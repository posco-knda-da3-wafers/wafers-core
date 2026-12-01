# 대시보드 조회 API 명세 (초안)

`wafers-dashboard`의 데모 API(`demo_fleet.json` 기반)를 실제 DB(`db/sql/001_schema_plain.sql`) 조회로 교체하기 위한 API 목록입니다.
구현 위치는 `wafers-core/api/app/` (FastAPI)를 가정합니다.

## 버전

### v0.1.0 (26/12/01)
- 최초 작성: 프론트 데모 데이터 ↔ DB 컬럼 매핑, 조회 API 9종 + 쓰기 API 2종

---

## 0. 공통 규약

| 항목 | 규칙 |
|---|---|
| 장비 키 | `tool_id` 문자열 (`'01M01'`~`'10M02'`, 20대). 프론트의 `module_id`/`cases` 키와 **동일 값**이므로 그대로 사용 |
| 모델 버전 | 쿼리 `model_version` 생략 시 `model_registry.is_active = TRUE` 인 버전 |
| 기준 시각 `as_of` | 백필 데이터는 과거 재생이라 "지금"이 없음 → 생략 시 **`max(predictions.checkpoint_ts)`** 를 현재 시각으로 간주. 모든 "현재 상태" API는 `as_of` 기준으로 계산 |
| 시각 표시 | `*_ts`는 `2000-01-01T00:00Z + 익명초`로 만든 **합성 시각**. 응답에 그대로 내려주되, 화면에는 날짜 대신 `HH:MM`·상대시간(“3시간 전”)만 쓰는 것을 권장 |
| 응답 헤더 | 프론트 기존 관례대로 `Cache-Control: no-store` |
| 제외 항목 | Stage 2(저압 vs 누출 유형 분해)는 **비활성** → 응답·화면에 유형 확률 넣지 않음 |

### 장비 상태(`status`) 판정 규칙 — 프론트 4단계에 맞춤

`as_of` 시점의 최신 `predictions` 1행 + 활성 `alarms` 기준:

| status | 조건 (위에서부터 우선) | 프론트 의미 |
|---|---|---|
| `priority` | `as_of < active_until` 인 P1 경보(`P1_new`/`P1_escalation`) 존재 | 6시간 내 냉각손실 위험 |
| `watch` | 활성 P2 경보(`P2_new`) | 24시간 내 위험 |
| `hold` | 최신 예측 `is_fresh = FALSE` 또는 `as_of`와 30분+ 차이 (비가동) | 판단 보류 |
| `watch` | `r2_triggered`/`r4_triggered` = TRUE | 고압 재가동 규칙 |

> 활성 경보는 장비가 멈춰도 12h 유지되므로 `hold`보다 우선.
> **`as_of` 미지정 시 장비별 자기 마지막 체크포인트 기준** (PHM 시각이 장비마다 몇 달씩 어긋나 있어 전역 시각 하나로는 19대가 `hold`가 됨). 지정 시 20대 공통 시각.
| `normal` | 그 외 | 정상 |

> 데모의 `fault` 값(`low-pressure`/`helium-leak`/`high-pressure`) 중 앞의 둘은 Stage 2 비활성으로 구분 불가 → `cooling-loss` 하나로 통합, 고압 규칙은 `high-pressure` 유지.
> 데모의 `pressure`(냉각압력 z-점수)는 모델 DB에 원천 센서 테이블이 없어 **현재 제공 불가** (아래 §4 참고).

---

## 1. 조회 API

### 1-1. `GET /api/fleet/summary` — 상단 KPI
대체 대상: `/api/demo-status`

```json
{
  "as_of": "2000-03-14T09:10:00Z",
  "model_version": "d0_unweighted_v1.0",
  "toolCount": 20,
  "counts": {"normal": 15, "watch": 3, "priority": 1, "hold": 1},
  "activeAlarms": 4,
  "alarmsLast24h": 3
}
```
- 소스: `predictions`(장비별 최신행), `alarms`(`active_until > as_of`), `model_registry`
- 데모의 `deliveryPercent`, `latencyMs`는 DB에 근거가 없음 → 제거하거나 별도 모니터링 값으로 대체

### 1-2. `GET /api/tools` — 장비 20대 현황판
대체 대상: `/api/operations-layout`, `/api/maintenance-layout`의 `cases`

```json
{
  "as_of": "...",
  "tools": [
    {
      "tool_id": "04M02",
      "status": "priority",
      "fault": "cooling-loss",
      "p1_prob": 0.4052,
      "p2_prob": 0.5814,
      "score": 0.4052,
      "is_fresh": true,
      "window_age_minutes": 2.4,
      "r2_triggered": false,
      "r4_triggered": false,
      "active_alarm": {"alarm_id": 10421, "alarm_tier": "P1_new", "fired_ts": "...", "active_until": "...", "ops_status": "new"}
    }
  ]
}
```
- `score` = priority면 `p1_prob`, 그 외 `p2_prob` (프론트 기존 필드 호환용)
- SQL 핵심: `DISTINCT ON (tool_id) ... WHERE checkpoint_ts <= :as_of ORDER BY tool_id, checkpoint_ts DESC` + 활성 경보 LEFT JOIN

### 1-3. `GET /api/tools/{tool_id}` — 장비 상세 헤더
- 1-2의 단일 장비 + `alarm_state`(디바운스 카운트 `p1_consec_count`/`p2_consec_count`, `p1_active_until`/`p2_active_until`)
- 임계값(`thr_p1`, `thr_p2`)을 함께 내려 게이지에 임계선 표시

### 1-4. `GET /api/tools/{tool_id}/predictions?from=&to=&step=` — 위험도 추이 차트
```json
{
  "tool_id": "04M02",
  "thr_p1": 0.180233, "thr_p2": 0.273669,
  "points": [{"ts": "...", "p1": 0.12, "p2": 0.21, "fresh": true, "r2": false, "r4": false}]
}
```
- 기본 범위: `as_of` 직전 48시간 (10분 간격 → 288점)
- `step=1h` 등 다운샘플 옵션 (구간 max 값). 장비당 최대 ~1.9만 행이라 장기 조회 시 필수
- 차트에 같은 구간의 경보 발령 지점을 겹치려면 1-5를 `tool_id`+기간으로 함께 호출

### 1-5. `GET /api/alarms` — 경보 목록
쿼리: `tool_id`, `tier`(`P1_new,P2_new,P1_escalation,PRESSURE_HIGH_R2,PRESSURE_HIGH_R4`), `ops_status`, `active_only`(bool), `from`, `to`, `limit`(기본 50), `offset`

```json
{
  "total": 431,
  "items": [
    {
      "alarm_id": 10421, "tool_id": "09M01", "alarm_tier": "P1_escalation",
      "fired_ts": "...", "active_until": "...", "is_active": true,
      "alarm_prob": 0.2087, "threshold_used": 0.180233,
      "parent_alarm_id": 10415, "ops_status": "new",
      "history_abs_share_pct": 84.2, "sensor_abs_share_pct": 15.8,
      "top_subsystem": "최근 고장 재발이력"
    }
  ]
}
```
- `top_subsystem`: 해당 경보 `alarm_causes` 중 `abs_share_pct` 최대 행의 `subsystem`
- 정렬: `fired_ts DESC` (인덱스 `alarms_status_fired` 활용)
- `eval_match_status`(사후 채점: 정탐/오경보)는 운영 화면에서는 숨기고, 분석 탭에서만 노출 권장

### 1-6. `GET /api/alarms/{alarm_id}` — 경보 상세 (알람 카드)
```json
{
  "alarm": { "...1-5 항목 전체...", "base_logit": -4.3006, "shap_model_track": "P1_6h" },
  "subsystems": [
    {"subsystem": "최근 고장 재발이력", "group": "history", "abs_share_pct": 61.0, "direction": "risk"}
  ],
  "causes": [
    {
      "rank_in_group": 1, "feature_group": "sensor", "feature_name": "ETCHPBNGASREADBACK__std_6h",
      "feature_kr": "PBN 가스 리드백 6h 변동성", "subsystem": "진공·가스 계통 변동이상",
      "feature_value": 0.381, "shap_logit": 0.2581, "direction": "risk",
      "abs_share_pct": 6.5, "recommended_action": "PBN 가스 리드백 안정성 ... 점검"
    }
  ],
  "parent": {"alarm_id": 10415, "alarm_tier": "P2_new"},
  "feedback": []
}
```
- `subsystems`: `alarm_causes`를 `subsystem`별로 `abs_share_pct` 합산 (6개 부위 막대그래프용)
- `causes`: 18행 전체. 프론트에서 이력 Top-3 / 센서 위험 Top-5 / 센서 보호 Top-2로 잘라 표시
- 카드 레이아웃은 `outputs/final_system/sample_alert_cards.json` 구조를 기준으로 맞춤

### 1-7. `GET /api/meta/features` — 피처·부위·권장조치 마스터
- `feature_subsystem_mapping` 18행 그대로. 프론트 툴팁·범례용, 앱 시작 시 1회 로드 후 캐시
- **지금 DB에 데이터 있음** → 가장 먼저 구현·연결 테스트하기 좋음

### 1-8. `GET /api/meta/model` — 운영 모델 정보
- `model_registry` 활성 행: `model_version`, `thr_p1`, `thr_p2`, `operating_point_preset`, `debounce_steps`, `cooldown_hours`, `pressure_high_rules_json`, `stage2_status`
- **지금 DB에 데이터 있음**

### 1-9. `GET /api/metrics?suite=&subset=` — 성능 지표 (분석 탭, 선택)
- `evaluation_metrics` 조회. 현재 0행(평가 CSV 미수령) → 후순위

---

## 2. 쓰기 API (정비 워크플로)

### 2-1. `PATCH /api/alarms/{alarm_id}` — 경보 확인/처리 상태 변경
```json
{"ops_status": "ack", "version_hint": "2000-03-14T09:10:00Z"}
```
- 허용 전이: `new → ack → in_progress → resolved` (`expired`는 시스템만 설정)
- `ack` 시 서버가 `ack_by`(세션 사용자), `ack_at` 기록
- 동시 수정 방지: 낙관적 잠금 (현재 프론트 work-orders의 `version` 방식 재사용)

### 2-2. `POST /api/feedback` — 현장 점검 결과 등록
```json
{
  "alarm_id": 10421, "tool_id": "09M01", "inspected_at": "...",
  "finding_code": "true_precursor", "actual_fault_type": "pressure_low",
  "affected_subsystem": "냉각유량 변동·제어이상", "action_taken": "...",
  "pm_reset_performed": false, "downtime_minutes": 45
}
```
- `maintenance_feedback` INSERT. `operator_id`는 바디가 아니라 **세션 사용자**로 서버가 채움
- `finding_code` ∈ `true_precursor, confirmed_fault, false_alarm, process_change, unable_to_verify`
- `alarm_id` NULL 허용 (미탐 고장 자발 등록)

---

## 3. 프론트 데모 → 실제 API 교체표

| 프론트 파일 | 현재 호출 | 교체 |
|---|---|---|
| `login.js` | `/api/demo-status` | `/api/fleet/summary` |
| `dashboard.js` (운영) | `/api/operations-layout` | `/api/fleet/summary` + `/api/tools` |
| `maintenance.js` (정비) | `/api/maintenance-layout` | `/api/tools` + `/api/alarms?active_only=true` |
| `workspace.js` | `/api/work-orders` (SQLite) | `/api/alarms` + `PATCH /api/alarms/{id}` + `POST /api/feedback` |
| `ion-mill.html` (단면도 팝업) | 정적 | `/api/alarms/{id}`의 `subsystems` → 부위 하이라이트 |

> work-orders(작업지시: 제출/승인/반려/완료)는 DB 스키마에 대응 테이블이 없음. `alarms.ops_status` + `maintenance_feedback`으로 충분한지, 별도 `work_orders` 테이블을 추가할지 팀 결정 필요.

---

## 4. 결정 필요 / 미해결

1. ~~냉각압력 실시간 값(`pressure`)~~ — **결정(26/12/01): 화면에서 제거.**
2. ~~인증~~ — **결정(26/12/01): 기존 대시보드 로그인(운영/정비 역할) 유지.** 대시보드 서버가 세션·역할 검사 후 `/api/*`를 core API로 프록시.
3. ~~`as_of` 재생 모드~~ — **결정(26/12/01): 마지막 시점 고정으로 시작** (재생 모드는 추후).
4. **운영점 프리셋 전환 UI** — `FA_0.5`~`FA_4.0` 전환 노출 여부 (핸드오프 문서 5-2 #4).
5. ~~work_orders 테이블~~ — **결정(26/12/01): 메인 DB로 이관** (`work_orders` 테이블 추가 예정).

## 5. 구현 순서 제안

1. `GET /api/meta/features`, `GET /api/meta/model` — 지금 있는 데이터로 프론트↔API 연결 검증
2. SQLAlchemy 모델 8개 매핑 (`api/app/models.py`, DDL은 SQL 파일이 원본이므로 `create_all` 대상에서 제외)
3. CSV 백필 후: `/api/tools`, `/api/fleet/summary` → 운영 현황판 교체
4. `/api/alarms`, `/api/alarms/{id}` → 경보 목록·카드
5. `/api/tools/{id}/predictions` → 추이 차트
6. 쓰기 API 2종 → 정비 워크플로
