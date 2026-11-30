# 모델 → DB 핸드오프 명세서 (최종 `D0` 18피처+무가중 기준)

> **기준 모델**: `Final_D0_unweighted` (`D0` 18피처, 불균형처리 `none`, 4초 HF 제외)
> **구현 패키지**: `ml/scripts/` (`config`, `data`, `features`, `model`, `alarm`, `explain`, `evaluate`, `streaming`, `train`, `predict`, `export_for_db`)
> **DB 기준 스키마**: `db/sql/001_schema.sql` (PostgreSQL + TimescaleDB)
> **근거 산출물**: `outputs/all_tools/final_system/`, `outputs/all_tools/operating_points/` (연구 단계 스크립트 `25_final_system.py`·`26_operating_point_sweep.py` 기준)

---

## 0. 시스템 범위 및 비활성/운영 정책 요약

| 구성요소 | 운영 상태 | DB 연동 정책 | 비고 |
|---|---|---|---|
| **메인 냉각손실 경보 (`P1` 6h / `P2` 24h)** | **운영 (활성)** | `predictions` → `alarm_state` → `alarms` 적재 | 3-GBDT(LGB/XGB/Cat) × 3폴드 로짓 앙상블(총 18모델), `P1=0.180233` / `P2=0.273669` (기본 FA 1.5 기준) |
| **원인 진단 (근사 앙상블 TreeSHAP)** | **운영 (활성)** | 경보 발령 시 `alarm_causes` 적재 | 이력(8피처) / 센서(10피처) 분리, 음수(보호요인) 포함 원값 저장, 6개 설비 부위 매핑 |
| **고압(`pressure_high`) 재가동 규칙** | **운영 (`R2`/`R4`만 활성)** | `predictions`(또는 별도 규칙 플래그) 및 `alarms`(`tier=PRESSURE_HIGH_R2/R4`) 적재 | **`R2`**(12h+ 정지 후 재가동 2h 이내), **`R4`**(`R2` OR 24h 내 고압 재발)만 운영; `R3`/`R5`는 참고용 제외 |
| **Stage 2 (저압 vs 누출 유형 분해)** | **비활성 (`disabled`)** | **`alarms` / 알람 카드 / 운영 API에서 완전 제외** | `model_registry.stage2_status = 'disabled'`, 과거 참고 지표만 `evaluation_metrics`에 선택 보관 |
| **4초 HF 피처 / 7단계 SSL DL 피처** | **미채택 (제외)** | DB 수집·추론 파이프라인 불필요 | 3단계·7단계 검증 결과 `D0` 18피처 대비 실익 부재로 기각 |

---

## 1. 입력 측 요구사항 (모델 추론에 필요한 원천 데이터)

### 1-1. 시간 해상도 및 장비 키
- **장비 키 (`tool_id`)**: `VARCHAR(16)` — 20대 이온밀 장비 코드 (`01M01`, `01M02`, ..., `10M02`).
- **원천 텔레메트리 해상도**: 약 **4초** 주기 (`ml/data/interim/<tool_id>.parquet`), 이 중 `FIXTURESHUTTERPOSITION = 1`(실제 식각 구간) 행을 집계하여 **10분(600초) 체크포인트 격자**에서 추론한다.
  - **시각 타입 주의**: PHM 2018 원본 `time`은 익명화된 정수 초(`BIGINT`)이므로, 운영 DB에서는 `event_ts (TIMESTAMPTZ)`와 원본 호환용 `epoch_sec (BIGINT)`(또는 기준 시각 매핑) 정책을 확정해야 한다.
- **신선도 게이트 (`is_fresh`)**: 체크포인트 시점 `t` 기준 마지막 식각 행(`FIXTURESHUTTERPOSITION = 1`) 이후 경과 시간 `window_age_minutes <= 30`일 때만 유효 추론·발령 대상으로 인정한다(`>30`분은 비가동/판단 보류, `predictions`에는 `is_fresh=FALSE`로 기록하되 발령·디바운스 카운트 리셋).

### 1-2. 원천 텔레메트리 필요 컬럼 (`raw_telemetry_4s`)
최종 `D0` 18피처 중 **센서·PM 계열 10피처**와 **신선도·고압 R2 규칙** 계산에 실제로 필요한 최소 원천 컬럼은 **키/맥락 5개 + 물리센서 5개 + 사용량 카운터 3개 = 총 13컬럼**이다 (`FLOWCOOL_RESIDUAL`이 `D0`에 없으므로 `ETCHBEAMCURRENT` 및 잔차 회귀도 추론 시 불필요; 단, 향후 재학습·확장을 위해 원본 16센서 전체 보관을 권장).

| 구분 | 원천 컬럼명 | 타입 | 결측/특이사항 | 생성되는 `D0` 피처 / 운영 규칙 |
|---|---|---|---|---|
| 키/시각 | `Tool` (`tool_id`) | `VARCHAR(16)` | NOT NULL | 장비 파티션·정규화·상태머신 키 |
| 키/시각 | `time` | `BIGINT` / `TIMESTAMPTZ` | NOT NULL, 장비별 오름차순 | 10분 체크포인트·`window_age_minutes`·`R2` 공백 계산 |
| 공정 상태 | `FIXTURESHUTTERPOSITION` | `SMALLINT` | `1` = 식각 중 (`0,1,2,3,255`) | 식각 행 필터, `window_age_minutes`, `etch_hours_since_source_reset`, `R2` 정지/재가동 감지 |
| 운전 조건 | `recipe` | `INTEGER` | NOT NULL (식각 행) | 계층 강건 정규화 키 `(recipe, recipe_step) -> recipe -> tool` |
| 운전 조건 | `recipe_step` | `SMALLINT` / `DOUBLE` | NULL 시 `-1` 치환 | 계층 강건 정규화 키 |
| 물리센서 ① | `ETCHPBNGASREADBACK` | `DOUBLE` | 강건 z-정규화 후 `[-15, 15]` 클리핑 | `ETCHPBNGASREADBACK__std_6h`, `ETCHPBNGASREADBACK__w100_std` |
| 물리센서 ② | `ACTUALROTATIONANGLE` | `DOUBLE` | **5개 장비에서 상수/NULL** (GBDT가 NULL 네이티브 처리) | `ACTUALROTATIONANGLE__std_6h` |
| 물리센서 ③ | `FLOWCOOLPRESSURE` | `DOUBLE` | 강건 z-정규화 + 소스리셋 후 24h 기준선 필요 | `FLOWCOOLPRESSURE__drift_vs_post_reset` |
| 물리센서 ④ | `FLOWCOOLFLOWRATE` | `DOUBLE` | 강건 z-정규화 후 `[-15, 15]` 클리핑 | `FLOWCOOLFLOWRATE__std_6h` |
| 물리센서 ⑤ | `IONGAUGEPRESSURE` | `DOUBLE` | **비클리핑** 강건 z-점수 `< -3.0` 비율 | `IONGAUGEPRESSURE__frac_below_n3_24h` |
| PM 카운터 ① | `ETCHSOURCEUSAGE` | `DOUBLE` | 톱니 하강폭 `>= 0.5` 시 리셋(PM) 판정 | `hours_since_source_reset`, `etch_hours_since_source_reset`, `FLOWCOOLPRESSURE__drift_vs_post_reset` 기준시점 |
| PM 카운터 ② | `ETCHAUXSOURCETIMER` | `DOUBLE` | 톱니 하강폭 `>= 0.5` 시 리셋 판정 | `hours_since_aux_reset` |
| PM 카운터 ③ | `ETCHAUX2SOURCETIMER` | `DOUBLE` | 톱니 하강폭 `>= 0.5` 시 리셋 판정 | `hours_since_aux2_reset` |

> **센서 10피처 계산 윈도우 요약** (`ml/scripts/features.py`·`streaming.py` 기준, **폴드별 3개 전처리기 `0.40/0.475/0.55` 필수**):
> - `w100`: 동일 가동 세션(30분 이상 공백 미교차) 내 최근 식각 100행 (`MIN_ROWS_IN_WINDOW = 10` 미만 시 NULL).
> - `6h` / `24h`: 체크포인트 직전 6시간/24시간 식각 행 기준 (`>= 10`행 미만 시 NULL).
> - `drift_vs_post_reset`: 직전 `source_reset` 이후 최소 24h 경과 및 리셋 직후 24h 내 식각 행 `>= 100`개 충족 시 `mean_6h(FLOWCOOLPRESSURE) - reset_24h_baseline` (미충족 시 NULL).

### 1-3. 고장 이력 원천 테이블 (`fault_events`)
`D0`의 **고장 이력 8피처**(SHAP 비중 75.4%)와 고압 **`R4`** 규칙, 그리고 `R2` 공백 계산 시 "고장 유발 정지 제외"를 위해 아래 테이블이 필수적이다 (`ml/data/interim/faults.parquet` 기반).

| 컬럼명 | 타입 | 제약 | 설명 / 예시값 |
|---|---|---|---|
| `fault_id` | `BIGSERIAL` | PK | 내부 고유 ID |
| `tool_id` | `VARCHAR(16)` | NOT NULL, INDEX | 예: `'01M01'` |
| `fault_ts` | `TIMESTAMPTZ` (또는 `BIGINT`) | NOT NULL, INDEX | 고장 발생 시각 (원천 `time`: `6533184`) |
| `fault_type` | `VARCHAR(32)` | NOT NULL, CHECK | `'pressure_low'`, `'leak'`, `'pressure_high'` (3종 정규화 코드) |
| `fault_name` | `VARCHAR(128)` | NULL | 원천 고장명 (예: `'FlowCool Pressure Dropped Below Limit'`) |
| `is_merged_canonical` | `BOOLEAN` | NOT NULL DEFAULT TRUE | **중복 병합 규칙 적용 여부**: 동일 `tool_id`+`fault_type`에서 1h 이내 연타 OR 사이 식각 가동 `< 20분`이면 1건으로 병합 (`FAULT_MERGE_HOURS=1`, `FAULT_MIN_ETCHING_MINUTES=20`) |
| `is_onset` | `BOOLEAN` | NULL | 초발 에피소드 여부: 직전 동일(또는 냉각손실 통합) 고장 대비 달력 `>= 24h` AND 실 식각 `>= 6h` 경과 |

- **산출되는 `D0` 이력 8피처 (체크포인트 `t` 기준, 엄격 인과 `fault_ts <= t`)**:
  1. `hours_since_fault_any` (전체 3유형 통합 직전 고장 경과시간, h)
  2. `hours_since_fault_pressure_low`
  3. `hours_since_fault_pressure_high` (**고압 `R4` 규칙 `<= 24.0h`에도 사용**)
  4. `hours_since_fault_leak`
  5. `faults_last_24h` (과거 24h 내 병합 고장 건수)
  6. `faults_last_7d` (과거 7일 내 병합 고장 건수)
  7. `hours_since_fault_cooling_loss` (`pressure_low` ∪ `leak` 통합 직전 경과시간, h)
  8. `log1p_hours_since_cooling_loss` (`ln(1 + hours_since_fault_cooling_loss)`)

---

## 2. 출력 측 테이블 제안 (DDL 수준 스키마 및 실제 예시값)

> 타입 표기는 PostgreSQL(TimescaleDB 호환) 표준 기준이며, MySQL/SQLite 등 타 RDBMS로 1:1 매핑 가능하다.

### 2-1. `model_registry` (모델 버전·하이퍼파라미터·임계값 마스터)
- **PK**: `model_version` (`VARCHAR(64)`)
- **역할**: 추론·SHAP·대시보드가 참조하는 단일 진실원천(SSOT). 운영점 전환(6단계 스윕) 시 임계값 프리셋 관리 포함.

| 컬럼명 | 타입 | 제약 | 설명 | 실제 예시값 (`Final_D0_unweighted`) |
|---|---|---|---|---|
| `model_version` | `VARCHAR(64)` | PK | 배포 버전 ID | `'d0_unweighted_v1.0'` |
| `model_name` | `VARCHAR(64)` | NOT NULL | 모델 식별명 | `'Final_D0_unweighted'` |
| `config_fingerprint` | `CHAR(64)` | NOT NULL, UNIQUE | SHA-256 설정 해시 | `'4b746c90678b955f1eb5a187114207ea6126a5b4a850641e7c7dbaf1acaff82b'` |
| `features_json` | `JSONB` | NOT NULL | **정확한 18피처 목록·순서** (순서 변경 금지) | `["hours_since_fault_any", ..., "hours_since_aux_reset"]` |
| `imbalance_method` | `VARCHAR(32)` | NOT NULL | 불균형 처리 방식 | `'none'` (`es_weighted=false`) |
| `thr_p1` | `DOUBLE PRECISION` | NOT NULL | P1(6h) 운영 임계값 (기본 cal 0.8 FA/wk) | `0.180233` |
| `thr_p2` | `DOUBLE PRECISION` | NOT NULL | P2(24h) 운영 임계값 (기본 cal 1.5 FA/wk) | `0.273669` |
| `operating_point_preset` | `VARCHAR(32)` | NOT NULL | 활성 운영점 프리셋 (6단계 연동) | `'FA_1.5_balanced'` (대안: `FA_1.0_fp_costly`, `FA_2.0_fn_costly` 등) |
| `debounce_steps` | `SMALLINT` | NOT NULL | 연속 임계 초과 횟수 | `2` (20분) |
| `cooldown_hours` | `DOUBLE PRECISION` | NOT NULL | active 유지 및 재알림 억제 시간 | `12.0` |
| `p1_escalation_enabled` | `BOOLEAN` | NOT NULL | P2 쿨다운 중 P1 긴급 승격 허용 | `TRUE` |
| `fold_weights_json` | `JSONB` | NOT NULL | 3-Fold 확장창 가중치 | `[0.25, 0.35, 0.40]` |
| `fam_weights_p1_json` | `JSONB` | NOT NULL | P1 패밀리 로짓 가중치 | `{"lgb": 0.32577, "xgb": 0.32851, "cat": 0.34572}` |
| `fam_weights_p2_json` | `JSONB` | NOT NULL | P2 패밀리 로짓 가중치 | `{"lgb": 0.30288, "xgb": 0.31475, "cat": 0.38237}` |
| `locked_trees_json` | `JSONB` | NOT NULL | Fold3 고정 트리수 및 XGB `best_iteration` 범위 | `{"p1_fold3":{"lgb":299,"xgb":250,"cat":84},"p2_fold3":{"lgb":250,"xgb":216,"cat":80},"xgb_iter_end":{"p1_f1":263,"p1_f2":236,"p2_f1":210,"p2_f2":221}}` |
| `split_spec_json` | `JSONB` | NOT NULL | 학습·튜닝·보정·테스트 분할 및 purge | `{"folds":[["fold1",0.4,0.475],["fold2",0.475,0.55],["fold3",0.55,null]],"cal":[0.55,0.7],"test":[0.7,1.0],"purge_h":72}` |
| `stage2_status` | `VARCHAR(32)` | NOT NULL | Stage 2 상태 (**비활성 고정**) | `'disabled'` |
| `pressure_high_rules_json` | `JSONB` | NOT NULL | 활성 고압 규칙 목록 | `["R2","R4"]` |
| `artifact_uri` | `TEXT` | NOT NULL | 18개 네이티브 모델 + 전처리 기준 파일 경로 | `'outputs/all_tools/final_system/models/'` |
| `is_active` | `BOOLEAN` | NOT NULL | 현재 운영 모델 여부 | `TRUE` |
| `created_at` | `TIMESTAMPTZ` | NOT NULL | 등록 시각 | `'2026-11-30T08:50:00+09:00'` |

---

### 2-2. `feature_subsystem_mapping` (18피처 → 6부위 → 권장조치 마스터)
- **PK**: `feature_name` (`VARCHAR(64)`)
- **원천 파일**: `outputs/all_tools/final_system/feature_subsystem_mapping_18.csv` (18행 그대로 적재 가능)

| 컬럼명 | 타입 | 제약 | 설명 | 실제 예시값 |
|---|---|---|---|---|
| `feature_name` | `VARCHAR(64)` | PK | 모델 피처 코드명 | `'FLOWCOOLFLOWRATE__std_6h'` |
| `feature_order` | `SMALLINT` | NOT NULL, UNIQUE | `D0` 입력 벡터 순서 (`0`~`17`) | `13` |
| `feature_group` | `VARCHAR(16)` | NOT NULL, CHECK | `'history'` (8개) / `'sensor'` (10개) | `'sensor'` |
| `subsystem` | `VARCHAR(64)` | NOT NULL | 6개 설비 부위명 (빈 부위 없음) | `'냉각유량 변동·제어이상'` |
| `kr_name` | `VARCHAR(64)` | NOT NULL | 현장 표시 한글명 | `'냉각유량 6h 변동성'` |
| `physical_meaning` | `TEXT` | NOT NULL | 물리적 의미 설명 | `'최근 6h FlowCool 유량 표준편차'` |
| `recommended_action` | `TEXT` | NOT NULL | 현장 점검 권장 조치 | `'냉각수 유량 제어기(MFC)·공급 펌프 유량 변동성 점검'` |

- **6개 설비 부위 목록 (18피처 1:1 커버)**:
  1. `최근 고장 재발이력` (history, 8피처)
  2. `진공·가스 계통 변동이상` (sensor, 3피처)
  3. `연속 고부하·소모품/PM 경과` (sensor, 4피처)
  4. `냉각압력 PM기준 드리프트` (sensor, 1피처)
  5. `냉각유량 변동·제어이상` (sensor, 1피처)
  6. `회전 기구부 변동이상` (sensor, 1피처)

---

### 2-3. `predictions` (10분 체크포인트별 시계열 추론 로그)
- **PK (복합키)**: `(tool_id, checkpoint_ts, model_version)`
- **권장 인덱스 / 파티셔닝**: `checkpoint_ts` 기준 월/주 단위 파티셔닝 (TimescaleDB hypertable 권장 — 20대 × 10분 = 일 2,880행, 연 약 105만 행 규모로 매우 경량).

| 컬럼명 | 타입 | 제약 | 설명 | 예시값 |
|---|---|---|---|---|
| `tool_id` | `VARCHAR(16)` | PK, NOT NULL | 장비 ID | `'01M02'` |
| `checkpoint_ts` | `TIMESTAMPTZ` | PK, NOT NULL | 10분 체크포인트 시각 | `'2026-11-30T09:10:00+09:00'` |
| `model_version` | `VARCHAR(64)` | PK, FK → `model_registry` | 추론 모델 버전 | `'d0_unweighted_v1.0'` |
| `is_fresh` | `BOOLEAN` | NOT NULL | `window_age_minutes <= 30` 여부 | `TRUE` |
| `window_age_minutes` | `DOUBLE PRECISION` | NULL | 마지막 식각 행 이후 경과(분) | `2.4` |
| `p1_prob` | `DOUBLE PRECISION` | NULL | P1(6h) 냉각손실 예측 확률 `[0, 1]` | `0.4052` |
| `p2_prob` | `DOUBLE PRECISION` | NULL | P2(24h) 냉각손실 예측 확률 `[0, 1]` | `0.5814` |
| `p1_logit` | `DOUBLE PRECISION` | NULL | P1 앙상블 로짓 (SHAP 정합성 검증용) | `-0.3839` |
| `p2_logit` | `DOUBLE PRECISION` | NULL | P2 앙상블 로짓 | `0.3285` |
| `r2_triggered` | `BOOLEAN` | NOT NULL DEFAULT FALSE | 고압 규칙 `R2` (12h+ 정지 후 2h 내 재가동) | `FALSE` |
| `r4_triggered` | `BOOLEAN` | NOT NULL DEFAULT FALSE | 고압 규칙 `R4` (`R2` OR 24h 내 고압 재발) | `FALSE` |
| `features_snapshot_json` | `JSONB` | NULL | (선택) 18피처 입력값 스냅샷 (감사·재현용; 용량 절감 시 발령 시점만 저장 가능) | `{"hours_since_fault_cooling_loss":15.32,"FLOWCOOLFLOWRATE__std_6h":1.682,...}` |
| `created_at` | `TIMESTAMPTZ` | NOT NULL DEFAULT NOW() | 적재 시각 | `'2026-11-30T09:10:03+09:00'` |

---

### 2-4. `alarms` (발령 이벤트 및 라이프사이클 관리)
- **PK**: `alarm_id` (`BIGSERIAL` 또는 `UUID`)
- **UNIQUE 제약**: `(tool_id, fired_ts, alarm_tier, model_version)` (재시도·재시작 시 중복 발령 방지!)
- **인덱스**: `(tool_id, active_until DESC)`, `(ops_status, fired_ts DESC)`
- **중요 구분**: 실시간 운영 상태(`ops_status`: `new`/`active`/`ack`/`resolved`/`expired`)와 사후 고장 매칭 채점 상태(`eval_match_status`: `new_alarm`/`covered_by_active`/`late`/`missed`/`false_alarm`)는 시점이 다르므로 별도 컬럼으로 분리한다.

| 컬럼명 | 타입 | 제약 | 설명 | 실제 예시값 (`sample_alert_cards.json` 기반) |
|---|---|---|---|---|
| `alarm_id` | `BIGSERIAL` | PK | 고유 발령 ID | `10421` |
| `tool_id` | `VARCHAR(16)` | NOT NULL, INDEX | 장비 ID | `'09M01'` |
| `model_version` | `VARCHAR(64)` | NOT NULL, FK → `model_registry` | 모델 버전 | `'d0_unweighted_v1.0'` |
| `fired_ts` | `TIMESTAMPTZ` | NOT NULL | 실제 경보 발령 시각 | `'2026-11-30T09:10:00+09:00'` |
| `active_until` | `TIMESTAMPTZ` | NOT NULL | 12h active/쿨다운 만료 시각 (`fired_ts + 12h`; 고압 규칙은 규칙별 만료) | `'2026-11-30T21:10:00+09:00'` |
| `alarm_domain` | `VARCHAR(24)` | NOT NULL, CHECK | `'cooling_loss'` / `'pressure_high_rule'` | `'cooling_loss'` |
| `alarm_tier` | `VARCHAR(32)` | NOT NULL, CHECK | `'P1_new'`, `'P2_new'`, `'P1_escalation'`, `'PRESSURE_HIGH_R2'`, `'PRESSURE_HIGH_R4'` | `'P1_escalation'` |
| `is_escalation` | `BOOLEAN` | NOT NULL DEFAULT FALSE | P2 쿨다운 중 P1 긴급 승격 여부 | `TRUE` |
| `parent_alarm_id` | `BIGINT` | NULL, FK → `alarms(alarm_id)` | `P1_escalation` 시 기존 활성 P2 경보 ID 참조 | `10415` |
| `alarm_prob` | `DOUBLE PRECISION` | NULL | 발령 모델 확률 (`P1_6h` 또는 `P2_24h`; 규칙 경보는 NULL) | `0.2087` |
| `threshold_used` | `DOUBLE PRECISION` | NULL | 발령 시 적용된 임계값 (`0.180233` 또는 `0.273669`) | `0.180233` |
| `shap_model_track` | `VARCHAR(32)` | NULL | 원인진단에 사용된 모델 트랙 (`'P1_6h'` / `'P2_24h'` / `NULL`) | `'P1_6h'` |
| `base_logit` | `DOUBLE PRECISION` | NULL | 앙상블 기준 로짓 (`P1=-4.3006` 등) | `-4.3006` |
| `history_abs_share_pct` | `DOUBLE PRECISION` | NULL | 발령 SHAP 중 고장이력 `\|SHAP\|` 비중(%) | `84.2` |
| `sensor_abs_share_pct` | `DOUBLE PRECISION` | NULL | 발령 SHAP 중 10분 센서 `\|SHAP\|` 비중(%) | `15.8` |
| `is_onset_candidate` | `BOOLEAN` | NULL | 인과적 초발 후보 여부 (발령 시점 기준 직전 냉각고장 `>=24h` & 식각 `>=6h` 또는 이력 없음) | `FALSE` |
| `ops_status` | `VARCHAR(24)` | NOT NULL DEFAULT `'new'` | 실시간 운영 상태: `'new'`, `'ack'`, `'in_progress'`, `'resolved'`, `'expired'` | `'new'` |
| `ack_by` / `ack_at` | `VARCHAR(64)` / `TIMESTAMPTZ` | NULL | 담당자 확인자·확인 시각 | `NULL` |
| `eval_match_status` | `VARCHAR(24)` | NULL | 사후 배치 채점 결과: `'new_alarm'`, `'covered_by_active'`, `'late'`, `'false_alarm'` | `'new_alarm'` |
| `matched_fault_id` | `BIGINT` | NULL, FK → `fault_events` | 사후 매칭된 실제 고장 ID | `NULL` |
| `dispatch_fire_lead_hours` | `DOUBLE PRECISION` | NULL | 사후 검증: 실제 발령 시점 기준 선행시간(h) | `21.23` |
| `lead_hours_effective` | `DOUBLE PRECISION` | NULL | 사후 검증: 24h 내 유효 커버 선행시간(h) | `21.23` |

> **Stage 2 제외 명시**: `alarms` 테이블에는 `stage2_leak_prob` / `predicted_subtype` 컬럼을 두지 않는다(비활성 확정).

---

### 2-5. `alarm_causes` (발령별 근사 앙상블 TreeSHAP 원인 분해)
- **PK**: `(alarm_id, cause_level, rank_no)` 또는 `cause_id (BIGSERIAL)` + `UNIQUE(alarm_id, feature_name)`
- **FK**: `alarm_id` → `alarms(alarm_id)` (`ON DELETE CASCADE`), `feature_name` → `feature_subsystem_mapping(feature_name)`
- **권장 적재 방식**: 발령 1건당 Top-k(권장: **이력 Top-3 + 센서 위험요인 Top-5 + 센서 보호요인 Top-2**, 또는 **18피처 전체 저장** — 18행 × 일 3.3건 = 일 ~60행으로 초경량이어서 전체 18피처 또는 부위별 6행+피처 Top-k 저장 모두 부담 없음).

| 컬럼명 | 타입 | 제약 | 설명 | 실제 예시값 (`01M02` P1 경보) |
|---|---|---|---|---|
| `cause_id` | `BIGSERIAL` | PK | 고유 행 ID | `88201` |
| `alarm_id` | `BIGINT` | NOT NULL, FK → `alarms` | 대상 발령 ID | `10410` |
| `rank_in_group` | `SMALLINT` | NOT NULL | 그룹(`history`/`sensor`) 내 기여 순위 (`1, 2, ...`) | `1` |
| `feature_group` | `VARCHAR(16)` | NOT NULL, CHECK | `'history'` / `'sensor'` | `'sensor'` |
| `subsystem` | `VARCHAR(64)` | NOT NULL | 6개 설비 부위명 | `'진공·가스 계통 변동이상'` |
| `feature_name` | `VARCHAR(64)` | NOT NULL, FK → `feature_subsystem_mapping` | 원인 피처 코드명 | `'ETCHPBNGASREADBACK__std_6h'` |
| `feature_kr` | `VARCHAR(64)` | NOT NULL | 한글명 (조회 성능용 비정규화) | `'PBN 가스 리드백 6h 변동성'` |
| `feature_value` | `DOUBLE PRECISION` | NULL | 발령 시점 피처 입력값 (결측 시 NULL) | `0.381` |
| `shap_logit` | `DOUBLE PRECISION` | NOT NULL | **음수 포함 원값** 근사 앙상블 로짓 SHAP | `0.2581` |
| `direction` | `VARCHAR(16)` | NOT NULL, CHECK | `'risk'` (`shap_logit > 0`) / `'protective'` (`< 0`) / `'neutral'` | `'risk'` |
| `abs_share_pct` | `DOUBLE PRECISION` | NOT NULL | 전체 `Σ\|SHAP\|` 대비 비중(%) | `6.5` (부위 합산 `11.2`) |
| `group_abs_share_pct` | `DOUBLE PRECISION` | NOT NULL | 동일 그룹(센서 또는 이력) 내 `\|SHAP\|` 비중(%) | `35.1` (부위 합산 `60.7`) |
| `recommended_action` | `TEXT` | NOT NULL | 현장 점검 권장 조치 | `'PBN 가스 리드백 안정성 및 챔버 이온게이지 진공 하한 이탈 점검'` |
| `shap_method` | `VARCHAR(48)` | NOT NULL | 설명 산출 방식 | `'approx_ensemble_fold_logit_shap'` |

---

### 2-6. `evaluation_metrics` (대시보드용 검증 성능·95% CI·운영점 스윕)
- **PK**: `metric_id` (`BIGSERIAL`) + `UNIQUE(model_version, eval_suite, subset, track_or_rule, operating_point, metric_name)`
- **역할**: 5단계 최종 평가(`final_alarm_burden.csv`, `final_bootstrap_ci.csv`, `pressure_high_rules.csv`) + 6단계 운영점 스윕(`operating_point_sweep.csv`, `scenario_recommendations.csv`, `operating_point_bootstrap_ci.csv`)을 대시보드에서 즉시 조회.

| 컬럼명 | 타입 | 제약 | 설명 | 실제 예시값 |
|---|---|---|---|---|
| `metric_id` | `BIGSERIAL` | PK | 고유 ID | `1` |
| `model_version` | `VARCHAR(64)` | NOT NULL, FK → `model_registry` | 평가 대상 모델 버전 | `'d0_unweighted_v1.0'` |
| `eval_suite` | `VARCHAR(32)` | NOT NULL | `'final_test_70_100'`, `'operating_point_sweep'`, `'pressure_high_rules'`, `'stage2_reference_only'` | `'operating_point_sweep'` |
| `subset` | `VARCHAR(24)` | NOT NULL | `'all_20_tools'` / `'excl_03M02'` | `'all_20_tools'` |
| `track_or_rule` | `VARCHAR(48)` | NOT NULL | `'P1_OR_P2'`, `'P2_24h'`, `'P1_6h'`, `'R2'`, `'R4'` | `'P1_OR_P2'` |
| `operating_point` | `VARCHAR(32)` | NOT NULL | 보정 FA 목표 또는 규칙명 (`'FA_0.5'`~`'FA_4.0'`, `'default'`) | `'FA_1.5'` |
| `scenario_tag` | `VARCHAR(64)` | NULL | 시나리오 권장 태그 (6단계) | `'현재(1.5), R=10최적, C(<=4/d)'` |
| `metric_name` | `VARCHAR(48)` | NOT NULL | 지표명 (`obs_cov`, `cons_cov`, `onset_cov`, `precision`, `f2_obs`, `pr_auc`, `brier`, `fa_wk`, `dispatches_per_day`, `sav_cons_R10` 등) | `'f2_obs'` |
| `metric_value` | `DOUBLE PRECISION` | NOT NULL | 점추정치 | `0.6292` |
| `ci_lo` | `DOUBLE PRECISION` | NULL | 장비 클러스터 부트스트랩(B=2,000) 95% CI 하한 | `0.37422` |
| `ci_hi` | `DOUBLE PRECISION` | NULL | 장비 클러스터 부트스트랩(B=2,000) 95% CI 상한 | `0.75706` |
| `ci_method` | `VARCHAR(32)` | NULL | `'tool_cluster_b2000'` / `'event_block_b2000'` | `'tool_cluster_b2000'` |
| `extra_json` | `JSONB` | NULL | 임계값(`thr_p1`, `thr_p2`), 미탐/헛출동 건수 등 보조 메타 | `{"thr_p1":0.18023,"thr_p2":0.27367,"fn_obs":52,"fp_dispatch":240,"disp_day":3.27}` |
| `evaluated_at` | `TIMESTAMPTZ` | NOT NULL | 산출 시각 | `'2026-11-30T09:22:14+09:00'` |

---

### 2-7. `(선택)` `maintenance_feedback` (현장 점검 결과 → 향후 재학습 라벨 환류)
- **PK**: `feedback_id` (`BIGSERIAL`)
- **FK**: `alarm_id` → `alarms(alarm_id)` (NULL 허용: 미탐 고장 후 자발적 등록 지원)

| 컬럼명 | 타입 | 제약 | 설명 | 예시값 |
|---|---|---|---|---|
| `feedback_id` | `BIGSERIAL` | PK | 점검 피드백 ID | `501` |
| `alarm_id` | `BIGINT` | NULL, FK → `alarms` | 연계된 경보 ID (미탐 고장은 NULL) | `10421` |
| `tool_id` | `VARCHAR(16)` | NOT NULL | 장비 ID | `'09M01'` |
| `inspected_at` | `TIMESTAMPTZ` | NOT NULL | 현장 점검 완료 시각 | `'2026-11-30T10:30:00+09:00'` |
| `operator_id` | `VARCHAR(64)` | NOT NULL | 점검 엔지니어 ID | `'eng_kim01'` |
| `finding_code` | `VARCHAR(32)` | NOT NULL, CHECK | `'true_precursor'`(이상 확인·예방조치), `'confirmed_fault'`(고장 발생), `'false_alarm'`(정상), `'process_change'`(레시피/PM 영향), `'unable_to_verify'` | `'true_precursor'` |
| `actual_fault_type` | `VARCHAR(32)` | NULL | 확인된 고장 유형 (`'pressure_low'`, `'leak'`, `'pressure_high'`, `'other'`, `NULL`) | `'pressure_low'` |
| `affected_subsystem` | `VARCHAR(64)` | NULL | 실제 이상 발견 부위 (SHAP 검증용) | `'냉각유량 변동·제어이상'` |
| `action_taken` | `TEXT` | NULL | 수행한 정비/조치 내용 | `'FlowCool 레귤레이터 압력 재조정 및 라인 누설 점검'` |
| `pm_reset_performed` | `BOOLEAN` | NOT NULL DEFAULT FALSE | 부품 교체/PM 수행 여부 (향후 기준선 재설정 트리거) | `FALSE` |
| `downtime_minutes` | `INTEGER` | NULL | 비가동 소요 시간(분) | `45` |
| `usable_for_retrain` | `BOOLEAN` | NOT NULL DEFAULT TRUE | 재학습 라벨 편입 가능 여부 (예방 조치로 고장이 회피된 `true_precursor`는 우측절단/양성 검토 필요) | `TRUE` |

---

### 2-8. `(운영 필수 보조)` `alarm_state` (상태머신 영속 테이블)
- **PK**: `(tool_id, model_version)` — 장비당 정확히 1행 (20행 고정). 3절의 10분 주기 상태머신이 프로세스 재시작·장애 복구 시에도 100% 동일하게 동작하도록 유지한다.

| 컬럼명 | 타입 | 제약 | 설명 | 예시값 |
|---|---|---|---|---|
| `tool_id` | `VARCHAR(16)` | PK | 장비 ID | `'09M01'` |
| `model_version` | `VARCHAR(64)` | PK, FK → `model_registry` | 모델 버전 | `'d0_unweighted_v1.0'` |
| `last_checkpoint_ts` | `TIMESTAMPTZ` | NULL | 직전 평가 체크포인트 시각 (연속성 `<= 15분` 검증용) | `'2026-11-30T09:00:00+09:00'` |
| `p1_consec_count` | `SMALLINT` | NOT NULL DEFAULT 0 | P1 연속 `fresh & prob >= thr_p1` 횟수 (`>= 2` 시 디바운스 통과) | `1` |
| `p2_consec_count` | `SMALLINT` | NOT NULL DEFAULT 0 | P2 연속 `fresh & prob >= thr_p2` 횟수 (`>= 2` 시 디바운스 통과) | `2` |
| `p1_active_until` | `TIMESTAMPTZ` | NULL | P1 active/쿨다운 만료 시각 (`t < p1_active_until` 동안 P1 억제) | `NULL` |
| `p2_active_until` | `TIMESTAMPTZ` | NULL | P2 active/쿨다운 만료 시각 (`t < p2_active_until` 동안 P2 억제, P1은 승격 가능) | `'2026-11-30T18:40:00+09:00'` |
| `active_alarm_id` | `BIGINT` | NULL, FK → `alarms` | 현재 활성 경보 ID (`P1_escalation` 시 `parent_alarm_id`로 연결) | `10415` |
| `r2_active_until` | `TIMESTAMPTZ` | NULL | 고압 `R2` 중복 알림 억제 만료 시각 (선택: 재가동 2h 창당 1회) | `NULL` |
| `r4_active_until` | `TIMESTAMPTZ` | NULL | 고압 `R4` 중복 알림 억제 만료 시각 (선택) | `NULL` |
| `updated_at` | `TIMESTAMPTZ` | NOT NULL DEFAULT NOW() | 마지막 갱신 시각 | `'2026-11-30T09:00:02+09:00'` |

---

## 3. 10분 주기 운영 흐름 및 상태머신 설계

### 3-1. 10분 체크포인트 실행 순서 (장비별 트랜잭션)

```
[매 10분 정각 t (예: 09:10:00)]
  │
  ├─ 1) 원천 수집 조회
  │     - raw_telemetry_4s: 최근 24h 식각 행(shutter=1) + 카운터 3종 (증분 상태 활용 시 최근 10분+롤링 버퍼)
  │     - fault_events: 해당 장비 최근 7d 병합 고장 이력 (fault_ts <= t)
  │
  ├─ 2) 인과 18피처 + 신선도 + 고압 R2/R4 변수 계산 (features.py / streaming.py)
  │     - 진입부 멱등성 가드: t <= last_checkpoint_ts(중복/역순)이면 상태·버퍼 변경 없이 즉시 skip
  │     - 폴드별 3개 저장 전처리 기준(ref 0.40/0.475/0.55, 단일 복제 금지) 적용
  │     - window_age_minutes 산출 -> is_fresh = (window_age_minutes <= 30)
  │     - R2 = (last_nonfault_gap_hours >= 12.0) AND (hours_since_restart <= 2.0)
  │     - R4 = R2 OR (hours_since_fault_pressure_high <= 24.0)
  │     - 재시작 워밍업 가드: 24h 센서 이력 미복원 시(warmup_ready=FALSE) 예측만 기록하고 발령·상태 전이 차단
  │
  ├─ 3) 18개 네이티브 모델 앙상블 추론 (model.py — 3폴드 입력 필수)
  │     - P1(6h): 3패밀리×3폴드(9모델) 추론 -> fold 가중평균(0.25/0.35/0.40) -> logit -> fam 가중평균 -> sigmoid
  │     - P2(24h): 동일 식 적용 (★ XGBoost는 반드시 저장된 best_iteration 기준 iteration_range=(0, bi+1) 적용!)
  │     - predictions UPSERT (PK: tool_id, checkpoint_ts, model_version; checkpoint_ts = phm_ts(checkpoint_sec))
  │
  ├─ 4) P1/P2 통합 디바운스 · 쿨다운 · 승격 상태머신 (alarm.py, alarm_state 행 잠금 SELECT ... FOR UPDATE)
  │     - 상태시각 되감기 금지: t <= last_checkpoint_ts 입력 시 상태 불변
  │     - 연속성 판정: contiguous = (t - last_checkpoint_ts <= 900s [15분])
  │     - P1 카운터: if (is_fresh and p1_prob >= thr_p1): p1_consec = (p1_consec + 1 if contiguous else 1) else: 0
  │     - P2 카운터: if (is_fresh and p2_prob >= thr_p2): p2_consec = (p2_consec + 1 if contiguous else 1) else: 0
  │     - deb_p1 = (p1_consec >= 2), deb_p2 = (p2_consec >= 2)
  │     - 발령 분기 (alarm.py::OperationalAlarmStateMachine, 연구 스크립트 20번과 100% 일치; 전역 bigint alarm_id 발급):
  │         [분기 A] deb_p1 == True:
  │           - if t < p1_active_until: P1 쿨다운 중 -> 재알림 억제
  │           - elif t < p2_active_until:
  │               -> ★ P1_escalation 발령 (alarms INSERT, parent_alarm_id=active_alarm_id)
  │               -> p1_active_until = t + 12h; p2_active_until = max(p2_active_until, t + 12h)
  │           - else:
  │               -> P1_new 발령 (alarms INSERT)
  │               -> p1_active_until = t + 12h; p2_active_until = t + 12h
  │         [분기 B] deb_p1 == False and deb_p2 == True:
  │           - if t < p2_active_until: P2(또는 P1) 쿨다운 중 -> 재알림 억제
  │           - else:
  │               -> P2_new 발령 (alarms INSERT)
  │               -> p2_active_until = t + 12h
  │     - (별도 규칙 트랙) R2/R4 충족 시 고압 규칙 경보 발령 (alarms INSERT, tier=PRESSURE_HIGH_R2/R4)
  │     - alarm_state UPDATE (last_checkpoint_ts = t 등)
  │
  └─ 5) 발령 발생 시 온디맨드 근사 앙상블 TreeSHAP 산출 -> alarm_causes INSERT
        - P1_new / P1_escalation -> P1(6h) 9모델 TreeSHAP 합산
        - P2_new -> P2(24h) 9모델 TreeSHAP 합산
        - (고압 R2/R4 규칙 발령은 규칙 근거 텍스트 기록, TreeSHAP 미적용)
        - 트랜잭션 COMMIT -> 대시보드/알림 채널(Webhook/UI) 푸시
```

### 3-2. DB에 반드시 유지해야 할 상태값 요약 (재시작 안전성)
1. **경보 상태머신 (`alarm_state`)**: `last_checkpoint_ts`, `p1_consec_count`, `p2_consec_count`, `p1_active_until`, `p2_active_until`, `active_alarm_id` (및 고압 규칙 dedup용 `r2_active_until`/`r4_active_until`).
2. **피처 계산용 장기 상태 (`tool_feature_state` — 추가 개발 항목)**:
   - PM 리셋 추적: `last_source_reset_ts`, `last_aux_reset_ts`, `last_aux2_reset_ts`, 직전 카운터값 3종, `etch_sec_since_source_reset`
   - `FLOWCOOLPRESSURE__drift_vs_post_reset` 기준선: `post_reset_pressure_sum`, `post_reset_pressure_cnt`, `post_reset_baseline`
   - `R2` 정지/재가동 추적: `last_etching_ts`, `last_nonfault_gap_hours`, `last_restart_ts`
3. **멱등성(Idempotency) 원칙**: 동일 `(tool_id, checkpoint_ts)`가 재처리되더라도 `predictions`는 `UPSERT`, `alarms`는 `UNIQUE(tool_id, fired_ts, alarm_tier, model_version)`으로 중복 생성을 방지하고, `alarm_state`는 `t <= last_checkpoint_ts`이면 상태 갱신을 건너뛴다.

---

## 4. 현재 코드에서 바로 Export 가능한 것 vs 추가 개발 필요한 것

### 4-1. 현재 바로 Export 가능한 산출물 (추가 학습·수정 불필요)

| 현재 파일 경로 | 대상 DB 테이블 / 용도 | 상태 |
|---|---|---|
| `outputs/all_tools/final_system/models/final_ensemble_manifest.json` | `model_registry` (피처 18개 순서, 임계값, fam/fold 가중치, locked_trees, fingerprint) | **즉시 적재 가능** |
| `outputs/all_tools/final_system/models/*.{txt,json,cbm}` (18개 모델) | 모델 아티팩트 스토리지 (`model_registry.artifact_uri`) | **즉시 배포 가능** *(단, XGB `iteration_range` 주의)* |
| `outputs/all_tools/final_system/feature_subsystem_mapping_18.csv` | `feature_subsystem_mapping` (18피처→6부위→권장조치 1:1 매핑) | **즉시 적재 가능** |
| `outputs/all_tools/final_system/final_alarm_burden.csv` + `final_bootstrap_ci.csv` + `pressure_high_rules.csv` | `evaluation_metrics` (5단계 최종 성능·95% CI·고압 R2/R4 실적) | **즉시 적재 가능** |
| `outputs/all_tools/operating_points/operating_point_sweep.csv` + `scenario_recommendations.csv` + `operating_point_bootstrap_ci.csv` | `evaluation_metrics` (6단계 FA 0.5~4.0 운영점 스윕·비용절감·시나리오 A/B/C 권장) | **즉시 적재 가능** |
| `outputs/all_tools/final_system/sample_alert_cards.json` | UI/백엔드 알람 카드 계약 예시 (5건) | **즉시 참조 가능** |
| `outputs/all_tools/final_system/final_event_classification.csv` | 오프라인 테스트(70~100%) 사건 4분류 백필 데이터 (대시보드 데모용) | **즉시 적재 가능** |

### 4-2. 패키징 구현 완료 현황 (`ml/scripts/`) 및 운영 잔여 과제

| 우선순위 | 항목 | 상태 | 구현 모듈 및 검증 내용 |
|---|---|---|---|
| **P0** | **폴드별 3전처리기 적합 상태 JSON 직렬화** | **구현 완료** | `ml/scripts/features.py` (`FeaturePreprocessor.save_json/load_json`). 폴드별 `0.40/0.475/0.55` 3개 전처리기 강제(단일 복제 fallback 제거), `pytest` 3폴드 JSON 왕복 일치(`<1e-5`) 검증. |
| **P0** | **독립 네이티브 모델 로더 & XGB `iteration_range`** | **구현 완료** | `ml/scripts/model.py` (`D0EnsembleModel.load`), `train.py`, `predict.py`. 18개 네이티브 모델 로드 시 XGB `iteration_range=(0, bi+1)` 및 3폴드 입력 강제, 연구 스크립트 `25_final_system.py` 대비 `<= 2.98e-08` 일치. |
| **P0** | **실시간 10분 스트리밍 워커 (`ToolStreamState`)** | **구현 완료** | `ml/scripts/streaming.py` (`StreamingWorker`). 3폴드 D0 18피처 증분 계산, `t<=last_checkpoint_ts` 멱등 `skip`, 재시작 24h 워밍업 미충족 시 발령 차단(`require_warmup`/`warmup_window_start_ts`), 전역 `bigint` `alarm_id` 시퀀스 주입 지원. |
| **P1** | **프로덕션 근사 앙상블 TreeSHAP 서비스** | **구현 완료** | `ml/scripts/explain.py` (`EnsembleTreeSHAPExplainer`, `to_alarm_causes_records`). 3폴드 네이티브 모델 직접 계산, `sample_alert_cards.json` 5건 전수 일치. |
| **P1** | **운영 상태머신 · R2/R4 · 테스트 DB 백필 익스포터** | **구현 완료** | `ml/scripts/alarm.py` (`AlarmState` JSON 직렬화·되감기 금지·`parent_alarm_id`), `ml/scripts/export_for_db.py` — 70~100% 테스트 구간 CSV 4종(`predictions.csv` 377,421행, `alarms.csv` 431행, `alarm_causes.csv` 7,758행, `alarm_state_final.csv` 20행) 출력 및 `001_schema.sql` CHECK 전수 통과. |
| **P2** | **운영 DB 적재 파이프라인 · 드리프트 감시** | **운영 잔여** | 실제 DB 서버에 `export_for_db.py` 출력 적재 및 실시간 스트리밍 DB 어댑터(`SELECT ... FOR UPDATE`, `nextval('alarms_alarm_id_seq')`) 연결, 주간 FA/wk·피처 결측률 모니터링, `maintenance_feedback` 재학습 환류. |

---

## 5. DB 연동 결정 사항 (`db/sql/001_schema.sql` 기준)

### 5-1. 확정 완료 항목
1. **RDBMS / 시계열 엔진**: **PostgreSQL + TimescaleDB** 확정 (`predictions` 7일 단위 hypertable, `JSONB`, 행 잠금 지원).
2. **시각 컬럼 규약**: 익명 정수 초(`checkpoint_sec` / `fired_sec BIGINT >= 0`)와 합성 표시 시각 `phm_ts(sec) = TIMESTAMPTZ '2000-01-01 00:00:00+00' + sec * INTERVAL '1 second'` 병행 저장 및 `CHECK` 강제 확정.
3. **경보 ID 규약**: `alarms.alarm_id` (`BIGSERIAL`), `parent_alarm_id` (`BIGINT`), `alarm_state.active_alarm_id` (`BIGINT`), `alarm_causes.alarm_id` (`BIGINT`) — 전역 양의 정수 시퀀스로 통일(`streaming.py`의 `alarm_id_generator` 및 `export_for_db.py` 1-based 전역 ID 정합).
4. **백필(70~100%) Export 및 `alarm_causes` 저장 범위**: `ml/scripts/export_for_db.py`로 오경보 포함 전 431건 발령과 전 경보 18피처 TreeSHAP(7,758행, `direction`/`rank_in_group`/`abs_share_pct` CHECK 충족), `alarm_state_final.csv`(20대) 생성 완료.

### 5-2. 운영 단계 정책 확인 남음
1. **실시간 스트리밍 전환 범위**: 대시보드 백필 데모 이후 10분 주기 준실시간 워커(`streaming.py`)를 DB 트랜잭션·메시지 큐와 어떤 주기로 연동할지.
2. **고압 `R2`/`R4` 알림 채널 정책**: `predictions.r2_triggered`/`r4_triggered` 플래그 기록 외에 `alarms` 적재 시 재가동 1건당 쿨다운(기본 12h) 알림 정책 확정.
3. **`predictions.features_snapshot_json` 저장 범위**: 전 체크포인트 저장 vs 발령 시점만 저장(용량 절감) 선택.
4. **운영점 프리셋(`FA_1.5` vs 가변)**: 대시보드에서 6단계 운영점(`FA_0.5`~`FA_4.0`) 전환 UI를 노출할지, `FA_1.5_balanced` 단일 고정으로 운영할지.
