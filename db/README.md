# 모델 운영 DB 스키마 · 적재 도구 (`db/`)

최종 확정 D0 18피처 냉각손실 조기경보 모델(`d0_unweighted_v1.0`)의 예측·경보·원인진단(TreeSHAP)·상태머신·정비 피드백을 저장하는 PostgreSQL 스키마 초안과 멱등 백필 적재·검증 스크립트입니다.

- 기존 팀 구성(`docker-compose.yml`, `.env.example`, `api/app/models.py`, `api/app/database.py`)은 수정하지 않고 공존하도록 구성했습니다.
- `db/load/backfill.py`와 `db/load/validate.py`는 산출물과 CSV만 읽으며 학습·추론 코드를 실행하지 않습니다.

---

## 디렉터리 구조

```text
db/
├── README.md
├── sql/
│   ├── 001_schema_plain.sql   # 기본 스키마 (일반 PostgreSQL — 루트 docker-compose postgres:16 호환)
│   └── 001_schema.sql         # 선택 스키마 (TimescaleDB 확장 환경용, predictions 7일 hypertable)
├── load/
│   ├── backfill.py            # 모델 메타 + export CSV 4종 멱등 UPSERT 적재기 (기본 dry-run)
│   ├── validate.py            # Python/SQL 구문 · 산출물 정합성 · DB 실제 행수/FK 검증기
│   └── requirements.txt       # 적재·검증 전용 의존성 (pandas, psycopg, pglast)
└── docs/
    ├── erd.md                 # 8개 테이블 ERD (Mermaid + 제약 설명)
    └── erd.png                # ERD 다이어그램
```

---

## 스키마 적용 및 백필 실행

저장소 루트(`wafers-core/`)에서 실행합니다. 비밀번호는 `.env`에만 저장하고 셸 명령이나 공유 로그에 노출하지 않습니다.

### 1) 루트 `docker-compose.yml` (`postgres:16`) 기준 스키마 적용
```bash
# 루트 .env 준비 후 DB 컨테이너 기동
docker compose up -d db

# 기본 일반 PostgreSQL 스키마 적용 (8개 테이블 + phm_ts 함수 + 인덱스)
docker compose exec -T db sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < db/sql/001_schema_plain.sql
```

> **TimescaleDB 선택 적용**: `timescaledb` 확장이 설치된 PostgreSQL 이미지를 사용할 경우 `001_schema_plain.sql` 대신 `db/sql/001_schema.sql`을 적용하면 `predictions` 테이블에 7일 단위 hypertable이 생성됩니다. 두 파일의 8개 테이블·컬럼·PK/FK/UNIQUE/CHECK·인덱스는 동일합니다.

### 2) 테스트 구간 CSV 백필 및 DB 검증
모델 번들(`outputs/models/`) 설치 및 `ml/scripts/export_for_db.py --out-dir outputs/db_export` 실행 후 적재합니다.

```bash
# 적재·검증 의존성 설치
pip install -r db/load/requirements.txt

# 1) 구문만 빠르게 점검 (모델/CSV 미설치 환경에서도 가능)
python -B db/load/validate.py --syntax-only

# 2) Dry-run 계획 확인 (DB 미접속, outputs/db_load_report.json 생성)
python -B db/load/backfill.py --source outputs/models --export-dir outputs/db_export

# 3) 단일 트랜잭션 멱등 UPSERT 커밋 (루트 .env의 POSTGRES_* / DB_PORT 자동 인식)
python -B db/load/backfill.py --source outputs/models --export-dir outputs/db_export --load

# 4) 커밋된 실제 행수 · parent/active 경보 참조 · SHAP 매핑 · 최신 체크포인트 검증
python -B db/load/validate.py --source outputs/models --export-dir outputs/db_export --database
```

### 3) 8개 테이블 및 70~100% 테스트 백필 기준 행수

| 테이블 | 역할 | 70~100% 기준 행수 |
|---|---|---:|
| `model_registry` | 확정 모델 사양·18피처 순서·임계값·가중치·fingerprint | 1 |
| `feature_subsystem_mapping` | D0 18피처 → 6개 설비 부위 → 권장 점검 조치 매핑 | 18 |
| `evaluation_metrics` | 평가 지표·95% CI·운영점 스윕 기록 (선택 평가 CSV 존재 시 적재) | 선택 |
| `predictions` | 20대 10분 체크포인트별 `p1_prob`/`p2_prob`/`is_fresh`/`R2`/`R4` | 377,421 |
| `alarms` | 오경보 포함 전체 발령(`P1_new`/`P2_new`/`P1_escalation`) + `parent_alarm_id` | 431 |
| `alarm_causes` | 전 경보 × 18피처 TreeSHAP 기여도 (`431 × 18`) | 7,758 |
| `alarm_state` | 테스트 종료 시점 20대별 디바운스·12h 쿨다운 상태 스냅샷 | 20 |
| `maintenance_feedback` | 현장 엔지니어 점검·피드백 기록 (초기 백필 시 빈 테이블) | 0 |

- **시간 규약(`phm_ts`)**: PHM 2018 익명 정수초(`checkpoint_sec`, `fired_sec`)에 기준시각 **`2000-01-01T00:00:00Z`**을 더해 만든 합성 표시 시각(`TIMESTAMPTZ`)이며 실제 제조 날짜가 아닙니다. DB `CHECK`가 `*_ts = phm_ts(*_sec)` 일치를 강제합니다.
- **멱등성**: 자연키(`UNIQUE`/`PRIMARY KEY`) 기준 UPSERT로 재실행해도 중복 적재되지 않으며, CSV의 경보 ID는 DB 시퀀스 전역 `alarm_id`로 변환해 `parent_alarm_id`·`active_alarm_id`·`alarm_causes.alarm_id` FK를 자동 재매핑합니다.

---

## 조율 필요 (우리 스키마 vs `api/app/models.py` 차이)

현재 `develop`의 `api/app/models.py`는 FastAPI-PostgreSQL 연동 테스트용 단일 테이블(`sensor_readings`)만 정의하고 있습니다. 아래 차이는 백엔드/API 팀원과 합의 후 통합할 항목입니다.

| 비교 항목 | 현재 `api/app/models.py` (테스트용) | `db/sql/001_schema_plain.sql` (ML 운영 초안) | 조율 필요 사항 |
|---|---|---|---|
| **테이블 구성** | `sensor_readings` **1개** (원천 센서 수집 테스트) | 모델 운영·예측·경보·원인·피드백 **8개** (`model_registry`, `feature_subsystem_mapping`, `evaluation_metrics`, `predictions`, `alarms`, `alarm_state`, `alarm_causes`, `maintenance_feedback`) | 테이블명 충돌은 없어 즉시 공존 가능. 원천 수집 테이블(`sensor_readings`)과 모델 출력 8개 테이블을 동일 DB에서 함께 운영할지 확정 필요 |
| **장비 식별자** | `equipment_id: int` (정수 `1`, `2`, …) | `tool_id: varchar(16)` (PHM 장비 코드 `'01M01'`~`'10M02'`) | API·DB 간 장비 키를 `tool_id varchar(16)`로 통일할지, 별도 `tools(equipment_id PK, tool_code UNIQUE)` 마스터 테이블을 둘지 결정 필요 |
| **센서 컬럼 (`sensor_readings`)** | 테스트용 3개 (`temperature`, `pressure`, `rf_power`) | 모델 입력용 원천 테이블은 스키마 범위 외. 단, D0 18피처 실시간 추론에는 4초 원천 **10컬럼** 필수(`time`, `Tool`, `FIXTURESHUTTERPOSITION`, `recipe`, `recipe_step`, 물리센서 5종, PM 카운터 3종) | `POST /ingest` 스키마를 PHM 필수 10컬럼으로 확장할지, 1단계에서는 `predictions`·`alarms`·`alarm_causes` 조회 API(`GET`)부터 우선 구현할지 결정 필요 |
| **시각 표현** | `ts: TIMESTAMPTZ DEFAULT now()` (실제 서버 시각) | `checkpoint_ts`/`fired_ts` (`TIMESTAMPTZ`) + 원본 익명 정수초 `checkpoint_sec`/`fired_sec` (`BIGINT`) 이중 저장 + `CHECK(*_ts = phm_ts(*_sec))` | 데모·백필 재생 시 `phm_ts` 규약 유지 여부 및 향후 실공정 실시간 시각 전환 시 `*_sec` CHECK 제약 완화/분리 방안 합의 필요 |
| **스키마 관리 방식** | FastAPI `lifespan`에서 `Base.metadata.create_all(engine)` 자동 생성 | SQL DDL 파일(`001_schema_plain.sql`) 명시 적용 (`CHECK`·복합 FK·`phm_ts` 함수 포함) | SQLAlchemy ORM 모델에 8개 테이블을 매핑하되 DDL/Alembic 마이그레이션을 단일 진실 원천(SSOT)으로 둘지, `docker-entrypoint-initdb.d` 자동 초기화로 연결할지 결정 필요 |
| **DB 엔진 / 접속 URL** | `postgres:16`(일반 PG), `DATABASE_URL=postgresql+psycopg://...` | `001_schema_plain.sql`은 일반 `postgres:16`과 100% 호환(`backfill.py`도 `+psycopg` URL 정규화 지원). TimescaleDB는 `001_schema.sql` 선택 적용 | 현재 `postgres:16` 유지로 바로 개발 가능. 장기 시계열 압축/파티셔닝 필요 시 `timescale/timescaledb:latest-pg16` 전환 여부 추후 결정 |
