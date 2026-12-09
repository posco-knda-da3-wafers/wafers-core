# DB 스키마 SQL (`db/`)

PostgreSQL 테이블 정의 SQL 파일 모음입니다. 고정 참조 데이터(설비 20대·고장 이력)만 SQL 안에 있고,
**모델 버전 데이터(예측·경보·원인·경보 상태·피처 매핑)는 릴리스 적재기(`api/app/jobs/load_release.py`)가 넣습니다.**
루트 `docker-compose.yml`의 `db` 서비스가 이 파일들을 `/docker-entrypoint-initdb.d/`에 마운트해 **DB 컨테이너가 처음 뜰 때 자동으로 실행**합니다.
DB 데이터는 tmpfs(메모리)에 있으므로 컨테이너가 다시 뜰 때마다 빈 DB에서 전부 다시 만들어집니다.

---

## 디렉터리 구조

```text
db/
├── README.md
├── sql/
│   ├── core.sql                       # tools, users, faults, maintenance_records (+ tools·faults 시드)
│   ├── models.sql                     # models: 모델 버전 레지스트리
│   ├── predictions.sql                # phm_ts() 함수 + predictions (버전별)
│   ├── alarms.sql                     # alarms (버전별)
│   ├── alarm_causes.sql               # alarm_causes (버전은 alarm_id 로 따라감)
│   ├── alarm_state.sql                # alarm_state (버전별)
│   ├── feature_subsystem_mapping.sql  # feature_subsystem_mapping (버전별, 모델 묶음의 매핑 CSV)
│   ├── logs.sql                       # logs (원천 센서 로그, 테이블만 생성)
│   ├── model_deployments.sql          # model_deployments: 설비별 "언제 어느 버전이 활성"이었는지 (운영 이력)
│   ├── model_events.sql               # model_events: 등록·판정·전환 감사 이력 (추가만)
│   └── tools.sql                      # tools 단독 정의 (compose에 마운트되지 않음, core.sql과 같은 정의)
├── ci/make_seed.py                    # CI 용 더미 모델 릴리스(outputs/releases/ci_dummy_v1.0) 생성
└── docs/
    └── erd.md                         # 현재 스키마 ERD (Mermaid)
```

---

## 실행 순서

컨테이너 안 파일명 앞 번호가 실행 순서입니다. FK와 `phm_ts()` 함수 때문에 순서를 바꾸면 안 됩니다.

| 순서 | 파일 | 만드는 테이블 | 선행 조건 |
|---|---|---|---|
| 001 | `core.sql` | tools, users, faults, maintenance_records (+ tools·faults 데이터) | - |
| 002 | `models.sql` | models | - |
| 003 | `predictions.sql` | predictions (+ `phm_ts()`) | tools, models |
| 004 | `alarms.sql` | alarms | tools, models, `phm_ts()` |
| 005 | `alarm_causes.sql` | alarm_causes | alarms |
| 006 | `alarm_state.sql` | alarm_state | tools, models, alarms |
| 007 | `feature_subsystem_mapping.sql` | feature_subsystem_mapping | models |
| 008 | `logs.sql` | logs | - |
| 009 | `model_deployments.sql` | model_deployments (+ `btree_gist` 확장) | tools, models |
| 010 | `model_events.sql` | model_events | models |

- init SQL 이 끝나면 **모델 버전 데이터가 없는 빈 테이블**입니다(API `/api/tools` 등은 503 "predictions 데이터가 없습니다").
  `outputs/releases/` 의 릴리스를 적재해야 화면이 채워집니다:
  ```bash
  docker compose exec -T api python -m app.jobs.load_release --all /app/releases --if-empty --wait-db 120
  ```
  릴리스 만들기·형식은 [docs/MLOPS_RELEASE.md](../docs/MLOPS_RELEASE.md). 로컬 DB 는 tmpfs 라 `db` 컨테이너를 다시 띄울 때마다 위 명령을 다시 실행합니다.
- 각 파일은 `BEGIN ~ COMMIT`으로 묶여 있어 하나라도 실패하면 그 파일의 변경은 전부 취소됩니다.
- `logs`는 테이블과 인덱스만 만들고 데이터는 넣지 않습니다.
- 초기화가 끝나기 전에도 healthcheck(`pg_isready`)가 healthy 를 낼 수 있습니다. 적재기의 `--wait-db 초`는 그동안 접속을 재시도합니다.

---

## 모델 버전 관리 (MLOps)

여러 모델 버전의 예측·경보를 **함께 보관**하고, 화면에는 **각 시각에 활성이던 버전**의 값만 이어 붙여 보여 줍니다(운영 이력 합성). 그래서 버전을 바꿔도 그래프가 끊기지 않습니다.

| 테이블 | 버전 정보 | 설명 |
|---|---|---|
| `models` | PK `model_version` | 임계값·예측 구간(`p1_hours`/`p2_hours`)·지표(`metrics`)·판정(`gate`)·재학습 사유(`trigger`)·상태(`status`). 학습 컷 `available_from_frac` 이전 예측은 학습 데이터라 저장하지 않음. `status='active'`는 1개만 허용 |
| `predictions` | PK `(model_version, tool_id, checkpoint_sec)` | 버전마다 한 벌. 조회는 `(tool_id, checkpoint_sec)` 인덱스 |
| `alarms` / `alarm_state` | `model_version` 컬럼 | 버전마다 경보 상태머신을 따로 돌린 결과. `alarm_causes`는 `alarm_id`로 버전을 따라감 |
| `model_deployments` | `(tool_id, model_version, from_sec, to_sec)` | 설비별 활성 구간. 같은 설비에서 구간이 겹치면 거부(EXCLUDE 제약) |
| `model_events` | `model_version` | 등록·적재·판정·전환·롤백 기록 (추가만) |
| `maintenance_records` | 없음 | 설비 기준 기록. `alarm_id`는 작성 당시 버전의 경보를 가리킴 |

화면용 조회 패턴(시각별 활성 버전만 선택):

```sql
SELECT p.*
FROM predictions p
JOIN model_deployments d
  ON d.tool_id = p.tool_id AND d.model_version = p.model_version
 AND p.checkpoint_sec >= d.from_sec AND (d.to_sec IS NULL OR p.checkpoint_sec < d.to_sec)
WHERE p.tool_id = :tool_id AND p.checkpoint_sec BETWEEN :from AND :to;
```

> **임시 단계**: API 는 아직 버전 합성 조회를 하지 않아(5단계 예정) 예측 버전이 둘 이상이면 화면 행이 중복됩니다. 그래서 적재기는 당분간 **DB 에 한 버전만** 허용합니다(`SINGLE_VERSION_GUARD`, `--allow-multiple` 로 무시). `models.is_active`도 그때까지만 쓰는 호환 컬럼입니다.

---

## 시간 규약 (`phm_ts`)

PHM 2018 데이터의 시각은 익명화된 정수 초(`*_sec`, `bigint`)이며 실제 날짜가 아닙니다.
`predictions.sql`에 정의된 `phm_ts(sec)` = `2000-01-01T00:00:00Z + sec초` 로 표시용 시각을 만들고,
`predictions.checkpoint_ts`, `alarms.fired_ts`, `alarms.active_until_ts`는 이 함수로 자동 계산되는 생성 컬럼입니다.

테이블 관계는 [docs/erd.md](docs/erd.md)를 참고하세요.
