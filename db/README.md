# DB 스키마 · 시드 SQL (`db/`)

PostgreSQL 테이블 정의와 초기 데이터(시드)를 담은 SQL 파일 모음입니다.
루트 `docker-compose.yml`의 `db` 서비스가 이 파일들을 `/docker-entrypoint-initdb.d/`에 마운트해 **DB 컨테이너가 처음 뜰 때 자동으로 실행**합니다.
DB 데이터는 tmpfs(메모리)에 있으므로 컨테이너가 다시 뜰 때마다 빈 DB에서 전부 다시 만들어집니다.

---

## 디렉터리 구조

```text
db/
├── README.md
├── sql/
│   ├── core.sql                       # tools, users, faults, maintenance_records (+ tools·faults 시드)
│   ├── models.sql                     # models: 모델 버전 레지스트리 (학습 산출물 manifest JSON 적재)
│   ├── predictions.sql                # phm_ts() 함수 + predictions (버전별, CSV 적재)
│   ├── alarms.sql                     # alarms (버전별, CSV 적재)
│   ├── alarm_causes.sql               # alarm_causes (값은 SQL 안에 포함, 버전은 alarm_id 로 따라감)
│   ├── alarm_state.sql                # alarm_state (버전별, 값은 SQL 안에 포함)
│   ├── feature_subsystem_mapping.sql  # feature_subsystem_mapping (값은 SQL 안에 포함)
│   ├── logs.sql                       # logs (원천 센서 로그, 테이블만 생성)
│   ├── model_deployments.sql          # model_deployments: 설비별 "언제 어느 버전이 활성"이었는지 (운영 이력)
│   ├── model_events.sql               # model_events: 등록·판정·전환 감사 이력 (추가만)
│   └── tools.sql                      # tools 단독 정의 (compose에 마운트되지 않음, core.sql과 같은 정의)
└── docs/
    └── erd.md                         # 현재 스키마 ERD (Mermaid)
```

---

## 실행 순서

컨테이너 안 파일명 앞 번호가 실행 순서입니다. FK와 `phm_ts()` 함수 때문에 순서를 바꾸면 안 됩니다.

| 순서 | 파일 | 만드는 테이블 | 필요한 외부 파일 | 선행 조건 |
|---|---|---|---|---|
| 001 | `core.sql` | tools, users, faults, maintenance_records | - | - |
| 002 | `models.sql` | models | `outputs/models/final_ensemble_manifest.json` | - |
| 003 | `predictions.sql` | predictions (+ `phm_ts()`) | `outputs/db_export/predictions.csv` | tools, models |
| 004 | `alarms.sql` | alarms | `outputs/db_export/alarms.csv` | tools, models, `phm_ts()` |
| 005 | `alarm_causes.sql` | alarm_causes | - | alarms |
| 006 | `alarm_state.sql` | alarm_state | - | tools, models, alarms |
| 007 | `feature_subsystem_mapping.sql` | feature_subsystem_mapping | - | models |
| 008 | `logs.sql` | logs | - | - |
| 009 | `model_deployments.sql` | model_deployments (+ `btree_gist` 확장) | - | tools, models, predictions(시드) |
| 010 | `model_events.sql` | model_events | - | models |

- `outputs/`는 git에서 제외되어 있습니다. 위 **외부 파일이 로컬에 없으면 DB 컨테이너가 정상 기동하지 않습니다.**
  (CSV는 `ml/scripts/04_export_for_db.py --out-dir outputs/db_export`로 생성, 자세한 내용은 `outputs/README.md`)
- 각 파일은 `BEGIN ~ COMMIT`으로 묶여 있어 하나라도 실패하면 그 파일의 변경은 전부 취소됩니다.
- `logs`는 테이블과 인덱스만 만들고 데이터는 넣지 않습니다.
- 초기화가 끝나기 전에도 healthcheck(`pg_isready`)가 healthy 를 낼 수 있습니다. 예측 37만 행 COPY 동안은 `docker compose logs db`에 `init process complete`가 찍힐 때까지 기다립니다.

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

> **임시 단계**: 지금은 시드 CSV/manifest 를 버전 `d0_unweighted_v1.0` 하나로 적재하고 `model_deployments`에 설비별 "처음부터 활성" 행을 넣습니다. `models.is_active`는 API 전환 전까지만 쓰는 호환 컬럼입니다. 버전 적재기(`app.jobs.load_release`)가 생기면 시드를 제거하고 모든 버전을 적재기로 등록합니다.

---

## 시간 규약 (`phm_ts`)

PHM 2018 데이터의 시각은 익명화된 정수 초(`*_sec`, `bigint`)이며 실제 날짜가 아닙니다.
`predictions.sql`에 정의된 `phm_ts(sec)` = `2000-01-01T00:00:00Z + sec초` 로 표시용 시각을 만들고,
`predictions.checkpoint_ts`, `alarms.fired_ts`, `alarms.active_until_ts`는 이 함수로 자동 계산되는 생성 컬럼입니다.

테이블 관계는 [docs/erd.md](docs/erd.md)를 참고하세요.
