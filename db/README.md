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
│   ├── predictions.sql                # phm_ts() 함수 + predictions (CSV 적재)
│   ├── alarms.sql                     # alarms (CSV 적재)
│   ├── alarm_causes.sql               # alarm_causes (값은 SQL 안에 포함)
│   ├── alarm_state.sql                # alarm_state (값은 SQL 안에 포함)
│   ├── models.sql                     # models (학습 산출물 manifest JSON 적재)
│   ├── feature_subsystem_mapping.sql  # feature_subsystem_mapping (값은 SQL 안에 포함)
│   ├── logs.sql                       # logs (원천 센서 로그, 테이블만 생성)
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
| 002 | `predictions.sql` | predictions (+ `phm_ts()`) | `outputs/db_export/predictions.csv` | tools |
| 003 | `alarms.sql` | alarms | `outputs/db_export/alarms.csv` | tools, `phm_ts()` |
| 004 | `alarm_causes.sql` | alarm_causes | - | alarms |
| 005 | `alarm_state.sql` | alarm_state | - | tools, alarms |
| 006 | `models.sql` | models | `outputs/models/final_ensemble_manifest.json` | - |
| 007 | `feature_subsystem_mapping.sql` | feature_subsystem_mapping | - | models |
| 008 | `logs.sql` | logs | - | - |

- `outputs/`는 git에서 제외되어 있습니다. 위 **외부 파일이 로컬에 없으면 DB 컨테이너가 정상 기동하지 않습니다.**
  (CSV는 `ml/scripts/04_export_for_db.py --out-dir outputs/db_export`로 생성, 자세한 내용은 `outputs/README.md`)
- 각 파일은 `BEGIN ~ COMMIT`으로 묶여 있어 하나라도 실패하면 그 파일의 변경은 전부 취소됩니다.
- `logs`는 테이블과 인덱스만 만들고 데이터는 넣지 않습니다.

---

## 시간 규약 (`phm_ts`)

PHM 2018 데이터의 시각은 익명화된 정수 초(`*_sec`, `bigint`)이며 실제 날짜가 아닙니다.
`predictions.sql`에 정의된 `phm_ts(sec)` = `2000-01-01T00:00:00Z + sec초` 로 표시용 시각을 만들고,
`predictions.checkpoint_ts`, `alarms.fired_ts`, `alarms.active_until_ts`는 이 함수로 자동 계산되는 생성 컬럼입니다.

테이블 관계는 [docs/erd.md](docs/erd.md)를 참고하세요.
