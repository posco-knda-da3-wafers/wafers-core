# DB ERD

기준: `../sql/`의 `core.sql`, `models.sql`, `predictions.sql`, `alarms.sql`, `alarm_causes.sql`, `alarm_state.sql`, `feature_subsystem_mapping.sql`, `logs.sql`, `model_deployments.sql`, `model_events.sql` (docker-compose가 실행하는 초기화 스크립트). `double_precision`은 SQL의 `double precision`입니다.

```mermaid
erDiagram
    tools {
        smallserial id PK
        varchar(5) tool_id UK
        smallint tool_number
        smallint module_number
    }

    users {
        bigserial id PK
        varchar(50) username
        varchar(255) email UK
        varchar(60) password "bcrypt hash"
        varchar(12) employee_number UK
        varchar(30) department
        varchar(30) position
        varchar entity_status
    }

    faults {
        bigserial id PK
        bigint fault_sec
        varchar(64) fault_name
        varchar(5) tool_id FK
        varchar(32) fault_type
    }

    maintenance_records {
        bigserial id PK
        varchar(5) tool_id FK
        bigint alarm_id FK "nullable"
        text author
        text content
        text log_type
        timestamptz logged_at
        timestamptz created_at
        timestamptz updated_at
    }

    predictions {
        varchar(64) model_version PK,FK
        varchar(5) tool_id PK,FK
        bigint checkpoint_sec PK
        timestamptz checkpoint_ts "generated: phm_ts(checkpoint_sec)"
        boolean is_fresh
        double_precision window_age_minutes
        double_precision p1_prob
        double_precision p2_prob
        double_precision p1_logit
        double_precision p2_logit
        boolean r2_triggered
        boolean r4_triggered
    }

    alarms {
        bigserial id PK
        varchar(64) model_version FK
        varchar(5) tool_id FK
        bigint fired_sec
        timestamptz fired_ts "generated: phm_ts(fired_sec)"
        bigint active_until_sec
        timestamptz active_until_ts "generated: phm_ts(active_until_sec)"
        text alarm_domain
        text alarm_tier
        boolean is_escalation
        bigint parent_id FK "self reference, nullable"
        double_precision alarm_prob
        double_precision threshold_used
        text shap_model_track
        double_precision base_logit
        double_precision history_abs_share_pct
        double_precision sensor_abs_share_pct
        text eval_match_status
        boolean is_normal_48h_fa
        double_precision lead_hours_effective
        bigint source_dispatch_id
    }

    alarm_causes {
        bigserial id PK
        bigint alarm_id FK
        text feature_name "no FK constraint"
        smallint rank_in_group
        text feature_group
        text subsystem
        text feature_kr
        double_precision feature_value
        double_precision shap_logit
        text direction
        double_precision abs_share_pct
        double_precision group_abs_share_pct
        text recommended_action
        text shap_method
    }

    alarm_state {
        bigserial id PK
        varchar(64) model_version FK
        varchar(5) tool_id FK
        bigint last_checkpoint_sec
        smallint p1_consec_count
        smallint p2_consec_count
        bigint p1_active_until_sec
        bigint p2_active_until_sec
        bigint active_alarm_id FK "nullable"
        bigint r2_active_until_sec
        bigint r4_active_until_sec
    }

    models {
        varchar(64) model_version PK
        text model_name
        smallint p1_hours
        smallint p2_hours
        double_precision thr_p1
        double_precision thr_p2
        smallint debounce_steps
        double_precision cooldown_hours
        char(64) config_fingerprint
        char(64) artifact_sha256 UK "nullable"
        jsonb manifest
        text status "candidate|active|archived|rejected|approved"
        smallint cycle
        varchar(64) parent_version FK "nullable"
        double_precision available_from_frac "학습 컷 T"
        numrange eval_window
        jsonb metrics
        jsonb gate
        jsonb trigger
        text release_tag
        boolean is_active "임시 호환"
        timestamptz created_at
    }

    model_deployments {
        bigserial id PK
        varchar(5) tool_id FK
        varchar(64) model_version FK
        bigint from_sec
        bigint to_sec "nullable = 계속 활성"
        text source "seed|pipeline|manual"
        text reason
        timestamptz created_at
    }

    model_events {
        bigserial id PK
        timestamptz at
        text action
        varchar(64) model_version FK
        varchar(64) from_version FK "nullable"
        text reason
        text actor
        jsonb detail
    }

    feature_subsystem_mapping {
        bigserial id PK
        varchar(64) model_version FK
        text feature_name
        smallint feature_order
        text feature_group
        text subsystem
        text kr_name
        text physical_meaning
        text recommended_action
    }

    logs {
        bigserial id PK
        bigint ts
        varchar(16) tool_id
        integer stage
        integer lot
        bigint runnum
        integer recipe
        double_precision recipe_step
        double_precision sensors "17 sensor columns"
    }

    tools ||--o{ faults : "tool_id"
    tools ||--o{ maintenance_records : "tool_id"
    tools ||--o{ predictions : "tool_id"
    tools ||--o{ alarms : "tool_id"
    tools ||--o{ alarm_state : "tool_id"
    alarms o|--o{ alarms : "parent_id"
    alarms ||--o{ alarm_causes : "alarm_id"
    alarms o|--o{ alarm_state : "active_alarm_id"
    models ||--o{ feature_subsystem_mapping : "model_version"
    models ||--o{ predictions : "model_version"
    models ||--o{ alarms : "model_version"
    models ||--o{ alarm_state : "model_version"
    models ||--o{ model_deployments : "model_version"
    models ||--o{ model_events : "model_version"
    models o|--o{ models : "parent_version"
    tools ||--o{ model_deployments : "tool_id"
    alarms o|--o{ maintenance_records : "alarm_id"
    feature_subsystem_mapping o|..o{ alarm_causes : "feature_name (logical)"
```

## 읽는 법과 제약

- 실선은 실제 FK 제약, 점선은 **FK 제약이 없는 논리적 관계**입니다.
  - `alarm_causes.feature_name` → `feature_subsystem_mapping.feature_name`: 값으로만 대응합니다.
- `maintenance_records.alarm_id` → `alarms.id` FK는 `core.sql`(001)이 `alarms`(004)보다 먼저 실행되므로 `alarms.sql` 끝에서 `ALTER TABLE`로 추가합니다.
- 관계 기호: `||` 필수 1, `o|` 선택 0..1, `o{` 0..N. `alarms.parent_id`, `alarm_state.active_alarm_id`, `maintenance_records.alarm_id`는 NULL을 허용합니다.
- `tools.tool_id`(PHM 장비 코드 `'01M01'`~`'10M02'`)는 UNIQUE이며, 다른 테이블은 `tools.id`가 아니라 이 컬럼을 FK로 참조합니다.
- 복합 PK: `predictions(model_version, tool_id, checkpoint_sec)` (조회용 인덱스 `predictions_tool_time(tool_id, checkpoint_sec)`).
- UNIQUE: `users.email`, `users.employee_number`, `models.artifact_sha256`, `models`의 `status='active'` 1개(부분 유니크 인덱스), `alarm_state(model_version, tool_id)`, `feature_subsystem_mapping(model_version, feature_name)`, `feature_subsystem_mapping(model_version, feature_order)`.
- CHECK: `models.thr_p1`·`thr_p2` 0~1, `debounce_steps > 0`, `cooldown_hours > 0`, `p2_hours > p1_hours`, `status` 5종; `model_deployments.to_sec > from_sec`, `source` 3종; `model_events.action` 6종; `feature_subsystem_mapping.feature_order` 0~17, `feature_group IN ('history','sensor')`.
- 생성 컬럼: `predictions.checkpoint_ts`, `alarms.fired_ts`, `alarms.active_until_ts`는 `phm_ts(*_sec)`(= `2000-01-01T00:00:00Z + sec`)로 자동 계산되는 합성 표시 시각입니다.
- `logs`는 다른 테이블과 관계가 없는 원천 센서 로그 테이블입니다(인덱스 `logs_tool_ts(tool_id, ts)`). 센서 17개 컬럼은 다이어그램에서 `sensors` 한 줄로 줄였으며 전체 정의는 `logs.sql`을 참고하세요.
- EXCLUDE: `model_deployments`는 같은 `tool_id`에서 `[from_sec, to_sec)` 구간이 겹칠 수 없습니다(`btree_gist`). 한 시각에 설비당 활성 버전은 하나입니다.
- 운영 이력 합성: 화면은 `predictions`/`alarms`를 `model_deployments`와 조인해 각 시각에 활성이던 버전의 행만 씁니다. 조회 예시는 [../README.md](../README.md)의 "모델 버전 관리"를 참고하세요.
