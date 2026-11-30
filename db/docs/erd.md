# 모델 운영 DB ERD

기준: `../sql/001_schema_plain.sql` (기본 일반 PostgreSQL) 및 `../sql/001_schema.sql` (선택 TimescaleDB hypertable). 8개 테이블의 PK/FK와 주요 컬럼만 표시합니다. `double_precision`은 SQL의 `double precision`입니다.

```mermaid
erDiagram
    model_registry {
        varchar(64) model_version PK
        text model_name
        char(64) config_fingerprint UK
        jsonb features_json
        double_precision thr_p1
        double_precision thr_p2
        smallint debounce_steps
        double_precision cooldown_hours
        boolean p1_escalation_enabled
        boolean is_active
    }

    feature_subsystem_mapping {
        varchar(64) model_version PK,FK
        text feature_name PK
        smallint feature_order
        text feature_group
        text subsystem
        text kr_name
        text recommended_action
    }

    evaluation_metrics {
        bigserial metric_id PK
        varchar(64) model_version FK
        text eval_suite
        text subset
        text metric_name
        double_precision metric_value
        double_precision ci_lo
        double_precision ci_hi
        timestamptz evaluated_at
    }

    predictions {
        varchar(16) tool_id PK
        timestamptz checkpoint_ts PK "optional TimescaleDB 7d hypertable"
        bigint checkpoint_sec
        varchar(64) model_version PK,FK
        boolean is_fresh
        double_precision window_age_minutes
        double_precision p1_prob
        double_precision p2_prob
        double_precision p1_logit
        double_precision p2_logit
        boolean r2_triggered
        boolean r4_triggered
        jsonb features_snapshot_json
    }

    alarms {
        bigserial alarm_id PK
        varchar(16) tool_id
        varchar(64) model_version FK
        timestamptz fired_ts
        bigint fired_sec
        timestamptz active_until
        text alarm_domain
        text alarm_tier
        boolean is_escalation
        bigint parent_alarm_id FK
        double_precision alarm_prob
        double_precision threshold_used
        text ops_status
    }

    alarm_state {
        varchar(16) tool_id PK
        varchar(64) model_version PK,FK
        timestamptz last_checkpoint_ts
        bigint last_checkpoint_sec
        smallint p1_consec_count
        smallint p2_consec_count
        timestamptz p1_active_until
        timestamptz p2_active_until
        bigint active_alarm_id FK
        timestamptz r2_active_until
        timestamptz r4_active_until
        timestamptz updated_at
    }

    alarm_causes {
        bigserial cause_id PK
        bigint alarm_id FK
        varchar(64) model_version FK
        text feature_name FK
        smallint rank_in_group
        text feature_group
        text subsystem
        double_precision feature_value
        double_precision shap_logit
        text direction
        double_precision abs_share_pct
        double_precision group_abs_share_pct
        text shap_method
    }

    maintenance_feedback {
        bigserial feedback_id PK
        bigint alarm_id FK
        varchar(16) tool_id
        timestamptz inspected_at
        text operator_id
        text finding_code
        text actual_fault_type
        text action_taken
        boolean usable_for_retrain
    }

    model_registry ||--o{ feature_subsystem_mapping : "model_version"
    model_registry ||--o{ evaluation_metrics : "model_version"
    model_registry ||--o{ predictions : "model_version"
    model_registry ||--o{ alarms : "model_version"
    model_registry ||--o{ alarm_state : "model_version"
    alarms o|--o{ alarms : "parent_alarm_id"
    alarms o|--o{ alarm_state : "active_alarm_id"
    alarms ||--o{ alarm_causes : "alarm_id + model_version"
    feature_subsystem_mapping ||--o{ alarm_causes : "model_version + feature_name"
    alarms o|--o{ maintenance_feedback : "alarm_id"
```

![모델 운영 DB ERD](erd.png)

## 읽는 법과 제약

- 기본 스키마(`001_schema_plain.sql`)는 일반 PostgreSQL 테이블이며, TimescaleDB 확장을 사용하는 `001_schema.sql` 적용 시 `predictions`가 `checkpoint_ts` 기준 **7일 hypertable**로 분할됩니다. PK는 `(tool_id, checkpoint_ts, model_version)`입니다.
- PK가 여러 컬럼에 표시되면 하나의 복합 PK입니다. FK는 참조에 참여하는 컬럼이며, 복합 FK는 관계 라벨에 전체 컬럼을 표시했습니다.
- 관계의 `||`는 필수 1, `o|`는 선택 0..1, `o{`는 0..N입니다. 부모는 자식이 없어도 존재할 수 있습니다.
- `alarms.parent_alarm_id`, `alarm_state.active_alarm_id`, `maintenance_feedback.alarm_id`는 NULL을 허용합니다. 그 외 표시된 FK는 필수입니다.
- 복합 FK: `alarm_causes(alarm_id, model_version)` → `alarms(alarm_id, model_version)` (`ON DELETE CASCADE`); `alarm_causes(model_version, feature_name)` → `feature_subsystem_mapping(model_version, feature_name)`.
- 추가 복합 UNIQUE: `feature_subsystem_mapping(model_version, feature_order)`; `alarms(tool_id, fired_ts, alarm_tier, model_version)` 및 `(alarm_id, model_version)`; `alarm_causes(alarm_id, feature_name)`; `evaluation_metrics(model_version, eval_suite, subset, track_or_rule, operating_point, metric_name)`.
- `tool_id`는 PHM 장비 식별 문자열(`'01M01'`~`'10M02'`)이며, `checkpoint_ts`와 `fired_ts`는 `phm_ts(원본 초)`로 만든 합성 표시 시각(`2000-01-01T00:00:00Z + sec`)입니다.
