-- ML 산출 CSV (outputs/db_export, ml/scripts/04_export_for_db.py 생성) 원본 적재용 스테이징 테이블. 일반 PostgreSQL(postgres:16) 호환.
-- 컬럼명은 CSV 헤더 그대로이며, 정규 테이블(001_schema.sql)과 이름이 겹치지 않도록 export_ 접두사를 붙인다.
-- *_sec 는 익명화된 정수 초(BIGINT)이며 실제 날짜가 아니다(표시용 시각 변환은 phm_ts()). enum/범위 CHECK 는 정규 테이블에 맡기고 여기서는 두지 않는다.

-- predictions.csv (377,421행)
CREATE TABLE IF NOT EXISTS export_predictions (
 tool_id varchar(16) NOT NULL,
 checkpoint_sec bigint NOT NULL,
 is_fresh boolean NOT NULL,
 window_age_minutes double precision,
 p1_prob double precision,
 p2_prob double precision,
 p1_logit double precision,
 p2_logit double precision,
 r2_triggered boolean NOT NULL,
 r4_triggered boolean NOT NULL,
 PRIMARY KEY (tool_id, checkpoint_sec)
);

-- alarms.csv (431행). alarm_id 는 원천(CSV) 로컬 ID 이며 정규 alarms.alarm_id(bigserial)와 다르다.
CREATE TABLE IF NOT EXISTS export_alarms (
 alarm_id bigint PRIMARY KEY,
 tool_id varchar(16) NOT NULL,
 model_version varchar(64) NOT NULL,
 fired_sec bigint NOT NULL,
 active_until_sec bigint NOT NULL,
 alarm_domain text NOT NULL,
 tier text NOT NULL,                                        -- 정규 테이블의 alarm_tier
 is_escalation boolean NOT NULL,
 parent_alarm_id bigint,                                    -- 원천 alarm_id 참조(에스컬레이션이 아니면 NULL)
 alarm_prob double precision,
 threshold_used double precision,
 shap_model_track text,
 base_logit double precision,
 history_abs_share_pct double precision,
 sensor_abs_share_pct double precision,
 eval_match_status text,
 is_normal_48h_fa boolean,
 dispatch_fire_lead_hours double precision,
 lead_hours_effective double precision,
 source_dispatch_id bigint
);
CREATE INDEX IF NOT EXISTS export_alarms_tool_fired ON export_alarms(tool_id, fired_sec);

-- alarm_causes.csv (7,758행 = 알람 431 x 피처 18). alarm_id 는 export_alarms.alarm_id 를 가리키지만 적재 순서 의존을 피하려 FK 는 두지 않는다.
CREATE TABLE IF NOT EXISTS export_alarm_causes (
 alarm_id bigint NOT NULL,
 model_version varchar(64) NOT NULL,
 feature text NOT NULL,                                     -- 정규 테이블의 feature_name
 rank_in_group smallint NOT NULL,
 feature_group text NOT NULL,
 subsystem text NOT NULL,
 feature_kr text NOT NULL,
 feature_value double precision,                            -- NULL 가능
 shap_logit double precision NOT NULL,
 direction text NOT NULL,
 abs_share_pct double precision NOT NULL,
 group_abs_share_pct double precision NOT NULL,
 recommended_action text NOT NULL,
 shap_method text NOT NULL,
 PRIMARY KEY (alarm_id, feature)
);

-- alarm_state_final.csv (20행, 설비당 1행)
CREATE TABLE IF NOT EXISTS export_alarm_state_final (
 tool_id varchar(16) NOT NULL,
 model_version varchar(64) NOT NULL,
 last_checkpoint_sec bigint,
 p1_consec_count smallint NOT NULL,
 p2_consec_count smallint NOT NULL,
 p1_active_until_sec bigint,
 p2_active_until_sec bigint,
 active_alarm_id bigint,                                    -- 원천 alarm_id 참조
 r2_active_until_sec bigint,
 r4_active_until_sec bigint,
 PRIMARY KEY (tool_id, model_version)
);
