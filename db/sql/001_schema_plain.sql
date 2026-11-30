-- Plain PostgreSQL fallback: predictions is a regular table, not a hypertable.
BEGIN;
-- TimescaleDB extension omitted.
-- Synthetic display time ONLY: original anonymous seconds are never real dates.
CREATE OR REPLACE FUNCTION phm_ts(sec bigint) RETURNS timestamptz
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
 SELECT TIMESTAMPTZ '2000-01-01 00:00:00+00' + sec * INTERVAL '1 second'
$$;
CREATE TABLE IF NOT EXISTS model_registry (
 model_version varchar(64) PRIMARY KEY, model_name text NOT NULL,
 config_fingerprint char(64) NOT NULL UNIQUE CHECK(config_fingerprint ~ '^[0-9a-f]{64}$'),
 features_json jsonb NOT NULL CHECK(jsonb_array_length(features_json)=18),
 imbalance_method text NOT NULL, es_weighted boolean NOT NULL,
 thr_p1 double precision NOT NULL CHECK(thr_p1 BETWEEN 0 AND 1),
 thr_p2 double precision NOT NULL CHECK(thr_p2 BETWEEN 0 AND 1),
 operating_point_preset text NOT NULL, debounce_steps smallint NOT NULL CHECK(debounce_steps>0),
 cooldown_hours double precision NOT NULL CHECK(cooldown_hours>0),
 p1_escalation_enabled boolean NOT NULL, fold_weights_json jsonb NOT NULL,
 fam_weights_p1_json jsonb NOT NULL, fam_weights_p2_json jsonb NOT NULL,
 locked_trees_json jsonb NOT NULL, split_spec_json jsonb NOT NULL,
 stage2_status text NOT NULL DEFAULT 'disabled' CHECK(stage2_status='disabled'),
 pressure_high_rules_json jsonb NOT NULL, artifact_uri text NOT NULL,
 is_active boolean NOT NULL DEFAULT true, created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS feature_subsystem_mapping (
 model_version varchar(64) REFERENCES model_registry NOT NULL,
 feature_name text NOT NULL, feature_order smallint NOT NULL CHECK(feature_order BETWEEN 0 AND 17),
 feature_group text NOT NULL CHECK(feature_group IN ('history','sensor')),
 subsystem text NOT NULL, kr_name text NOT NULL, physical_meaning text NOT NULL,
 recommended_action text NOT NULL,
 PRIMARY KEY(model_version,feature_name), UNIQUE(model_version,feature_order)
);
CREATE TABLE IF NOT EXISTS evaluation_metrics (
 metric_id bigserial PRIMARY KEY, model_version varchar(64) REFERENCES model_registry NOT NULL,
 eval_suite text NOT NULL, subset text NOT NULL, track_or_rule text NOT NULL,
 operating_point text NOT NULL, scenario_tag text, metric_name text NOT NULL,
 metric_value double precision NOT NULL, ci_lo double precision, ci_hi double precision,
 ci_method text, extra_json jsonb NOT NULL DEFAULT '{}', evaluated_at timestamptz NOT NULL,
 UNIQUE(model_version,eval_suite,subset,track_or_rule,operating_point,metric_name),
 CHECK(ci_lo IS NULL OR ci_hi IS NULL OR ci_lo<=ci_hi)
);
CREATE TABLE IF NOT EXISTS predictions (
 tool_id varchar(16) NOT NULL, checkpoint_ts timestamptz NOT NULL,
 checkpoint_sec bigint NOT NULL CHECK(checkpoint_sec>=0),
 model_version varchar(64) REFERENCES model_registry NOT NULL,
 is_fresh boolean NOT NULL, window_age_minutes double precision CHECK(window_age_minutes>=0),
 p1_prob double precision CHECK(p1_prob BETWEEN 0 AND 1),
 p2_prob double precision CHECK(p2_prob BETWEEN 0 AND 1),
 p1_logit double precision, p2_logit double precision,
 r2_triggered boolean NOT NULL DEFAULT false, r4_triggered boolean NOT NULL DEFAULT false,
 features_snapshot_json jsonb, created_at timestamptz NOT NULL DEFAULT now(),
 PRIMARY KEY(tool_id,checkpoint_ts,model_version), CHECK(checkpoint_ts=phm_ts(checkpoint_sec)),
 CHECK(NOT is_fresh OR (p1_prob IS NOT NULL AND p2_prob IS NOT NULL))
);
-- Hypertable creation omitted; all keys, checks, foreign keys and indexes retained.
CREATE INDEX IF NOT EXISTS predictions_model_time ON predictions(model_version,checkpoint_ts DESC);
CREATE TABLE IF NOT EXISTS alarms (
 alarm_id bigserial PRIMARY KEY, tool_id varchar(16) NOT NULL,
 model_version varchar(64) REFERENCES model_registry NOT NULL,
 fired_ts timestamptz NOT NULL, fired_sec bigint NOT NULL CHECK(fired_sec>=0),
 active_until timestamptz NOT NULL, alarm_domain text NOT NULL CHECK(alarm_domain IN ('cooling_loss','pressure_high_rule')),
 alarm_tier text NOT NULL CHECK(alarm_tier IN ('P1_new','P2_new','P1_escalation','PRESSURE_HIGH_R2','PRESSURE_HIGH_R4')),
 is_escalation boolean NOT NULL DEFAULT false, parent_alarm_id bigint REFERENCES alarms,
 alarm_prob double precision CHECK(alarm_prob BETWEEN 0 AND 1),
 threshold_used double precision CHECK(threshold_used BETWEEN 0 AND 1),
 shap_model_track text CHECK(shap_model_track IN ('P1_6h','P2_24h')),
 base_logit double precision, history_abs_share_pct double precision CHECK(history_abs_share_pct BETWEEN 0 AND 100),
 sensor_abs_share_pct double precision CHECK(sensor_abs_share_pct BETWEEN 0 AND 100),
 is_onset_candidate boolean, ops_status text NOT NULL DEFAULT 'expired'
 CHECK(ops_status IN ('new','active','ack','in_progress','resolved','expired')),
 ack_by text, ack_at timestamptz,
 eval_match_status text CHECK(eval_match_status IN ('new_alarm','covered_by_active','late','false_alarm')),
 dispatch_fire_lead_hours double precision, lead_hours_effective double precision,
 source_dispatch_id bigint, source_json jsonb NOT NULL DEFAULT '{}',
 UNIQUE(tool_id,fired_ts,alarm_tier,model_version), UNIQUE(alarm_id,model_version),
 CHECK(fired_ts=phm_ts(fired_sec)), CHECK(active_until>fired_ts),
 CHECK(is_escalation=(alarm_tier='P1_escalation')),
 CHECK((alarm_domain='pressure_high_rule')=(alarm_tier IN ('PRESSURE_HIGH_R2','PRESSURE_HIGH_R4')))
);
CREATE INDEX IF NOT EXISTS alarms_tool_active ON alarms(tool_id,active_until DESC);
CREATE INDEX IF NOT EXISTS alarms_status_fired ON alarms(ops_status,fired_ts DESC);
CREATE TABLE IF NOT EXISTS alarm_state (
 tool_id varchar(16) NOT NULL, model_version varchar(64) REFERENCES model_registry NOT NULL,
 last_checkpoint_ts timestamptz, last_checkpoint_sec bigint,
 p1_consec_count smallint NOT NULL DEFAULT 0 CHECK(p1_consec_count>=0),
 p2_consec_count smallint NOT NULL DEFAULT 0 CHECK(p2_consec_count>=0),
 p1_active_until timestamptz, p2_active_until timestamptz,
 active_alarm_id bigint REFERENCES alarms, r2_active_until timestamptz,r4_active_until timestamptz,
 updated_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY(tool_id,model_version)
);
CREATE TABLE IF NOT EXISTS alarm_causes (
 cause_id bigserial PRIMARY KEY, alarm_id bigint NOT NULL,
 model_version varchar(64) NOT NULL, feature_name text NOT NULL,
 rank_in_group smallint NOT NULL CHECK(rank_in_group>0),
 feature_group text NOT NULL CHECK(feature_group IN ('history','sensor')),
 subsystem text NOT NULL, feature_kr text NOT NULL, feature_value double precision,
 shap_logit double precision NOT NULL, direction text NOT NULL CHECK(direction IN ('risk','protective','neutral')),
 abs_share_pct double precision NOT NULL CHECK(abs_share_pct BETWEEN 0 AND 100),
 group_abs_share_pct double precision NOT NULL CHECK(group_abs_share_pct BETWEEN 0 AND 100),
 recommended_action text NOT NULL, shap_method text NOT NULL,
 FOREIGN KEY(alarm_id,model_version) REFERENCES alarms(alarm_id,model_version) ON DELETE CASCADE,
 FOREIGN KEY(model_version,feature_name) REFERENCES feature_subsystem_mapping(model_version,feature_name),
 UNIQUE(alarm_id,feature_name), CHECK(direction=CASE WHEN shap_logit>0 THEN 'risk' WHEN shap_logit<0 THEN 'protective' ELSE 'neutral' END)
);
CREATE INDEX IF NOT EXISTS causes_alarm_abs ON alarm_causes(alarm_id,abs_share_pct DESC);
CREATE TABLE IF NOT EXISTS maintenance_feedback (
 feedback_id bigserial PRIMARY KEY, alarm_id bigint REFERENCES alarms,
 tool_id varchar(16) NOT NULL, inspected_at timestamptz NOT NULL, operator_id text NOT NULL,
 finding_code text NOT NULL CHECK(finding_code IN ('true_precursor','confirmed_fault','false_alarm','process_change','unable_to_verify')),
 actual_fault_type text CHECK(actual_fault_type IN ('pressure_low','leak','pressure_high','other')),
 affected_subsystem text, action_taken text, pm_reset_performed boolean NOT NULL DEFAULT false,
 downtime_minutes integer CHECK(downtime_minutes>=0), usable_for_retrain boolean NOT NULL DEFAULT true
);
COMMIT;
