-- 경보 테이블 + CSV 적재. tools(core.sql)에 FK가 있고, phm_ts() 함수(predictions.sql)를 쓰므로 둘 다 이후에 실행되어야 한다.
-- BEGIN~COMMIT으로 묶어 하나라도 실패하면 전부 취소된다(앞선 파일에는 영향 없음).
BEGIN;

-- 재실행용 삭제. CASCADE 는 maintenance_records 의 FK 제약만 함께 지운다(테이블·데이터는 유지, 아래에서 다시 건다)
DROP TABLE IF EXISTS alarms CASCADE;

CREATE TABLE alarms (
  id              bigserial        PRIMARY KEY,
  tool_id               varchar(5)       NOT NULL REFERENCES tools(tool_id),
  fired_sec             bigint,                       -- 원본 익명 정수 초
  fired_ts              timestamptz GENERATED ALWAYS AS (phm_ts(fired_sec)) STORED,                 -- fired_sec에서 자동 계산
  active_until_sec      bigint,
  active_until_ts       timestamptz GENERATED ALWAYS AS (phm_ts(active_until_sec)) STORED,          -- active_until_sec에서 자동 계산
  alarm_domain          text             NOT NULL,
  alarm_tier            text             NOT NULL,    -- CSV의 tier 컬럼
  is_escalation         boolean          NOT NULL DEFAULT false,  -- 고압 규칙 경보처럼 값이 없으면 false
  parent_id       bigint           REFERENCES alarms(id),  -- 승격(escalation) 경보의 부모 경보. 자기 참조
  alarm_prob            double precision,
  threshold_used        double precision,
  shap_model_track      text,
  base_logit            double precision,
  history_abs_share_pct double precision,
  sensor_abs_share_pct  double precision,
  eval_match_status     text,
  is_normal_48h_fa      boolean,
  lead_hours_effective  double precision,
  source_dispatch_id    bigint
);

-- CSV는 테이블에 없는 컬럼(model_version, dispatch_fire_lead_hours)까지 20개라서
-- COPY가 컬럼을 건너뛸 수 없다. 임시 테이블에 CSV 전체를 먼저 읽고, 필요한 컬럼만 옮긴다(COMMIT 시 자동 삭제).
CREATE TEMP TABLE alarms_stage (
  id bigint, tool_id varchar(5), model_version text, fired_sec bigint, active_until_sec bigint,
  alarm_domain text, tier text, is_escalation boolean, parent_id bigint,
  alarm_prob double precision, threshold_used double precision, shap_model_track text, base_logit double precision,
  history_abs_share_pct double precision, sensor_abs_share_pct double precision, eval_match_status text,
  is_normal_48h_fa boolean, dispatch_fire_lead_hours double precision, lead_hours_effective double precision,
  source_dispatch_id bigint
) ON COMMIT DROP;

-- 서버 쪽 COPY: 컨테이너 안 경로(docker-compose.yml에서 마운트한 CSV). 빈 값은 NULL, True/False는 boolean으로 읽힌다.
COPY alarms_stage FROM '/seed/alarms.csv' WITH (FORMAT csv, HEADER true);

-- id는 CSV 값을 그대로 쓴다(parent_id가 이 id를 가리킴). 생성 컬럼 fired_ts/active_until_ts는 DB가 채운다.
INSERT INTO alarms (id, tool_id, fired_sec, active_until_sec, alarm_domain, alarm_tier, is_escalation, parent_id,
                    alarm_prob, threshold_used, shap_model_track, base_logit, history_abs_share_pct, sensor_abs_share_pct,
                    eval_match_status, is_normal_48h_fa, lead_hours_effective, source_dispatch_id)
SELECT id, tool_id, fired_sec, active_until_sec, alarm_domain, tier, is_escalation, parent_id,
       alarm_prob, threshold_used, shap_model_track, base_logit, history_abs_share_pct, sensor_abs_share_pct,
       eval_match_status, is_normal_48h_fa, lead_hours_effective, source_dispatch_id
FROM alarms_stage;

-- id를 직접 넣었으므로 bigserial 시퀀스를 최댓값으로 맞춘다(안 하면 이후 INSERT가 id 1부터 시작해 PK 충돌)
SELECT setval(pg_get_serial_sequence('alarms', 'id'), (SELECT max(id) FROM alarms));

-- 정비 기록의 연결 경보 FK: core.sql(001) 실행 시점에는 alarms 가 없어서 여기서 건다. 자발 점검은 NULL
ALTER TABLE maintenance_records
  ADD CONSTRAINT maintenance_records_alarm_id_fkey FOREIGN KEY (alarm_id) REFERENCES alarms(id);

COMMIT;
