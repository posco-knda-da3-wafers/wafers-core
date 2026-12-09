-- 경보 테이블. 데이터는 버전 적재기가 넣는다. tools(core.sql)·models(models.sql)에 FK가 있고, phm_ts() 함수(predictions.sql)를 쓰므로 모두 이후에 실행되어야 한다.
-- BEGIN~COMMIT으로 묶어 하나라도 실패하면 전부 취소된다(앞선 파일에는 영향 없음).
--
-- 버전별 경보: 모델 버전마다 경보 상태머신을 따로 돌린 결과라 같은 설비에 버전별 경보가 따로 있다.
-- id 는 버전과 무관한 전역 번호(bigserial)다. 버전 적재 시 원본 경보 번호를 새 id 로 바꿔 넣는다(parent_id·alarm_causes 도 함께 변환).
BEGIN;

-- 재실행용 삭제. CASCADE 는 maintenance_records 의 FK 제약만 함께 지운다(테이블·데이터는 유지, 아래에서 다시 건다)
DROP TABLE IF EXISTS alarms CASCADE;

CREATE TABLE alarms (
  id              bigserial        PRIMARY KEY,
  model_version         varchar(64)      NOT NULL REFERENCES models(model_version),  -- 이 경보를 낸 모델 버전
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

-- API 는 설비·시간 범위로 경보를 찾은 뒤 model_deployments 와 조인한다
CREATE INDEX alarms_tool_fired ON alarms (tool_id, fired_sec);
CREATE INDEX alarms_version ON alarms (model_version);

-- 정비 기록의 연결 경보 FK: core.sql(001) 실행 시점에는 alarms 가 없어서 여기서 건다. 자발 점검은 NULL
ALTER TABLE maintenance_records
  ADD CONSTRAINT maintenance_records_alarm_id_fkey FOREIGN KEY (alarm_id) REFERENCES alarms(id);

COMMIT;
