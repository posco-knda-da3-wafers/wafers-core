-- 경보 원인(SHAP 기여도) 테이블. 데이터는 버전 적재기(app.jobs.load_release)가 넣는다. alarms(004_alarms.sql)에 FK가 있으므로 그 이후에 실행되어야 한다.
-- BEGIN~COMMIT으로 묶어 하나라도 실패하면 전부 취소된다.
-- 모델 버전은 alarm_id 로 alarms.model_version 을 따라간다(경보 1건은 한 버전에만 속하므로 컬럼을 중복 저장하지 않음).
BEGIN;

-- 재실행용 삭제
DROP TABLE IF EXISTS alarm_causes;

CREATE TABLE alarm_causes (
  id            bigserial        PRIMARY KEY,
  alarm_id            bigint           NOT NULL REFERENCES alarms(id),  -- 경보 1건당 여러 원인 행. alarms의 자식이라 FK 추가
  feature_name        text             NOT NULL,   -- CSV의 feature 컬럼
  rank_in_group       smallint         NOT NULL,   -- 그룹(history/sensor) 내 기여도 순위
  feature_group       text             NOT NULL,   -- history / sensor
  subsystem           text             NOT NULL,
  feature_kr          text             NOT NULL,
  feature_value       double precision,            -- 값이 없으면 NULL
  shap_logit          double precision NOT NULL,
  direction           text             NOT NULL,   -- risk / protective
  abs_share_pct       double precision NOT NULL,
  group_abs_share_pct double precision NOT NULL,
  recommended_action  text             NOT NULL,
  shap_method         text             NOT NULL
);

COMMIT;
