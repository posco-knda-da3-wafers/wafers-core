-- 예측 결과 테이블. 데이터는 버전 적재기(app.jobs.load_release)가 넣는다. tools(core.sql)·models(models.sql)에 FK가 있으므로 둘 다 이후에 실행되어야 한다.
-- BEGIN~COMMIT으로 묶어 하나라도 실패하면 전부 취소된다(앞선 파일에는 영향 없음).
--
-- 버전별 예측: 같은 설비·시각이라도 모델 버전마다 한 행씩 있다. 버전 v 의 예측은 그 버전의 학습 컷 T 이후만 저장한다.
-- 화면에 보일 행은 model_deployments(그 시각에 활성이던 버전)와 조인해 고른다(운영 이력 합성).
BEGIN;

-- 재실행용 삭제
DROP TABLE IF EXISTS predictions;

-- 합성 표시 시각 변환: 익명 정수 초 + 2018-01-01 00:00:00 UTC (실제 날짜가 아님)
-- IMMUTABLE이어야 생성 컬럼(GENERATED)에서 사용할 수 있다.
CREATE OR REPLACE FUNCTION phm_ts(sec bigint) RETURNS timestamptz
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
 SELECT TIMESTAMPTZ '2018-01-01 00:00:00+00' + sec * INTERVAL '1 second'
$$;

CREATE TABLE predictions (
  model_version      varchar(64)      NOT NULL REFERENCES models(model_version),  -- 이 예측을 낸 모델 버전
  tool_id            varchar(5)       NOT NULL REFERENCES tools(tool_id),
  checkpoint_sec     bigint           NOT NULL,   -- 원본 익명 정수 초
  checkpoint_ts      timestamptz GENERATED ALWAYS AS (phm_ts(checkpoint_sec)) STORED,  -- checkpoint_sec에서 자동 계산(항상 일치)
  is_fresh           boolean          NOT NULL,
  window_age_minutes double precision,
  p1_prob            double precision,
  p2_prob            double precision,
  p1_logit           double precision,
  p2_logit           double precision,
  r2_triggered       boolean          NOT NULL,
  r4_triggered       boolean          NOT NULL,
  PRIMARY KEY (model_version, tool_id, checkpoint_sec)   -- 복합 PK: 버전·설비·시각 조합이 행의 실제 식별자
);

-- API 는 버전을 모른 채 설비·시간 범위로 조회한 뒤 model_deployments 와 조인한다 → 설비·시각 순 인덱스
CREATE INDEX predictions_tool_time ON predictions (tool_id, checkpoint_sec);

-- 재생 범위(min/max checkpoint_sec)는 거의 모든 조회 API 가 요청마다 계산한다 (app/fleet_state.py resolve_as_of).
-- 위 인덱스들은 checkpoint_sec 가 앞 열이 아니라 min/max 에 못 쓰여 매번 전체 스캔(약 75만 행, ~100ms)이 됐다 → 전용 인덱스로 양 끝만 읽는다
-- 운영 DB(이미 초기화된 볼륨)에는 init SQL 이 다시 돌지 않으므로 같은 인덱스를 따로 만든다:
--   CREATE INDEX CONCURRENTLY IF NOT EXISTS predictions_checkpoint_sec ON predictions (checkpoint_sec);
CREATE INDEX predictions_checkpoint_sec ON predictions (checkpoint_sec);

COMMIT;
