-- 예측 결과 테이블 + CSV 적재. tools(core.sql)·models(models.sql)에 FK가 있으므로 둘 다 이후에 실행되어야 한다.
-- BEGIN~COMMIT으로 묶어 COPY가 실패하면 테이블 생성까지 취소된다(앞선 파일에는 영향 없음).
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

-- [임시] 시드 CSV 에는 model_version 열이 없다. models 시드 버전을 읽어(\gset) COPY 동안만 기본값으로 채운다.
-- 버전 적재기(app.jobs.load_release)가 생기면 이 시드는 제거한다.
SELECT model_version AS seed_version FROM models WHERE status = 'active' \gset
ALTER TABLE predictions ALTER COLUMN model_version SET DEFAULT :'seed_version';

-- 서버 쪽 COPY: 컨테이너 안 경로(docker-compose.yml에서 마운트한 CSV).
-- 생성 컬럼(checkpoint_ts)과 model_version 은 컬럼 목록에서 제외해 DB가 채우게 한다. True/False 문자열은 boolean으로 읽힌다.
COPY predictions (tool_id, checkpoint_sec, is_fresh, window_age_minutes, p1_prob, p2_prob, p1_logit, p2_logit, r2_triggered, r4_triggered)
  FROM '/seed/predictions.csv' WITH (FORMAT csv, HEADER true);

ALTER TABLE predictions ALTER COLUMN model_version DROP DEFAULT;

COMMIT;
