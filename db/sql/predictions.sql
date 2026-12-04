-- 예측 결과 테이블 + CSV 적재. tools(core.sql)에 FK가 있으므로 core 다음에 실행되어야 한다.
-- BEGIN~COMMIT으로 묶어 COPY가 실패하면 테이블 생성까지 취소된다(core.sql에는 영향 없음).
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
  PRIMARY KEY (tool_id, checkpoint_sec)               -- 복합 PK: 이 조합이 행의 실제 식별자
);

-- 서버 쪽 COPY: 컨테이너 안 경로(docker-compose.yml에서 마운트한 CSV).
-- 생성 컬럼(checkpoint_ts)과 created_at은 컬럼 목록에서 제외해 DB가 채우게 한다. True/False 문자열은 boolean으로 읽힌다.
COPY predictions (tool_id, checkpoint_sec, is_fresh, window_age_minutes, p1_prob, p2_prob, p1_logit, p2_logit, r2_triggered, r4_triggered)
  FROM '/seed/predictions.csv' WITH (FORMAT csv, HEADER true);

COMMIT;
