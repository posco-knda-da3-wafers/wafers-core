-- 모델 정보 테이블 + 적재. 학습 산출물 outputs/models/final_ensemble_manifest.json 을 그대로 읽어 넣는다.
-- feature_subsystem_mapping(007)이 model_version 으로 이 테이블을 FK 참조하는 부모 테이블이라, 그보다 먼저(006) 실행되어야 한다.
-- BEGIN~COMMIT으로 묶어 하나라도 실패하면 전부 취소된다.
BEGIN;

-- 재실행용 삭제
DROP TABLE IF EXISTS models;

-- API 가 자주 쓰는 값은 숫자 컬럼으로 뽑고(타입·범위 검사), 나머지는 원본 JSON 전체를 jsonb 로 보관한다.
-- jsonb: 저장 시 JSON 문법 검증, manifest->'thresholds'->>'debounce_steps' 처럼 SQL 로 꺼낼 수 있음.
CREATE TABLE models (
  model_version      varchar(64)      PRIMARY KEY,                               
  model_name         text             NOT NULL,                                  -- manifest.model_name
  config_fingerprint char(64)         NOT NULL UNIQUE,                           -- manifest.config_fingerprint (학습 설정 해시)
  thr_p1             double precision NOT NULL CHECK (thr_p1 BETWEEN 0 AND 1),   -- P1(6h 긴급) 경보 기준 확률
  thr_p2             double precision NOT NULL CHECK (thr_p2 BETWEEN 0 AND 1),   -- P2(24h 예방) 경보 기준 확률
  debounce_steps     smallint         NOT NULL CHECK (debounce_steps > 0),       -- 연속 몇 번 넘어야 발령하는지
  cooldown_hours     double precision NOT NULL CHECK (cooldown_hours > 0),       -- 발령 후 재알림 억제 시간
  manifest           jsonb            NOT NULL,                                  -- 원본 manifest 전체 (features, weights, model_files 등)
  is_active          boolean          NOT NULL DEFAULT true,                     -- 현재 운영 중인 모델
  created_at         timestamptz      NOT NULL DEFAULT now()
);

-- 초기화 SQL 은 psql 로 실행되므로 \set 으로 마운트된 파일 내용을 변수에 읽을 수 있다.
-- 모델을 다시 학습해 manifest 가 바뀌어도 이 SQL 은 고칠 필요 없이 컨테이너 재기동만 하면 된다.
-- 키가 없으면 NOT NULL 위반으로 실패하므로 잘못된 값이 조용히 들어가지 않는다.
\set manifest `cat /seed/final_ensemble_manifest.json`
INSERT INTO models (model_version, model_name, config_fingerprint,
                            thr_p1, thr_p2, debounce_steps, cooldown_hours, manifest)
SELECT 'd0_unweighted_v1.0',
       m->>'model_name',
       m->>'config_fingerprint',
       (m->'thresholds'->>'thr_p1_cal_0p8_fa_wk')::double precision,
       (m->'thresholds'->>'thr_p2_cal_1p5_fa_wk')::double precision,
       (m->'thresholds'->>'debounce_steps')::smallint,
       (m->'thresholds'->>'cooldown_hours')::double precision,
       m
FROM (SELECT :'manifest'::jsonb AS m) s;

COMMIT;
