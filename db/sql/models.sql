-- 모델 버전 레지스트리 테이블 + 시드. predictions·alarms·alarm_state·feature_subsystem_mapping·model_deployments·model_events 가
-- model_version 으로 이 테이블을 FK 참조하는 부모 테이블이라 core(001) 바로 다음(002)에 실행되어야 한다.
-- BEGIN~COMMIT으로 묶어 하나라도 실패하면 전부 취소된다.
--
-- 버전 하나 = 학습 산출물 묶음(모델 18개 + 전처리기 + manifest) 하나. 모델 파일은 DB가 아니라
-- EC2 디스크(outputs/releases/<버전>/)에 두고, 여기에는 경로를 찾을 정보·SHA-256·임계값·성능 지표·판정만 보관한다.
-- "언제 어느 버전이 활성이었나"는 시각 기준이라 model_deployments(009)가 담당한다. is_active 는 API 전환 전까지만 쓰는 임시 호환 컬럼.
BEGIN;

-- 재실행용 삭제. CASCADE 는 자식 테이블들의 FK 제약만 함께 지운다(각 자식 파일이 테이블을 다시 만든다)
DROP TABLE IF EXISTS models CASCADE;

-- API 가 자주 쓰는 값은 숫자 컬럼으로 뽑고(타입·범위 검사), 나머지는 원본 JSON 전체를 jsonb 로 보관한다.
-- jsonb: 저장 시 JSON 문법 검증, manifest->'thresholds'->>'debounce_steps' 처럼 SQL 로 꺼낼 수 있음.
CREATE TABLE models (
  model_version       varchar(64)      PRIMARY KEY,
  model_name          text             NOT NULL,                                  -- manifest.model_name
  p1_hours            smallint         NOT NULL CHECK (p1_hours > 0),             -- P1(긴급) 예측 구간(h). 3h12h 모델=3, 구형=6
  p2_hours            smallint         NOT NULL CHECK (p2_hours > p1_hours),      -- P2(예방) 예측 구간(h). 3h12h 모델=12, 구형=24
  thr_p1              double precision NOT NULL CHECK (thr_p1 BETWEEN 0 AND 1),   -- P1 경보 기준 확률
  thr_p2              double precision NOT NULL CHECK (thr_p2 BETWEEN 0 AND 1),   -- P2 경보 기준 확률
  debounce_steps      smallint         NOT NULL CHECK (debounce_steps > 0),       -- 연속 몇 번 넘어야 발령하는지
  cooldown_hours      double precision NOT NULL CHECK (cooldown_hours > 0),       -- 발령 후 재알림 억제 시간
  config_fingerprint  char(64)         NOT NULL,                                  -- 학습 설정 해시. 같은 설정으로 다시 학습한 버전도 있을 수 있어 UNIQUE 아님
  artifact_sha256     char(64)         UNIQUE,                                    -- 모델 파일 묶음 전체 해시(VERSION.txt 기준). 시드는 NULL
  manifest            jsonb            NOT NULL,                                  -- 원본 manifest 전체 (features, weights, model_files 등)
  -- MLOps 판정 정보 ----------------------------------------------------------------
  status              text             NOT NULL DEFAULT 'candidate'
                      CHECK (status IN ('candidate', 'active', 'archived', 'rejected', 'approved')),
                      -- candidate: 그림자 평가 중 / active: 최신 운영 버전 / archived: 교체됨
                      -- rejected: 승격 판정 거절(보관, 수동 전환은 사유 필수) / approved: 판정 통과했으나 이후 운영 구간 없음
  cycle               smallint         NOT NULL DEFAULT 0 CHECK (cycle >= 0),     -- 재생 시뮬레이션 사이클 번호 (기준 모델 = 0)
  parent_version      varchar(64)      REFERENCES models(model_version),          -- 비교 대상이었던 champion 버전
  available_from_frac double precision NOT NULL CHECK (available_from_frac BETWEEN 0 AND 1),
                      -- 학습 데이터 컷 T(장비별 시간축 비율). 이 시점 이후만 예측을 저장·표시한다(이전 구간은 학습 데이터라 누수)
  eval_window         numrange,                                                   -- 판정에 쓴 평가 구간(비율), 예: [0.8,0.9)
  metrics             jsonb            NOT NULL DEFAULT '{}'::jsonb,              -- {"20_tools": {recall, f2, fa_per_week, precision, event_count}, "19_tools": {...}}
  gate                jsonb,                                                      -- 승격 판정 결과 {verdict, checks, fa_cap, min_events}
  trigger             jsonb,                                                      -- 재학습 사유 {status, reasons, psi_max, weekly_fa_history}
  release_tag         text,                                                       -- GitHub Release 태그 (model-<버전>). 시드는 NULL
  is_active           boolean          NOT NULL DEFAULT false,                    -- [임시 호환] API 가 model_deployments 로 전환되면 제거
  created_at          timestamptz      NOT NULL DEFAULT now()
);

-- 최신 운영 버전은 하나뿐이다
CREATE UNIQUE INDEX models_single_active ON models ((true)) WHERE status = 'active';

-- 시드: 초기화 SQL 은 psql 로 실행되므로 \set 으로 마운트된 manifest 파일 내용을 변수에 읽는다.
-- 3h12h manifest 는 thresholds.thr_p1/thr_p2 와 horizons_hours 를 갖고, 구형(6h24h) manifest 는 *_cal_* 키만 갖는다 → 둘 다 지원.
-- 키가 없으면 NOT NULL 위반으로 실패하므로 잘못된 값이 조용히 들어가지 않는다.
-- [임시] 버전 적재기(app.jobs.load_release)가 생기면 이 시드는 제거하고 모든 버전을 적재기로 등록한다.
\set manifest `cat /seed/final_ensemble_manifest.json`
INSERT INTO models (model_version, model_name, p1_hours, p2_hours, thr_p1, thr_p2, debounce_steps, cooldown_hours,
                    config_fingerprint, manifest, status, cycle, available_from_frac, is_active)
SELECT 'd0_unweighted_v1.0',
       m->>'model_name',
       COALESCE((m->'horizons_hours'->>0)::smallint, 6),
       COALESCE((m->'horizons_hours'->>1)::smallint, 24),
       COALESCE(m->'thresholds'->>'thr_p1', m->'thresholds'->>'thr_p1_cal_0p8_fa_wk')::double precision,
       COALESCE(m->'thresholds'->>'thr_p2', m->'thresholds'->>'thr_p2_cal_1p5_fa_wk')::double precision,
       (m->'thresholds'->>'debounce_steps')::smallint,
       (m->'thresholds'->>'cooldown_hours')::double precision,
       COALESCE(m->>'config_fingerprint', m->>'source_fingerprint'),
       m,
       'active',
       0,
       0.70,        -- 기준 모델: 55~70% 보정 후 70%부터 운영
       true
FROM (SELECT :'manifest'::jsonb AS m) s;

COMMIT;
