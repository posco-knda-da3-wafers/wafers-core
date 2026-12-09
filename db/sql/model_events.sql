-- 모델 버전 감사 이력 테이블 + 시드. models(002)에 FK가 있으므로 그 이후에 실행되어야 한다.
-- BEGIN~COMMIT으로 묶어 하나라도 실패하면 전부 취소된다.
--
-- 등록·적재·승격/보류 판정·수동 전환·롤백을 추가만 하는 기록(append-only)으로 남긴다. 행을 수정·삭제하지 않는다.
BEGIN;

-- 재실행용 삭제
DROP TABLE IF EXISTS model_events;

CREATE TABLE model_events (
  id             bigserial    PRIMARY KEY,
  at             timestamptz  NOT NULL DEFAULT now(),
  action         text         NOT NULL CHECK (action IN (
                   'register',         -- 버전 등록(models 행 생성)
                   'load',             -- 예측·경보 적재 완료
                   'gate_promote',     -- 승격 판정 통과 → 활성 전환
                   'gate_hold',        -- 승격 판정 미통과 → 기존 버전 유지
                   'manual_activate',  -- 대시보드 수동 전환 (거절 버전은 사유 필수)
                   'rollback'          -- 직전 버전으로 복구
                 )),
  model_version  varchar(64)  NOT NULL REFERENCES models(model_version),   -- 대상 버전
  from_version   varchar(64)  REFERENCES models(model_version),            -- 전환 전 버전 (전환·롤백일 때)
  reason         text,
  actor          text         NOT NULL,                                     -- pipeline / db_init / 사번 등
  detail         jsonb        NOT NULL DEFAULT '{}'::jsonb                  -- 판정 지표, 전환 시각(설비별 초) 등
);

CREATE INDEX model_events_version ON model_events (model_version, at);

-- [임시] 시드 버전 등록 기록. 버전 적재기가 생기면 적재기가 register/load 이벤트를 남긴다.
INSERT INTO model_events (action, model_version, reason, actor)
SELECT 'register', model_version, '초기 시드 버전', 'db_init'
FROM models WHERE status = 'active';

COMMIT;
