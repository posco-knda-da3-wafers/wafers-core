-- 모델 교대 기록표(운영 이력) 테이블 + 시드. tools(001)·models(002)에 FK가 있고, 시드가 predictions(003)를 읽으므로 그 이후에 실행되어야 한다.
-- BEGIN~COMMIT으로 묶어 하나라도 실패하면 전부 취소된다.
--
-- "설비 X 에서 from_sec ~ to_sec 동안 버전 V 가 활성이었다"를 한 행으로 남긴다.
-- 화면(그래프·경보·임계값)은 각 시각에 활성이던 버전의 예측만 이어 붙여 보여 준다(운영 이력 합성) → 버전을 바꿔도 그래프가 끊기지 않는다.
-- 장비마다 데이터 기간이 달라 같은 "90% 시점"도 실제 초가 다르므로 설비별로 기록한다.
-- 행은 파이프라인 자동 판정(source='pipeline')과 대시보드 수동 전환(source='manual')이 추가한다.
BEGIN;

-- EXCLUDE 제약에서 varchar(tool_id) 동등 비교를 GiST 로 쓰려면 btree_gist 확장이 필요하다 (postgres 공식 이미지에 포함)
CREATE EXTENSION IF NOT EXISTS btree_gist;

-- 재실행용 삭제
DROP TABLE IF EXISTS model_deployments;

CREATE TABLE model_deployments (
  id             bigserial    PRIMARY KEY,
  tool_id        varchar(5)   NOT NULL REFERENCES tools(tool_id),
  model_version  varchar(64)  NOT NULL REFERENCES models(model_version),
  from_sec       bigint       NOT NULL,                        -- 활성 시작 시각(익명 정수 초, 포함)
  to_sec         bigint,                                       -- 활성 종료 시각(미포함). NULL = 지금까지 계속 활성
  source         text         NOT NULL CHECK (source IN ('seed', 'pipeline', 'manual')),
  reason         text,                                         -- 판정 사유 또는 수동 전환 사유
  created_at     timestamptz  NOT NULL DEFAULT now(),
  CHECK (to_sec IS NULL OR to_sec > from_sec),
  -- 같은 설비에서 활성 구간이 겹치면 한 시각에 버전이 둘이 되므로 금지한다. int8range(from, NULL) = 끝이 열린 구간
  CONSTRAINT model_deployments_no_overlap
    EXCLUDE USING gist (tool_id WITH =, int8range(from_sec, to_sec) WITH &&)
);

-- [임시] 시드: models 시드 버전이 설비별 첫 예측 시각부터 계속 활성. 버전 적재기가 생기면 적재기가 release.json 의 구간으로 넣는다.
INSERT INTO model_deployments (tool_id, model_version, from_sec, to_sec, source, reason)
SELECT p.tool_id, p.model_version, min(p.checkpoint_sec), NULL, 'seed', '초기 시드 버전'
FROM predictions p
JOIN models m ON m.model_version = p.model_version AND m.status = 'active'
GROUP BY p.tool_id, p.model_version;

COMMIT;
