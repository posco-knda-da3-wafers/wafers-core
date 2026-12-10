-- 피처 → 설비 부위 매핑 참조 테이블. 데이터는 버전 적재기가 모델 묶음의 매핑 CSV 로 넣는다. models(002_models.sql)에 FK가 있으므로 그 이후(007)에 실행되어야 한다.
-- BEGIN~COMMIT으로 묶어 하나라도 실패하면 전부 취소된다.
BEGIN;

DROP TABLE IF EXISTS feature_subsystem_mapping;

CREATE TABLE feature_subsystem_mapping (
  id                 bigserial    PRIMARY KEY,
  model_version      varchar(64)  NOT NULL REFERENCES models(model_version),
  feature_name       text         NOT NULL,
  feature_order      smallint     NOT NULL CHECK(feature_order BETWEEN 0 AND 17),   -- 모델 입력 피처 순서 0~17 
  feature_group      text         NOT NULL CHECK(feature_group IN ('history','sensor')),   -- history / sensor
  subsystem          text         NOT NULL,   -- 설비 부위
  kr_name            text         NOT NULL,
  physical_meaning   text         NOT NULL,
  recommended_action text         NOT NULL,
  UNIQUE (model_version, feature_name),       -- 같은 모델의 피처 중복 방지
  UNIQUE (model_version, feature_order)       -- 피처 순서 중복 방지
);

COMMIT;
