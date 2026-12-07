-- 피처 → 설비 부위 매핑 참조 테이블 + 시드. models(006_models.sql)에 FK가 있으므로 그 이후(007)에 실행되어야 한다.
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
  UNIQUE (model_version, feature_name),       -- 같은 모델의 피처 중복 시드 방지
  UNIQUE (model_version, feature_order)       -- 피처 순서 중복 방지
);

-- 시드 18행 (outputs/models/feature_subsystem_mapping_18.csv 기준, feature_order는 CSV 행 순서 0~17 = 모델 manifest 피처 순서)
INSERT INTO feature_subsystem_mapping (model_version, feature_name, feature_order, feature_group, subsystem, kr_name, physical_meaning, recommended_action) VALUES ('d0_unweighted_v1.0','hours_since_fault_any',0,'history','최근 고장 재발이력','직전 전체고장 경과시간','가장 최근 임의 유형 고장 후 경과(h)','직전 고장 근본조치 완료 여부 및 최근 재발 이력 재확인'),('d0_unweighted_v1.0','hours_since_fault_pressure_low',1,'history','최근 고장 재발이력','직전 저압고장 경과시간','가장 최근 냉각 저압 고장 후 경과(h)','직전 고장 근본조치 완료 여부 및 최근 재발 이력 재확인'),('d0_unweighted_v1.0','hours_since_fault_pressure_high',2,'history','최근 고장 재발이력','직전 고압고장 경과시간','가장 최근 냉각 고압 고장 후 경과(h)','직전 고장 근본조치 완료 여부 및 최근 재발 이력 재확인'),('d0_unweighted_v1.0','hours_since_fault_leak',3,'history','최근 고장 재발이력','직전 누출고장 경과시간','가장 최근 냉각 누출 고장 후 경과(h)','직전 고장 근본조치 완료 여부 및 최근 재발 이력 재확인'),('d0_unweighted_v1.0','faults_last_24h',4,'history','최근 고장 재발이력','최근 24h 고장 횟수','과거 24시간 내 누적 고장 발생 건수','직전 고장 근본조치 완료 여부 및 최근 재발 이력 재확인'),('d0_unweighted_v1.0','faults_last_7d',5,'history','최근 고장 재발이력','최근 7일 고장 횟수','과거 7일간 누적 고장 발생 건수','직전 고장 근본조치 완료 여부 및 최근 재발 이력 재확인'),('d0_unweighted_v1.0','hours_since_fault_cooling_loss',6,'history','최근 고장 재발이력','직전 냉각손실 경과시간','저압·누출 통합 직전 냉각고장 후 경과(h)','직전 고장 근본조치 완료 여부 및 최근 재발 이력 재확인'),('d0_unweighted_v1.0','log1p_hours_since_cooling_loss',7,'history','최근 고장 재발이력','직전 냉각손실 경과(로그)','log1p(직전 냉각손실 경과시간)','직전 고장 근본조치 완료 여부 및 최근 재발 이력 재확인'),('d0_unweighted_v1.0','ETCHPBNGASREADBACK__std_6h',8,'sensor','진공·가스 계통 변동이상','PBN 가스 리드백 6h 변동성','최근 6h PBN 가스 유량/압력 리드백 표준편차','PBN 가스 리드백 안정성 및 챔버 이온게이지 진공 하한 이탈 점검'),('d0_unweighted_v1.0','ACTUALROTATIONANGLE__std_6h',9,'sensor','회전 기구부 변동이상','웨이퍼 회전각 6h 변동성','최근 6h 실제 회전각 표준편차(기구부/전환 흔들림)','웨이퍼 회전각 구동부 변동 및 공정 전환 상태 점검'),('d0_unweighted_v1.0','etch_hours_since_source_reset',10,'sensor','연속 고부하·소모품/PM 경과','소스 리셋 후 누적 식각시간','추정 PM(소스 카운터 리셋) 이후 실 식각 누적시간(h)','소스·보조전원 PM 주기, 누적 식각 부하 및 소모품 교체 상태 점검'),('d0_unweighted_v1.0','ETCHPBNGASREADBACK__w100_std',11,'sensor','진공·가스 계통 변동이상','PBN 가스 리드백 단기(w100) 변동성','최근 식각 100샘플(~6.7분) PBN 가스 변동성','PBN 가스 리드백 안정성 및 챔버 이온게이지 진공 하한 이탈 점검'),('d0_unweighted_v1.0','FLOWCOOLPRESSURE__drift_vs_post_reset',12,'sensor','냉각압력 PM기준 드리프트','냉각압력 PM기준 대비 드리프트','소스 리셋 직후 24h 정상 기준 대비 현재 6h 냉각압력 편차','PM(소스리셋) 기준 대비 냉각압력 하강 및 레귤레이터·압력라인 점검'),('d0_unweighted_v1.0','FLOWCOOLFLOWRATE__std_6h',13,'sensor','냉각유량 변동·제어이상','냉각유량 6h 변동성','최근 6h FlowCool 유량 표준편차','냉각수 유량 제어기(MFC)·공급 펌프 유량 변동성 점검'),('d0_unweighted_v1.0','hours_since_aux2_reset',14,'sensor','연속 고부하·소모품/PM 경과','보조전원2 리셋 후 경과시간','보조전원2(Aux2) 카운터 리셋 이후 경과시간(h)','소스·보조전원 PM 주기, 누적 식각 부하 및 소모품 교체 상태 점검'),('d0_unweighted_v1.0','hours_since_source_reset',15,'sensor','연속 고부하·소모품/PM 경과','소스 리셋 후 경과시간','추정 소스 PM 이후 달력 경과시간(h)','소스·보조전원 PM 주기, 누적 식각 부하 및 소모품 교체 상태 점검'),('d0_unweighted_v1.0','IONGAUGEPRESSURE__frac_below_n3_24h',16,'sensor','진공·가스 계통 변동이상','이온게이지 진공 -3σ 하회비율(24h)','최근 24h 챔버 진공도가 정상 -3σ 아래로 이탈한 비율','PBN 가스 리드백 안정성 및 챔버 이온게이지 진공 하한 이탈 점검'),('d0_unweighted_v1.0','hours_since_aux_reset',17,'sensor','연속 고부하·소모품/PM 경과','보조전원1 리셋 후 경과시간','보조전원(Aux) 카운터 리셋 이후 경과시간(h)','소스·보조전원 PM 주기, 누적 식각 부하 및 소모품 교체 상태 점검');

COMMIT;
