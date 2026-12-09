-- 설비별 경보 상태 스냅샷(디바운스·쿨다운 상태) 테이블 + 시드. tools(001), models(002), alarms(004) 이후에 실행되어야 한다.
-- BEGIN~COMMIT으로 묶어 하나라도 실패하면 전부 취소된다.
-- 버전별 상태: 모델 버전마다 경보 상태머신을 따로 돌리므로 (버전, 설비)당 한 행이다.
BEGIN;

-- 재실행용 삭제
DROP TABLE IF EXISTS alarm_state;

CREATE TABLE alarm_state (
  id            bigserial   PRIMARY KEY,
  model_version       varchar(64) NOT NULL REFERENCES models(model_version),  -- 이 상태를 만든 모델 버전
  tool_id             varchar(5)  NOT NULL REFERENCES tools(tool_id),   -- 설비별 상태
  last_checkpoint_sec bigint,                       -- 마지막으로 처리한 체크포인트(익명 정수 초)
  p1_consec_count     smallint,                     -- P1 연속 초과 횟수(디바운스)
  p2_consec_count     smallint,                     -- P2 연속 초과 횟수(디바운스)
  p1_active_until_sec bigint,                       -- P1 경보 유지 종료 시각(초). 없으면 NULL
  p2_active_until_sec bigint,
  active_alarm_id     bigint      REFERENCES alarms(id),  -- 현재 활성 경보. 없으면 NULL
  r2_active_until_sec bigint,
  r4_active_until_sec bigint,
  UNIQUE (model_version, tool_id)                   -- 버전·설비당 상태 1행
);

-- [임시] 시드 20행 (outputs/db_export/alarm_state_final.csv 기준, 빈 값은 NULL). 버전은 models 시드 버전을 COPY 동안만 기본값으로 채운다.
-- 버전 적재기(app.jobs.load_release)가 생기면 이 시드는 제거한다.
SELECT model_version AS seed_version FROM models WHERE status = 'active' \gset
ALTER TABLE alarm_state ALTER COLUMN model_version SET DEFAULT :'seed_version';
INSERT INTO alarm_state (tool_id, last_checkpoint_sec, p1_consec_count, p2_consec_count, p1_active_until_sec, p2_active_until_sec, active_alarm_id, r2_active_until_sec, r4_active_until_sec) VALUES ('01M01',42950400,0,0,NULL,42142200,2,39103200,40657200),('01M02',39703200,0,0,36853200,37345800,38,39717600,39717600),('02M01',32408400,0,0,24357600,29065800,43,32201400,32201400),('02M02',36398400,0,0,NULL,NULL,NULL,NULL,36180000),('03M01',41571600,0,0,35092200,35168400,46,39897000,40059000),('03M02',43942800,0,0,37921800,38098800,156,35408400,42499200),('04M01',43541400,0,0,NULL,NULL,NULL,42027600,42027600),('04M02',42412800,0,0,42105000,42105000,193,42014400,42014400),('05M01',42549000,0,0,NULL,NULL,NULL,41478000,41478000),('05M02',43167600,0,0,NULL,NULL,NULL,42631800,42631800),('06M01',41664600,0,0,40218600,40584000,203,40675200,41175000),('06M02',40512600,0,0,29770800,30923400,205,40176600,40269000),('07M01',42367200,0,0,37234800,37350600,213,36159000,36159000),('07M02',40333800,0,0,NULL,37558800,220,36210000,36210000),('08M01',38984400,0,0,38988600,38988600,302,37318800,38753400),('08M02',42948600,0,0,NULL,NULL,NULL,38721600,38721600),('09M01',43205400,0,0,37626000,38226600,430,36954000,42909600),('09M02',46123800,0,0,NULL,NULL,NULL,44116200,45758400),('10M01',43335600,0,0,NULL,35554200,431,42954000,42954000),('10M02',41016600,0,0,NULL,NULL,NULL,40502400,40502400);
ALTER TABLE alarm_state ALTER COLUMN model_version DROP DEFAULT;

COMMIT;
