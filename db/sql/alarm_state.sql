-- 설비별 경보 상태 스냅샷(디바운스·쿨다운 상태) 테이블. 데이터는 버전 적재기가 넣는다. tools(001), models(002), alarms(004) 이후에 실행되어야 한다.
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

COMMIT;
