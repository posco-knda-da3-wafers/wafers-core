-- 정비 기록 (대시보드 설비 화면 '정비 기록'): 장비별 시간·내용 기록 (정비 출발, 조치 완료 등).
-- 001_schema*.sql 적용 후 실행.
BEGIN;
CREATE TABLE IF NOT EXISTS maintenance_logs (
 log_id bigserial PRIMARY KEY,
 tool_id varchar(16) NOT NULL,
 alarm_id bigint REFERENCES alarms(alarm_id) ON DELETE SET NULL,
 logged_at timestamptz NOT NULL,
 log_type text NOT NULL CHECK(log_type IN ('depart','arrive','inspect','done','other')),
 content text NOT NULL DEFAULT '' CHECK(length(content) <= 1000),
 author text NOT NULL,
 created_at timestamptz NOT NULL DEFAULT now(),
 updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS maintenance_logs_tool_time ON maintenance_logs(tool_id, logged_at DESC);
COMMIT;
