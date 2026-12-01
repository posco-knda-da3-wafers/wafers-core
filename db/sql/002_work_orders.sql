-- 정비 작업지시 (대시보드 '정비 업무'). 001_schema*.sql 적용 후 실행.
-- 경보(alarms) 1건 → 작업지시 1건. 장비당 진행 중(returned 아님) 작업지시는 최대 1건.
BEGIN;
CREATE TABLE IF NOT EXISTS work_orders (
 work_order_id bigserial PRIMARY KEY,
 tool_id varchar(16) NOT NULL,
 alarm_id bigint REFERENCES alarms(alarm_id),
 owner text NOT NULL,
 status text NOT NULL DEFAULT 'review'
  CHECK(status IN ('review','pending','rejected','approved','completed','returned')),
 due_on date NOT NULL,
 scheduled_on date,
 version integer NOT NULL DEFAULT 0 CHECK(version>=0),
 created_at timestamptz NOT NULL DEFAULT now(),
 updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS work_orders_one_open_per_tool
 ON work_orders(tool_id) WHERE status <> 'returned';
CREATE UNIQUE INDEX IF NOT EXISTS work_orders_alarm ON work_orders(alarm_id) WHERE alarm_id IS NOT NULL;
CREATE TABLE IF NOT EXISTS work_history (
 id bigserial PRIMARY KEY,
 work_order_id bigint NOT NULL REFERENCES work_orders ON DELETE CASCADE,
 action text NOT NULL CHECK(action IN ('submit','approve','reject','complete','restore')),
 actor text NOT NULL, role text NOT NULL CHECK(role IN ('operations','maintenance')),
 note text NOT NULL DEFAULT '', at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS work_history_order ON work_history(work_order_id, id DESC);
COMMIT;
