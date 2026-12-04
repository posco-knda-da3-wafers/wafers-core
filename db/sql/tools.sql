-- 설비(tools) 마스터 테이블
DROP TABLE IF EXISTS tools;
CREATE TABLE tools (
  id            smallserial PRIMARY KEY,
  tool_id       varchar(5)  NOT NULL UNIQUE,
  tool_number   smallint    NOT NULL,
  module_number smallint    NOT NULL
);
INSERT INTO tools (tool_id, tool_number, module_number) VALUES ('01M01',1,1),('01M02',1,2),('02M01',2,1),('02M02',2,2),('03M01',3,1),('03M02',3,2),('04M01',4,1),('04M02',4,2),('05M01',5,1),('05M02',5,2),('06M01',6,1),('06M02',6,2),('07M01',7,1),('07M02',7,2),('08M01',8,1),('08M02',8,2),('09M01',9,1),('09M02',9,2),('10M01',10,1),('10M02',10,2) ON CONFLICT (tool_id) DO NOTHING;
