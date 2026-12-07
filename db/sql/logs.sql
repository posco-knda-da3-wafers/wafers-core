-- 원천 센서 로그 (PHM 2018 ion-mill, 24컬럼). 샘플/전체 CSV 적재용. 일반 PostgreSQL(postgres:16) 호환.
-- 컬럼명은 전부 소문자. CSV 헤더를 소문자로 바꾼 이름이며 예외는 Tool -> tool_id, time -> ts.
-- ts 는 익명화된 정수 초(BIGINT)이며 실제 날짜가 아니다.

CREATE TABLE IF NOT EXISTS logs (
 id bigserial PRIMARY KEY,
 ts bigint NOT NULL,                                        -- CSV time: 원본 정수 초
 tool_id varchar(16) NOT NULL,
 stage integer,
 lot integer,
 runnum bigint,
 recipe integer,
 recipe_step double precision,
 iongaugepressure double precision,
 etchbeamvoltage double precision,
 etchbeamcurrent double precision,
 etchsuppressorvoltage double precision,
 etchsuppressorcurrent double precision,
 flowcoolflowrate double precision,
 flowcoolpressure double precision,
 etchgaschannel1readback double precision,
 etchpbngasreadback double precision,
 fixturetiltangle double precision,
 rotationspeed double precision,
 actualrotationangle double precision,
 fixtureshutterposition double precision,
 etchsourceusage double precision,
 etchauxsourcetimer double precision,
 etchaux2sourcetimer double precision,
 actualstepduration double precision
);
-- (tool_id, ts)는 유일하지 않다(같은 초에 중복 행 존재) -> 대리키 id 를 PK로 쓰고 조회용 인덱스만 둔다.
CREATE INDEX IF NOT EXISTS logs_tool_ts ON logs(tool_id, ts);
