from datetime import datetime

from pydantic import BaseModel, ConfigDict


class ReadingCreate(BaseModel):
    """POST /ingest 요청 본문"""

    equipment_id: int
    ts: datetime | None = None  # 생략하면 서버 시각으로 저장
    temperature: float
    pressure: float
    rf_power: float

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "equipment_id": 1,
                "temperature": 62.5,
                "pressure": 20.3,
                "rf_power": 500.0,
            }
        }
    )


class ReadingOut(BaseModel):
    """저장된 측정값 응답"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    equipment_id: int
    ts: datetime
    temperature: float
    pressure: float
    rf_power: float


class LogOut(BaseModel):
    """logs 테이블 1행 응답"""

    model_config = ConfigDict(from_attributes=True)

    id: int
    ts: int
    tool_id: str
    stage: int | None
    lot: int | None
    runnum: int | None
    recipe: int | None
    recipe_step: float | None
    iongaugepressure: float | None
    etchbeamvoltage: float | None
    etchbeamcurrent: float | None
    etchsuppressorvoltage: float | None
    etchsuppressorcurrent: float | None
    flowcoolflowrate: float | None
    flowcoolpressure: float | None
    etchgaschannel1readback: float | None
    etchpbngasreadback: float | None
    fixturetiltangle: float | None
    rotationspeed: float | None
    actualrotationangle: float | None
    fixtureshutterposition: float | None
    etchsourceusage: float | None
    etchauxsourcetimer: float | None
    etchaux2sourcetimer: float | None
    actualstepduration: float | None


class LogSummary(BaseModel):
    """GET /logs/summary 응답"""

    row_count: int
    tools: list[str]
    ts_min: int | None
    ts_max: int | None


class FleetCounts(BaseModel):
    """상태별 모듈 수 (normal + watch + priority + hold = tool_count)"""

    normal: int  # 정상 (초록)
    watch: int  # 관찰 필요: 활성 P2 경보 또는 고압 R2/R4 (주황)
    priority: int  # 우선 점검: 활성 P1 경보 (빨강)
    hold: int  # 판단 보류: is_fresh=FALSE 또는 예측 없음 (회색)


class FleetSummary(BaseModel):
    """GET /api/fleet/summary 응답. 키 이름은 프론트 스펙 그대로 (activeAlarms, alarmsLast24h 는 camelCase)"""

    replay_minutes: int | None  # 요청값 그대로, 생략 시 null
    replay_max_minutes: int  # 재생바 끝값 = (MAX - MIN checkpoint_sec) / 60
    tool_count: int
    total: int  # tool_count 와 동일 (프론트 호환용)
    monitored: int  # total - hold
    counts: FleetCounts
    activeAlarms: int  # fired_sec <= as_of < active_until_sec
    alarmsLast24h: int  # as_of 직전 24시간 내 발령
