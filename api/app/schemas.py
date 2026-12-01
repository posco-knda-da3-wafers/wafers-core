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
