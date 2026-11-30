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
