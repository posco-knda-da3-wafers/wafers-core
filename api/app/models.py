from datetime import datetime

from sqlalchemy import DateTime, Float, Index, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class SensorReading(Base):
    """설비 센서 측정값 1건. (테스트용으로 센서 3개만 정의 - 분석 확정 후 컬럼 확장)"""

    __tablename__ = "sensor_readings"
    # 설비별 최근 데이터 조회가 잦으므로 (설비, 시각) 복합 인덱스
    __table_args__ = (Index("ix_sensor_readings_equipment_ts", "equipment_id", "ts"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    equipment_id: Mapped[int]
    ts: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    temperature: Mapped[float] = mapped_column(Float)  # 챔버 온도 (°C)
    pressure: Mapped[float] = mapped_column(Float)  # 챔버 압력 (mTorr)
    rf_power: Mapped[float] = mapped_column(Float)  # RF 전력 (W)
