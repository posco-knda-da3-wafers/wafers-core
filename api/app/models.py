from datetime import datetime

from sqlalchemy import BigInteger, DateTime, Float, Index, String, func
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


class Log(Base):
    """원천 센서 로그 1행 (PHM 2018 CSV 24컬럼). DDL 은 db/sql/002_logs.sql 과 동일하게 유지."""

    __tablename__ = "logs"
    __table_args__ = (Index("logs_tool_ts", "tool_id", "ts"),)

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    ts: Mapped[int] = mapped_column(BigInteger)  # 익명화된 정수 초 (실제 날짜 아님)
    tool_id: Mapped[str] = mapped_column(String(16))
    stage: Mapped[int | None]
    lot: Mapped[int | None]
    runnum: Mapped[int | None] = mapped_column(BigInteger)
    recipe: Mapped[int | None]
    recipe_step: Mapped[float | None]
    iongaugepressure: Mapped[float | None]
    etchbeamvoltage: Mapped[float | None]
    etchbeamcurrent: Mapped[float | None]
    etchsuppressorvoltage: Mapped[float | None]
    etchsuppressorcurrent: Mapped[float | None]
    flowcoolflowrate: Mapped[float | None]
    flowcoolpressure: Mapped[float | None]
    etchgaschannel1readback: Mapped[float | None]
    etchpbngasreadback: Mapped[float | None]
    fixturetiltangle: Mapped[float | None]
    rotationspeed: Mapped[float | None]
    actualrotationangle: Mapped[float | None]
    fixtureshutterposition: Mapped[float | None]
    etchsourceusage: Mapped[float | None]
    etchauxsourcetimer: Mapped[float | None]
    etchaux2sourcetimer: Mapped[float | None]
    actualstepduration: Mapped[float | None]
