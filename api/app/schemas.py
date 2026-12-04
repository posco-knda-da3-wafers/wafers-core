from datetime import datetime
from typing import Literal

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


class ActiveAlarm(BaseModel):
    """설비에 as_of 시점 활성인 대표 경보 1건 (P1 우선, 같은 등급이면 최신 발령)"""

    alarm_id: int
    alarm_tier: str  # P1_new / P2_new / P1_escalation
    alarm_prob: float | None  # 발령 시점 확률
    fired_ts: datetime
    active_until: datetime


class ToolState(BaseModel):
    """설비 1대의 as_of 시점 상태"""

    tool_id: str
    as_of: datetime  # 기준 시각 (합성 UTC, 모든 설비 동일)
    checkpoint_ts: datetime | None  # as_of 이하 최신 예측 시각. 예측이 없으면 null
    status: Literal["normal", "watch", "priority", "hold"]
    fault: Literal["cooling_loss", "pressure_high"] | None  # priority/watch 일 때만
    p1_prob: float | None  # hold 면 null
    p2_prob: float | None  # hold 면 null
    score: float | None  # priority=p1_prob, normal/watch=p2_prob, hold=null
    is_fresh: bool
    window_age_minutes: float | None
    r2_triggered: bool
    r4_triggered: bool
    alarms_24h: int  # as_of 직전 24시간 이 설비 경보 수
    active_alarm: ActiveAlarm | None


class ToolList(BaseModel):
    """GET /api/tools 응답"""

    tools: list[ToolState]


class PredictionPoint(BaseModel):
    """그래프 점 1개. 프론트 스펙대로 짧은 키 사용"""

    ts: datetime  # checkpoint_ts
    p1: float | None  # p1_prob (is_fresh=false 면 null 가능)
    p2: float | None  # p2_prob
    fresh: bool  # is_fresh
    r2: bool  # r2_triggered
    r4: bool  # r4_triggered


class AlarmMarker(BaseModel):
    """그래프 구간 안에서 발령된 경보 마커"""

    alarm_id: int
    alarm_tier: str
    fired_ts: datetime
    active_until: datetime
    alarm_prob: float | None


class ToolPredictions(BaseModel):
    """GET /api/tools/{tool_id}/predictions 응답"""

    tool_id: str
    as_of: datetime  # 그래프 오른쪽 끝 기준 시각
    hours: int
    step_minutes: int
    thr_p1: float  # models.thr_p1 (P1 6h 기준 점선)
    thr_p2: float  # models.thr_p2 (P2 24h 기준 점선)
    points: list[PredictionPoint]  # 시간순
    alarms: list[AlarmMarker]  # 발령 시각순
