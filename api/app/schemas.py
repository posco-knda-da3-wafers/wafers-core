from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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


class AlarmInfo(BaseModel):
    """경보 1건 상세 (alarms 테이블)"""

    alarm_id: int
    tool_id: str
    alarm_tier: str  # P1_new / P2_new / P1_escalation
    alarm_prob: float | None  # 발령 당시 확률
    threshold_used: float | None  # 당시 적용 기준 확률
    fired_ts: datetime
    history_abs_share_pct: float | None  # 고장 이력 피처 기여 비중(%)
    sensor_abs_share_pct: float | None  # 센서 피처 기여 비중(%)
    alarm_domain: str  # cooling_loss / pressure_high_rule
    is_escalation: bool  # P2→P1 승격 여부
    parent_alarm_id: int | None  # 승격 시 부모 경보 ID
    active_until: datetime
    shap_model_track: str | None  # P1_6h / P2_24h
    base_logit: float | None


class SubsystemShare(BaseModel):
    """부위(subsystem, feature_group)별 원인 기여 집계. 2D 절개도 강조용"""

    subsystem: str
    group: Literal["history", "sensor"]  # alarm_causes.feature_group
    risk_share_pct: float  # 위험을 올린(risk) 요인의 비중 합
    top_action: str | None  # risk 요인 중 비중 1위의 권장 조치. risk 가 없으면 null
    abs_share_pct: float  # 위험+안심 전체 비중 합


class AlarmCause(BaseModel):
    """피처별 원인 기여 1행 (alarm_causes)"""

    feature_kr: str
    feature_value: float | None
    direction: Literal["risk", "protective"]
    abs_share_pct: float
    rank_in_group: int
    feature_group: Literal["history", "sensor"]
    feature_name: str
    subsystem: str
    shap_logit: float  # +위험, -안심
    group_abs_share_pct: float
    recommended_action: str


class AlarmDetail(BaseModel):
    """GET /api/alarms/{alarm_id} 응답"""

    alarm: AlarmInfo
    subsystems: list[SubsystemShare]  # risk_share_pct 내림차순
    causes: list[AlarmCause]  # abs_share_pct 내림차순


class MaintenanceLog(BaseModel):
    """정비 기록 1건 (maintenance_records)"""

    log_id: int  # maintenance_records.id
    tool_id: str
    alarm_id: int | None  # 연결 경보. 자발 점검이면 null
    author: str
    logged_at: datetime | None  # 실제 현장 작업 시각
    log_type: str  # depart / arrive / inspect / done / other
    content: str
    created_at: datetime | None
    updated_at: datetime | None


class MaintenanceLogUpdate(BaseModel):
    """PUT /api/maintenance-logs/{log_id} 요청 본문 = 수정 가능한 필드 전체.
    tool_id·alarm_id 는 수정 대상이 아니라서 정의하지 않는다 (본문에 와도 무시됨)."""

    logged_at: datetime  # 실제 현장 작업 시각 (시간대 포함 ISO 문자열)
    log_type: Literal["depart", "arrive", "inspect", "done", "other"]
    content: str = Field(min_length=1)
    author: str = Field(min_length=1)  # 대시보드 서버가 로그인 세션에서 주입

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "logged_at": "2026-12-03T20:45:00+09:00",
                "log_type": "other",
                "content": "대상: 냉각 유량 조절기 / 방법: 조치 후 유량 표시 추이를 확인 / 결과: 재점검 내용 기록.",
                "author": "설비 책임자",
            }
        }
    )


class MaintenanceLogCreate(MaintenanceLogUpdate):
    """POST /api/maintenance-logs 요청 본문 = 수정 필드 + 대상 설비·경보"""

    tool_id: str
    alarm_id: int | None = None  # 연결 경보. 자발 점검이면 생략/null

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "tool_id": "03M02",
                "alarm_id": 156,
                "logged_at": "2026-12-03T20:45:00+09:00",
                "log_type": "other",
                "content": "조치 후 냉각 유량 표시값을 다시 확인하고 점검 결과를 정리함.",
                "author": "설비 책임자",
            }
        }
    )


class MaintenanceLogDeleted(BaseModel):
    """DELETE /api/maintenance-logs/{log_id} 응답"""

    deleted: int  # 삭제된 log_id


class MaintenanceLogList(BaseModel):
    """GET /api/maintenance-logs 응답. 기록이 없으면 logs=[]"""

    logs: list[MaintenanceLog]  # logged_at 최신순
