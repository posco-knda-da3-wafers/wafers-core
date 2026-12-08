"""재생 기준 시각(as_of) 계산 + 설비별 상태 판정.

/api/fleet/summary 와 /api/tools 가 같은 함수를 쓰므로 summary 의 counts 와
tools 목록의 status 개수가 항상 일치한다.
"""

from typing import Any

from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

P1_TIERS = ("P1_new", "P1_escalation")
P2_TIERS = ("P2_new",)
RULE_TIERS = ("PRESSURE_HIGH_R2", "PRESSURE_HIGH_R4")  # 고압 규칙 경보 (12h 쿨다운)

# alarms.alarm_domain → ToolState.fault (스키마 Literal 값)
DOMAIN_TO_FAULT = {"cooling_loss": "cooling_loss", "pressure_high_rule": "pressure_high"}


def resolve_as_of(db: Session, replay_minutes: int | None) -> tuple[int, int]:
    """(as_of_sec, replay_max_minutes) 반환.

    replay_minutes = 재생 시작점(MIN checkpoint_sec)에서 지난 분. 생략하면 전체 데이터의 최신 시각.
    """
    min_sec, max_sec = db.execute(
        text("SELECT min(checkpoint_sec), max(checkpoint_sec) FROM predictions")
    ).one()
    if max_sec is None:
        raise HTTPException(status_code=503, detail="predictions 데이터가 없습니다")

    replay_max_minutes = (max_sec - min_sec) // 60
    if replay_minutes is None:
        return max_sec, replay_max_minutes
    if replay_minutes > replay_max_minutes:
        raise HTTPException(
            status_code=422,
            detail=f"replay_minutes 는 0~{replay_max_minutes} 범위여야 합니다",
        )
    return min_sec + replay_minutes * 60, replay_max_minutes


# 설비 20대 각각: as_of 이하 최신 예측 1행 + as_of 에 활성인 대표 경보 1건 + 직전 24시간 경보 수.
# 대표 경보는 P1 → P2 → 고압 규칙 경보 순, 같은 등급이면 가장 최근 발령을 고른다
# (status 와 경보 등급이 어긋나지 않고, 늦게 난 규칙 경보가 P2 를 가리지 않도록).
# tools 기준 LEFT JOIN 이라 예측이 없는 설비도 한 행으로 나온다.
TOOL_STATES_SQL = text("""
WITH latest AS (
    SELECT DISTINCT ON (tool_id)
           tool_id, checkpoint_ts, is_fresh, window_age_minutes,
           p1_prob, p2_prob, r2_triggered, r4_triggered
    FROM predictions
    WHERE checkpoint_sec <= :as_of
    ORDER BY tool_id, checkpoint_sec DESC
),
active AS (
    SELECT DISTINCT ON (tool_id)
           tool_id, id, alarm_tier, alarm_domain, alarm_prob, fired_ts, active_until_ts
    FROM alarms
    WHERE fired_sec <= :as_of AND active_until_sec > :as_of
    ORDER BY tool_id,
             CASE WHEN alarm_tier IN ('P1_new', 'P1_escalation') THEN 0
                  WHEN alarm_tier = 'P2_new' THEN 1
                  ELSE 2 END,
             fired_sec DESC
),
recent AS (
    SELECT tool_id, count(*) AS n
    FROM alarms
    WHERE fired_sec > :as_of - 86400 AND fired_sec <= :as_of
    GROUP BY tool_id
)
SELECT t.tool_id,
       phm_ts(CAST(:as_of AS bigint)) AS as_of,
       l.checkpoint_ts, l.is_fresh, l.window_age_minutes,
       l.p1_prob, l.p2_prob, l.r2_triggered, l.r4_triggered,
       a.id AS alarm_id, a.alarm_tier, a.alarm_domain, a.alarm_prob,
       a.fired_ts, a.active_until_ts,
       coalesce(r.n, 0) AS alarms_24h
FROM tools t
LEFT JOIN latest l ON l.tool_id = t.tool_id
LEFT JOIN active a ON a.tool_id = t.tool_id
LEFT JOIN recent r ON r.tool_id = t.tool_id
ORDER BY t.tool_id
""")


def classify(row: Any) -> str:
    """우선순위: hold > priority > watch > normal"""
    if not row.is_fresh:  # 예측 없음(None) 또는 is_fresh=false
        return "hold"
    if row.alarm_tier in P1_TIERS:
        return "priority"
    if (
        row.alarm_tier in P2_TIERS
        or row.alarm_tier in RULE_TIERS
        or row.r2_triggered
        or row.r4_triggered
    ):
        return "watch"
    return "normal"


def fetch_tool_states(db: Session, as_of: int) -> list[dict]:
    """설비별 상태 dict 목록 (tool_id 순). /api/tools 응답의 tools 항목 형태."""
    states = []
    for row in db.execute(TOOL_STATES_SQL, {"as_of": as_of}).all():
        status = classify(row)
        hidden = status == "hold"  # 보류면 예측 확률을 숨긴다

        if status in ("priority", "watch"):
            # 활성 경보가 있으면 그 도메인(스키마 값으로 변환), 없으면 R2/R4 고압 규칙
            fault = DOMAIN_TO_FAULT.get(row.alarm_domain, "pressure_high")
        else:
            fault = None

        if hidden:
            score = None
        elif status == "priority":
            score = row.p1_prob
        else:
            score = row.p2_prob

        active_alarm = None
        if row.alarm_id is not None:
            active_alarm = {
                "alarm_id": row.alarm_id,
                "alarm_tier": row.alarm_tier,
                "alarm_prob": row.alarm_prob,
                "fired_ts": row.fired_ts,
                "active_until": row.active_until_ts,
            }

        states.append(
            {
                "tool_id": row.tool_id,
                "as_of": row.as_of,
                "checkpoint_ts": row.checkpoint_ts,
                "status": status,
                "fault": fault,
                "p1_prob": None if hidden else row.p1_prob,
                "p2_prob": None if hidden else row.p2_prob,
                "score": score,
                "is_fresh": bool(row.is_fresh),
                "window_age_minutes": row.window_age_minutes,
                "r2_triggered": bool(row.r2_triggered),
                "r4_triggered": bool(row.r4_triggered),
                "alarms_24h": row.alarms_24h,
                "active_alarm": active_alarm,
            }
        )
    return states
