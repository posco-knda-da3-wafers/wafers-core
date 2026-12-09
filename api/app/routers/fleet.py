from collections import Counter

from fastapi import APIRouter, Depends, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.composition import SHOWN_ALARMS_CTE
from app.database import get_db
from app.fleet_state import fetch_tool_states, resolve_as_of
from app.schemas import FleetCounts, FleetSummary

router = APIRouter(prefix="/api/fleet", tags=["fleet"])

# 설비 수와 무관한 전체 경보 건수 (한 설비에 경보가 여러 건 활성일 수 있음).
# 그 시각에 활성이던 버전의 경보만 센다(운영 이력 합성, app.composition)
ALARM_COUNTS_SQL = text(f"""
WITH {SHOWN_ALARMS_CTE}
SELECT
    count(*) FILTER (WHERE fired_sec <= :as_of AND until_sec > :as_of) AS active,
    count(*) FILTER (WHERE fired_sec >  :as_of - 86400 AND fired_sec <= :as_of) AS last_24h
FROM shown_alarms
""")


@router.get("/summary", response_model=FleetSummary)
def fleet_summary(
    replay_minutes: int | None = Query(
        None, ge=0, description="재생 시작점에서 지난 분. 생략하면 최신 시점"
    ),
    db: Session = Depends(get_db),
):
    as_of, replay_max_minutes = resolve_as_of(db, replay_minutes)

    # /api/tools 와 같은 판정 결과를 세므로 두 API 의 숫자가 항상 일치한다
    states = fetch_tool_states(db, as_of)
    by_status = Counter(s["status"] for s in states)
    counts = FleetCounts(
        normal=by_status["normal"],
        watch=by_status["watch"],
        priority=by_status["priority"],
        hold=by_status["hold"],
    )
    tool_count = len(states)

    active, last_24h = db.execute(ALARM_COUNTS_SQL, {"as_of": as_of}).one()

    return FleetSummary(
        replay_minutes=replay_minutes,
        replay_max_minutes=replay_max_minutes,
        tool_count=tool_count,
        total=tool_count,
        monitored=tool_count - counts.hold,
        counts=counts,
        activeAlarms=active,
        alarmsLast24h=last_24h,
    )
