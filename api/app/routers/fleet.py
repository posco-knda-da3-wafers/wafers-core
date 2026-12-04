from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import FleetCounts, FleetSummary

router = APIRouter(prefix="/api/fleet", tags=["fleet"])

# 재생 기준 시각(as_of) 시점의 설비별 상태 집계.
# 설비마다 as_of 이전 가장 최근 예측 1행 + as_of 에 활성인 경보로 상태를 정한다 (우선순위: hold > priority > watch > normal).
# tools 를 기준으로 LEFT JOIN 하므로 예측이 아직 없는 설비도 hold 로 집계된다.
STATUS_COUNTS_SQL = text("""
WITH latest AS (
    SELECT DISTINCT ON (tool_id) tool_id, is_fresh, r2_triggered, r4_triggered
    FROM predictions
    WHERE checkpoint_sec <= :as_of
    ORDER BY tool_id, checkpoint_sec DESC
),
active AS (
    SELECT tool_id,
           bool_or(alarm_tier IN ('P1_new', 'P1_escalation')) AS has_p1,
           bool_or(alarm_tier = 'P2_new')                     AS has_p2
    FROM alarms
    WHERE fired_sec <= :as_of AND active_until_sec > :as_of
    GROUP BY tool_id
)
SELECT CASE
           WHEN l.tool_id IS NULL OR NOT l.is_fresh THEN 'hold'
           WHEN coalesce(a.has_p1, false) THEN 'priority'
           WHEN coalesce(a.has_p2, false) OR l.r2_triggered OR l.r4_triggered THEN 'watch'
           ELSE 'normal'
       END AS status,
       count(*) AS n
FROM tools t
LEFT JOIN latest l ON l.tool_id = t.tool_id
LEFT JOIN active a ON a.tool_id = t.tool_id
GROUP BY 1
""")

ALARM_COUNTS_SQL = text("""
SELECT
    count(*) FILTER (WHERE fired_sec <= :as_of AND active_until_sec > :as_of) AS active,
    count(*) FILTER (WHERE fired_sec >  :as_of - 86400 AND fired_sec <= :as_of) AS last_24h
FROM alarms
""")


@router.get("/summary", response_model=FleetSummary)
def fleet_summary(
    replay_minutes: int | None = Query(
        None, ge=0, description="재생 시작점에서 지난 분. 생략하면 최신 시점"
    ),
    db: Session = Depends(get_db),
):
    min_sec, max_sec = db.execute(
        text("SELECT min(checkpoint_sec), max(checkpoint_sec) FROM predictions")
    ).one()
    if max_sec is None:
        raise HTTPException(status_code=503, detail="predictions 데이터가 없습니다")

    replay_max_minutes = (max_sec - min_sec) // 60
    if replay_minutes is None:
        as_of = max_sec
    elif replay_minutes > replay_max_minutes:
        raise HTTPException(
            status_code=422,
            detail=f"replay_minutes 는 0~{replay_max_minutes} 범위여야 합니다",
        )
    else:
        as_of = min_sec + replay_minutes * 60

    rows = db.execute(STATUS_COUNTS_SQL, {"as_of": as_of}).all()
    counts = FleetCounts(normal=0, watch=0, priority=0, hold=0)
    for status, n in rows:
        setattr(counts, status, n)
    tool_count = counts.normal + counts.watch + counts.priority + counts.hold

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
