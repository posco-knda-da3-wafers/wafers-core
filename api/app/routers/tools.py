from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import get_db
from app.fleet_state import fetch_tool_states, resolve_as_of
from app.schemas import ToolList, ToolPredictions

router = APIRouter(prefix="/api/tools", tags=["tools"])

# 예측은 10분 간격(checkpoint_sec 가 600의 배수)으로 저장되어 있다
CHECKPOINT_STEP_MINUTES = 10

# 현재 운영 중인 모델의 기준 확률 (db/sql/models.sql 이 manifest 에서 적재)
THRESHOLDS_SQL = text("""
SELECT thr_p1, thr_p2
FROM models
WHERE is_active
ORDER BY created_at DESC
LIMIT 1
""")

# (as_of - hours, as_of] 구간에서 step 간격 시각의 예측만 시간순으로.
# 간격은 절대 시각 기준(checkpoint_sec % step = 0)이라 replay_minutes 가 어떤 값이어도 점이 맞춰진다.
# 설비가 쉬던 구간은 행이 없으므로 점도 빠진다.
POINTS_SQL = text("""
SELECT checkpoint_ts AS ts, p1_prob AS p1, p2_prob AS p2,
       is_fresh AS fresh, r2_triggered AS r2, r4_triggered AS r4
FROM predictions
WHERE tool_id = :tool_id
  AND checkpoint_sec >  :as_of - :range_sec
  AND checkpoint_sec <= :as_of
  AND checkpoint_sec % :step_sec = 0
ORDER BY checkpoint_sec
""")

# 같은 구간에 발령된 이 설비의 경보 (그래프 X축 마커)
ALARMS_SQL = text("""
SELECT id AS alarm_id, alarm_tier, fired_ts, active_until_ts AS active_until, alarm_prob
FROM alarms
WHERE tool_id = :tool_id
  AND fired_sec >  :as_of - :range_sec
  AND fired_sec <= :as_of
ORDER BY fired_sec
""")


@router.get("", response_model=ToolList)
def list_tools(
    replay_minutes: int | None = Query(
        None, ge=0, description="재생 시작점에서 지난 분. 생략하면 최신 시점"
    ),
    db: Session = Depends(get_db),
):
    as_of, _ = resolve_as_of(db, replay_minutes)
    return {"tools": fetch_tool_states(db, as_of)}


@router.get("/{tool_id}/predictions", response_model=ToolPredictions)
def tool_predictions(
    tool_id: str,
    hours: int = Query(24, ge=1, le=168, description="조회할 과거 시간 범위(시간)"),
    step_minutes: int = Query(
        10, ge=CHECKPOINT_STEP_MINUTES, description="그래프 점 간격(분). 10의 배수"
    ),
    replay_minutes: int | None = Query(
        None, ge=0, description="재생 시작점에서 지난 분. 생략하면 최신 시점"
    ),
    db: Session = Depends(get_db),
):
    if step_minutes % CHECKPOINT_STEP_MINUTES != 0:
        raise HTTPException(
            status_code=422,
            detail=f"step_minutes 는 {CHECKPOINT_STEP_MINUTES}의 배수여야 합니다",
        )
    exists = db.execute(
        text("SELECT 1 FROM tools WHERE tool_id = :tool_id"), {"tool_id": tool_id}
    ).first()
    if exists is None:
        raise HTTPException(status_code=404, detail=f"설비 {tool_id} 가 없습니다")

    thresholds = db.execute(THRESHOLDS_SQL).first()
    if thresholds is None:
        raise HTTPException(status_code=503, detail="운영 중인 모델 정보(models)가 없습니다")

    # /api/tools 와 같은 기준 시각 (생략 시 전체 데이터 최신 시각)
    as_of, _ = resolve_as_of(db, replay_minutes)
    params = {"tool_id": tool_id, "as_of": as_of, "range_sec": hours * 3600}

    as_of_ts = db.execute(
        text("SELECT phm_ts(CAST(:as_of AS bigint))"), {"as_of": as_of}
    ).scalar_one()
    points = db.execute(
        POINTS_SQL, {**params, "step_sec": step_minutes * 60}
    ).mappings().all()
    alarms = db.execute(ALARMS_SQL, params).mappings().all()

    return {
        "tool_id": tool_id,
        "as_of": as_of_ts,
        "hours": hours,
        "step_minutes": step_minutes,
        "thr_p1": thresholds.thr_p1,
        "thr_p2": thresholds.thr_p2,
        "points": points,
        "alarms": alarms,
    }
