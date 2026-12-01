"""대시보드 조회 API (docs/API_DASHBOARD.md).

테이블 정의의 원본은 db/sql/001_schema_plain.sql 이므로 ORM 모델(create_all) 대신 SQL로 조회한다.
"""
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import get_db

router = APIRouter(prefix="/api", tags=["dashboard"])

ACTIVE_MODEL = "SELECT model_version FROM model_registry WHERE is_active ORDER BY created_at DESC LIMIT 1"


def _no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"


def active_model_version(db: Session) -> str:
    version = db.execute(text(ACTIVE_MODEL)).scalar()
    if version is None:
        raise HTTPException(status_code=503, detail="no active model in model_registry")
    return version


# 장비별 기준 시각(as_of)의 최신 예측 + 활성 경보.
# PHM 시각은 장비마다 익명화되어 서로 정렬되지 않으므로, as_of 미지정 시 장비별 자기 마지막 체크포인트를 기준으로 한다.
# 재생(replay_minutes): 장비별 테스트 시작 시각 + 경과 분. 장비마다 시간대가 달라도 같은 진행도로 재생된다.
REF_AS_OF = """
    CASE WHEN CAST(:as_of AS timestamptz) IS NOT NULL THEN CAST(:as_of AS timestamptz)
         WHEN CAST(:replay AS integer) IS NOT NULL
              THEN min(checkpoint_ts) + make_interval(mins => CAST(:replay AS integer))
         ELSE max(checkpoint_ts) END
"""

FLEET_SQL = f"""
WITH ref AS (
    SELECT tool_id, {REF_AS_OF} AS as_of
    FROM predictions WHERE model_version = :v GROUP BY tool_id
),
latest AS (
    SELECT DISTINCT ON (p.tool_id) p.tool_id, ref.as_of, p.checkpoint_ts, p.is_fresh,
           p.window_age_minutes, p.p1_prob, p.p2_prob, p.r2_triggered, p.r4_triggered
    FROM predictions p JOIN ref USING (tool_id)
    WHERE p.model_version = :v AND p.checkpoint_ts <= ref.as_of
    ORDER BY p.tool_id, p.checkpoint_ts DESC
),
active AS (
    SELECT DISTINCT ON (a.tool_id) a.tool_id, a.alarm_id, a.alarm_tier, a.fired_ts,
           a.active_until, a.ops_status, a.alarm_prob
    FROM alarms a JOIN ref USING (tool_id)
    WHERE a.model_version = :v AND a.fired_ts <= ref.as_of AND a.active_until > ref.as_of
    ORDER BY a.tool_id, (a.alarm_tier LIKE 'P1%') DESC, a.fired_ts DESC
),
recent AS (
    SELECT a.tool_id, count(*) AS alarms_24h
    FROM alarms a JOIN ref USING (tool_id)
    WHERE a.model_version = :v AND a.fired_ts <= ref.as_of
      AND a.fired_ts > ref.as_of - INTERVAL '24 hours'
    GROUP BY a.tool_id
)
SELECT l.*, ac.alarm_id, ac.alarm_tier, ac.fired_ts, ac.active_until, ac.ops_status,
       ac.alarm_prob, COALESCE(r.alarms_24h, 0) AS alarms_24h
FROM latest l
LEFT JOIN active ac USING (tool_id)
LEFT JOIN recent r USING (tool_id)
WHERE (CAST(:tool_id AS text) IS NULL OR l.tool_id = CAST(:tool_id AS text))
ORDER BY l.tool_id
"""

STALE_MINUTES = 30


def _status(row) -> tuple[str, str | None]:
    """docs/API_DASHBOARD.md §0 상태 판정. (status, fault) 반환."""
    stale = (row["as_of"] - row["checkpoint_ts"]).total_seconds() > STALE_MINUTES * 60
    tier = row["alarm_tier"]
    # 활성 경보는 장비가 멈춰도(비신선) 12h 동안 유지되므로 hold보다 우선한다.
    if tier in ("P1_new", "P1_escalation"):
        return "priority", "cooling-loss"
    if tier == "P2_new":
        return "watch", "cooling-loss"
    if not row["is_fresh"] or stale:
        return "hold", None
    if row["r2_triggered"] or row["r4_triggered"]:
        return "watch", "high-pressure"
    return "normal", None


def _tool_payload(row) -> dict:
    status, fault = _status(row)
    return {
        "tool_id": row["tool_id"],
        "as_of": row["as_of"],
        "checkpoint_ts": row["checkpoint_ts"],
        "status": status,
        "fault": fault,
        "p1_prob": row["p1_prob"],
        "p2_prob": row["p2_prob"],
        "score": row["p1_prob"] if status == "priority" else row["p2_prob"],
        "is_fresh": row["is_fresh"],
        "window_age_minutes": row["window_age_minutes"],
        "r2_triggered": row["r2_triggered"],
        "r4_triggered": row["r4_triggered"],
        "alarms_24h": row["alarms_24h"],
        "active_alarm": None if row["alarm_id"] is None else {
            "alarm_id": row["alarm_id"],
            "alarm_tier": row["alarm_tier"],
            "fired_ts": row["fired_ts"],
            "active_until": row["active_until"],
            "ops_status": row["ops_status"],
            "alarm_prob": row["alarm_prob"],
        },
    }


ReplayMinutes = Query(None, ge=0, description="재생 경과(분): 장비별 테스트 시작 + 경과")


def _fleet(
    db: Session, version: str, as_of: datetime | None, replay: int | None = None, tool_id: str | None = None
) -> list[dict]:
    rows = db.execute(
        text(FLEET_SQL), {"v": version, "as_of": as_of, "replay": replay, "tool_id": tool_id}
    ).mappings().all()
    return [_tool_payload(r) for r in rows]


def _replay_max_minutes(db: Session, version: str) -> int:
    return int(
        db.execute(
            text(
                """
                SELECT max(extract(epoch FROM span) / 60) FROM (
                    SELECT max(checkpoint_ts) - min(checkpoint_ts) AS span
                    FROM predictions WHERE model_version = :v GROUP BY tool_id
                ) s
                """
            ),
            {"v": version},
        ).scalar()
        or 0
    )


@router.get("/fleet/summary")
def fleet_summary(
    response: Response,
    as_of: datetime | None = None,
    replay_minutes: int | None = ReplayMinutes,
    db: Session = Depends(get_db),
):
    _no_store(response)
    version = active_model_version(db)
    tools = _fleet(db, version, as_of, replay_minutes)
    counts = dict.fromkeys(("normal", "watch", "priority", "hold"), 0)
    for t in tools:
        counts[t["status"]] += 1
    mode = "fixed" if as_of else "replay" if replay_minutes is not None else "per_tool_latest"
    return {
        "model_version": version,
        "as_of_mode": mode,
        "replayMinutes": replay_minutes,
        "replayMaxMinutes": _replay_max_minutes(db, version),
        "toolCount": len(tools),
        "total": len(tools),
        "monitored": len(tools) - counts["hold"],
        "counts": counts,
        "activeAlarms": sum(t["active_alarm"] is not None for t in tools),
        "alarmsLast24h": sum(t["alarms_24h"] for t in tools),
    }


@router.get("/fleet/trend")
def fleet_trend(
    response: Response,
    hours: int = Query(24, ge=1, le=24 * 30),
    step_minutes: int = Query(60, ge=10, le=24 * 60),
    replay_minutes: int | None = ReplayMinutes,
    db: Session = Depends(get_db),
):
    """전체 설비 위험도 추이: 장비별 기준 시각에서 거꾸로 센 구간(bucket)별 평균·최대 확률과 경보 수."""
    _no_store(response)
    version = active_model_version(db)
    params = {"v": version, "as_of": None, "replay": replay_minutes,
              "secs": hours * 3600, "step": step_minutes * 60}
    ref = f"""
        WITH ref AS (
            SELECT tool_id, {REF_AS_OF} AS as_of
            FROM predictions WHERE model_version = :v GROUP BY tool_id
        )
    """
    preds = db.execute(
        text(
            ref + """
            SELECT floor(extract(epoch FROM ref.as_of - p.checkpoint_ts) / :step)::int AS b,
                   avg(p.p1_prob) AS p1_avg, max(p.p1_prob) AS p1_max, avg(p.p2_prob) AS p2_avg,
                   count(DISTINCT p.tool_id) FILTER (WHERE p.is_fresh) AS active_tools
            FROM predictions p JOIN ref USING (tool_id)
            WHERE p.model_version = :v AND p.checkpoint_ts <= ref.as_of
              AND p.checkpoint_ts > ref.as_of - make_interval(secs => :secs)
            GROUP BY 1
            """
        ),
        params,
    ).mappings().all()
    alarms = db.execute(
        text(
            ref + """
            SELECT floor(extract(epoch FROM ref.as_of - a.fired_ts) / :step)::int AS b, count(*) AS alarms
            FROM alarms a JOIN ref USING (tool_id)
            WHERE a.model_version = :v AND a.fired_ts <= ref.as_of
              AND a.fired_ts > ref.as_of - make_interval(secs => :secs)
            GROUP BY 1
            """
        ),
        params,
    ).mappings().all()
    counts = {r["b"]: r["alarms"] for r in alarms}
    by_bucket = {r["b"]: r for r in preds}
    buckets = hours * 60 // step_minutes
    points = []
    for b in range(buckets - 1, -1, -1):  # 과거 → 현재
        r = by_bucket.get(b)
        points.append({
            "offset_hours": -(b * step_minutes) / 60,
            "p1_avg": r["p1_avg"] if r else None,
            "p1_max": r["p1_max"] if r else None,
            "p2_avg": r["p2_avg"] if r else None,
            "active_tools": r["active_tools"] if r else 0,
            "alarms": counts.get(b, 0),
        })
    thr = db.execute(
        text("SELECT thr_p1, thr_p2 FROM model_registry WHERE model_version = :v"), {"v": version}
    ).mappings().one()
    return {"hours": hours, "step_minutes": step_minutes, "replay_minutes": replay_minutes, **thr, "points": points}


@router.get("/tools")
def list_tools(
    response: Response,
    as_of: datetime | None = None,
    replay_minutes: int | None = ReplayMinutes,
    db: Session = Depends(get_db),
):
    _no_store(response)
    version = active_model_version(db)
    return {"model_version": version, "tools": _fleet(db, version, as_of, replay_minutes)}


@router.get("/tools/{tool_id}")
def get_tool(
    tool_id: str,
    response: Response,
    as_of: datetime | None = None,
    replay_minutes: int | None = ReplayMinutes,
    db: Session = Depends(get_db),
):
    _no_store(response)
    version = active_model_version(db)
    tools = _fleet(db, version, as_of, replay_minutes, tool_id)
    if not tools:
        raise HTTPException(status_code=404, detail="unknown tool_id")
    state = db.execute(
        text(
            """
            SELECT p1_consec_count, p2_consec_count, p1_active_until, p2_active_until,
                   active_alarm_id, last_checkpoint_ts
            FROM alarm_state WHERE tool_id = :t AND model_version = :v
            """
        ),
        {"t": tool_id, "v": version},
    ).mappings().first()
    thr = db.execute(
        text("SELECT thr_p1, thr_p2 FROM model_registry WHERE model_version = :v"), {"v": version}
    ).mappings().one()
    return {**tools[0], **thr, "alarm_state": dict(state) if state else None}


@router.get("/tools/{tool_id}/predictions")
def tool_predictions(
    tool_id: str,
    response: Response,
    hours: float = Query(24, gt=0, le=24 * 30, description="as_of 직전 조회 시간(h)"),
    step_minutes: int = Query(10, ge=10, le=24 * 60, description="다운샘플 간격(분), 구간 max"),
    as_of: datetime | None = None,
    replay_minutes: int | None = ReplayMinutes,
    db: Session = Depends(get_db),
):
    _no_store(response)
    version = active_model_version(db)
    end = db.execute(
        text(f"SELECT {REF_AS_OF} FROM predictions WHERE tool_id = :t AND model_version = :v"),
        {"as_of": as_of, "replay": replay_minutes, "t": tool_id, "v": version},
    ).scalar()
    if end is None:
        raise HTTPException(status_code=404, detail="unknown tool_id")
    params = {"t": tool_id, "v": version, "end": end, "hours": hours, "step": step_minutes * 60}
    points = db.execute(
        text(
            """
            SELECT to_timestamp(floor(extract(epoch FROM checkpoint_ts) / :step) * :step) AS ts,
                   max(p1_prob) AS p1, max(p2_prob) AS p2, bool_and(is_fresh) AS fresh,
                   bool_or(r2_triggered) AS r2, bool_or(r4_triggered) AS r4
            FROM predictions
            WHERE tool_id = :t AND model_version = :v
              AND checkpoint_ts > CAST(:end AS timestamptz) - make_interval(secs => :hours * 3600)
              AND checkpoint_ts <= :end
            GROUP BY 1 ORDER BY 1
            """
        ),
        params,
    ).mappings().all()
    alarms = db.execute(
        text(
            """
            SELECT alarm_id, alarm_tier, fired_ts, active_until, alarm_prob
            FROM alarms
            WHERE tool_id = :t AND model_version = :v AND fired_ts <= :end
              AND active_until > CAST(:end AS timestamptz) - make_interval(secs => :hours * 3600)
            ORDER BY fired_ts
            """
        ),
        params,
    ).mappings().all()
    thr = db.execute(
        text("SELECT thr_p1, thr_p2 FROM model_registry WHERE model_version = :v"), {"v": version}
    ).mappings().one()
    return {
        "tool_id": tool_id,
        "as_of": end,
        "hours": hours,
        "step_minutes": step_minutes,
        **thr,
        "points": [dict(p) for p in points],
        "alarms": [dict(a) for a in alarms],
    }


@router.get("/alarms/{alarm_id}")
def get_alarm(alarm_id: int, response: Response, db: Session = Depends(get_db)):
    """알람 카드: 경보 + 설비 부위별 원인 비중 + 18피처 TreeSHAP 원인·권장 조치."""
    _no_store(response)
    alarm = db.execute(
        text(
            """
            SELECT alarm_id, tool_id, model_version, alarm_domain, alarm_tier, is_escalation,
                   parent_alarm_id, fired_ts, active_until, alarm_prob, threshold_used,
                   shap_model_track, base_logit, history_abs_share_pct, sensor_abs_share_pct,
                   ops_status, ack_by, ack_at
            FROM alarms WHERE alarm_id = :id
            """
        ),
        {"id": alarm_id},
    ).mappings().first()
    if alarm is None:
        raise HTTPException(status_code=404, detail="unknown alarm_id")
    causes = db.execute(
        text(
            """
            SELECT rank_in_group, feature_group, feature_name, feature_kr, subsystem, feature_value,
                   shap_logit, direction, abs_share_pct, group_abs_share_pct, recommended_action
            FROM alarm_causes WHERE alarm_id = :id ORDER BY abs_share_pct DESC
            """
        ),
        {"id": alarm_id},
    ).mappings().all()
    subsystems: dict[str, dict] = {}
    for c in causes:
        s = subsystems.setdefault(
            c["subsystem"],
            {"subsystem": c["subsystem"], "group": c["feature_group"], "abs_share_pct": 0.0,
             "risk_share_pct": 0.0, "top_action": None},
        )
        s["abs_share_pct"] += c["abs_share_pct"]
        if c["direction"] == "risk":
            s["risk_share_pct"] += c["abs_share_pct"]
            s["top_action"] = s["top_action"] or c["recommended_action"]
    parent = None
    if alarm["parent_alarm_id"] is not None:
        parent = db.execute(
            text("SELECT alarm_id, alarm_tier, fired_ts FROM alarms WHERE alarm_id = :p"),
            {"p": alarm["parent_alarm_id"]},
        ).mappings().first()
    feedback = db.execute(
        text(
            """
            SELECT feedback_id, inspected_at, operator_id, finding_code, actual_fault_type,
                   affected_subsystem, action_taken
            FROM maintenance_feedback WHERE alarm_id = :id ORDER BY inspected_at DESC
            """
        ),
        {"id": alarm_id},
    ).mappings().all()
    return {
        "alarm": dict(alarm),
        "subsystems": sorted(subsystems.values(), key=lambda s: -s["risk_share_pct"]),
        "causes": [dict(c) for c in causes],
        "parent": dict(parent) if parent else None,
        "feedback": [dict(f) for f in feedback],
    }


@router.get("/meta/model")
def meta_model(response: Response, db: Session = Depends(get_db)):
    _no_store(response)
    row = db.execute(
        text(
            """
            SELECT model_version, model_name, thr_p1, thr_p2, operating_point_preset,
                   debounce_steps, cooldown_hours, p1_escalation_enabled,
                   pressure_high_rules_json AS pressure_high_rules, stage2_status, created_at
            FROM model_registry WHERE model_version = :v
            """
        ),
        {"v": active_model_version(db)},
    ).mappings().one()
    return dict(row)


@router.get("/meta/features")
def meta_features(response: Response, db: Session = Depends(get_db)):
    _no_store(response)
    version = active_model_version(db)
    rows = db.execute(
        text(
            """
            SELECT feature_order, feature_name, feature_group, subsystem, kr_name,
                   physical_meaning, recommended_action
            FROM feature_subsystem_mapping WHERE model_version = :v ORDER BY feature_order
            """
        ),
        {"v": version},
    ).mappings().all()
    return {"model_version": version, "features": [dict(r) for r in rows]}
