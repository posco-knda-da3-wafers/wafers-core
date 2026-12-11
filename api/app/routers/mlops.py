"""모델 버전 목록·운영 지표·버전 전환 API (PostgreSQL 레지스트리 기반).

- 버전 정보: models (임계값·지표·판정·재학습 사유), 등록은 릴리스 적재기(app.jobs.load_release)
- 활성 버전: model_deployments (설비별 [from_sec, to_sec) 활성 구간). 화면은 각 시각의 활성 버전 값만 이어 붙인다
- 전환(POST): 재생 시각부터 설비별 교대 기록을 바꾼다. 그 이전 그래프는 그대로, 이후는 새 버전 값으로 이어진다
- 감사 이력: model_events (manual_activate / rollback)
"""
from __future__ import annotations

import hmac
import json
import math
import os
import re
from collections import Counter

from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.composition import CURRENT_VERSIONS_CTE, DEPLOYED_PREDICTIONS_JOIN
from app.database import get_db
from app.fleet_state import resolve_as_of
from app.jobs.load_release import LOCK_KEY

router = APIRouter(prefix="/api/v1", tags=["mlops"])
VERSION = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
TRIGGER_STATUSES = {"ok", "warning", "retrain_recommended"}


class ActivationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    replay_minutes: int | None = Field(default=None, ge=0, description="전환 시각(재생 시작점에서 지난 분). 생략하면 최신 시점")
    reason: str | None = Field(default=None, max_length=512)
    force: bool = Field(default=False, description="판정 미통과 버전 강제 전환 (reason 필수)")


def control_enabled() -> bool:
    return os.environ.get("MLOPS_CONTROL_ENABLED", "").lower() in {"1", "true"}


def require_control(token: str | None) -> None:
    """명시적으로 켠 제어 API만 허용한다. 토큰을 설정했으면 상수 시간 비교로 검증한다."""
    if not control_enabled():
        raise HTTPException(403, "mlops_control_disabled")
    expected = os.environ.get("MLOPS_CONTROL_TOKEN", "")
    if expected and (not isinstance(token, str) or not hmac.compare_digest(token.encode(), expected.encode())):
        raise HTTPException(403, "invalid_control_token")


def number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def headline(metrics: dict | None) -> dict:
    """화면용 대표 지표: 20대 기준 (없으면 null). 키는 ml/mlops/evaluation.py 출력과 같다."""
    m = (metrics or {}).get("20_tools") or {}
    return {"fa_per_tool_week": number(m.get("fa_per_tool_week", m.get("fa_per_week"))),
            "recall": number(m.get("event_coverage_rate", m.get("recall"))),
            "f2": number(m.get("f2")), "precision": number(m.get("precision"))}


def as_of_or_none(db: Session, replay_minutes: int | None) -> int | None:
    """예측이 하나도 없으면(빈 DB) None. 범위를 벗어난 replay_minutes 는 422."""
    try:
        return resolve_as_of(db, replay_minutes)[0]
    except HTTPException as error:
        if error.status_code == 503:
            return None
        raise


MODELS_SQL = text("""
SELECT model_version, model_name, p1_hours, p2_hours, thr_p1, thr_p2, status, cycle, parent_version,
       available_from_frac, eval_window::text AS eval_window, metrics, gate, trigger, config_fingerprint,
       artifact_sha256, release_tag, created_at
FROM models
ORDER BY cycle, created_at, model_version
""")

# 버전별: 기준 시각에 활성인 설비 수, 그 시각까지 예측이 있는(=학습이 끝난) 설비 수, 그 이전에 운영된 적 있는지.
# 기준 시각은 '재생 시각 + 1초' (전환은 재생 시각의 다음 순간부터 적용되므로, 지금 전환하면 적용될 시점 기준으로 판단)
VERSION_STATE_SQL = text(f"""
WITH {CURRENT_VERSIONS_CTE},
first_seen AS (
    -- 버전·설비별 첫 예측 시각 (PK 인덱스 조회, 전체 예측 집계를 피함)
    SELECT m.model_version, t.tool_id,
           (SELECT min(p.checkpoint_sec) FROM predictions p
            WHERE p.model_version = m.model_version AND p.tool_id = t.tool_id) AS first_sec
    FROM models m CROSS JOIN tools t
)
SELECT m.model_version,
       (SELECT count(*) FROM current_versions c WHERE c.model_version = m.model_version) AS active_tools,
       (SELECT count(*) FROM first_seen f WHERE f.model_version = m.model_version AND f.first_sec <= :as_of)
           AS available_tools,
       EXISTS (SELECT 1 FROM model_deployments d
               WHERE d.model_version = m.model_version AND d.from_sec <= :as_of) AS deployed_before
FROM models m
""")


def effective_sec(as_of: int) -> int:
    """재생 시각 as_of 에서 전환하면 적용되는 시각. as_of 체크포인트까지는 기존 버전 값이 그대로 남는다."""
    return as_of + 1


def version_states(db: Session, as_of: int | None) -> dict[str, dict]:
    if as_of is None:
        return {}
    at = effective_sec(as_of)
    return {r["model_version"]: dict(r) for r in db.execute(VERSION_STATE_SQL, {"as_of": at}).mappings()}


def fleet_version(states: dict[str, dict]) -> str | None:
    """as_of 에 가장 많은 설비에서 활성인 버전 (설비마다 교대 시각이 달라 섞여 있을 수 있음)."""
    counts = Counter({v: s["active_tools"] for v, s in states.items() if s["active_tools"]})
    return counts.most_common(1)[0][0] if counts else None


@router.get("/models")
def list_models(
    replay_minutes: int | None = Query(None, ge=0, description="재생 시작점에서 지난 분. 생략하면 최신 시점"),
    db: Session = Depends(get_db),
):
    """버전 목록 + 재생 시각 기준 활성 여부·전환 가능 여부."""
    as_of = as_of_or_none(db, replay_minutes)
    states = version_states(db, as_of)
    active = fleet_version(states)
    tool_count = db.execute(text("SELECT count(*) FROM tools")).scalar_one()
    items = []
    for row in db.execute(MODELS_SQL).mappings():
        version = row["model_version"]
        st = states.get(version, {"active_tools": 0, "available_tools": 0, "deployed_before": False})
        gate = row["gate"] or {}
        verdict = gate.get("verdict")
        is_active = version == active
        rollback = bool(st["deployed_before"]) and not is_active
        requires_force = not (verdict == "promote" or st["deployed_before"])
        available = st["available_tools"] > 0
        if is_active:
            blocked = None
        elif not available:
            blocked = "재생 시각에 아직 학습되지 않은 버전입니다 (미래 모델)"
        elif requires_force:
            blocked = "승격 판정 미통과: 사유를 입력해 강제 전환만 가능합니다"
        else:
            blocked = None
        trigger = row["trigger"] or {}
        items.append({
            "version": version,
            "display_name": f"{row['model_name']} ({row['p1_hours']}h·{row['p2_hours']}h)",
            "status": row["status"],
            "is_active": is_active,
            "active_tools": st["active_tools"], "available_tools": st["available_tools"], "tool_count": tool_count,
            **headline(row["metrics"]),
            "metrics": row["metrics"] or {},
            "thr_p1": row["thr_p1"], "thr_p2": row["thr_p2"],
            "cycle": row["cycle"], "parent_version": row["parent_version"],
            "available_from_frac": row["available_from_frac"], "eval_window": row["eval_window"],
            "gate_verdict": verdict, "gate": row["gate"],
            "trigger_status": trigger.get("status"), "trigger_reasons": trigger.get("reasons"),
            "fingerprint": row["config_fingerprint"], "artifact_sha256": row["artifact_sha256"],
            "release_tag": row["release_tag"], "created_at": row["created_at"],
            "can_activate": bool(not is_active and available and not requires_force),
            "can_rollback": bool(rollback and available),
            "requires_force": bool(requires_force and not is_active),
            "blocked_reason": blocked,
            "note": f"cycle {row['cycle']} · 학습 컷 {row['available_from_frac']:.0%}"
                    + (f" · 평가 {row['eval_window']}" if row["eval_window"] else ""),
        })
    return {"active_version": active, "as_of_sec": as_of, "replay_minutes": replay_minutes, "models": items,
            "control_enabled": control_enabled(),
            "metrics_scope": "버전별 판정 평가 구간(eval_window) 지표", "source": "live"}


KPI_SQL = text(f"""
SELECT count(*) AS n, count(*) FILTER (WHERE p.is_fresh) AS fresh
FROM predictions p
{DEPLOYED_PREDICTIONS_JOIN}
WHERE p.checkpoint_sec > :as_of - 86400 AND p.checkpoint_sec <= :as_of
""")


@router.get("/ops/kpi")
def ops_kpi(
    replay_minutes: int | None = Query(None, ge=0, description="재생 시작점에서 지난 분. 생략하면 최신 시점"),
    db: Session = Depends(get_db),
):
    """재생 시각에 활성인 버전의 판정 지표 + 최근 24시간 표시 예측의 최근 식각 기록 비율."""
    as_of = as_of_or_none(db, replay_minutes)
    if as_of is None:
        raise HTTPException(503, "predictions 데이터가 없습니다")
    states = version_states(db, as_of)
    version = fleet_version(states)
    row = db.execute(text("SELECT metrics, trigger FROM models WHERE model_version = :v"), {"v": version}).mappings().first()
    metrics, trigger = (row["metrics"], row["trigger"] or {}) if row else ({}, {})
    n, fresh = db.execute(KPI_SQL, {"as_of": as_of}).one()
    psi = [number(v) for v in (trigger.get("sensor_psi") or {}).values()]
    psi = [v for v in psi if v is not None]
    status = trigger.get("status")
    window_end = db.execute(text("SELECT phm_ts(CAST(:s AS bigint))"), {"s": as_of}).scalar_one()
    return {"model_version": version,
            "fa_per_tool_week": headline(metrics)["fa_per_tool_week"],
            "fresh_ratio": fresh / n if n else None,
            "max_feature_psi": max(psi) if psi else number(trigger.get("psi_max")),
            "mtta_minutes": None,
            "trigger_status": status if status in TRIGGER_STATUSES else None,
            "window_end": window_end, "window_end_sec": as_of,
            "source": "live", "snapshot_kind": "db_replay", "metrics_model_version": version,
            "note": "FA 는 활성 버전의 판정 평가 구간 지표, 최근 식각 기록 비율은 재생 시각 직전 24시간 표시 예측 기준"}


@router.post("/models/{version}/activate")
def activate(version: str, payload: ActivationRequest | None = None,
             x_mlops_token: str | None = Header(default=None), db: Session = Depends(get_db)):
    """재생 시각부터 version 으로 전환한다 (설비별 교대 기록 갱신). 이전에 운영된 버전이면 롤백으로 기록한다.

    규칙: 재생 시각까지 예측이 없는 설비(=아직 학습 전)는 건너뛰고, 전환 가능한 설비가 없으면 409.
          승격 판정 통과(promote) 또는 이전 운영 버전이 아니면 force + reason 이 있어야 한다.
    """
    require_control(x_mlops_token)
    payload = payload or ActivationRequest()
    if not VERSION.fullmatch(version) or version in {".", ".."}:
        raise HTTPException(422, "invalid_model_version")
    reason = (payload.reason or "").strip() or None
    if payload.force and not reason:
        raise HTTPException(422, "reason_required_for_force")

    try:
        # 적재기와 같은 advisory lock: 전환끼리, 전환과 적재가 동시에 교대 기록을 바꾸지 않게 직렬화
        db.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": LOCK_KEY})
        model = db.execute(text("SELECT model_version, gate FROM models WHERE model_version = :v FOR UPDATE"),
                           {"v": version}).mappings().first()
        if model is None:
            raise HTTPException(409, "model_version_not_registered")
        as_of = as_of_or_none(db, payload.replay_minutes)
        if as_of is None:
            raise HTTPException(409, "no_predictions")
        states = version_states(db, as_of)
        previous = fleet_version(states)
        st = states.get(version, {"deployed_before": False})
        verdict = (model["gate"] or {}).get("verdict")
        action = "rollback" if st["deployed_before"] else "manual_activate"
        if verdict != "promote" and not st["deployed_before"] and not payload.force:
            raise HTTPException(409, "promotion_gate_rejected")

        at = effective_sec(as_of)  # 재생 시각의 체크포인트까지는 기존 버전, 그다음부터 새 버전
        rows = db.execute(text(f"""
            WITH {CURRENT_VERSIONS_CTE}
            SELECT t.tool_id, c.model_version AS current_version,
                   (SELECT min(checkpoint_sec) FROM predictions p
                    WHERE p.model_version = :v AND p.tool_id = t.tool_id) AS first_sec
            FROM tools t LEFT JOIN current_versions c ON c.tool_id = t.tool_id
            ORDER BY t.tool_id"""), {"as_of": at, "v": version}).mappings().all()
        switched, already, future = [], [], []
        for r in rows:
            if r["current_version"] == version:
                already.append(r["tool_id"])
            elif r["first_sec"] is None or r["first_sec"] > at:
                future.append(r["tool_id"])
            else:
                switched.append(r["tool_id"])
        if not switched:
            raise HTTPException(409, "already_active" if already else "model_not_available_at_replay")

        for tool in switched:
            # 전환 시각 이후의 교대 계획은 지우고, 덮고 있던 구간은 전환 시각에서 끝낸 뒤 새 구간을 연다
            db.execute(text("DELETE FROM model_deployments WHERE tool_id = :t AND from_sec >= :at"), {"t": tool, "at": at})
            db.execute(text("""UPDATE model_deployments SET to_sec = :at
                               WHERE tool_id = :t AND from_sec < :at AND (to_sec IS NULL OR to_sec > :at)"""),
                       {"t": tool, "at": at})
            db.execute(text("""INSERT INTO model_deployments (tool_id, model_version, from_sec, to_sec, source, reason)
                               VALUES (:t, :v, :at, NULL, 'manual', :reason)"""),
                       {"t": tool, "v": version, "at": at, "reason": reason})

        db.execute(text("UPDATE models SET status = 'archived' WHERE status = 'active' AND model_version <> :v"), {"v": version})
        db.execute(text("UPDATE models SET status = 'active' WHERE model_version = :v"), {"v": version})
        detail = {"at_sec": at, "replay_minutes": payload.replay_minutes, "force": payload.force,
                  "gate_verdict": verdict, "switched_tools": switched, "already_active_tools": already,
                  "not_trained_tools": future}
        db.execute(text("""INSERT INTO model_events (action, model_version, from_version, reason, actor, detail)
                           VALUES (:a, :v, :f, :r, 'dashboard', CAST(:d AS jsonb))"""),
                   {"a": action, "v": version, "f": previous if previous != version else None, "r": reason,
                    "d": json.dumps(detail, ensure_ascii=False)})
        switched_at = db.execute(text("SELECT phm_ts(CAST(:s AS bigint))"), {"s": at}).scalar_one()
        db.commit()
    except Exception:
        db.rollback()
        raise
    return {"active_version": version, "model_version": version, "previous_version": previous, "action": action,
            "switched_at": switched_at, "switched_at_sec": at, "switched_tools": switched,
            "skipped_tools": {"already_active": already, "not_trained_yet": future},
            "source": "live", "activation_scope": "db_model_deployments"}
