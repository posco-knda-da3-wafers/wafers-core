"""정비 작업지시 API (db/sql/002_work_orders.sql).

대시보드 서버가 로그인 세션의 actor/role을 넘겨 호출하는 내부 API.
상태 전이 규칙은 기존 대시보드 데모(work_orders.py)와 동일하다.
"""
from datetime import date, datetime, timedelta, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.dashboard import active_model_version
from app.database import get_db

router = APIRouter(prefix="/api/work-orders", tags=["work-orders"])

KST = timezone(timedelta(hours=9))
# action: (권한 역할, 허용 현재 상태, 다음 상태)
TRANSITIONS = {
    "submit": ("maintenance", {"review", "rejected"}, "pending"),
    "approve": ("operations", {"pending"}, "approved"),
    "reject": ("operations", {"pending"}, "rejected"),
    "complete": ("maintenance", {"approved"}, "completed"),
    "restore": ("operations", {"completed"}, "returned"),
}

ORDER_SQL = """
SELECT w.work_order_id, w.tool_id AS module_id, w.alarm_id, w.owner, w.status,
       w.due_on::text AS due_on, w.scheduled_on::text AS scheduled_on, w.version,
       a.alarm_tier, a.alarm_prob, a.threshold_used, a.fired_ts,
       CASE WHEN a.alarm_domain = 'pressure_high_rule' THEN 'high-pressure' ELSE 'cooling-loss' END AS fault,
       CASE WHEN a.alarm_tier LIKE 'P1%' THEN 'priority' ELSE 'watch' END AS severity,
       top.subsystem AS top_subsystem, top.recommended_action AS top_action
FROM work_orders w
LEFT JOIN alarms a ON a.alarm_id = w.alarm_id
LEFT JOIN LATERAL (
    SELECT subsystem, recommended_action FROM alarm_causes c
    WHERE c.alarm_id = w.alarm_id AND c.direction = 'risk'
    ORDER BY c.abs_share_pct DESC LIMIT 1
) top ON TRUE
"""


def today() -> date:
    return datetime.now(KST).date()


def _no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"


def _snapshot(db: Session) -> dict:
    orders = db.execute(text(ORDER_SQL + " ORDER BY w.due_on, w.tool_id")).mappings().all()
    history = db.execute(
        text(
            """
            SELECT h.id, w.tool_id AS module_id, h.action, h.actor, h.role, h.note, h.at
            FROM work_history h JOIN work_orders w USING (work_order_id)
            ORDER BY h.id DESC
            """
        )
    ).mappings().all()
    return {
        "today": today().isoformat(),
        "orders": [dict(o) for o in orders],
        "history": [{**dict(h), "at": h["at"].astimezone(KST).isoformat(timespec="seconds")} for h in history],
    }


@router.get("")
def list_work_orders(response: Response, db: Session = Depends(get_db)):
    _no_store(response)
    return _snapshot(db)


class SyncRequest(BaseModel):
    owner: str = Field(min_length=1, max_length=64)


@router.post("/sync")
def sync_work_orders(body: SyncRequest, response: Response, db: Session = Depends(get_db)):
    """진행 중 작업지시가 없는 장비마다 가장 최근 경보로 '검토 필요' 작업지시를 만든다 (멱등)."""
    _no_store(response)
    version = active_model_version(db)
    created = db.execute(
        text(
            """
            INSERT INTO work_orders (tool_id, alarm_id, owner, status, due_on)
            SELECT DISTINCT ON (a.tool_id) a.tool_id, a.alarm_id, :owner, 'review', :due
            FROM alarms a
            WHERE a.model_version = :v
              AND NOT EXISTS (SELECT 1 FROM work_orders w WHERE w.tool_id = a.tool_id AND w.status <> 'returned')
              AND NOT EXISTS (SELECT 1 FROM work_orders w WHERE w.alarm_id = a.alarm_id)
            ORDER BY a.tool_id, a.fired_ts DESC
            RETURNING work_order_id
            """
        ),
        {"owner": body.owner, "due": today() + timedelta(days=1), "v": version},
    ).rowcount
    db.commit()
    return {"created": created}


class Transition(BaseModel):
    action: Literal["submit", "approve", "reject", "complete", "restore"]
    version: int = Field(ge=0)
    note: str = Field("", max_length=600)
    scheduled_on: date | None = None
    actor: str = Field(min_length=1, max_length=64)
    role: Literal["operations", "maintenance"]


@router.post("/{tool_id}/transition")
def transition(tool_id: str, body: Transition, response: Response, db: Session = Depends(get_db)):
    _no_store(response)
    required_role, allowed, destination = TRANSITIONS[body.action]
    if body.role != required_role:
        raise HTTPException(status_code=403, detail="invalid_role")
    note = body.note.strip()
    if body.action in {"submit", "reject", "complete"} and not note:
        raise HTTPException(status_code=422, detail="note_required")
    if body.action == "submit" and (body.scheduled_on is None or body.scheduled_on < today()):
        raise HTTPException(status_code=422, detail="schedule_required")

    order = db.execute(
        text("SELECT * FROM work_orders WHERE tool_id = :t AND status <> 'returned' FOR UPDATE"),
        {"t": tool_id},
    ).mappings().first()
    if order is None:
        raise HTTPException(status_code=404, detail="order_missing")
    if body.role == "maintenance" and order["owner"] != body.actor:
        raise HTTPException(status_code=403, detail="not_assigned")
    if order["version"] != body.version or order["status"] not in allowed:
        raise HTTPException(status_code=409, detail="state_changed")

    scheduled = body.scheduled_on if body.action == "submit" else order["scheduled_on"]
    db.execute(
        text(
            """
            UPDATE work_orders SET status = :s, scheduled_on = :d, version = version + 1, updated_at = now()
            WHERE work_order_id = :id
            """
        ),
        {"s": destination, "d": scheduled, "id": order["work_order_id"]},
    )
    db.execute(
        text(
            """
            INSERT INTO work_history (work_order_id, action, actor, role, note)
            VALUES (:id, :a, :actor, :role, :note)
            """
        ),
        {"id": order["work_order_id"], "a": body.action, "actor": body.actor, "role": body.role, "note": note},
    )
    # 경보 운영 상태 동기화: 승인 → 처리 중, 가동 복귀 → 해결
    if order["alarm_id"] is not None and destination in {"approved", "returned"}:
        db.execute(
            text("UPDATE alarms SET ops_status = :s WHERE alarm_id = :a"),
            {"s": "in_progress" if destination == "approved" else "resolved", "a": order["alarm_id"]},
        )
    db.commit()
    return _snapshot(db)
