"""정비 기록 API (db/sql/003_maintenance_logs.sql).

장비별로 '몇 시 정비 출발 / 몇 시 조치 완료' 같은 기록을 저장·수정·삭제한다.
대시보드 서버가 로그인 세션의 사용자(author)를 넘겨 호출하는 내부 API.
"""
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import get_db

router = APIRouter(prefix="/api/maintenance-logs", tags=["maintenance-logs"])

LogType = Literal["depart", "arrive", "inspect", "done", "other"]
COLUMNS = "log_id, tool_id, alarm_id, logged_at, log_type, content, author, created_at, updated_at"


def _no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"


@router.get("")
def list_logs(
    response: Response,
    tool_id: str | None = Query(None, max_length=16),
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    _no_store(response)
    rows = db.execute(
        text(
            f"""
            SELECT {COLUMNS} FROM maintenance_logs
            WHERE CAST(:t AS text) IS NULL OR tool_id = CAST(:t AS text)
            ORDER BY logged_at DESC, log_id DESC LIMIT :n
            """
        ),
        {"t": tool_id, "n": limit},
    ).mappings().all()
    return {"logs": [dict(r) for r in rows]}


class LogIn(BaseModel):
    tool_id: str = Field(pattern=r"^\d{2}M\d{2}$")
    alarm_id: int | None = Field(None, ge=1)
    logged_at: datetime
    log_type: LogType
    content: str = Field("", max_length=1000)
    author: str = Field(min_length=1, max_length=64)


@router.post("", status_code=201)
def create_log(body: LogIn, response: Response, db: Session = Depends(get_db)):
    _no_store(response)
    row = db.execute(
        text(
            f"""
            INSERT INTO maintenance_logs (tool_id, alarm_id, logged_at, log_type, content, author)
            VALUES (:tool_id, :alarm_id, :logged_at, :log_type, :content, :author)
            RETURNING {COLUMNS}
            """
        ),
        {**body.model_dump(), "content": body.content.strip()},
    ).mappings().one()
    db.commit()
    return dict(row)


class LogUpdate(BaseModel):
    logged_at: datetime
    log_type: LogType
    content: str = Field("", max_length=1000)
    author: str = Field(min_length=1, max_length=64)


@router.put("/{log_id}")
def update_log(log_id: int, body: LogUpdate, response: Response, db: Session = Depends(get_db)):
    _no_store(response)
    row = db.execute(
        text(
            f"""
            UPDATE maintenance_logs
            SET logged_at = :logged_at, log_type = :log_type, content = :content,
                author = :author, updated_at = now()
            WHERE log_id = :id
            RETURNING {COLUMNS}
            """
        ),
        {**body.model_dump(), "content": body.content.strip(), "id": log_id},
    ).mappings().first()
    if row is None:
        raise HTTPException(status_code=404, detail="log_missing")
    db.commit()
    return dict(row)


@router.delete("/{log_id}")
def delete_log(log_id: int, response: Response, db: Session = Depends(get_db)):
    _no_store(response)
    deleted = db.execute(text("DELETE FROM maintenance_logs WHERE log_id = :id"), {"id": log_id}).rowcount
    if not deleted:
        raise HTTPException(status_code=404, detail="log_missing")
    db.commit()
    return {"deleted": log_id}
