from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.database import get_db
from app.fleet_state import fetch_tool_states, resolve_as_of
from app.schemas import ToolList

router = APIRouter(prefix="/api/tools", tags=["tools"])


@router.get("", response_model=ToolList)
def list_tools(
    replay_minutes: int | None = Query(
        None, ge=0, description="재생 시작점에서 지난 분. 생략하면 최신 시점"
    ),
    db: Session = Depends(get_db),
):
    as_of, _ = resolve_as_of(db, replay_minutes)
    return {"tools": fetch_tool_states(db, as_of)}
