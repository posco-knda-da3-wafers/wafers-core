from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import MaintenanceLogList

router = APIRouter(prefix="/api/maintenance-logs", tags=["maintenance"])

# 최신 작업이 위로. logged_at 은 NULL 허용이라 NULL 은 맨 뒤, 같은 시각이면 나중에 입력한 기록이 위
LOGS_SQL = text("""
SELECT id AS log_id, tool_id, alarm_id, author, logged_at, log_type, content,
       created_at, updated_at
FROM maintenance_records
WHERE tool_id = :tool_id
ORDER BY logged_at DESC NULLS LAST, id DESC
""")


@router.get("", response_model=MaintenanceLogList)
def list_maintenance_logs(
    tool_id: str = Query(..., description="설비 id (예: 03M02)"),
    db: Session = Depends(get_db),
):
    # 없는 설비(오타 등)는 404 — 기록이 없는 설비의 빈 배열과 구분하기 위해
    exists = db.execute(
        text("SELECT 1 FROM tools WHERE tool_id = :tool_id"), {"tool_id": tool_id}
    ).first()
    if exists is None:
        raise HTTPException(status_code=404, detail=f"설비 {tool_id} 가 없습니다")

    # 기록이 없으면 빈 리스트 → {"logs": []}
    return {"logs": db.execute(LOGS_SQL, {"tool_id": tool_id}).mappings().all()}
