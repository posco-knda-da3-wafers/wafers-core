from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import (
    MaintenanceLog,
    MaintenanceLogCreate,
    MaintenanceLogDeleted,
    MaintenanceLogList,
    MaintenanceLogUpdate,
)

router = APIRouter(prefix="/api/maintenance-logs", tags=["maintenance"])

LOG_COLUMNS = """id AS log_id, tool_id, alarm_id, author, logged_at, log_type, content,
       created_at, updated_at"""

# 최신 작업이 위로. logged_at 은 NULL 허용이라 NULL 은 맨 뒤, 같은 시각이면 나중에 입력한 기록이 위
LOGS_SQL = text(f"""
SELECT {LOG_COLUMNS}
FROM maintenance_records
WHERE tool_id = :tool_id
ORDER BY logged_at DESC NULLS LAST, id DESC
""")

# created_at/updated_at 은 컬럼 기본값이 없어 DB 서버 시각(now())으로 채운다. 처음엔 둘이 같다
INSERT_SQL = text(f"""
INSERT INTO maintenance_records
    (tool_id, alarm_id, author, content, log_type, logged_at, created_at, updated_at)
VALUES
    (:tool_id, :alarm_id, :author, :content, :log_type, :logged_at, now(), now())
RETURNING {LOG_COLUMNS}
""")

# 수정 가능한 4개 필드만 바꾸고 updated_at 을 지금 시각으로. tool_id·alarm_id·created_at 은 그대로
UPDATE_SQL = text(f"""
UPDATE maintenance_records
SET logged_at = :logged_at, log_type = :log_type, content = :content, author = :author,
    updated_at = now()
WHERE id = :log_id
RETURNING {LOG_COLUMNS}
""")

DELETE_SQL = text("""
DELETE FROM maintenance_records
WHERE id = :log_id
RETURNING id
""")


def ensure_tool_exists(db: Session, tool_id: str) -> None:
    """없는 설비(오타 등)는 404 — 기록이 없는 설비의 빈 배열과 구분하기 위해"""
    exists = db.execute(
        text("SELECT 1 FROM tools WHERE tool_id = :tool_id"), {"tool_id": tool_id}
    ).first()
    if exists is None:
        raise HTTPException(status_code=404, detail=f"설비 {tool_id} 가 없습니다")


@router.get("", response_model=MaintenanceLogList)
def list_maintenance_logs(
    tool_id: str = Query(..., description="설비 id (예: 03M02)"),
    db: Session = Depends(get_db),
):
    ensure_tool_exists(db, tool_id)
    # 기록이 없으면 빈 리스트 → {"logs": []}
    return {"logs": db.execute(LOGS_SQL, {"tool_id": tool_id}).mappings().all()}


@router.post("", response_model=MaintenanceLog, status_code=201)
def create_maintenance_log(payload: MaintenanceLogCreate, db: Session = Depends(get_db)):
    ensure_tool_exists(db, payload.tool_id)

    # 경보 존재 여부는 DB FK 도 막지만, 설비 일치 여부 검사와 명확한 422 메시지를 위해 API 에서 먼저 확인한다:
    # 존재하는 경보이고, 같은 설비의 경보여야 한다
    if payload.alarm_id is not None:
        alarm_tool = db.execute(
            text("SELECT tool_id FROM alarms WHERE id = :alarm_id"),
            {"alarm_id": payload.alarm_id},
        ).scalar_one_or_none()
        if alarm_tool is None:
            raise HTTPException(status_code=422, detail=f"경보 {payload.alarm_id} 가 없습니다")
        if alarm_tool != payload.tool_id:
            raise HTTPException(
                status_code=422,
                detail=f"경보 {payload.alarm_id} 는 설비 {alarm_tool} 의 경보입니다 (요청 설비: {payload.tool_id})",
            )

    row = db.execute(INSERT_SQL, payload.model_dump()).mappings().one()
    db.commit()  # get_db 는 자동 커밋하지 않는다
    return row


@router.put("/{log_id}", response_model=MaintenanceLog)
def update_maintenance_log(
    log_id: int, payload: MaintenanceLogUpdate, db: Session = Depends(get_db)
):
    row = db.execute(UPDATE_SQL, {**payload.model_dump(), "log_id": log_id}).mappings().first()
    if row is None:
        # 프론트가 판별하는 고정 에러 문자열 (스펙)
        raise HTTPException(status_code=404, detail="log_missing")
    db.commit()
    return row


@router.delete("/{log_id}", response_model=MaintenanceLogDeleted)
def delete_maintenance_log(log_id: int, db: Session = Depends(get_db)):
    deleted = db.execute(DELETE_SQL, {"log_id": log_id}).scalar_one_or_none()
    if deleted is None:
        # 이미 삭제됐거나 없는 기록. 프론트가 판별하는 고정 에러 문자열 (스펙)
        raise HTTPException(status_code=404, detail="log_missing")
    db.commit()
    return {"deleted": deleted}
