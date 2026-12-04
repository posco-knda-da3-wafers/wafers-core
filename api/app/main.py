from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.database import engine, get_db
from app.models import Base, Log, SensorReading
from app.routers import alarms, fleet, maintenance, tools
from app.schemas import LogOut, LogSummary, ReadingCreate, ReadingOut


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 서버 시작 시 테이블이 없으면 생성 (마이그레이션 도구 없이 시작)
    Base.metadata.create_all(engine)
    yield


app = FastAPI(title="Wafers API", lifespan=lifespan)
app.include_router(fleet.router)
app.include_router(tools.router)
app.include_router(alarms.router)
app.include_router(maintenance.router)


@app.get("/health")
def health():
    return {"status": "good"}


@app.get("/health/db")
def health_db(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        raise HTTPException(status_code=503, detail="database unavailable")
    return {"status": "ok", "database": "connected"}


@app.post("/ingest", response_model=ReadingOut, status_code=201)
def ingest(payload: ReadingCreate, db: Session = Depends(get_db)):
    # ts 가 없으면 DB 기본값(현재 시각)이 쓰이도록 제외
    reading = SensorReading(**payload.model_dump(exclude_none=True))
    db.add(reading)
    db.commit()
    db.refresh(reading)
    return reading


@app.get("/readings", response_model=list[ReadingOut])
def list_readings(
    n: int = Query(10, ge=1, le=1000, description="가져올 최근 건수"),
    equipment_id: int | None = Query(None, description="설비 번호로 필터"),
    db: Session = Depends(get_db),
):
    stmt = select(SensorReading).order_by(SensorReading.ts.desc()).limit(n)
    if equipment_id is not None:
        stmt = stmt.where(SensorReading.equipment_id == equipment_id)
    return db.scalars(stmt).all()


@app.get("/logs/summary", response_model=LogSummary)
def logs_summary(db: Session = Depends(get_db)):
    count, ts_min, ts_max = db.execute(
        select(func.count(Log.id), func.min(Log.ts), func.max(Log.ts))
    ).one()
    tools = db.scalars(select(Log.tool_id).distinct().order_by(Log.tool_id)).all()
    return LogSummary(row_count=count, tools=list(tools), ts_min=ts_min, ts_max=ts_max)


@app.get("/logs", response_model=list[LogOut])
def list_logs(
    tool: str | None = Query(None, description="설비 id (예: 01M01)"),
    from_ts: int | None = Query(None, description="이 값 이상의 ts(정수 초)부터"),
    limit: int = Query(100, ge=1, le=1000, description="가져올 건수"),
    db: Session = Depends(get_db),
):
    stmt = select(Log).order_by(Log.ts, Log.id).limit(limit)
    if tool is not None:
        stmt = stmt.where(Log.tool_id == tool)
    if from_ts is not None:
        stmt = stmt.where(Log.ts >= from_ts)
    return db.scalars(stmt).all()
