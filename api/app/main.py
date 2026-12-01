from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.dashboard import router as dashboard_router
from app.database import engine, get_db
from app.maintenance_logs import router as maintenance_logs_router
from app.work_orders import router as work_orders_router
from app.models import Base, SensorReading
from app.schemas import ReadingCreate, ReadingOut


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 서버 시작 시 테이블이 없으면 생성 (마이그레이션 도구 없이 시작)
    Base.metadata.create_all(engine)
    yield


app = FastAPI(title="Wafers API", lifespan=lifespan)
app.include_router(dashboard_router)
app.include_router(work_orders_router)
app.include_router(maintenance_logs_router)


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
