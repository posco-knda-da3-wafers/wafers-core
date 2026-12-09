from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database import get_db
from app.routers import alarms, fleet, maintenance, tools
from app.routers import mlops

app = FastAPI(title="Wafers API")
app.include_router(fleet.router)
app.include_router(tools.router)
app.include_router(alarms.router)
app.include_router(maintenance.router)
app.include_router(mlops.router)  # 모델 버전 목록·운영 지표·버전 전환 (DB 레지스트리)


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
