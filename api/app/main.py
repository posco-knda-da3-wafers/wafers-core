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
app.include_router(mlops.router)  # 기존 API에 파일 기반 MLOps 경로 3종을 추가한다.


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
