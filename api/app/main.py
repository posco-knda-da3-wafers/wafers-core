from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.orm import Session

import os

from app.database import MAX_CONNECTIONS, get_db
from app.inflight import InflightLimit
from app.routers import alarms, fleet, maintenance, tools
from app.routers import mlops

app = FastAPI(title="Wafers API")

# 동시 처리 상한: DB 최대 연결 수보다 작게 (이유는 app/inflight.py). 넘치는 요청은 최대 10초 기다린 뒤 503
MAX_INFLIGHT = min(int(os.environ.get("API_MAX_INFLIGHT", "10")), MAX_CONNECTIONS)
app.add_middleware(InflightLimit, limit=MAX_INFLIGHT,
                   wait_seconds=float(os.environ.get("API_QUEUE_WAIT_SECONDS", "10")))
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
