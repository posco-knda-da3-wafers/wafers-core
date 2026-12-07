"""DB 없이 파일 상태 사본으로 MLOps HTTP 3종을 검증하는 교육용 실행 앱."""
from fastapi import FastAPI
from app.routers import mlops

app = FastAPI(title="MLOps file registry prototype")
app.include_router(mlops.router)  # 지표 조회·모델 목록·버전 전환 경로를 한 번에 등록한다.
