import os

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# docker-compose 가 .env 값으로 조립해서 넘겨주는 접속 주소
DATABASE_URL = os.environ["DATABASE_URL"]

# 연결 풀: 최대 연결 = POOL_SIZE + MAX_OVERFLOW. app/inflight.py 의 동시 처리 상한(API_MAX_INFLIGHT)이 이보다 작아야
# 요청이 연결을 기다리며 스레드를 붙잡는 일이 없다 (2026-12-14 부하 테스트에서 연결 고갈로 API 전체가 멈춤).
POOL_SIZE = 10
MAX_OVERFLOW = 5
MAX_CONNECTIONS = POOL_SIZE + MAX_OVERFLOW

# pool_pre_ping: 끊어진 연결을 쓰기 전에 확인해서 자동 복구
# pool_timeout 5초: 연결을 못 얻으면 Nginx 타임아웃(15초)보다 훨씬 먼저 실패시켜 요청이 쌓이지 않게 한다
# 세션 안전장치 (Postgres 서버 설정이 아니라 이 API 의 연결에만 적용 → 적재기 load_release 의 긴 작업에는 영향 없음):
#   statement_timeout 20초: 비정상적으로 오래 걸리는 쿼리는 끊는다 (모델 전환의 Nginx 타임아웃 30초 이내)
#   idle_in_transaction_session_timeout 60초: 연결을 쥔 채 멈춘 세션을 DB 가 정리 → 풀이 영구히 막히지 않게
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_size=POOL_SIZE,
    max_overflow=MAX_OVERFLOW,
    pool_timeout=5,
    connect_args={"options": "-c statement_timeout=20000 -c idle_in_transaction_session_timeout=60000"},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False)


def get_db():
    """요청마다 DB 세션을 열고, 끝나면 닫는다 (FastAPI Depends 용)."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
