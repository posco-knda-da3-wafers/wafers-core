import os

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# docker-compose 가 .env 값으로 조립해서 넘겨주는 접속 주소
DATABASE_URL = os.environ["DATABASE_URL"]

# pool_pre_ping: 끊어진 연결을 쓰기 전에 확인해서 자동 복구
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False)


def get_db():
    """요청마다 DB 세션을 열고, 끝나면 닫는다 (FastAPI Depends 용)."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
