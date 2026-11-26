# 빌드 위치: wafers-core/api (docker build -t wafers-api ./api)
FROM python:3.12-slim

# .pyc 파일 생성 방지, 로그를 버퍼링 없이 즉시 출력
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 의존성을 코드보다 먼저 설치 -> 코드만 바뀌면 이 레이어는 캐시를 재사용해 빌드가 빨라짐
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

EXPOSE 8000

# 컨테이너 밖(내 브라우저)에서 접속하려면 0.0.0.0 으로 열어야 함
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
