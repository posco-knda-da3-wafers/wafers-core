"""동시 처리 상한 (순수 ASGI 미들웨어).

왜 필요한가 (2026-12-14 부하 테스트에서 재현):
  조회 엔드포인트는 동기 def + response_model 이라 FastAPI 가 두 번 스레드풀(기본 40개)을 쓴다.
    ① 엔드포인트 실행 (여기서 DB 연결을 잡는다)  ② 응답 검증(serialize_response)
  ①이 끝난 요청은 DB 연결을 쥔 채(idle in transaction) ②의 스레드를 기다리는데, 요청이 수백 건 몰리면
  스레드 40개가 모두 '연결 대기(pool_timeout)'로 막혀 ②가 영영 차례를 못 받는다 → 연결 15개가 반납되지 않고 API 전체가 멈춤.
  쿼리가 8ms 로 빨라져도 똑같이 멈췄다 (원인은 쿼리 속도가 아니라 대기 순서).

해결: 한꺼번에 처리하는 요청 수를 DB 연결 수보다 작게 묶는다. 나머지는 이벤트 루프에서 가볍게 기다리고,
  wait_seconds 안에 차례가 안 오면 곧바로 503 을 준다 (Nginx 15초 타임아웃보다 먼저 → 쌓이지 않음).
  limit <= DB 풀 최대 연결 수, limit < 스레드풀 크기(40) 이면 ①②가 연결·스레드를 기다리는 일이 없다.
"""

import asyncio
import json


class InflightLimit:
    def __init__(self, app, limit: int, wait_seconds: float, exempt_paths: tuple[str, ...] = ("/health",)):
        if limit < 1:
            raise ValueError("limit 는 1 이상이어야 합니다")
        self.app = app
        self.limit = limit
        self.wait_seconds = wait_seconds
        self.exempt_paths = frozenset(exempt_paths)   # DB 를 안 쓰는 경로 (상태 확인은 막히지 않게)
        self._semaphore: asyncio.Semaphore | None = None

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] in self.exempt_paths:
            await self.app(scope, receive, send)
            return
        if self._semaphore is None:   # 실행 중인 이벤트 루프 안에서 만든다
            self._semaphore = asyncio.Semaphore(self.limit)
        try:
            await asyncio.wait_for(self._semaphore.acquire(), self.wait_seconds)
        except TimeoutError:
            await self._busy(send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            self._semaphore.release()

    @staticmethod
    async def _busy(send):
        body = json.dumps({"detail": "요청이 몰려 잠시 처리할 수 없습니다. 잠시 후 다시 시도하세요."},
                          ensure_ascii=False).encode()
        await send({"type": "http.response.start", "status": 503, "headers": [
            (b"content-type", b"application/json; charset=utf-8"),
            (b"content-length", str(len(body)).encode()),
            (b"retry-after", b"1"),
        ]})
        await send({"type": "http.response.body", "body": body})
