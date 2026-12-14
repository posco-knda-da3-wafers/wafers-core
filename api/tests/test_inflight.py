"""app/inflight.py 동시 처리 상한 미들웨어 (DB 불필요)."""

import asyncio
import sys
from pathlib import Path

# CI 는 레포 루트에서 python -m pytest api/tests 로 실행 → api/ 를 경로에 넣어야 app 패키지를 찾는다 (다른 테스트와 같은 방식)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "api"))

from app.inflight import InflightLimit  # noqa: E402


def make_app(active, peak, hold):
    async def app(scope, receive, send):
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        await asyncio.sleep(hold)
        active[0] -= 1
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})
    return app


async def call(mw, path="/api/tools"):
    sent = []

    async def send(message):
        sent.append(message)

    await mw({"type": "http", "path": path}, None, send)
    return sent[0]["status"]


def test_limits_concurrency_and_queues_the_rest():
    active, peak = [0], [0]
    mw = InflightLimit(make_app(active, peak, 0.02), limit=3, wait_seconds=5)

    async def run():
        return await asyncio.gather(*(call(mw) for _ in range(20)))

    statuses = asyncio.run(run())
    assert statuses == [200] * 20   # 기다렸다가 모두 처리
    assert peak[0] == 3             # 동시에 3건만


def test_returns_503_when_wait_exceeded():
    active, peak = [0], [0]
    mw = InflightLimit(make_app(active, peak, 0.3), limit=1, wait_seconds=0.05)

    async def run():
        return await asyncio.gather(call(mw), call(mw))

    assert sorted(asyncio.run(run())) == [200, 503]


def test_health_is_not_limited():
    active, peak = [0], [0]
    mw = InflightLimit(make_app(active, peak, 0.2), limit=1, wait_seconds=0.01)

    async def run():
        busy = asyncio.create_task(call(mw))
        await asyncio.sleep(0.01)
        health = await call(mw, "/health")
        return health, await busy

    assert asyncio.run(run()) == (200, 200)
