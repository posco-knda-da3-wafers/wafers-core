"""테스트용 센서 데이터를 POST /ingest 로 전송한다. (표준 라이브러리만 사용, 추가 설치 불필요)

사용법 (wafers-core 폴더에서):
    python scripts/seed_test_data.py              # 50건
    python scripts/seed_test_data.py --n 200 --url http://localhost:8000
"""

import argparse
import json
import random
import urllib.request
from datetime import datetime, timedelta, timezone


def post(url: str, body: dict) -> None:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as res:
        assert res.status == 201, res.status


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=50, help="전송할 건수")
    parser.add_argument("--url", default="http://localhost:8000", help="API 주소")
    args = parser.parse_args()

    now = datetime.now(timezone.utc)
    temperature, pressure, rf_power = 62.0, 20.0, 500.0  # 시작값

    for i in range(args.n):
        # 직전 값에서 조금씩 변하는 값(랜덤 워크)으로 시계열처럼 생성
        temperature += random.gauss(0, 0.3)
        pressure += random.gauss(0, 0.1)
        rf_power += random.gauss(0, 2.0)
        post(
            f"{args.url}/ingest",
            {
                "equipment_id": random.choice([1, 2]),
                "ts": (now - timedelta(seconds=args.n - i)).isoformat(),
                "temperature": round(temperature, 2),
                "pressure": round(pressure, 2),
                "rf_power": round(rf_power, 1),
            },
        )
    print(f"{args.n}건 전송 완료 -> {args.url}/readings 에서 확인")


if __name__ == "__main__":
    main()
