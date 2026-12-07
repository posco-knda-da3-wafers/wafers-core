"""원천 센서 로그 CSV를 logs 테이블에 COPY 로 적재한다 (샘플: 앞 N행).

사용법 (wafers-core 에서):
    python db/load/load_raw_csv.py --csv ml/data/01_M01_DC_train.csv --limit 300000 --truncate
전체 적재는 --limit 를 생략한다. 접속 정보는 루트 .env(POSTGRES_*, DB_PORT)를 자동 인식한다.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backfill import load_local_env  # noqa: E402  (.env -> PG* 환경변수, 비밀번호 출력 안 함)

# CSV 헤더(원본 대소문자) -> logs 테이블 컬럼. 테이블 컬럼은 전부 소문자이며 CSV 헤더를 소문자로 바꾼 이름이다.
# Tool -> tool_id, time -> ts 만 예외. CSV 컬럼 순서와 동일.
CSV_HEADERS = [
    "time", "Tool", "stage", "Lot", "runnum", "recipe", "recipe_step",
    "IONGAUGEPRESSURE", "ETCHBEAMVOLTAGE", "ETCHBEAMCURRENT", "ETCHSUPPRESSORVOLTAGE",
    "ETCHSUPPRESSORCURRENT", "FLOWCOOLFLOWRATE", "FLOWCOOLPRESSURE", "ETCHGASCHANNEL1READBACK",
    "ETCHPBNGASREADBACK", "FIXTURETILTANGLE", "ROTATIONSPEED", "ACTUALROTATIONANGLE",
    "FIXTURESHUTTERPOSITION", "ETCHSOURCEUSAGE", "ETCHAUXSOURCETIMER", "ETCHAUX2SOURCETIMER",
    "ACTUALSTEPDURATION",
]
RENAMED = {"Tool": "tool_id", "time": "ts"}  # 이름이 바뀌는 컬럼 (time 은 타입명과 겹쳐 ts 로)
COLUMNS = {h: RENAMED.get(h, h.lower()) for h in CSV_HEADERS}
CHUNK = 200_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None, help="앞에서부터 적재할 행 수 (생략 시 전체)")
    ap.add_argument("--truncate", action="store_true", help="적재 전 테이블 비우기 (재실행용)")
    args = ap.parse_args()

    load_local_env()
    cols = ", ".join(COLUMNS.values())
    t0 = time.time()
    total = 0
    with psycopg.connect() as conn:  # PGHOST/PGPORT/... 환경변수 사용
        with conn.cursor() as cur:
            if args.truncate:
                cur.execute("TRUNCATE logs RESTART IDENTITY")
            reader = pd.read_csv(args.csv, nrows=args.limit, chunksize=CHUNK)
            for chunk in reader:
                chunk = chunk[list(COLUMNS)]
                buf = chunk.to_csv(index=False, header=False)
                with cur.copy(f"COPY logs ({cols}) FROM STDIN (FORMAT csv)") as cp:
                    cp.write(buf)
                total += len(chunk)
                print(f"  {total:,} rows", flush=True)
            cur.execute("SELECT count(*) FROM logs")
            in_db = cur.fetchone()[0]
            cur.execute("ANALYZE logs")
        conn.commit()
    print(f"loaded {total:,} rows in {time.time() - t0:.1f}s; table now has {in_db:,} rows")


if __name__ == "__main__":
    main()
