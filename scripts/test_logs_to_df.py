"""logs 테이블을 pandas DataFrame(df)으로 불러올 수 있는지 DB 직접 조회로 확인한다.

사용법 (wafers-core 에서, DB 컨테이너가 떠 있어야 함):
    python scripts/test_logs_to_df.py
"""

import sys
import time
from pathlib import Path

import pandas as pd
import psycopg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "db" / "load"))
from backfill import load_local_env  # noqa: E402  (.env -> PG* 환경변수, 비밀번호 출력 안 함)

CSV = ROOT / "ml" / "data" / "01_M01_DC_train.csv"
EXPECTED_ROWS = 300_000


def main() -> None:
    load_local_env()

    t0 = time.time()
    with psycopg.connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT * FROM logs ORDER BY id")
        columns = [d.name for d in cur.description]
        df = pd.DataFrame(cur.fetchall(), columns=columns)
    print(f"조회 + DataFrame 생성: {time.time() - t0:.1f}s")

    print(f"\nshape: {df.shape}")
    print(f"memory: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
    print("\ndtypes:")
    print(df.dtypes.to_string())
    print(f"\nNaN 총합: {int(df.isna().sum().sum())}")
    print("\nhead:")
    print(df.head())

    # --- 검증 ---
    assert len(df) == EXPECTED_ROWS, f"행수 불일치: {len(df)}"
    assert df.shape[1] == 25, f"컬럼수 불일치: {df.shape[1]}"
    assert str(df["ts"].dtype) == "int64", df["ts"].dtype
    assert df["ts"].is_monotonic_increasing, "ts 가 시간순이 아님"

    # 원본 CSV 앞 5행과 값 비교 (DB 컬럼은 소문자, Tool -> tool_id, time -> ts)
    src = pd.read_csv(CSV, nrows=5).rename(columns={"Tool": "tool_id", "time": "ts"})
    src.columns = [c.lower() for c in src.columns]
    db5 = df.head(5)[src.columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(db5, src, check_dtype=False, check_exact=False)

    print("\nOK: df 로딩 및 원본 CSV 대조 통과")


if __name__ == "__main__":
    main()
