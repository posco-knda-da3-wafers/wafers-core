"""CI용 더미 시드 생성: DB init SQL 이 읽는 outputs/ 파일 3개를 최소 내용으로 만든다.

outputs/ 는 git 에 없으므로 CI 에서는 이 스크립트로 채운 뒤 docker compose 로 DB 를 띄운다.
- predictions.sql  → outputs/db_export/predictions.csv
- alarms.sql       → outputs/db_export/alarms.csv  (alarm_causes.sql/alarm_state.sql 이 id 1~431 을 FK 로 참조)
- models.sql       → outputs/models/final_ensemble_manifest.json

로컬 실제 산출물을 덮어쓰지 않도록 이미 있는 파일은 건너뛴다(--force 로 덮어쓰기).
사용: python db/ci/make_seed.py [--out 디렉터리] [--force]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # wafers-core

# core.sql 의 설비 20대
TOOLS = [f"{t:02d}M{m:02d}" for t in range(1, 11) for m in (1, 2)]

# alarm_causes.sql / alarm_state.sql 이 참조하는 경보 id 최댓값
MAX_ALARM_ID = 431

# 예측 체크포인트(익명 정수 초). 경보 활성 구간은 모두 이보다 앞에서 끝나게 둔다.
CHECKPOINTS = (100_000, 100_600)

PREDICTION_COLUMNS = [  # predictions.sql 의 COPY 컬럼 순서
    "tool_id", "checkpoint_sec", "is_fresh", "window_age_minutes",
    "p1_prob", "p2_prob", "p1_logit", "p2_logit", "r2_triggered", "r4_triggered",
]

ALARM_COLUMNS = [  # alarms.sql 의 alarms_stage 컬럼 순서 (04_export_for_db.py 출력과 동일)
    "alarm_id", "tool_id", "model_version", "fired_sec", "active_until_sec", "alarm_domain", "tier",
    "is_escalation", "parent_alarm_id", "alarm_prob", "threshold_used", "shap_model_track", "base_logit",
    "history_abs_share_pct", "sensor_abs_share_pct", "eval_match_status", "is_normal_48h_fa",
    "dispatch_fire_lead_hours", "lead_hours_effective", "source_dispatch_id",
]

MANIFEST = {  # models.sql 이 읽는 키만
    "model_name": "ci_dummy",
    "config_fingerprint": "0" * 64,
    "thresholds": {
        "thr_p1_cal_0p8_fa_wk": 0.5,
        "thr_p2_cal_1p5_fa_wk": 0.3,
        "debounce_steps": 2,
        "cooldown_hours": 12.0,
    },
}


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def prediction_rows() -> list[list]:
    return [
        [tool, sec, True, 10.0, 0.05, 0.1, -2.9, -2.2, False, False]
        for tool in TOOLS
        for sec in CHECKPOINTS
    ]


def alarm_rows() -> list[list]:
    rows = []
    for aid in range(1, MAX_ALARM_ID + 1):
        fired = aid * 100
        rows.append([
            aid, TOOLS[(aid - 1) % len(TOOLS)], "ci", fired, fired + 50, "cooling_loss", "P2_new",
            False, "", 0.4, 0.3, "P2_24h", -1.0,
            50.0, 50.0, "", False,
            "", "", aid,
        ])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs", help="outputs 디렉터리 (기본: wafers-core/outputs)")
    parser.add_argument("--force", action="store_true", help="이미 있는 파일도 덮어쓰기")
    args = parser.parse_args()

    targets = {
        args.out / "db_export/predictions.csv": lambda p: write_csv(p, PREDICTION_COLUMNS, prediction_rows()),
        args.out / "db_export/alarms.csv": lambda p: write_csv(p, ALARM_COLUMNS, alarm_rows()),
        args.out / "models/final_ensemble_manifest.json": lambda p: p.write_text(json.dumps(MANIFEST, indent=2), encoding="utf-8"),
    }
    for path, write in targets.items():
        if path.exists() and not args.force:
            print(f"skip (exists): {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path)
        print(f"wrote: {path}")


if __name__ == "__main__":
    main()
