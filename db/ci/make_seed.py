"""CI용 더미 모델 버전 릴리스 생성: outputs/releases/ci_dummy_v1.0 을 최소 내용으로 만든다.

init SQL 은 빈 테이블만 만들고, 모델 버전 데이터는 릴리스 적재기(api/app/jobs/load_release.py)가 넣는다.
CI 에서는 이 스크립트로 릴리스를 만든 뒤 DB·API 를 띄우고 적재기를 실행한다:
    docker compose exec -T api python -m app.jobs.load_release --all /app/releases --if-empty --wait-db 120

- status=active, 설비별 첫 예측부터 활성 → /api/tools 의 임계값(models.is_active)과 그래프가 채워진다
- 경보 431건(421번은 1번의 승격 경보), 경보마다 원인 2행, 설비별 경보 상태 20행, 피처 매핑 2행

로컬 실제 릴리스를 덮어쓰지 않도록 이미 있으면 건너뛴다(--force 로 다시 만들기).
사용: python db/ci/make_seed.py [--out 디렉터리] [--force]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # wafers-core
sys.path.insert(0, str(ROOT / "ml"))

from mlops.release import package_release  # noqa: E402  (표준 라이브러리만 사용)

VERSION = "ci_dummy_v1.0"

# core.sql 의 설비 20대
TOOLS = [f"{t:02d}M{m:02d}" for t in range(1, 11) for m in (1, 2)]

N_ALARMS = 431
ESCALATION_ID = 421  # 01M01 경보. 1번(01M01)의 승격 경보이자 01M01 의 활성 경보 (id 재매핑 확인용)

# 예측 체크포인트(익명 정수 초). 경보 활성 구간은 모두 이보다 앞에서 끝나게 둔다.
CHECKPOINTS = (100_000, 100_600)

PREDICTION_COLUMNS = [
    "tool_id", "checkpoint_sec", "is_fresh", "window_age_minutes",
    "p1_prob", "p2_prob", "p1_logit", "p2_logit", "r2_triggered", "r4_triggered",
]
ALARM_COLUMNS = [  # 04_export_for_db.py 출력과 같은 순서
    "alarm_id", "tool_id", "model_version", "fired_sec", "active_until_sec", "alarm_domain", "tier",
    "is_escalation", "parent_alarm_id", "alarm_prob", "threshold_used", "shap_model_track", "base_logit",
    "history_abs_share_pct", "sensor_abs_share_pct", "eval_match_status", "is_normal_48h_fa",
    "dispatch_fire_lead_hours", "lead_hours_effective", "source_dispatch_id",
]
CAUSE_COLUMNS = [
    "alarm_id", "model_version", "feature", "rank_in_group", "feature_group", "subsystem", "feature_kr",
    "feature_value", "shap_logit", "direction", "abs_share_pct", "group_abs_share_pct",
    "recommended_action", "shap_method",
]
STATE_COLUMNS = [
    "tool_id", "model_version", "last_checkpoint_sec", "p1_consec_count", "p2_consec_count",
    "p1_active_until_sec", "p2_active_until_sec", "active_alarm_id", "r2_active_until_sec", "r4_active_until_sec",
]
MAPPING_COLUMNS = ["feature", "group", "subsystem", "kr_name", "physical_meaning", "action"]

MANIFEST = {  # 적재기가 읽는 키만
    "model_name": "ci_dummy",
    "config_fingerprint": "0" * 64,
    "horizons_hours": [3, 12],
    "thresholds": {"thr_p1": 0.5, "thr_p2": 0.3, "debounce_steps": 2, "cooldown_hours": 12.0},
}


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def build_inputs(work: Path) -> tuple[Path, Path]:
    bundle, export = work / "bundle", work / "export"
    bundle.mkdir()
    export.mkdir()
    (bundle / "final_ensemble_manifest.json").write_text(json.dumps(MANIFEST, indent=2), encoding="utf-8")
    write_csv(bundle / "feature_subsystem_mapping_18.csv", MAPPING_COLUMNS, [
        ["hours_since_fault", "history", "이력", "마지막 고장 후 경과", "경과 시간", "점검"],
        ["flowcool_pressure_mean", "sensor", "냉각", "냉각 압력 평균", "압력", "냉각 라인 점검"],
    ])

    write_csv(export / "predictions.csv", PREDICTION_COLUMNS, [
        [tool, sec, True, 10.0, 0.05, 0.1, -2.9, -2.2, False, False] for tool in TOOLS for sec in CHECKPOINTS])

    alarms = []
    for aid in range(1, N_ALARMS + 1):
        fired = aid * 100
        parent = 1 if aid == ESCALATION_ID else ""
        alarms.append([aid, TOOLS[(aid - 1) % len(TOOLS)], VERSION, fired, fired + 50, "cooling_loss", "P2_new",
                       aid == ESCALATION_ID, parent, 0.4, 0.3, "P2_12h", -1.0, 50.0, 50.0, "", False, "", "", aid])
    write_csv(export / "alarms.csv", ALARM_COLUMNS, alarms)

    write_csv(export / "alarm_causes.csv", CAUSE_COLUMNS, [
        [aid, VERSION, feat, 1, group, "냉각", "피처", 1.0, 0.2, "risk", 50.0, 100.0, "점검", "tree_shap"]
        for aid in range(1, N_ALARMS + 1)
        for feat, group in (("hours_since_fault", "history"), ("flowcool_pressure_mean", "sensor"))])

    # 01M01 만 승격 경보를 활성 경보로 가리킨다 (active_alarm_id 재매핑 확인용)
    write_csv(export / "alarm_state_final.csv", STATE_COLUMNS, [
        [tool, VERSION, CHECKPOINTS[-1], 0, 0, "", "", ESCALATION_ID if i == 0 else "", "", ""]
        for i, tool in enumerate(TOOLS)])
    return bundle, export


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/releases", help="릴리스 상위 폴더")
    parser.add_argument("--force", action="store_true", help="이미 있으면 다시 만들기")
    args = parser.parse_args()

    if (args.out / VERSION).exists() and not args.force:
        print(f"skip (exists): {args.out / VERSION}")
        return
    with tempfile.TemporaryDirectory() as tmp:
        bundle, export = build_inputs(Path(tmp))
        root = package_release(VERSION, bundle, export, args.out, available_from_frac=0.0, status="active",
                               deploy_from_first_prediction=True, note="CI 더미 릴리스", overwrite=True)
    print(f"wrote: {root}")


if __name__ == "__main__":
    main()
