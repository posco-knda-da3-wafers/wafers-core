"""모델 묶음 + DB 적재용 CSV 를 '릴리스 폴더' 하나로 묶는다 (표준 라이브러리만 사용).

릴리스 폴더는 EC2 의 적재기(api/app/jobs/load_release.py)가 검증·적재하는 단위다. 형식은 docs/MLOPS_RELEASE.md.

    outputs/releases/<버전>/
      release.json   SHA256SUMS   bundle/...   data/{predictions,alarms,alarm_causes,alarm_state}.csv

예) 기존 6h24h 시드 모델을 기준 버전으로 묶기:
    python ml/scripts/package_release.py --version d0_unweighted_v1.0 --bundle outputs/models \\
        --export outputs/db_export --available-from 0.70 --status active --deploy-from-first-prediction
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .storage import file_sha, fingerprint, tree_sha

SCHEMA_VERSION = 1
STATUSES = ("candidate", "active", "archived", "rejected", "approved")
# 04_export_for_db.py 출력 파일 → 릴리스 안 경로
EXPORT_FILES = {
    "predictions.csv": "data/predictions.csv",
    "alarms.csv": "data/alarms.csv",
    "alarm_causes.csv": "data/alarm_causes.csv",
    "alarm_state_final.csv": "data/alarm_state.csv",
}


def first_prediction_per_tool(predictions_csv: Path) -> dict[str, int]:
    """설비별 첫 예측 시각(초). 기준 버전을 '처음부터 활성'으로 둘 때 활성 시작 시각으로 쓴다."""
    first: dict[str, int] = {}
    with Path(predictions_csv).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            sec = int(float(row["checkpoint_sec"]))
            tool = row["tool_id"]
            if tool not in first or sec < first[tool]:
                first[tool] = sec
    return dict(sorted(first.items()))


def write_checksums(root: Path) -> int:
    """SHA256SUMS: 자기 자신을 뺀 모든 파일의 'sha256  상대경로' (적재기가 하나라도 다르면 거부)."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts)
    lines = [f"{file_sha(p)}  {p.relative_to(root).as_posix()}" for p in files]
    (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def package_release(
    version: str,
    bundle_dir: Path | str,
    export_dir: Path | str,
    out_root: Path | str,
    *,
    available_from_frac: float,
    status: str = "candidate",
    cycle: int = 0,
    parent_version: str | None = None,
    eval_window: tuple[float, float] | None = None,
    metrics: dict | None = None,
    gate: dict | None = None,
    trigger: dict | None = None,
    deployments: list[dict] | None = None,
    deploy_from_first_prediction: bool = False,
    note: str | None = None,
    overwrite: bool = False,
) -> Path:
    """릴리스 폴더를 만들고 경로를 돌려준다. 이미 있으면 overwrite=True 일 때만 다시 만든다.

    deployments: [{"tool_id": "01M01", "from_sec": 40000000, "reason": "..."}] — 이 버전이 활성화되는 설비별 시작 시각.
    deploy_from_first_prediction=True 이면 설비별 첫 예측 시각부터 활성(기준 버전용)으로 채운다.
    """
    if status not in STATUSES:
        raise ValueError(f"status 는 {STATUSES} 중 하나")
    if not 0 <= available_from_frac <= 1:
        raise ValueError("available_from_frac 는 0~1")
    bundle_dir, export_dir = Path(bundle_dir), Path(export_dir)
    if not (bundle_dir / "final_ensemble_manifest.json").is_file():
        raise FileNotFoundError(f"모델 묶음에 final_ensemble_manifest.json 이 없습니다: {bundle_dir}")
    for name in EXPORT_FILES:
        if not (export_dir / name).is_file():
            raise FileNotFoundError(f"DB 적재용 CSV 가 없습니다: {export_dir / name}")

    root = Path(out_root) / version
    if root.exists():
        if not overwrite:
            raise FileExistsError(f"릴리스 폴더가 이미 있습니다: {root} (--overwrite 로 다시 만들기)")
        shutil.rmtree(root)
    tmp = root.with_name(root.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "data").mkdir(parents=True)

    shutil.copytree(bundle_dir, tmp / "bundle", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name, rel in EXPORT_FILES.items():
        shutil.copyfile(export_dir / name, tmp / rel)

    if deploy_from_first_prediction:
        deployments = [{"tool_id": tool, "from_sec": sec, "reason": "기준 버전: 첫 예측부터 활성"}
                       for tool, sec in first_prediction_per_tool(tmp / "data/predictions.csv").items()]

    meta = {
        "schema_version": SCHEMA_VERSION,
        "model_version": version,
        "status": status,
        "cycle": cycle,
        "parent_version": parent_version,
        "available_from_frac": available_from_frac,
        "eval_window": list(eval_window) if eval_window else None,
        "metrics": metrics or {},
        "gate": gate,
        "trigger": trigger,
        "deployments": deployments or [],
        # ml/mlops/storage.py 규약과 같은 묶음 해시 (적재기가 다시 계산해 비교)
        "artifact_sha256": fingerprint(tree_sha(tmp / "bundle")),
        "release_tag": f"model-{version}",
        "note": note,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (tmp / "release.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_checksums(tmp)
    tmp.rename(root)  # 다 만든 뒤에만 최종 이름으로 바꿔, 반쯤 만든 폴더가 적재되지 않게 한다
    return root


def release_digest(root: Path | str) -> str:
    """SHA256SUMS 전체의 해시 (릴리스 하나를 짧게 가리킬 때)."""
    return hashlib.sha256((Path(root) / "SHA256SUMS").read_bytes()).hexdigest()
