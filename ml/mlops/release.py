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
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from .logging_config import get_logger
from .storage import file_sha, fingerprint, tree_sha

LOGGER = get_logger(__name__)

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
        LOGGER.info("기존 릴리스 폴더를 다시 만듭니다 (--overwrite): %s", root)
        shutil.rmtree(root)
    tmp = root.with_name(f".{root.name}.tmp")  # 점으로 시작 → 적재기 --all 이 건너뜀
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
    # 다 만든 뒤에만 최종 이름으로 바꿔, 반쯤 만든 폴더가 적재되지 않게 한다.
    # Windows 에서는 백신·색인기가 방금 쓴 파일을 잠깐 잡고 있어 이름 바꾸기가 실패할 수 있어 잠시 재시도한다.
    for attempt in range(20):
        try:
            tmp.rename(root)
            break
        except PermissionError:
            if attempt == 19:
                raise
            LOGGER.debug("릴리스 폴더 이름 바꾸기 재시도 %d/20: %s", attempt + 1, root)
            time.sleep(0.25)
    LOGGER.info("릴리스 패키징 완료: %s (status=%s, cycle=%s) → %s", version, status, cycle, root)
    return root


def release_digest(root: Path | str) -> str:
    """SHA256SUMS 전체의 해시 (릴리스 하나를 짧게 가리킬 때)."""
    return hashlib.sha256((Path(root) / "SHA256SUMS").read_bytes()).hexdigest()


def verify_release(root: Path | str) -> dict:
    """업로드 전 로컬 점검: SHA256SUMS 와 파일이 일치하고 목록 밖 파일이 없는지, release.json 버전이 폴더 이름과 같은지.

    적재기(api/app/jobs/load_release.py)가 EC2 에서 같은 검사를 다시 한다. 여기서는 망가진 릴리스를 올리지 않기 위한 사전 확인.
    """
    root = Path(root)
    meta = json.loads((root / "release.json").read_text(encoding="utf-8"))
    if meta.get("model_version") != root.name:
        raise ValueError(f"폴더 이름({root.name})과 release.json model_version({meta.get('model_version')})이 다릅니다")
    listed = {}
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            listed[rel] = digest
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*")
              if p.is_file() and p.name != "SHA256SUMS" and "__pycache__" not in p.parts}
    if set(listed) != actual:
        raise ValueError(f"SHA256SUMS 목록과 파일이 다릅니다: 없음 {sorted(set(listed) - actual)[:5]}, "
                         f"목록 밖 {sorted(actual - set(listed))[:5]}")
    for rel, digest in listed.items():
        if file_sha(root / rel) != digest:
            raise ValueError(f"SHA-256 불일치: {rel}")
    return meta


def archive_release(root: Path | str, out_dir: Path | str) -> Path:
    """릴리스 폴더를 <버전>.tar.gz 한 파일로 묶는다 (GitHub Release 첨부·EC2 전송 단위).

    압축 안 경로는 모두 '<버전>/...' 이고 일반 파일·폴더만 담는다(링크 없음). 파일 순서·시각·소유자를 고정해
    같은 릴리스면 같은 바이트가 나오게 한다.
    """
    import gzip
    import tarfile

    root = Path(root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{root.name}.tar.gz"
    tmp = target.with_name(target.name + ".part")

    def clean(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mtime = 0
        info.mode = 0o755 if info.isdir() else 0o644
        return info

    paths = [root, *sorted(p for p in root.rglob("*") if "__pycache__" not in p.parts)]
    with tmp.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz, \
            tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for p in paths:
            arcname = PurePosixPath(root.name, *p.relative_to(root).parts).as_posix()
            tar.add(p, arcname=arcname, recursive=False, filter=clean)
    tmp.replace(target)
    return target
