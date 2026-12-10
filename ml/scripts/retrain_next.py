"""주기 자동 재학습: 다음 재생 사이클 하나를 돌리고 결과 릴리스를 GitHub Release 에 올린다.

GitHub Actions(.github/workflows/retrain.yml)가 정해진 주기마다 실행한다. 학습은 러너에서, EC2 는 적재만 한다.
실행마다 남은 사이클 중 다음 하나만 진행하고, 진행 상태는 GitHub Release 에 보관해 다음 실행이 이어 받는다.

  mlops-data-v1 (Release)  : 원천 데이터 ml/data/interim (parquet·manifest). upload-data 로 1회 올림
  model-<기준 버전>        : 기준(챔피언) 릴리스. publish_release.py 로 이미 올린 것
  mlops-state (Release)    : state.tar.gz = work/(cycle<k>/done.json·후보 번들) + releases/(사이클이 만든 릴리스)
                             Actions 캐시(7일 미사용 시 삭제)·artifact(최대 90일)는 주기보다 짧을 수 있어 Release 에 둔다.

순서: (러너) 입력 받기 → 상태의 릴리스 업로드 확인(지난 실패 복구) → run_cycles --max-cycles 1
      → 상태 저장 → 새 릴리스 업로드 → $GITHUB_OUTPUT 에 version 기록 → (워크플로) load-model 로 EC2 적재
상태를 먼저 저장하고 릴리스를 올린다: 업로드가 실패해도 다음 실행이 상태 안의 릴리스로 다시 올린다.

[실행 예] (저장소 루트 wafers-core/ 에서)
  python ml/scripts/retrain_next.py upload-data                # 원천 데이터 1회 업로드 (gh 로그인 필요)
  python ml/scripts/retrain_next.py run --dry-run              # 로컬 데이터로 다음 사이클 1개, 업로드 안 함
  python ml/scripts/retrain_next.py run --fetch                # 러너: 데이터·기준·상태 받아서 실행·업로드
"""
import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml"))

from mlops.cycles import CYCLE_BOUNDARIES, run_cycles  # noqa: E402
from mlops.logging_config import add_log_level_argument, configure_logging, get_logger  # noqa: E402
from mlops.publish import PublishError, upload_release  # noqa: E402

BASE_VERSION = "cooling_3h12h_v1.0"   # 3시간·12시간 모델(운영점 FA 2.0/주) → 승격 예산 2.0/주
DATA_TAG = "mlops-data-v1"
STATE_TAG = "mlops-state"
STATE_ASSET = "state.tar.gz"
DATA_DIR = REPO / "ml/data/interim"
RELEASES = REPO / "outputs/releases"
WORK = REPO / "outputs/mlops_runs/auto"
LOGGER = get_logger("scripts.retrain_next")


def gh(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(["gh", *args], cwd=REPO, text=True, encoding="utf-8", capture_output=True)
    if check and result.returncode != 0:
        raise PublishError(f"gh {' '.join(args)} 실패: {(result.stderr or result.stdout).strip()}")
    return result


def release_exists(tag: str) -> bool:
    return gh("release", "view", tag, check=False).returncode == 0


def safe_extract(archive: Path, dest: Path) -> None:
    """절대 경로·상위 경로·링크가 없는 일반 파일만 푼다."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(dest, filter="data")


def set_output(**values: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    lines = [f"{k}={v}" for k, v in values.items()]
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    for line in lines:
        LOGGER.info("output %s", line)


def upload_data() -> None:
    files = sorted(p for p in DATA_DIR.iterdir() if p.suffix in (".parquet", ".json"))
    if not any(p.name == "manifest.json" for p in files):
        raise FileNotFoundError(f"{DATA_DIR}/manifest.json 이 없습니다")
    if release_exists(DATA_TAG):
        gh("release", "upload", DATA_TAG, *map(str, files), "--clobber")
    else:
        gh("release", "create", DATA_TAG, *map(str, files), "--title", "MLOps 원천 데이터 v1", "--latest=false",
           "--notes", "주기 자동 재학습(retrain.yml) 입력: ml/data/interim 장비별 parquet·faults·manifest")
    LOGGER.info("%s: 파일 %d개 업로드", DATA_TAG, len(files))


def all_done() -> bool:
    """복원한 상태의 마지막 결과가 '남은 사이클 없음'이면 True (데이터를 받지 않고 끝내기 위함)."""
    path = WORK / "summary.json"
    if not path.exists():
        return False
    summary = json.loads(path.read_text(encoding="utf-8"))
    plan = json.loads((WORK / "plan.json").read_text(encoding="utf-8"))
    return not summary.get("remaining") and len(summary.get("cycles", [])) == len(plan["cycles"])


def fetch_inputs(base_version: str) -> None:
    """상태 → (남은 사이클이 있으면) 기준 릴리스·원천 데이터 순으로 받는다."""
    with tempfile.TemporaryDirectory() as tmp:
        if release_exists(STATE_TAG):
            gh("release", "download", STATE_TAG, "--pattern", STATE_ASSET, "--dir", tmp)
            restore_state(Path(tmp) / STATE_ASSET)
            if all_done():
                return
        else:
            LOGGER.info("상태 없음: 첫 사이클부터 시작")
        gh("release", "download", f"model-{base_version}", "--pattern", f"{base_version}.tar.gz", "--dir", tmp)
        safe_extract(Path(tmp) / f"{base_version}.tar.gz", RELEASES)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    gh("release", "download", DATA_TAG, "--dir", str(DATA_DIR), "--clobber")


def restore_state(archive: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        safe_extract(archive, Path(tmp))
        if (Path(tmp) / "work").exists():
            shutil.rmtree(WORK, ignore_errors=True)
            shutil.copytree(Path(tmp) / "work", WORK)
        for rel in (Path(tmp) / "releases").glob("*") if (Path(tmp) / "releases").exists() else []:
            shutil.rmtree(RELEASES / rel.name, ignore_errors=True)
            shutil.copytree(rel, RELEASES / rel.name)


def cycle_releases(summary: dict) -> list[str]:
    return [c["model_version"] for c in summary["cycles"] if (RELEASES / c["model_version"]).exists()]


def save_state(versions: list[str], out: Path) -> Path:
    with tarfile.open(out, "w:gz") as tar:
        tar.add(WORK, arcname="work")
        for v in versions:
            tar.add(RELEASES / v, arcname=f"releases/{v}")
    return out


def upload_state(archive: Path) -> None:
    if release_exists(STATE_TAG):
        gh("release", "upload", STATE_TAG, str(archive), "--clobber")
    else:
        gh("release", "create", STATE_TAG, str(archive), "--title", "MLOps 자동 재학습 상태", "--latest=false",
           "--notes", "retrain.yml 이 실행마다 교체한다. 지우면 다음 실행이 첫 사이클부터 다시 시작한다.")


def run(a) -> int:
    global DATA_DIR, RELEASES, WORK
    custom = (a.data_dir, a.releases_root, a.work_dir) != (DATA_DIR, RELEASES, WORK)
    if custom and not a.dry_run:
        raise ValueError("업로드는 기본 경로에서만 합니다 (upload_release 가 outputs/releases 를 씀). 경로를 바꾸면 --dry-run")
    DATA_DIR, RELEASES, WORK = a.data_dir.resolve(), a.releases_root.resolve(), a.work_dir.resolve()
    base_release = RELEASES / a.base_version
    if a.fetch:
        fetch_inputs(a.base_version)
    if all_done():
        if not a.dry_run:   # 마지막 실행에서 릴리스 업로드만 실패했으면 여기서 복구
            done = json.loads((WORK / "summary.json").read_text(encoding="utf-8"))
            for v in cycle_releases(done):
                print(json.dumps(upload_release(v, REPO), ensure_ascii=False), flush=True)
        set_output(version="", remaining="0")
        LOGGER.info("할 일 없음: 모든 사이클이 끝났습니다 (처음부터 다시 하려면 mlops-state 릴리스를 지움)")
        return 0
    boundaries = tuple(float(x) for x in a.boundaries.split(","))
    summary = run_cycles(base_release, DATA_DIR, WORK, RELEASES, boundaries=boundaries, max_cycles=1)
    executed, remaining = summary["executed"], summary["remaining"]
    for c in summary["cycles"]:
        LOGGER.log(logging.INFO if c["verdict"] == "promote" else logging.WARNING, "사이클 %s %s: %s → %s (%s)",
                   c["cycle"], c["model_version"], c["verdict"], c["status"], c["reason"])
    print(json.dumps({"executed": executed, "remaining": remaining, "timeline": summary["timeline"]}, ensure_ascii=False))

    versions = cycle_releases(summary)
    if a.dry_run:
        LOGGER.info("[dry-run] 업로드 생략: 상태(%d개 릴리스 포함), 새 릴리스 %s", len(versions), executed or "없음")
    else:
        if executed:
            with tempfile.TemporaryDirectory() as tmp:
                upload_state(save_state(versions, Path(tmp) / STATE_ASSET))
        for v in versions:   # 새 릴리스 + 지난 실행에서 업로드가 실패한 릴리스 (같은 내용이면 건너뜀)
            print(json.dumps(upload_release(v, REPO), ensure_ascii=False), flush=True)
    set_output(version=executed[0] if executed else "", remaining=str(len(remaining)))
    if not executed:
        LOGGER.info("할 일 없음: 모든 사이클이 끝났습니다 (처음부터 다시 하려면 mlops-state 릴리스를 지움)")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_log_level_argument(p)
    sub = p.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("upload-data", help=f"ml/data/interim 을 Release {DATA_TAG} 에 올림 (1회)")
    add_log_level_argument(up, default=argparse.SUPPRESS)   # 하위 명령 뒤에 써도 같은 값
    r = sub.add_parser("run", help="다음 사이클 하나 실행")
    r.add_argument("--base-version", default=BASE_VERSION, help="기준(챔피언) 릴리스 버전")
    r.add_argument("--boundaries", default=",".join(f"{b:.2f}" for b in CYCLE_BOUNDARIES), help="사이클 경계")
    r.add_argument("--fetch", action="store_true", help="데이터·기준 릴리스·상태를 GitHub Release 에서 받음 (러너)")
    r.add_argument("--dry-run", action="store_true", help="업로드하지 않음 (로컬 시험)")
    r.add_argument("--data-dir", type=Path, default=DATA_DIR)
    r.add_argument("--releases-root", type=Path, default=RELEASES, help="바꾸면 --dry-run 만 (기준 릴리스도 여기서 찾음)")
    r.add_argument("--work-dir", type=Path, default=WORK, help="진행 상태 폴더")
    add_log_level_argument(r, default=argparse.SUPPRESS)
    a = p.parse_args()
    configure_logging(a.log_level)
    try:
        if a.cmd == "upload-data":
            upload_data()
            return 0
        return run(a)
    except (PublishError, FileNotFoundError, FileExistsError, ValueError) as error:
        LOGGER.error("실패: %s", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
