"""릴리스 폴더를 DB 에 올린다: GitHub Release 업로드 → load-model 워크플로 실행(EC2 적재) → 결과 대기.

  target="github": outputs/releases/<버전> 을 <버전>.tar.gz 로 묶어 GitHub Release(model-<버전>)에 첨부하고,
                   .github/workflows/load-model.yml 을 실행해 EC2 api 컨테이너에서 적재기를 돌린다. gh CLI 필요.
  target="local" : 업로드 없이 로컬 compose 의 api 컨테이너에서 같은 적재 명령을 실행한다(배포 전 확인용).

EC2 접속 키(.pem)는 GitHub Secrets 에만 있고 이 스크립트는 쓰지 않는다. 형식은 docs/MLOPS_RELEASE.md.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .logging_config import get_logger
from .release import archive_release, verify_release
from .storage import file_sha

LOGGER = get_logger(__name__)

WORKFLOW = "load-model.yml"


class PublishError(Exception):
    pass


def _run(cmd: list[str], *, cwd: Path | None = None, capture: bool = False) -> str:
    result = subprocess.run(cmd, cwd=cwd, text=True, encoding="utf-8",
                            stdout=subprocess.PIPE if capture else None, stderr=subprocess.PIPE if capture else None)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip() if capture else ""
        raise PublishError(f"명령 실패 (exit {result.returncode}): {' '.join(cmd)}\n{detail}".rstrip())
    return result.stdout or ""


def release_notes(meta: dict) -> str:
    """GitHub Release 본문: 사람이 읽을 요약 + 판정·지표 원문."""
    gate = meta.get("gate") or {}
    lines = [
        f"모델 버전 **{meta['model_version']}** (status: `{meta['status']}`, cycle {meta.get('cycle', 0)})",
        "",
        f"- 학습 컷 T: {meta.get('available_from_frac')}",
        f"- 비교 대상(parent): {meta.get('parent_version') or '-'}",
        f"- 평가 구간: {meta.get('eval_window') or '-'}",
        f"- 판정: {gate.get('verdict', '-')}",
        f"- 활성 시작 설비 수: {len(meta.get('deployments') or [])}",
        f"- artifact_sha256: `{meta.get('artifact_sha256')}`",
    ]
    if meta.get("note"):
        lines += ["", meta["note"]]
    lines += ["", "```json", json.dumps({"metrics": meta.get("metrics"), "gate": meta.get("gate"),
                                         "trigger": meta.get("trigger")}, ensure_ascii=False, indent=2), "```"]
    return "\n".join(lines)


def publish_local(version: str, repo_root: Path, *, dry_run: bool = False, force: bool = False,
                  actor: str = "local", compose_files: list[str] | None = None) -> None:
    """로컬 compose 의 api 컨테이너에서 적재 (EC2 워크플로가 실행하는 것과 같은 명령)."""
    verify_release(repo_root / "outputs/releases" / version)
    cmd = ["docker", "compose"]
    for f in compose_files or []:
        cmd += ["-f", f]
    cmd += ["exec", "-T", "api", "python", "-m", "app.jobs.load_release", f"/app/releases/{version}", "--actor", actor]
    if dry_run:
        cmd.append("--dry-run")
    if force:
        cmd.append("--force")
    LOGGER.info("로컬 적재 실행%s: %s", " (dry-run)" if dry_run else "", " ".join(cmd))
    _run(cmd, cwd=repo_root)


def _gh(*args: str, cwd: Path, capture: bool = True) -> str:
    return _run(["gh", *args], cwd=cwd, capture=capture)


def upload_release(version: str, repo_root: Path, *, replace_asset: bool = False) -> dict:
    """GitHub Release model-<버전> 에 <버전>.tar.gz 를 올린다. 이미 같은 파일이 있으면 건너뛴다."""
    if shutil.which("gh") is None:
        raise PublishError("gh CLI 가 없습니다. 설치(winget install GitHub.cli) 후 gh auth login 하세요")
    root = repo_root / "outputs/releases" / version
    meta = verify_release(root)
    archive = archive_release(root, repo_root / "outputs/release_dist")
    digest = file_sha(archive)
    tag = meta.get("release_tag") or f"model-{version}"

    exists = subprocess.run(["gh", "release", "view", tag], cwd=repo_root, capture_output=True).returncode == 0
    if not exists:
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
            f.write(release_notes(meta))
            notes = f.name
        try:
            _gh("release", "create", tag, str(archive), "--title", f"model {version}", "--notes-file", notes,
                "--latest=false", cwd=repo_root)
        finally:
            Path(notes).unlink(missing_ok=True)
        LOGGER.info("GitHub Release 생성·업로드: %s (%s)", tag, archive.name)
        return {"tag": tag, "asset": archive.name, "sha256": digest, "uploaded": True}

    # 이미 있는 릴리스: 첨부 파일이 같으면 그대로, 다르면 --replace-asset 일 때만 교체(버전 불변성)
    with tempfile.TemporaryDirectory() as tmp:
        _gh("release", "download", tag, "--pattern", archive.name, "--dir", tmp, cwd=repo_root)
        remote = Path(tmp) / archive.name
        same = remote.is_file() and file_sha(remote) == digest
    if same:
        LOGGER.info("이미 같은 파일이 올라가 있어 건너뜀: %s (%s)", tag, archive.name)
        return {"tag": tag, "asset": archive.name, "sha256": digest, "uploaded": False}
    if not replace_asset:
        raise PublishError(f"{tag} 에 내용이 다른 {archive.name} 이 이미 있습니다. 새 버전 이름을 쓰거나 --replace-asset 으로 교체하세요")
    _gh("release", "upload", tag, str(archive), "--clobber", cwd=repo_root)
    LOGGER.warning("기존 첨부 파일 교체 (--replace-asset): %s (%s)", tag, archive.name)
    return {"tag": tag, "asset": archive.name, "sha256": digest, "uploaded": True, "replaced": True}


def dispatch_load(version: str, repo_root: Path, *, dry_run: bool, force: bool, ref: str | None = None,
                  watch: bool = True) -> dict:
    """load-model.yml 실행을 요청하고, 그 실행이 끝날 때까지 기다린다."""
    # 로컬 시계가 GitHub 보다 빠를 수 있어 여유를 둔다 (그 사이 같은 버전 실행이 또 있을 가능성은 낮음)
    started = datetime.now(timezone.utc) - timedelta(seconds=60)
    args = ["workflow", "run", WORKFLOW, "-f", f"version={version}",
            "-f", f"dry_run={str(dry_run).lower()}", "-f", f"force={str(force).lower()}"]
    if ref:
        args += ["--ref", ref]
    _gh(*args, cwd=repo_root)

    # workflow run 은 실행 id 를 돌려주지 않으므로, 요청 시각 이후 생긴 실행 중 제목에 버전이 든 것을 찾는다
    run_id = None
    for _ in range(20):
        time.sleep(3)
        runs = json.loads(_gh("run", "list", "--workflow", WORKFLOW, "--event", "workflow_dispatch", "--limit", "10",
                              "--json", "databaseId,createdAt,displayTitle,url", cwd=repo_root))
        mine = [r for r in runs if version in r["displayTitle"]
                and datetime.fromisoformat(r["createdAt"].replace("Z", "+00:00")) >= started]
        if mine:
            run_id, url = mine[0]["databaseId"], mine[0]["url"]
            break
    if run_id is None:
        raise PublishError("워크플로 실행을 찾지 못했습니다. GitHub Actions 탭에서 확인하세요")
    LOGGER.info("load-model 실행: %s", url)
    if watch:
        _run(["gh", "run", "watch", str(run_id), "--exit-status"], cwd=repo_root)
    return {"run_id": run_id, "url": url}
