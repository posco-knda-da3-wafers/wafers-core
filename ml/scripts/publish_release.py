"""릴리스(outputs/releases/<버전>)를 DB 에 올린다: 로컬 compose 또는 GitHub Release + Actions(EC2).

[실행 예] (저장소 루트 wafers-core/ 에서)
  # 1) 배포 전 로컬 확인: 로컬 compose 의 api 컨테이너에서 적재 (EC2 워크플로와 같은 명령)
  python ml/scripts/publish_release.py --version cooling_3h12h_v1.0 --target local --dry-run
  python ml/scripts/publish_release.py --version cooling_3h12h_v1.0 --target local

  # 2) EC2: GitHub Release 업로드 → load-model.yml 실행 → 끝날 때까지 대기 (gh CLI 로그인 필요)
  python ml/scripts/publish_release.py --version cooling_3h12h_v1.0 --dry-run   # 전송·검증·시험 적재 후 되돌림
  python ml/scripts/publish_release.py --version cooling_3h12h_v1.0             # 실제 적재

  # 업로드만 (적재는 나중에 Actions 탭에서 Load model 실행)
  python ml/scripts/publish_release.py --version cooling_3h12h_v1.0 --no-load
"""
import argparse
import getpass
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml"))

from mlops.logging_config import add_log_level_argument, configure_logging, get_logger  # noqa: E402
from mlops.publish import PublishError, dispatch_load, publish_local, upload_release  # noqa: E402

LOGGER = get_logger("scripts.publish_release")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--version", required=True, help="outputs/releases 아래 릴리스 폴더 이름")
    p.add_argument("--target", choices=("github", "local"), default="github")
    p.add_argument("--dry-run", action="store_true", help="적재를 끝까지 해 보고 되돌림 (DB 변화 없음)")
    p.add_argument("--force", action="store_true", help="같은 버전 이름에 다른 모델 묶음 교체 허용 (적재기 --force)")
    p.add_argument("--no-load", action="store_true", help="github: 업로드만 하고 워크플로는 실행하지 않음")
    p.add_argument("--no-watch", action="store_true", help="github: 워크플로 실행만 요청하고 기다리지 않음")
    p.add_argument("--replace-asset", action="store_true", help="github: 같은 태그에 다른 파일이 있으면 교체")
    p.add_argument("--ref", default=None, help="github: 워크플로를 실행할 브랜치 (기본: 기본 브랜치)")
    p.add_argument("--compose-file", action="append", default=[], help="local: docker compose -f 파일 (여러 번 가능)")
    add_log_level_argument(p)
    a = p.parse_args()
    configure_logging(a.log_level)

    try:
        if a.target == "local":
            publish_local(a.version, REPO, dry_run=a.dry_run, force=a.force, actor=f"local:{getpass.getuser()}",
                          compose_files=a.compose_file)
            LOGGER.info("로컬 적재 완료%s: %s", " (dry-run, 되돌림)" if a.dry_run else "", a.version)
            return 0
        uploaded = upload_release(a.version, REPO, replace_asset=a.replace_asset)
        print(json.dumps(uploaded, ensure_ascii=False), flush=True)
        if not a.no_load:
            run = dispatch_load(a.version, REPO, dry_run=a.dry_run, force=a.force, ref=a.ref, watch=not a.no_watch)
            print(json.dumps(run, ensure_ascii=False))
    except (PublishError, ValueError, FileNotFoundError) as error:
        LOGGER.error("실패: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
