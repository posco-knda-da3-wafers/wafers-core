"""모델 묶음 + DB 적재용 CSV 를 릴리스 폴더(outputs/releases/<버전>/)로 묶는다.

[실행 예] (저장소 루트 wafers-core/ 에서)
  # 기존 6h24h 모델을 기준 버전으로 (설비별 첫 예측부터 활성)
  python ml/scripts/package_release.py --version d0_unweighted_v1.0 --bundle outputs/models \
      --export outputs/db_export --available-from 0.70 --status active --deploy-from-first-prediction

  # 3h12h 모델 (04_export_for_db.py --out-dir outputs/db_export_3h12h 로 CSV 를 먼저 만든 뒤)
  python ml/scripts/package_release.py --version cooling_3h12h_v1.0 --bundle outputs/models_3h12h \
      --export outputs/db_export_3h12h --available-from 0.70 --status active --deploy-from-first-prediction

[다음 단계]
  로컬 DB 에 적재: docker compose exec -T api python -m app.jobs.load_release /app/releases/<버전>
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml"))

from mlops.logging_config import add_log_level_argument, configure_logging, get_logger  # noqa: E402
from mlops.release import STATUSES, package_release  # noqa: E402

LOGGER = get_logger("scripts.package_release")


def _json_arg(value):
    if value is None:
        return None
    path = Path(value)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else json.loads(value)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--version", required=True, help="모델 버전 이름 (영문·숫자·._- 최대 64자)")
    p.add_argument("--bundle", type=Path, required=True, help="모델 폴더 (final_ensemble_manifest.json 포함)")
    p.add_argument("--export", type=Path, required=True, help="04_export_for_db.py 출력 폴더")
    p.add_argument("--out", type=Path, default=REPO / "outputs/releases", help="릴리스 상위 폴더")
    p.add_argument("--available-from", type=float, required=True, help="학습 컷 T (장비별 시간축 비율, 예: 0.70)")
    p.add_argument("--status", choices=STATUSES, default="candidate")
    p.add_argument("--cycle", type=int, default=0)
    p.add_argument("--parent-version", default=None)
    p.add_argument("--eval-window", type=float, nargs=2, default=None, metavar=("START", "END"))
    p.add_argument("--metrics", default=None, help="지표 JSON 문자열 또는 파일 경로")
    p.add_argument("--gate", default=None, help="판정 JSON 문자열 또는 파일 경로")
    p.add_argument("--trigger", default=None, help="재학습 사유 JSON 문자열 또는 파일 경로")
    p.add_argument("--deploy-from-first-prediction", action="store_true", help="설비별 첫 예측부터 활성 (기준 버전)")
    p.add_argument("--note", default=None)
    p.add_argument("--overwrite", action="store_true", help="같은 이름의 릴리스 폴더가 있으면 다시 만든다")
    add_log_level_argument(p)
    a = p.parse_args()
    configure_logging(a.log_level)
    LOGGER.info("릴리스 패키징 시작: %s (bundle=%s, export=%s)", a.version, a.bundle, a.export)
    root = package_release(
        a.version, a.bundle, a.export, a.out, available_from_frac=a.available_from, status=a.status, cycle=a.cycle,
        parent_version=a.parent_version, eval_window=tuple(a.eval_window) if a.eval_window else None,
        metrics=_json_arg(a.metrics), gate=_json_arg(a.gate), trigger=_json_arg(a.trigger),
        deploy_from_first_prediction=a.deploy_from_first_prediction, note=a.note, overwrite=a.overwrite)
    print(json.dumps({"release_dir": str(root), "files": sum(1 for _ in root.rglob("*") if _.is_file())},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
