"""재생 기반 재학습 사이클을 돌려 후보 버전 릴리스(outputs/releases/<버전>)를 만든다.

기준 릴리스(DB 에 이미 올라간 버전)를 챔피언으로 두고, 경계마다 재학습 → 그림자 평가 → 게이트 판정을 한다.
결과 릴리스는 publish_release.py 로 DB 에 올린다(부모 버전이 먼저 적재돼 있어야 함).

[실행 예] (저장소 루트 wafers-core/ 에서, lightgbm·xgboost·catboost 가 있는 환경)
  python ml/scripts/run_cycles.py --base-release outputs/releases/cooling_3h12h_v1.0
  # 1사이클로 되돌릴 때 (70~80% 운영 → .80 재학습 → 80~100% 평가)
  python ml/scripts/run_cycles.py --base-release outputs/releases/cooling_3h12h_v1.0 --boundaries 0.70,0.80,1.0

  # 만든 릴리스 적재 (로컬 compose)
  python ml/scripts/publish_release.py --version cooling_3h12h_v1.1 --target local
  python ml/scripts/publish_release.py --version cooling_3h12h_v1.2 --target local

같은 --work-dir 로 다시 실행하면 끝난 사이클(cycle<k>/done.json)은 건너뛰고 이어서 한다.
--max-cycles 1 이면 다음 사이클 하나만 돌린다 (주기 자동 재학습: retrain_next.py · .github/workflows/retrain.yml).
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml"))

from mlops.cycles import CYCLE_BOUNDARIES, MIN_EVAL_EVENTS, bundle_fa_cap, run_cycles  # noqa: E402
from mlops.logging_config import add_log_level_argument, configure_logging, get_logger  # noqa: E402

LOGGER = get_logger("scripts.run_cycles")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-release", type=Path, required=True, help="챔피언(기준) 릴리스 폴더")
    p.add_argument("--data-dir", type=Path, default=REPO / "ml/data/interim", help="manifest.json + 장비별 parquet")
    p.add_argument("--work-dir", type=Path, default=None, help="중간 산출물 (기본 outputs/mlops_runs/<기준 버전>)")
    p.add_argument("--releases-root", type=Path, default=REPO / "outputs/releases")
    p.add_argument("--boundaries", default=",".join(f"{b:.2f}" for b in CYCLE_BOUNDARIES),
                   help="사이클 경계 (기본 0.70,0.80,0.90,1.00 / 1사이클: 0.70,0.80,1.0)")
    p.add_argument("--fa-cap", type=float, default=None,
                   help="주간 오경보 예산 (기본: 기준 번들의 보정 목표, 3h12h manifest cal_fa_wk_p2 → 2.0)")
    p.add_argument("--min-events", type=int, default=MIN_EVAL_EVENTS, help="평가 고장이 이보다 적으면 hold")
    p.add_argument("--no-package", action="store_true", help="릴리스 폴더는 만들지 않고 판정까지만")
    p.add_argument("--overwrite", action="store_true", help="같은 이름의 릴리스 폴더가 있으면 다시 만듦")
    p.add_argument("--max-cycles", type=int, default=None,
                   help="이번에 새로 돌릴 사이클 수 (주기 재학습은 1: 실행마다 다음 사이클 하나, 결과는 작업 폴더 summary.json)")
    add_log_level_argument(p)
    a = p.parse_args()
    configure_logging(a.log_level)

    boundaries = tuple(float(x) for x in a.boundaries.split(","))
    fa_cap = a.fa_cap if a.fa_cap is not None else bundle_fa_cap(a.base_release / "bundle")
    work = a.work_dir or (REPO / "outputs/mlops_runs" /
                          f"{a.base_release.resolve().name}_{'-'.join(f'{b:g}' for b in boundaries)}_fa{fa_cap:g}")
    LOGGER.info("재학습 사이클 시작: 기준 %s, 경계 %s, 주간 오경보 예산 %g/주, 작업 폴더 %s", a.base_release, boundaries, fa_cap, work)
    summary = run_cycles(a.base_release, a.data_dir, work, a.releases_root, boundaries=boundaries, fa_cap=fa_cap,
                         min_events=a.min_events, overwrite=a.overwrite, package=not a.no_package,
                         max_cycles=a.max_cycles)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    LOGGER.info("작업 폴더: %s", work)
    return 0


if __name__ == "__main__":
    sys.exit(main())
