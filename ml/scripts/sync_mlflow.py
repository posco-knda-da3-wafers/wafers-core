"""Sync local file-backed MLOps results into MLflow Tracking / Model Registry (optional UI)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml"))

from mlops.mlflow_sync import (  # noqa: E402
    DEFAULT_EXPERIMENT,
    DEFAULT_REGISTERED_MODEL,
    sync_state_to_mlflow,
    tracking_uri_for,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=Path(os.environ.get("MLOPS_STATE_DIR", "demo_runs")),
        help="읽기 전용으로 참조할 MLOps 상태 폴더 (registry/state.json 포함)",
    )
    parser.add_argument(
        "--mlflow-dir",
        type=Path,
        default=REPO / "outputs/mlflow",
        help="로컬 MLflow SQLite DB 및 아티팩트 저장 폴더 (기본: outputs/mlflow)",
    )
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="원격 또는 커스텀 MLflow Tracking URI (미지정 시 --mlflow-dir의 SQLite 사용)",
    )
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT, help="MLflow Experiment 이름")
    parser.add_argument("--model-name", default=DEFAULT_REGISTERED_MODEL, help="MLflow Model Registry 모델 이름")
    parser.add_argument("--no-register", action="store_true", help="Model Registry 등록 생략 (실험 Run만 기록)")
    parser.add_argument("--no-artifacts", action="store_true", help="모델 번들 파일 복사 생략 (지표·메타만 기록)")
    parser.add_argument("--replace", action="store_true", help="동일 버전·지문 Run이 이미 있으면 삭제 후 다시 기록")
    parser.add_argument("--serve", action="store_true", help="동기화 후 로컬 MLflow UI 서버 실행")
    parser.add_argument("--host", default="127.0.0.1", help="MLflow UI 바인딩 호스트")
    parser.add_argument("--port", type=int, default=5000, help="MLflow UI 포트")
    args = parser.parse_args()

    result = sync_state_to_mlflow(
        state_dir=args.state_dir,
        mlflow_dir=args.mlflow_dir,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
        registered_model_name=args.model_name,
        register_models=not args.no_register,
        include_artifacts=not args.no_artifacts,
        replace=args.replace,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

    if args.serve:
        uri = args.tracking_uri or tracking_uri_for(args.mlflow_dir)
        cmd = [
            sys.executable,
            "-m",
            "mlflow",
            "ui",
            "--backend-store-uri",
            uri,
            "--host",
            args.host,
            "--port",
            str(args.port),
        ]
        print(f"MLflow UI 시작: http://{args.host}:{args.port} (종료: Ctrl+C)", flush=True)
        subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()
