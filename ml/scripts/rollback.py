"""One-command recovery to the verified previous active model."""
import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlops.logging_config import add_log_level_argument, configure_logging, get_logger
from mlops.registry import ModelRegistry

LOGGER = get_logger("scripts.rollback")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state-dir", type=Path, default=os.environ.get("MLOPS_STATE_DIR", "demo_runs"))
    add_log_level_argument(p)
    args = p.parse_args()
    configure_logging(args.log_level)
    LOGGER.info("직전 검증 모델로 롤백 시작: %s", args.state_dir / "registry")
    restored = ModelRegistry(args.state_dir / "registry").rollback()
    LOGGER.info("롤백 완료: 활성 모델 → %s", restored["model_version"])
    print(json.dumps({"active": restored["model_version"], "config_fingerprint": restored["config_fingerprint"]}))
