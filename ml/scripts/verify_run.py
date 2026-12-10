import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlops.logging_config import add_log_level_argument, configure_logging, get_logger
from mlops.verify import verify_run

LOGGER = get_logger("scripts.verify_run")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Verify completed simulation artifacts without training or threshold tuning")
    p.add_argument("--data-dir", type=Path, default=os.environ.get("MLOPS_DATA_DIR"), required=not bool(os.environ.get("MLOPS_DATA_DIR")))
    p.add_argument("--state-dir", type=Path, default=os.environ.get("MLOPS_STATE_DIR", "demo_runs"))
    add_log_level_argument(p)
    args = p.parse_args()
    configure_logging(args.log_level)
    LOGGER.info("완료된 시뮬레이션 산출물 검증: %s", args.state_dir)
    print(json.dumps(verify_run(args.state_dir, args.data_dir), ensure_ascii=True))
