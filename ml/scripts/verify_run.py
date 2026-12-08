import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlops.verify import verify_run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Verify completed simulation artifacts without training or threshold tuning")
    p.add_argument("--data-dir", type=Path, default=os.environ.get("MLOPS_DATA_DIR"), required=not bool(os.environ.get("MLOPS_DATA_DIR")))
    p.add_argument("--state-dir", type=Path, default=os.environ.get("MLOPS_STATE_DIR", "demo_runs"))
    args = p.parse_args()
    print(json.dumps(verify_run(args.state_dir, args.data_dir), ensure_ascii=True))
