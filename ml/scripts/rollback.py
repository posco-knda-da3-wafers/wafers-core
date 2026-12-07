"""One-command recovery to the verified previous active model."""
import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlops.registry import ModelRegistry

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state-dir", type=Path, default=os.environ.get("MLOPS_STATE_DIR", "demo_runs"))
    args = p.parse_args()
    restored = ModelRegistry(args.state_dir / "registry").rollback()
    print(json.dumps({"active": restored["model_version"], "config_fingerprint": restored["config_fingerprint"]}))
