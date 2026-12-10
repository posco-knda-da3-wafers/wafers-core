"""Thin command adapters around the same tested library used by the demo."""
import json
from .demo import parser, run, retrain, freeze, shadow, promotion_and_rollback, clean_json
from .logging_config import configure_logging, get_logger
from .storage import FileStorageAdapter
from .monitor import monitor_drift
from .pipeline import read_cached_folds

LOGGER = get_logger(__name__)


def main(command):
    args = parser(f"Portable MLOps: {command}").parse_args()
    configure_logging(args.log_level)
    LOGGER.info("MLOps 명령 시작: %s (state_dir=%s)", command, args.state_dir)
    if command == "rolling":
        run(args)
    elif command == "retrain":
        retrain(args)
        freeze(args)
        results = shadow(args)
        decision = promotion_and_rollback(args, results)
        print(json.dumps(clean_json(decision)))
    elif command == "shadow":
        results = shadow(args)
        print(json.dumps(clean_json({version: result.get("gate", {}) for version, result in results.items()})))
    elif command == "monitor":
        store = FileStorageAdapter(args.state_dir)
        folds = read_cached_folds(args.state_dir, "active_ops", args.data_dir, .70, .80, purge=0)
        weekly = store.read_json("weekly_fa_history.json") if store.path("weekly_fa_history.json").exists() else None
        report = monitor_drift(folds[0], store.read_json("drift_reference.json"), store.read_json("operations_metrics.json")["20_tools"], store.read_json("full_operations_input_audit.json")["valid_record_ratio"], args.fa_cap,
                               weekly_fa_history=weekly)
        store.write_json("drift_report.json", clean_json(report))
        print(json.dumps(clean_json(report)))
