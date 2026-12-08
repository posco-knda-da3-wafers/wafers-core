"""Independent checks of saved evidence; never trains or calibrates a model."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from .storage import FileStorageAdapter, tree_sha, fingerprint
from .registry import ModelRegistry
from .pipeline import load_preprocessors, RETRAIN_REFS, bounds
from .gate import promotion_gate


def verify_run(state_dir, data_dir):
    store = FileStorageAdapter(state_dir)
    report = store.read_json("rolling_demo_report.json")
    verification = store.read_json("rolling_verification.json")
    frozen = store.read_json("freeze_before_future.json")
    diagnostics = store.read_json("external_change_diagnostics.json")
    accepted = verification.get("acknowledged_concurrent_changes", {})
    accounted = verification["external_paths_unchanged"] or (bool(diagnostics) and not verification.get("unacknowledged_change_roots", list(diagnostics)) and all(root in accepted and accepted[root]["delta_sha256"] == fingerprint(delta) for root, delta in diagnostics.items()))
    checks = {"external_sources_accounted_for": bool(accounted),
              "candidate_frozen": verification["candidate_frozen_before_future_read"],
              "twenty_tools": len(verification["fit_isolation"]["raw_reads"]) == 20}
    fit = verification["fit_isolation"]
    reads = fit["raw_reads"] + fit.get("resume_tail_raw_reads", [])
    checks["all_pre_future_reads_below_boundary"] = all(r["max_loaded_time"] < r["cut_time"] and r["read_fraction_exclusive"] == .8 and (r["max_loaded_fault_time"] is None or r["max_loaded_fault_time"] < r["cut_time"]) for r in reads)
    tool_bounds = bounds(data_dir)
    for i, pp in enumerate(load_preprocessors(store.path("candidate"))):
        for tool, b in tool_bounds.items():
            expected = np.nextafter(b[0] + RETRAIN_REFS[i] * (b[1] - b[0]) - 72 * 3600, -np.inf)
            if pp.tool_stats[tool].ref_end_time != expected:
                raise AssertionError("Persisted preprocessor reference boundary mismatch")
    checks["persisted_preprocessor_boundaries"] = True
    training = store.read_json("training_report.json")
    checks["training_boundaries"] = training["native_models"] == 18 and all(p["max_train_time"] <= p["fold_end_time"] - 72 * 3600 for f in training["folds"] for p in f["per_tool_boundaries"])
    registry = ModelRegistry(store.path("registry"))
    row_keys = None
    for name, version, directory in (("active", "v1.0", "seed"), ("recal", "v1.0-recal", "recalibrated"), ("retrained", "v1.1", "candidate")):
        actual = tree_sha(store.path(directory))
        checks[f"frozen_and_registered_{version}"] = actual == frozen["artifacts"][name] == registry.get(version)["artifact_sha256"]
        predictions = pd.read_csv(store.path(f"predictions/future_{version}.csv"), usecols=["tool", "checkpoint_time", "model_version", "p1_prob", "p2_prob"])
        keys = predictions[["tool", "checkpoint_time"]]
        if row_keys is None:
            row_keys = keys
        elif not row_keys.equals(keys):
            raise AssertionError("Saved shadow row alignment mismatch")
        probs = predictions[["p1_prob", "p2_prob"]].to_numpy()
        checks[f"saved_probabilities_{version}"] = bool(np.isfinite(probs).all() and ((probs >= 0) & (probs <= 1)).all() and predictions.model_version.eq(version).all())
        checks[f"pipeline_{version}"] = all(report["shadow"][version]["integrity"].values())
    for version in ("v1.0-recal", "v1.1"):
        candidate = report["shadow"][version]
        repeated = promotion_gate(report["shadow"]["v1.0"]["metrics"], candidate["metrics"], candidate["integrity"], candidate["gate"]["fa_cap"])
        checks[f"recomputed_gate_{version}"] = repeated == candidate["gate"]
    checks["rollback_restored_original"] = registry.get_active()["model_version"] == "v1.0" and report["decision"]["rollback_drill"]["restored_original_bytes"]
    registry.verify_audit()
    drill_path = store.path("rollback_drill_registry")
    if drill_path.exists():
        drill = ModelRegistry(drill_path)
        checks["drill_registry_restored_original"] = drill.get_active()["artifact_sha256"] == registry.get("v1.0")["artifact_sha256"]
    junit = ET.parse(store.path("pytest_results.xml")).getroot()
    suites = [junit] if junit.tag == "testsuite" else list(junit.iter("testsuite"))
    tests = sum(int(s.attrib.get("tests", 0)) for s in suites)
    failures = sum(int(s.attrib.get("failures", 0)) + int(s.attrib.get("errors", 0)) for s in suites)
    checks["pytest_passed"] = tests >= 21 and failures == 0
    outcome = {"passed": all(v is True for v in checks.values()),
               "pipeline_passed": all(v is True for k, v in checks.items() if k != "external_sources_accounted_for"),
               "external_preservation_passed": verification["external_paths_unchanged"],
               "acknowledged_concurrent_roots": list(accepted), "checks": checks,
               "pytest": {"tests": tests, "failures_or_errors": failures},
               "report_sha256": fingerprint(report), "saved_future_rows_per_model": len(row_keys)}
    store.write_json("package_verification.json", outcome)
    if not outcome["passed"]:
        raise AssertionError(f"Saved evidence checks failed: {checks}")
    return outcome
