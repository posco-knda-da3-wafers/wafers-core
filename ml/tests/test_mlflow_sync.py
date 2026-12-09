"""Tests for the optional read-only MLflow tracking mirror."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

from mlops.gate import promotion_gate  # noqa: E402
from mlops.mlflow_sync import sync_state_to_mlflow  # noqa: E402
from mlops.registry import ModelRegistry  # noqa: E402
from mlops.storage import fingerprint, tree_sha  # noqa: E402

mlflow = pytest.importorskip("mlflow")
from mlflow.tracking import MlflowClient  # noqa: E402


def _make_fixture_state(root: Path, horizons=(6, 24)) -> Path:
    artifact = root / "fixture_model"
    artifact.mkdir(parents=True)
    (artifact / "final_ensemble_manifest.json").write_text(json.dumps({"model_name": "cooling_early_warning"}), encoding="utf-8")
    (artifact / f"p1_{horizons[0]}h_lgb_fold1.txt").write_text("fixture", encoding="utf-8")

    registry = ModelRegistry(root / "registry")
    active_m = {
        "20_tools": {"event_coverage_rate": 0.6354, "f2": 0.575, "fa_per_tool_week": 0.9058, "dispatch_hit_rate": 0.4167, "missed": 35},
        "19_tools": {"event_coverage_rate": 0.5570, "f2": 0.5123, "fa_per_tool_week": 0.8204, "dispatch_hit_rate": 0.3880, "missed": 35},
    }
    rejected_m = {
        "20_tools": {"event_coverage_rate": 0.5312, "f2": 0.5135, "fa_per_tool_week": 0.5544, "dispatch_hit_rate": 0.4528, "missed": 45},
        "19_tools": {"event_coverage_rate": 0.4304, "f2": 0.4277, "fa_per_tool_week": 0.4520, "dispatch_hit_rate": 0.4174, "missed": 45},
    }
    integrity = {"input": True, "probabilities": True, "state_machine": True, "determinism": True}
    shadow = {}
    initial = [0.081336, 0.127950] if horizons == (3, 12) else [0.180233, 0.273669]
    recalibrated = [v + .01 for v in initial] if horizons == (3, 12) else initial
    for version, metrics, thresholds in (
        ("v1.0", active_m, initial),
        ("v1.0-recal", active_m, recalibrated),
        ("v1.1", rejected_m, [0.234794, 0.344624]),
    ):
        cfg = {
            "model_name": "cooling_early_warning",
            "features": [f"f_{i}" for i in range(18)],
            "thresholds": thresholds,
            "alarm": {"cooldown_hours": 12, "debounce_steps": 2, "escalation": True},
            "fold_weights": [0.25, 0.35, 0.4],
            "split_spec": {"calibration": [0.55, 0.7], "fold_train_end": [0.4, 0.475, 0.55]},
            "version_tag": version,
        }
        if horizons == (3, 12):
            cfg["horizons_hours"] = list(horizons)
        registry.register(version, artifact, cfg, fingerprint(cfg))
        shadow[version] = {"metrics": metrics, "integrity": integrity, "thresholds": thresholds}
        if version != "v1.0":
            shadow[version]["gate"] = promotion_gate(active_m, metrics, integrity)

    registry.activate("v1.0", bootstrap=True)
    (root / "rolling_demo_report.json").write_text(
        json.dumps(
            {
                "operational_scope": {"operations": [0.7, 0.8], "future": [0.8, 1.0]},
                "decision": {"active_after_rollback_drill": "v1.0"},
                "shadow": shadow,
                "threshold_recalibration_noop": horizons == (6, 24),
            }
        ),
        encoding="utf-8",
    )
    (root / "drift_report.json").write_text(
        json.dumps(
            {
                "status": "warning",
                "fa_per_week": 1.3718,
                "dispatches_per_day": 4.73,
                "valid_record_ratio": 1.0,
                "sensor_psi": {"FLOWCOOLPRESSURE__drift_vs_post_reset": 0.1892},
            }
        ),
        encoding="utf-8",
    )
    (root / "rolling_demo_summary.md").write_text("# summary\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("horizons", [(6, 24), (3, 12)])
def test_mlflow_sync_is_read_only_idempotent_and_registers_aliases(tmp_path: Path, horizons) -> None:
    state_dir = _make_fixture_state(tmp_path / "state", horizons)
    mlflow_dir = tmp_path / "mlflow_store"
    before = tree_sha(state_dir)

    first = sync_state_to_mlflow(
        state_dir=state_dir,
        mlflow_dir=mlflow_dir,
        experiment_name="test-wafers-mlops",
        registered_model_name="test-wafers-model",
    )
    assert tree_sha(state_dir) == before, "MLflow sync must never modify source state_dir"
    assert [r["version"] for r in first["runs"]] == ["v1.0", "v1.0-recal", "v1.1"]
    assert all(r["action"] == "logged" for r in first["runs"])

    client = MlflowClient(tracking_uri=first["tracking_uri"])
    runs = {r.info.run_name: r for r in client.search_runs([first["experiment_id"]])}
    assert set(runs) == {"v1.0", "v1.0-recal", "v1.1"}
    assert runs["v1.0"].data.metrics["eval_20_recall"] == pytest.approx(0.6354)
    assert runs["v1.0"].data.metrics["ops_max_psi"] == pytest.approx(0.1892)
    assert "ops_max_psi" not in runs["v1.1"].data.metrics
    assert runs["v1.1"].data.metrics["gate_passed"] == 0.0
    assert runs["v1.0-recal"].data.metrics["gate_passed"] == 1.0
    label = "73.1%" if horizons == (3, 12) else "70.3%"
    count = "12h 관측 171건" if horizons == (3, 12) else "24h 관측 175건"
    assert label in runs["v1.0"].data.tags["wafers.eval_scope"]
    assert count in runs["v1.0"].data.tags["mlflow.note.content"]
    if horizons == (3, 12):
        assert "임계값 재보정 적용" in runs["v1.0-recal"].data.tags["mlflow.note.content"]
        assert "기존과 같은 임계값" not in runs["v1.0-recal"].data.tags["mlflow.note.content"]

    # Registered model aliases match active / approved / rejected states.
    active_mv = client.get_model_version_by_alias("test-wafers-model", "active")
    assert active_mv.tags["wafers.model_version"] == "v1.0"
    rejected_mv = client.get_model_version_by_alias("test-wafers-model", "rejected-candidate")
    assert rejected_mv.tags["wafers.model_version"] == "v1.1"

    # Second run is idempotent (no duplicate runs or model versions).
    second = sync_state_to_mlflow(
        state_dir=state_dir,
        mlflow_dir=mlflow_dir,
        experiment_name="test-wafers-mlops",
        registered_model_name="test-wafers-model",
    )
    assert all(r["action"] == "skipped_existing" for r in second["runs"])
    assert len(client.search_runs([first["experiment_id"]])) == 3
    assert len(client.search_model_versions("name = 'test-wafers-model'")) == 3
    assert label in client.get_run(runs["v1.0"].info.run_id).data.tags["wafers.eval_scope"]
    assert tree_sha(state_dir) == before
