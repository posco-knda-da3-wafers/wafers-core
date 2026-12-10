import json
import numpy as np
import pandas as pd
import pytest
from mlops.storage import FileStorageAdapter, PostgresStorageAdapter, fingerprint
from mlops.registry import ModelRegistry
from mlops.validate_input import validate_input
from mlops.monitor import make_reference, monitor_drift
from mlops.gate import promotion_gate
from mlops.recalibrate import recalibrate_thresholds
from mlops.evaluation import alarm_run, integrated_fa, state_machine_equivalence
from mlops.pipeline import read_tool, alignment_check
from mlops.runtime.config import CORE_REQUIRED_RAW_COLUMNS, CORE_FEATURES
from mlops.runtime.alarm import AlarmState, OperationalAlarmStateMachine


def stream(n=3000):
    f = pd.DataFrame({"tool": ["01M01"] * n, "checkpoint_time": np.arange(n) * 600,
                      "window_age_minutes": np.ones(n), "hours_to_cooling_loss": np.full(n, 1000.)})
    rng = np.random.default_rng(42)
    preds = {"p1_prob": rng.uniform(.01, .9, n), "p2_prob": rng.uniform(.01, .9, n)}
    return f, preds


def baseline_metrics():
    return {s: {"event_coverage_rate": .7, "f2": .63, "fa_per_tool_week": 1.0} for s in ("20_tools", "19_tools")}


def test_storage_paths_roundtrip_and_db_is_explicit(tmp_path):
    s = FileStorageAdapter(tmp_path)
    s.write_json("x/a.json", {"a": 1})
    assert s.read_json("x/a.json") == {"a": 1}
    s.append_jsonl("events.jsonl", {"n": 1})
    s.write_csv("data.csv", [{"a": 2}])
    assert s.read_csv("data.csv") == [{"a": "2"}]
    assert s.read_jsonl("events.jsonl") == [{"n": 1}]
    with pytest.raises(ValueError): s.path("../outside")
    with pytest.raises(NotImplementedError): PostgresStorageAdapter().read_json("x")


def test_postgres_registry_mapping_keeps_core_required_fields():
    cfg = {"model_name": "cooling_early_warning", "features": list(CORE_FEATURES), "thresholds": [.2, .3],
           "alarm": {"debounce_steps": 2, "cooldown_hours": 12, "escalation": True}, "fold_weights": [.25, .35, .4],
           "family_weights": {"6": {"lgb": 1.}, "24": {"lgb": 1.}}, "locked_trees": {}, "split_spec": {}}
    row = PostgresStorageAdapter.registry_row({"model_version": "v1", "config": cfg, "config_fingerprint": fingerprint(cfg), "artifact_uri": "models/v1"})
    assert len(row["features_json"]) == 18 and row["p1_escalation_enabled"] is True
    assert row["is_active"] is False


@pytest.mark.parametrize("windows", [(3, 12), (6, 24)])
def test_manifest_track_loading_and_registry_mapping(tmp_path, monkeypatch, windows):
    """새 구간과 기존 구간 모두 실제 트랙 키·임계값으로 예측하고 DB 메타데이터를 만든다."""
    from types import SimpleNamespace
    from mlops.runtime import model as runtime_model
    from mlops.pipeline import public_config, set_thresholds

    files = {f"p{i}_{w}h": {f: [f"p{i}_{w}h_{f}"] for f in runtime_model.FAMILIES}
             for i, w in enumerate(windows, 1)}
    manifest = {"features": list(CORE_FEATURES), "fold_weights": [1.], "model_files": files,
                "thresholds": {"thr_p1_cal_0p8_fa_wk": .2, "thr_p2_cal_1p5_fa_wk": .3}}
    for i, w in enumerate(windows, 1):
        manifest[f"fam_weights_p{i}_{w}h"] = dict.fromkeys(runtime_model.FAMILIES, 1.)
        manifest[f"locked_trees_p{i}_{w}h"] = dict.fromkeys(runtime_model.FAMILIES, 25)
    if windows == (3, 12):
        manifest["horizons_hours"] = list(windows)
        manifest["thresholds"].update(thr_p1=.081336, thr_p2=.127950)
    store = FileStorageAdapter(tmp_path)
    store.write_json("final_ensemble_manifest.json", manifest)
    monkeypatch.setattr(runtime_model, "load_native_model", lambda family, path: SimpleNamespace(
        predict_proba=lambda x: np.full(len(x), .25 if path.name.startswith("p1_") else .75)))
    model = runtime_model.COREEnsembleModel.load(tmp_path)
    assert model.horizons == windows
    assert model.thr_p1 == (.081336 if windows == (3, 12) else .2)
    result = model.predict_proba([np.zeros((2, 18), dtype=np.float32)])
    np.testing.assert_allclose(result["p1_prob"], .25)
    np.testing.assert_allclose(result["p2_prob"], .75)
    config = public_config(manifest, [])
    assert ("horizons_hours" in config) == (windows == (3, 12))
    row = PostgresStorageAdapter.registry_row({"model_version": "test", "config": config,
          "config_fingerprint": fingerprint(config), "artifact_uri": "models/test"})
    assert row["fam_weights_p1_json"] == manifest[f"fam_weights_p1_{windows[0]}h"]
    assert row["fam_weights_p2_json"] == manifest[f"fam_weights_p2_{windows[1]}h"]
    set_thresholds(tmp_path, (.11, .22))
    updated = store.read_json("final_ensemble_manifest.json")["thresholds"]
    assert updated["thr_p1"] == updated["thr_p1_cal_0p8_fa_wk"] == .11
    assert updated["thr_p2"] == updated["thr_p2_cal_1p5_fa_wk"] == .22
    manifest["horizons_hours"] = [1, 2]
    store.write_json("final_ensemble_manifest.json", manifest)
    with pytest.raises(ValueError, match="horizons"):
        runtime_model.COREEnsembleModel.load(tmp_path)


def test_checkpoint_grid_preserves_legacy_prediction_boundary():
    """예측 구간만 바꿔도 센서 이력 24시간과 기존 모델의 관측 종료 경계는 유지한다."""
    from mlops.runtime.data import build_checkpoint_times
    rows = np.array([0., 100 * 3600.])
    new = build_checkpoint_times(rows, np.array([]))
    old = build_checkpoint_times(rows, np.array([]), label_window_hours=24)
    assert new[0] == old[0] == 24 * 3600
    assert new[-1] - old[-1] == 12 * 3600


@pytest.mark.parametrize("nested", [True, False])
def test_demo_smoke_test_path_supports_repository_and_portable_layout(tmp_path, nested):
    from mlops.demo import smoke_test_path
    module = tmp_path / "ml/mlops/demo.py"
    expected = tmp_path / ("ml/tests/test_mlops_smoke.py" if nested else "tests/test_mlops_smoke.py")
    expected.parent.mkdir(parents=True)
    expected.touch()
    assert smoke_test_path(module) == expected


@pytest.mark.parametrize("windows,recall,f2,fa,count", [((3, 12), .731, .562, 1.68, 171), ((6, 24), .703, .629, 1.07, 175)])
def test_offline_benchmark_and_summary_are_horizon_aware(windows, recall, f2, fa, count):
    from mlops.policy import offline_benchmark, benchmark_for_report, benchmark_label
    from mlops.demo import summary
    benchmark = offline_benchmark(windows)
    assert (benchmark["recall"], benchmark["f2"], benchmark["fa_per_week"], benchmark["observable_events"]) == (recall, f2, fa, count)
    assert benchmark_for_report({"shadow": {"v1.0": {"metrics": {"20_tools": {"eval_window_h": windows[1]}}}}}) == benchmark
    report = {"benchmark_scope": benchmark, "shadow": {}, "drift": {"status": "warning"},
              "decision": {"gate_verdict": "hold", "rollback_drill": {}, "active_after_rollback_drill": "v1.0"},
              "verification": {"external_paths_unchanged": True}}
    text = summary(report)
    assert benchmark_label(benchmark) in text and f"{windows[1]}h 관측 {count}건" in text


def registry_fixture(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.txt").write_text("valid native fixture bytes")
    registry = ModelRegistry(tmp_path / "registry")
    cfg = {"features": ["x"], "thresholds": [.2, .3]}
    registry.register("v1.0", source, cfg, fingerprint(cfg))
    registry.activate("v1.0", bootstrap=True)
    return registry, source, cfg


def test_registry_gate_rollback_hash_chain(tmp_path):
    r, source, cfg = registry_fixture(tmp_path)
    with pytest.raises(ValueError): r.register("bad", source, cfg, "0" * 64)
    cfg2 = {**cfg, "thresholds": [.3, .4]}
    r.register("v1.1", source, cfg2, fingerprint(cfg2))
    r.set_shadow("v1.1")
    assert not r.activate("v1.1", {"verdict": "hold", "checks": {}})
    assert r.get_active()["model_version"] == "v1.0"
    gate = promotion_gate(baseline_metrics(), baseline_metrics(), {"all": True})
    assert r.activate("v1.1", gate)
    assert r.rollback()["model_version"] == "v1.0"
    assert len(r.verify_audit()) == 64
    with pytest.raises(ValueError): r.register("v1.0", source, cfg, fingerprint(cfg))
    with pytest.raises(ValueError): r.activate("v1.1", bootstrap=True)


def test_registry_detects_artifact_and_audit_tampering(tmp_path):
    r, _, _ = registry_fixture(tmp_path)
    path = r.store.path("versions/v1.0/artifacts/model.txt")
    original = path.read_bytes()
    path.write_bytes(b"modified")
    with pytest.raises(ValueError): r.get_active()
    path.write_bytes(original)
    log = r.store.path("audit_log.jsonl")
    log.write_text(log.read_text().replace('"bootstrap"', '"tampered"'))
    with pytest.raises(ValueError): r.verify_audit()


def test_registry_state_cannot_bypass_audited_transitions(tmp_path):
    r, _, _ = registry_fixture(tmp_path)
    r.store.write_json("state.json", {"active": None, "shadow": [], "previous": []})
    with pytest.raises(ValueError): r.get_active()


@pytest.mark.parametrize("failure", ["fa", "20", "19", "integrity", "undefined"])
def test_each_promotion_check_fails_closed(failure):
    active, candidate = baseline_metrics(), baseline_metrics()
    integrity = {"input": True, "probability": True, "determinism": True, "state_machine": True}
    if failure == "fa": candidate["20_tools"]["fa_per_tool_week"] = 1.51
    if failure == "20": candidate["20_tools"]["event_coverage_rate"] = .69
    if failure == "19": candidate["19_tools"]["f2"] = .62
    if failure == "integrity": integrity["determinism"] = False
    if failure == "undefined": candidate["19_tools"]["f2"] = float("nan")
    assert promotion_gate(active, candidate, integrity, fa_cap=1.5)["verdict"] == "hold"


def test_quality_structural_nan_infinity_and_order(tmp_path):
    f, _ = stream(10)
    f["structural_history"] = np.nan
    assert validate_input(f, list(f), critical_columns=["tool", "checkpoint_time"])["decision"] == "pass"
    f.loc[2, "checkpoint_time"] = -1
    assert validate_input(f, list(f))["decision"] == "hold"
    f, _ = stream(10)
    f.loc[0, "window_age_minutes"] = np.inf
    report = validate_input(f, list(f), audit_path=tmp_path / "audit.json")
    assert report["decision"] == "hold" and (tmp_path / "audit.json").exists()
    assert validate_input(f, ["missing"])["decision"] == "hold"
    f, _ = stream(10)
    f.loc[:5, "window_age_minutes"] = np.nan
    assert validate_input(f, list(f))["decision"] == "hold"


def test_drift_detects_real_distribution_shift_without_labels():
    rng = np.random.default_rng(1)
    ref = make_reference(pd.DataFrame({"sensor": rng.normal(size=10000)}), ["sensor"])
    same = monitor_drift(pd.DataFrame({"sensor": rng.normal(size=10000)}), ref, {}, 1.)
    shifted = monitor_drift(pd.DataFrame({"sensor": rng.normal(4, 1, 10000)}), ref, {}, 1.)
    assert same["status"] == "ok"
    assert shifted["status"] == "retrain_recommended"
    assert shifted["sensor_psi"]["sensor"] > .25


@pytest.mark.parametrize("history,events,current_fa,expected", [
    ([1.6, 1.8], [], 1.8, "warning"),
    ([1.6, 1.8, 1.7], [], 1.7, "retrain_recommended"),
    ([1.6, 1.0, 1.7], [], 1.7, "warning"),
    ([], ["component_replacement"], 0., "retrain_recommended"),
    ([], [], 0., "ok"),
])
def test_time_and_trigger_retraining_policy(history, events, current_fa, expected):
    report = monitor_drift(pd.DataFrame(), {}, {"fa_per_tool_week": current_fa}, 1., weekly_fa_history=history, operational_events=events)
    assert report["status"] == expected
    assert report["operational_policy"]["periodic_full_retraining"]["cadence"] == "1 to 3 months"


def test_recalibration_respects_integrated_not_separate_budgets():
    f, preds = stream()
    result = recalibrate_thresholds(f, preds, fa_cap=1.5)
    assert result["decision"] == "candidate"
    actual = integrated_fa(f, alarm_run(f, preds, result["thresholds"]))
    assert actual["fa_per_tool_week"] <= 1.5
    assert actual["false_positives"] == result["false_positives"]
    assert result == recalibrate_thresholds(f, preds, fa_cap=1.5)


def test_alarm_batch_incremental_debounce_suppression_escalation_idempotency():
    f, _ = stream(1000)
    p1 = np.zeros(len(f)); p2 = np.zeros(len(f))
    p2[1:8] = .9; p1[6:20] = .9; p1[200:210] = .9
    p = {"p1_prob": p1, "p2_prob": p2}
    assert state_machine_equivalence(f, p, (.5, .5))
    state = alarm_run(f, p, (.5, .5))
    assert "P1_escalation" in state["dispatches_df"].kind.tolist()
    m = OperationalAlarmStateMachine(.5, .5)
    st, _ = m.step(AlarmState(tool="01M01"), 600, .9, .9, True)
    same, event = m.step(st, 600, .9, .9, True)
    assert same == st and event is None


def test_read_barrier_filters_sensor_and_fault_rows(tmp_path):
    times = np.array([1, 7999, 9000])
    raw = {c: np.ones(3) for c in CORE_REQUIRED_RAW_COLUMNS}
    raw.update({"time": times, "Tool": ["01M01"] * 3})
    pd.DataFrame(raw).to_parquet(tmp_path / "01M01.parquet", index=False)
    pd.DataFrame({"time": [7990, 9001], "Tool": ["01M01"] * 2, "fault_type": ["pressure_low"] * 2}).to_parquet(tmp_path / "faults.parquet", index=False)
    audit = []
    frame, events = read_tool(tmp_path, "01M01", (0, 10000), .8, audit)
    assert frame.time.max() == 7999 and events.event_time.max() == 7990
    assert audit[0]["max_loaded_time"] < audit[0]["cut_time"]


def test_fold_alignment_rejects_shuffled_or_changed_labels():
    f, _ = stream(10)
    assert alignment_check([f, f.copy(), f.copy()])
    other = f.copy(); other.loc[0, "hours_to_cooling_loss"] = 2
    with pytest.raises(AssertionError): alignment_check([f, other, f])


def test_large_integer_parquet_filter_does_not_coerce_to_float32(tmp_path):
    from mlops.pipeline import read_cached_folds
    f = pd.DataFrame({"tool": ["01M01"] * 3, "checkpoint_time": np.array([19350000, 28000000, 28000001], dtype=np.int64),
                      "hours_to_cooling_loss": [1000., 1000., 1000.]})
    (tmp_path / "cache").mkdir()
    for i in range(3): f.to_parquet(tmp_path / f"cache/test_fold{i+1}.parquet", index=False)
    (tmp_path / "manifest.json").write_text(json.dumps({"01M01": {"time_min": 0, "time_max": 40000001}}))
    folds = read_cached_folds(tmp_path, "test", tmp_path, 0., .70, purge=0)
    assert folds[0].checkpoint_time.tolist() == [19350000, 28000000]


def test_event_recall_f2_and_integrated_fa_for_known_dispatch():
    from mlops.evaluation import evaluate
    f, p = stream(1000)
    remaining = 24. - f.checkpoint_time.to_numpy() / 3600
    f["hours_to_cooling_loss"] = np.where(remaining > 0, remaining, np.nan)
    f["hours_to_onset_cooling_loss"] = f.hours_to_cooling_loss
    f["hours_to_pressure_low"] = f.hours_to_cooling_loss
    f["hours_to_leak"] = np.nan
    p["p1_prob"][:] = 0
    p["p2_prob"][:] = 0
    p["p2_prob"][(f.checkpoint_time >= 20 * 3600) & (f.checkpoint_time < 21 * 3600)] = .9
    metrics, _, _ = evaluate(f, p, (.5, .5))
    assert metrics["20_tools"]["observable_events"] == 1
    assert metrics["20_tools"]["event_coverage_rate"] == 1.
    assert metrics["20_tools"]["f2"] == 1.
    assert metrics["20_tools"]["fa_per_tool_week"] == 0.


def test_native_fixed_learners_deterministic_and_three_fold_contract():
    from mlops.runtime.model import fit_gbdt_unweighted, wrap_fitted_model, COREEnsembleModel
    rng = np.random.default_rng(4)
    n = 1800
    f, _ = stream(n)
    for c in CORE_FEATURES: f[c] = rng.normal(size=n).astype(np.float32)
    f["hours_to_cooling_loss"] = np.where(np.arange(n) % 17 < 3, 1., 1000.)
    families = {}
    for family in ("lgb", "xgb", "cat"):
        trained = fit_gbdt_unweighted(family, f, None, fixed_trees=25)
        wrapped = wrap_fitted_model(family, trained)
        p = wrapped.predict_proba(f[list(CORE_FEATURES)].to_numpy())
        assert np.array_equal(p, wrapped.predict_proba(f[list(CORE_FEATURES)].to_numpy()))
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        families[family] = [wrapped] * 3
    m = COREEnsembleModel(list(CORE_FEATURES), {6: families, 24: families}, {6: {k: 1/3 for k in families}, 24: {k: 1/3 for k in families}})
    assert np.isfinite(m.predict_proba([f, f, f])["p2_prob"]).all()
    with pytest.raises(ValueError): m.predict_proba(f)


def test_feature_pipeline_future_sensor_and_fault_invariance():
    from mlops.runtime.features import FeaturePreprocessor, compute_core_features_for_tool
    from mlops.runtime.data import load_fault_events
    rng = np.random.default_rng(8)
    times = np.arange(0, 150 * 3600, 60)
    raw = {c: rng.normal(size=len(times)) for c in CORE_REQUIRED_RAW_COLUMNS}
    raw.update({"time": times, "Tool": ["01M01"] * len(times), "recipe": np.ones(len(times), dtype=int),
                "recipe_step": np.ones(len(times), dtype=int), "FIXTURESHUTTERPOSITION": np.ones(len(times))})
    for c in ("ETCHSOURCEUSAGE", "ETCHAUXSOURCETIMER", "ETCHAUX2SOURCETIMER"):
        raw[c] = np.arange(len(times), dtype=float)
    full = pd.DataFrame(raw)
    prefix = full.loc[full.time < 70 * 3600].copy()
    fault = pd.DataFrame({"time": [100 * 3600], "Tool": ["01M01"], "fault_type": ["pressure_low"]})
    events = load_fault_events("01M01", full.time.to_numpy(dtype=float), faults_df=fault)
    empty = events.iloc[:0].copy()
    pp = FeaturePreprocessor(min_regime_rows=10)
    pp.fit_tool("01M01", prefix, np.array([], dtype=float), 24 * 3600)
    pp.fit_pm_baseline("01M01", prefix, 24 * 3600)
    cp = np.array([30 * 3600, 50 * 3600], dtype=float)
    before = compute_core_features_for_tool("01M01", prefix, empty, pp, checkpoint_times=cp)
    after = compute_core_features_for_tool("01M01", full, events, pp, checkpoint_times=cp)
    pd.testing.assert_frame_equal(before, after)


def test_frozen_artifact_change_blocks_future_reads(tmp_path, monkeypatch):
    import mlops.pipeline as pipeline
    model = tmp_path / "models"
    model.mkdir()
    (model / "native.txt").write_text("changed bytes")
    store = FileStorageAdapter(tmp_path / "state")
    store.write_json("freeze_before_future.json", {"artifacts": {"active": {"native.txt": "0" * 64}}})
    def forbidden_read(*args, **kwargs):
        raise AssertionError("Future stream must not open after an integrity failure")
    monkeypatch.setattr(pipeline, "read_tool", forbidden_read)
    with pytest.raises(ValueError, match="Frozen model"):
        pipeline.prepare_future(tmp_path / "data", {"active": model}, tmp_path / "state")


def test_preservation_alert_keeps_reports_and_never_reverts_external_changes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import mlops.demo as demo
    from mlops.storage import tree_sha
    registry_fixture(tmp_path)
    store = FileStorageAdapter(tmp_path)
    protected = tmp_path / "external_fixture"
    protected.mkdir()
    (protected / "user.txt").write_text("before")
    store.write_json("source_preservation_before.json", {str(protected): tree_sha(protected)})
    (protected / "user.txt").write_text("concurrent change")
    frozen = {}
    for name, folder in (("active", "seed"), ("recal", "recalibrated"), ("retrained", "candidate")):
        root = tmp_path / folder
        root.mkdir()
        (root / "model.txt").write_text("frozen")
        frozen[name] = tree_sha(root)
    store.write_json("freeze_before_future.json", {"artifacts": frozen})
    store.write_json("shadow_comparison.json", {"v1.0": {"thresholds": [.2, .3]}, "v1.0-recal": {"thresholds": [.2, .3]}})
    store.write_json("promotion_and_rollback.json", {"audit_chain_verified": True})
    store.write_json("preregistration.json", {"fixed_offline_benchmark": {}})
    store.write_json("fit_isolation_audit.json", {})
    store.write_json("future_read_audit.json", {})
    store.write_json("drift_report.json", {})
    monkeypatch.setattr(demo, "summary", lambda report: "retained result")
    with pytest.raises(AssertionError, match="Integrity alert"):
        demo.finalize_saved(SimpleNamespace(state_dir=tmp_path))
    assert store.read_json("rolling_demo_report.json")["verification"]["external_paths_unchanged"] is False
    assert (protected / "user.txt").read_text() == "concurrent change"
    accepted = demo.finalize_saved(SimpleNamespace(state_dir=tmp_path, models_dir=tmp_path / "source", acknowledge_concurrent_dir=[protected], acknowledgement_note="Operator confirmed independent UI fixture change"))
    assert accepted["completion_status"] == "completed_with_acknowledged_concurrent_changes"
    assert accepted["verification"]["external_paths_unchanged"] is False
    (protected / "user.txt").write_text("another unreviewed change")
    with pytest.raises(AssertionError, match="Integrity alert"):
        demo.finalize_saved(SimpleNamespace(state_dir=tmp_path))
