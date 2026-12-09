"""Real HTTP tests against an isolated router process and copied registry state."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from urllib.request import build_opener

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "ml/scripts"))
from mlops.registry import ModelRegistry
from mlops.storage import fingerprint
from mlops.gate import promotion_gate
import run_mlops_bridge as bridge


@pytest.mark.parametrize("cap,fa", [(1.5, 1.0), (2.0, 1.68)])
def test_gate_revalidation_supports_both_operating_budgets(monkeypatch, cap, fa):
    """저장된 구형 예산은 유지하고 새 예산도 검증한다. 더 엄격한 환경 설정은 우선한다."""
    monkeypatch.syspath_prepend(str(ROOT / "api"))
    from app.routers.mlops import gate_for
    monkeypatch.delenv("MLOPS_FA_CAP", raising=False)
    metrics = {s: {"event_coverage_rate": .73, "f2": .56, "fa_per_tool_week": fa}
               for s in ("20_tools", "19_tools")}
    integrity = {"input": True, "probabilities": True, "determinism": True, "state_machine": True}
    candidate = {"metrics": metrics, "integrity": integrity,
                 "gate": promotion_gate(metrics, metrics, integrity, fa_cap=cap)}
    report = {"shadow": {"v1.0": {"metrics": metrics}, "candidate": candidate}}
    assert gate_for(report, "candidate")[1]
    monkeypatch.setenv("MLOPS_FA_CAP", "0.5")
    assert not gate_for(report, "candidate")[1]


@pytest.fixture(scope="session")
def source_state(tmp_path_factory):
    value = os.environ.get("MLOPS_TEST_SOURCE_STATE")
    if value:
        source = Path(value).resolve()
        assert (source / "registry/state.json").exists()
    else:
        # CI can run without the large real dataset; the live task uses its real copy.
        source = tmp_path_factory.mktemp("synthetic_source")
        artifact = source / "fixture_model"
        artifact.mkdir()
        (artifact / "model.txt").write_text("immutable fixture")
        r = ModelRegistry(source / "registry")
        active = {s: {"event_coverage_rate": .7, "f2": .63, "fa_per_tool_week": 1.0} for s in ("20_tools", "19_tools")}
        rejected = {s: {"event_coverage_rate": .5, "f2": .4, "fa_per_tool_week": .6} for s in active}
        integrity = {"input": True, "probabilities": True, "state_machine": True, "determinism": True}
        shadow = {}
        for version, metrics in (("v1.0", active), ("v1.0-recal", active), ("v1.1", rejected)):
            config = {"features": [f"feature_{i}" for i in range(18)], "version": version}
            r.register(version, artifact, config, fingerprint(config))
            shadow[version] = {"metrics": metrics, "integrity": integrity}
            if version != "v1.0":
                shadow[version]["gate"] = promotion_gate(active, metrics, integrity)
        r.activate("v1.0", bootstrap=True)
        (source / "rolling_demo_report.json").write_text(json.dumps({"shadow": shadow, "decision": {"active_after_rollback_drill": "v1.0"}}))
        (source / "drift_report.json").write_text(json.dumps({"fa_per_week": 1.2, "sensor_psi": {"sensor": .18}, "status": "warning", "maintenance_feedback": {}}))
        (source / "predictions").mkdir()
        (source / "predictions/operations_active.csv").write_text("checkpoint_time,window_age_minutes\n3600,10\n4200,60\n")
    before = bridge.file_hashes(source)
    yield source
    assert bridge.file_hashes(source) == before, "Frozen source was changed by HTTP tests"


@pytest.fixture(scope="session")
def server_python():
    executable = Path(os.environ.get("MLOPS_SERVER_PYTHON", sys.executable))
    assert executable.is_file(), "Configure MLOPS_SERVER_PYTHON with FastAPI/uvicorn installed"
    return executable


@pytest.fixture
def api(tmp_path, source_state, server_python):
    state = bridge.copy_state(source_state, tmp_path / "state")
    token = "api-test-control-token"
    process, url = bridge.api_process(server_python, source_state, state, tmp_path, {"MLOPS_CONTROL_TOKEN": token})
    client = SimpleNamespace(state=state, registry=ModelRegistry(state / "registry"), url=url, opener=build_opener(), headers={"X-MLOps-Token": token})
    try: yield client
    finally: bridge.stop_server(process)


def call(api, method, path, payload=None):
    return bridge.request(api.opener, method, api.url + path, payload, api.headers)


def test_kpi_contract_and_unknown_mtta(api):
    code, kpi = call(api, "GET", "/api/v1/ops/kpi")
    assert code == 200 and kpi["source"] == "live" and kpi["model_version"] == "v1.0"
    assert kpi["mtta_minutes"] is None and 0 <= kpi["fresh_ratio"] <= 1
    assert kpi["trigger_status"] in {"ok", "warning", "retrain_recommended"}
    assert kpi["snapshot_kind"] == "stored_operational_replay"


def test_model_list_real_gates_and_fingerprints(api):
    code, result = call(api, "GET", "/api/v1/models")
    assert code == 200 and result["active_version"] == "v1.0"
    models = {m["version"]: m for m in result["models"]}
    assert set(models) == {"v1.0", "v1.0-recal", "v1.1"}
    assert all(len(m["fingerprint"]) == 64 for m in models.values())
    assert models["v1.0-recal"]["can_activate"] is True
    assert models["v1.1"]["can_activate"] is False and models["v1.1"]["gate_verdict"] == "hold"


@pytest.mark.parametrize("noop,passed", [(True, True), (True, False), (False, True), (False, False)])
def test_recalibration_note_matches_actual_change_and_gate(api, noop, passed):
    """임계값 유지/변경과 승격 통과/보류를 혼동하지 않는 HTTP 설명을 확인한다."""
    path = api.state / "rolling_demo_report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["threshold_recalibration_noop"] = noop
    candidate = report["shadow"]["v1.0-recal"]
    if not passed:
        for metrics in candidate["metrics"].values():
            metrics["event_coverage_rate"] -= .01
    candidate["gate"] = promotion_gate(report["shadow"]["v1.0"]["metrics"], candidate["metrics"], candidate["integrity"])
    path.write_text(json.dumps(report), encoding="utf-8")
    code, result = call(api, "GET", "/api/v1/models")
    assert code == 200
    model = next(row for row in result["models"] if row["version"] == "v1.0-recal")
    expected = "같은 임계값" if noop else "임계값 재보정 적용"
    assert expected in model["note"]
    if not noop:
        assert "같은 임계값" not in model["note"]
    assert ("4대 승격 게이트 통과" if passed else "재현율 비퇴행 게이트 미충족으로 자동 보류") in model["note"]
    assert model["can_activate"] is passed


def test_rejected_retrain_is_audited_and_never_active(api):
    code, result = call(api, "POST", "/api/v1/models/v1.1/activate", {"reason": "test_gate_rejection"})
    assert code == 409 and result["detail"] == "promotion_gate_rejected"
    assert api.registry.get_active()["model_version"] == "v1.0"
    assert any(r["action"] == "promotion_rejected" and r["version"] == "v1.1" for r in api.registry.store.read_jsonl("audit_log.jsonl"))
    api.registry.verify_audit()


def test_approved_switch_and_one_click_rollback_restore_sha(api):
    before = api.registry.get_active()["artifact_sha256"]
    code, result = call(api, "POST", "/api/v1/models/v1.0-recal/activate", {"reason": "approved_switch"})
    assert code == 200 and result["action"] == "activate"
    assert api.registry.get_active()["model_version"] == "v1.0-recal"
    # Metrics from the older operational window are not invented for a new version.
    assert call(api, "GET", "/api/v1/ops/kpi")[1]["fa_per_tool_week"] is None
    code, result = call(api, "POST", "/api/v1/models/v1.0/activate", {"reason": "rollback"})
    assert code == 200 and result["action"] == "rollback"
    assert api.registry.get_active()["artifact_sha256"] == before
    api.registry.verify_audit()


def test_already_active_is_409(api):
    assert call(api, "POST", "/api/v1/models/v1.0/activate", {}) == (409, {"detail": "already_active"})


def test_missing_gate_fails_closed(api):
    p = api.state / "rolling_demo_report.json"
    report = json.loads(p.read_text(encoding="utf-8"))
    report["shadow"]["v1.0-recal"].pop("gate")
    p.write_text(json.dumps(report), encoding="utf-8")
    assert call(api, "POST", "/api/v1/models/v1.0-recal/activate", {})[0] == 409
    assert api.registry.get_active()["model_version"] == "v1.0"


def test_forged_passing_flag_cannot_override_failed_metrics(api):
    p = api.state / "rolling_demo_report.json"
    report = json.loads(p.read_text(encoding="utf-8"))
    report["shadow"]["v1.1"]["gate"] = report["shadow"]["v1.0-recal"]["gate"]
    p.write_text(json.dumps(report), encoding="utf-8")
    code, result = call(api, "POST", "/api/v1/models/v1.1/activate", {})
    assert code == 409 and result["detail"] == "promotion_gate_rejected"


def test_tampered_artifact_fails_integrity_before_activation(api):
    record = api.registry.get("v1.0-recal")
    artifact = next(p for p in Path(record["artifact_path"]).rglob("*") if p.is_file())
    artifact.write_bytes(artifact.read_bytes() + b"tamper")
    code, result = call(api, "POST", "/api/v1/models/v1.0-recal/activate", {})
    assert code == 503 and result["detail"] == "registry_integrity_failed"
    assert api.registry.get_active()["model_version"] == "v1.0"


def test_client_cannot_supply_gate_or_bootstrap(api):
    code, _ = call(api, "POST", "/api/v1/models/v1.1/activate", {"reason": "test", "gate": {"verdict": "promote"}, "bootstrap": True})
    assert code == 422
    assert api.registry.get_active()["model_version"] == "v1.0"


def test_unknown_and_invalid_versions_do_not_reach_filesystem(api):
    assert call(api, "POST", "/api/v1/models/unknown/activate", {})[0] == 409
    assert call(api, "POST", "/api/v1/models/" + "a" * 65 + "/activate", {})[0] == 422


def test_duplicate_activation_requests_are_serialized(api):
    def activate_once(_):
        return bridge.request(build_opener(), "POST", api.url + "/api/v1/models/v1.0-recal/activate", {}, api.headers)[0]
    with ThreadPoolExecutor(max_workers=2) as pool:
        codes = list(pool.map(activate_once, range(2)))
    assert sorted(codes) == [200, 409]
    assert api.registry.state()["previous"] == ["v1.0"]
    assert call(api, "POST", "/api/v1/models/v1.0/activate", {})[0] == 200


def test_registry_compare_and_swap_rejects_stale_state(api):
    gate = json.loads((api.state / "rolling_demo_report.json").read_text(encoding="utf-8"))["shadow"]["v1.0-recal"]["gate"]
    with pytest.raises(ValueError, match="registry_state_changed"):
        api.registry.activate("v1.0-recal", gate=gate, expected_active="stale-version")
    assert api.registry.get_active()["model_version"] == "v1.0"


def test_tampered_audit_chain_cannot_activate(api):
    path = api.state / "registry/audit_log.jsonl"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('"register"', '"changed"', 1), encoding="utf-8")
    code, data = call(api, "POST", "/api/v1/models/v1.0-recal/activate", {})
    assert code == 503 and data["detail"] == "registry_integrity_failed"
    assert json.loads((api.state / "registry/state.json").read_text())["active"] == "v1.0"


def test_frozen_directory_write_guard(tmp_path, source_state, server_python):
    state = bridge.copy_state(source_state, tmp_path / "state")
    port = bridge.free_port()
    env = bridge.base_env(state, state)
    env["MLOPS_CONTROL_TOKEN"] = "frozen-guard-test"
    process = bridge.start_server(server_python, "app.mlops_demo:app", ROOT / "api", port, env, tmp_path / "guard.log")
    url = f"http://127.0.0.1:{port}"
    before = bridge.file_hashes(state)
    try:
        bridge.wait_http(url + "/api/v1/models", process)
        code, data = bridge.request(build_opener(), "POST", url + "/api/v1/models/v1.0-recal/activate", {}, {"X-MLOps-Token": "frozen-guard-test"})
        assert code == 409 and data["detail"] == "frozen_state_read_only"
        assert bridge.file_hashes(state) == before
    finally:
        bridge.stop_server(process)


@pytest.mark.parametrize("enabled", [None, "0", "false", "unexpected"])
def test_control_is_disabled_without_explicit_opt_in(tmp_path, source_state, server_python, enabled):
    state = bridge.copy_state(source_state, tmp_path / "state")
    process, url = bridge.api_process(server_python, source_state, state, tmp_path,
                                     {"MLOPS_CONTROL_ENABLED": enabled, "MLOPS_CONTROL_TOKEN": None})
    before = bridge.file_hashes(state)
    try:
        assert bridge.request(build_opener(), "GET", url + "/api/v1/models")[0] == 200
        assert bridge.request(build_opener(), "GET", url + "/api/v1/ops/kpi")[0] == 200
        assert bridge.request(build_opener(), "POST", url + "/api/v1/models/v1.0-recal/activate", {}) == (403, {"detail": "mlops_control_disabled"})
        assert bridge.file_hashes(state) == before
    finally:
        bridge.stop_server(process)


def test_control_token_missing_wrong_and_valid(tmp_path, source_state, server_python):
    state = bridge.copy_state(source_state, tmp_path / "state")
    process, url = bridge.api_process(server_python, source_state, state, tmp_path,
                                     {"MLOPS_CONTROL_ENABLED": "true", "MLOPS_CONTROL_TOKEN": "expected-test-secret"})
    try:
        path = url + "/api/v1/models/v1.0-recal/activate"
        for headers in ({}, {"X-MLOps-Token": "wrong"}):
            assert bridge.request(build_opener(), "POST", path, {}, headers) == (403, {"detail": "invalid_control_token"})
        assert ModelRegistry(state / "registry").get_active()["model_version"] == "v1.0"
        code, result = bridge.request(build_opener(), "POST", path, {}, {"X-MLOps-Token": "expected-test-secret"})
        assert code == 200 and result["active_version"] == "v1.0-recal"
    finally:
        bridge.stop_server(process)


def test_public_registry_views_are_verified_independent_copies(api):
    state = api.registry.state()
    state["active"] = "changed"
    entries = api.registry.audit_entries()
    entries[0]["action"] = "changed"
    assert api.registry.state()["active"] == "v1.0"
    api.registry.verify_audit()
