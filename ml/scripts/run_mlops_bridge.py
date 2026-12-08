"""Start an isolated file-backed API/dashboard demo, or run its HTTP smoke test."""
from __future__ import annotations

import argparse
import csv
import hashlib
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPCookieProcessor, urlopen

REPO = Path(__file__).resolve().parents[2]


def file_hashes(root):
    root = Path(root)
    result = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file(): continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            for b in iter(lambda: f.read(1048576), b""):
                h.update(b)
        result[p.relative_to(root).as_posix()] = h.hexdigest()
    return result


def copy_state(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("The writable copy must be separate from the frozen source")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Choose a new empty writable state folder")
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source / "registry", destination / "registry")
    for name in ("drift_report.json", "rolling_demo_report.json"):
        shutil.copyfile(source / name, destination / name)
    (destination / "predictions").mkdir()
    observations = source / "predictions/operations_active.csv"
    if observations.is_file():
        shutil.copyfile(observations, destination / "predictions/operations_active.csv")
    return destination


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(python, app, app_dir, port, env, log_path):
    log = Path(log_path).open("wb")
    process = subprocess.Popen([str(python), "-B", "-m", "uvicorn", app, "--app-dir", str(app_dir), "--host", "127.0.0.1", "--port", str(port), "--no-access-log"],
                               env=env, stdout=log, stderr=subprocess.STDOUT,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    process._bridge_log = log
    return process


def stop_server(process):
    if process is None: return
    if process.poll() is None:
        process.terminate()
        try: process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait(timeout=5)
    process._bridge_log.close()


def wait_http(url, process):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Server stopped; inspect its run log")
        try:
            with urlopen(url, timeout=1) as response:
                if response.status < 500: return
        except HTTPError as e:
            if e.code < 500: return
        except (OSError, URLError): pass
        time.sleep(.1)
    raise RuntimeError("Local HTTP startup timeout")


def request(opener, method, url, payload=None, headers=None):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(url, data=body, method=method, headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with opener.open(req, timeout=10) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def base_env(source, state):
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", MLOPS_STATE_DIR=str(state), MLOPS_FROZEN_STATE_DIR=str(source), MLOPS_CONTROL_ENABLED="1")
    return env


def api_process(python, source, state, run_dir, control_env=None):
    port = free_port()
    env = base_env(source, state)
    for key, value in (control_env or {}).items():
        if value is None: env.pop(key, None)
        else: env[key] = value
    process = start_server(python, "app.mlops_demo:app", REPO / "api", port, env, Path(run_dir) / "core.log")
    url = f"http://127.0.0.1:{port}"
    try: wait_http(url + "/api/v1/models", process)
    except BaseException:
        stop_server(process); raise
    return process, url


def dashboard_process(python, workspace, core_url, run_dir):
    password = secrets.token_urlsafe(18)
    password_hash = subprocess.check_output([str(python), "-B", "-c", "import sys; from pwdlib import PasswordHash; print(PasswordHash.recommended().hash(sys.stdin.read()))"], input=password, text=True).strip()
    env = os.environ.copy()
    for key in ("WAFERS_ROLE_ADMIN_ID", "WAFERS_ROLE_ADMIN_HASH"):
        env.pop(key, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", WAFERS_CORE_API=core_url, WAFERS_DATA_SOURCE="demo",
               WAFERS_WORKSPACE_DB=str(Path(run_dir) / "workspace.sqlite3"),
               WAFERS_ROLE_OPERATIONS_ID="bridge-operations", WAFERS_ROLE_MAINTENANCE_ID="bridge-maintenance",
               WAFERS_ROLE_OPERATIONS_HASH=password_hash, WAFERS_ROLE_MAINTENANCE_HASH=password_hash,
               WAFERS_ROLE_SESSION_SECRET=secrets.token_urlsafe(32), WAFERS_ROLE_QUICK_LOGIN="0")
    port = free_port()
    process = start_server(python, "app.dashboard_server:app", workspace, port, env, Path(run_dir) / "dashboard.log")
    url = f"http://127.0.0.1:{port}"
    try: wait_http(url + "/login", process)
    except BaseException:
        stop_server(process); raise
    return process, url, password


def smoke(api_url, dashboard_url, password, state):
    sys.path.insert(0, str(REPO / "ml"))
    from mlops.registry import ModelRegistry
    registry = ModelRegistry(Path(state) / "registry")
    original = registry.get_active()["artifact_sha256"]
    opener = build_opener(HTTPCookieProcessor(CookieJar()))
    observed = []
    csrf = {}
    def check(method, path, expected, payload=None, headers=None):
        merged = {**(csrf if method == "POST" else {}), **(headers or {})}
        code, data = request(opener, method, dashboard_url + path, payload, merged)
        assert code == expected, (path, code, data)
        observed.append({"method": method, "path": path, "status": code, "detail": data.get("detail"), "action": data.get("action")})
        return data
    check("GET", "/api/v1/ops/kpi", 401)
    check("GET", "/api/v1/models", 401)
    check("POST", "/api/v1/models/v1.0-recal/activate", 401, {})
    login = Request(dashboard_url + "/login", data=urlencode({"employee-id": "bridge-operations", "password": password}).encode(), headers={"Content-Type": "application/x-www-form-urlencoded"}, method="POST")
    with opener.open(login, timeout=10) as response:
        assert response.status == 200 and not response.url.endswith("error=1")
    kpi = check("GET", "/api/v1/ops/kpi", 200)
    assert kpi["source"] == "live" and kpi["mtta_minutes"] is None and kpi["model_version"] == "v1.0"
    assert 0 <= kpi["fresh_ratio"] <= 1
    listed = check("GET", "/api/v1/models", 200)
    assert listed.get("workflow_token")
    csrf.update({"X-Workflow-Token": listed["workflow_token"], "Origin": dashboard_url})
    check("POST", "/api/v1/models/v1.0-recal/activate", 403, {}, {"X-Workflow-Token": ""})
    check("POST", "/api/v1/models/v1.0-recal/activate", 403, {}, {"X-Workflow-Token": "wrong"})
    check("POST", "/api/v1/models/v1.0-recal/activate", 403, {}, {"Origin": ""})
    # Origin이 없는 클라이언트는 같은 출처 Referer가 있어야 한다.
    no_origin = {"X-Workflow-Token": listed["workflow_token"]}
    assert request(opener, "POST", dashboard_url + "/api/v1/models/v1.0/activate", {}, no_origin)[0] == 403
    assert request(opener, "POST", dashboard_url + "/api/v1/models/v1.0/activate", {}, {**no_origin, "Referer": dashboard_url + "/equipment"})[0] == 409
    assert request(opener, "POST", dashboard_url + "/api/v1/models/v1.0/activate", {}, {**no_origin, "Origin": "https://ops.example.invalid", "X-Forwarded-Proto": "https", "X-Forwarded-Host": "ops.example.invalid"})[0] == 409
    # Core 비밀 토큰 누락·오류가 거절되는지도 실제 HTTP로 확인한다.
    control_token = os.environ.get("MLOPS_CONTROL_TOKEN")
    if control_token:
        path = api_url + "/api/v1/models/v1.0/activate"
        assert request(build_opener(), "POST", path, {}) == (403, {"detail": "invalid_control_token"})
        assert request(build_opener(), "POST", path, {}, {"X-MLOps-Token": "wrong"})[0] == 403
        assert request(build_opener(), "POST", path, {}, {"X-MLOps-Token": control_token})[0] == 409
    check("POST", "/api/v1/models/v1.0-recal/activate", 403, {}, {"Origin": "http://unrelated.invalid"})
    check("POST", "/api/v1/models/" + "a" * 65 + "/activate", 422, {})
    check("POST", "/api/v1/models/v1.0/activate", 409, {})
    rejected = check("POST", "/api/v1/models/v1.1/activate", 409, {"reason": "live_smoke_gate_rejection"}, {"Origin": dashboard_url})
    assert rejected["detail"] == "promotion_gate_rejected"
    approved = check("POST", "/api/v1/models/v1.0-recal/activate", 200, {"reason": "live_smoke_approved_switch"}, {"Origin": dashboard_url})
    assert approved["action"] == "activate"
    restored = check("POST", "/api/v1/models/v1.0/activate", 200, {"reason": "live_smoke_rollback"}, {"Origin": dashboard_url})
    assert restored["action"] == "rollback"
    assert registry.get_active()["model_version"] == "v1.0" and registry.get_active()["artifact_sha256"] == original
    registry.verify_audit()
    return {"checks": observed, "kpi": kpi, "restored_original_sha": True, "audit_chain_valid": True, "api_url": api_url, "dashboard_url": dashboard_url}


def main():
    # 제어는 이 격리 시연 프로세스에서만 명시적으로 켠다. 토큰을 로그에 출력하지 않는다.
    os.environ["MLOPS_CONTROL_TOKEN"] = os.environ.get("MLOPS_CONTROL_TOKEN") or secrets.token_urlsafe(32)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-state", type=Path, required=True)
    p.add_argument("--dashboard-workspace", type=Path, required=True)
    p.add_argument("--server-python", type=Path, required=True)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    run_dir = (args.run_dir or REPO / "outputs/mlops_bridge" / ("run_" + time.strftime("%Y%m%d_%H%M%S") + "_" + secrets.token_hex(3))).resolve()
    source = args.source_state.resolve()
    before = file_hashes(source)
    state = copy_state(source, run_dir / "state")
    api, dashboard = None, None
    result = {}
    try:
        api, api_url = api_process(args.server_python, source, state, run_dir)
        dashboard, dashboard_url, password = dashboard_process(args.server_python, args.dashboard_workspace, api_url, run_dir)
        if args.smoke:
            result = smoke(api_url, dashboard_url, password, state)
            # Offline core must yield 502 at the authenticated dashboard boundary.
            stop_server(api); api = None
            opener = build_opener(HTTPCookieProcessor(CookieJar()))
            login = Request(dashboard_url + "/login", data=urlencode({"employee-id": "bridge-operations", "password": password}).encode(), method="POST")
            with opener.open(login, timeout=10): pass
            offline = []
            for method, path in (("GET", "/api/v1/ops/kpi"), ("GET", "/api/v1/models"), ("POST", "/api/v1/models/v1.0-recal/activate")):
                auth = {"Origin": dashboard_url}
                if method == "POST":
                    # 기존 작업지시 조회가 제공하는 로그인 세션 토큰을 재사용한다.
                    auth["X-Workflow-Token"] = request(opener, "GET", dashboard_url + "/api/work-orders")[1]["token"]
                code, body = request(opener, method, dashboard_url + path, {} if method == "POST" else None, auth)
                assert code == 502 and body["detail"] == "core_api_unavailable"
                offline.append(code)
            result["offline_core_statuses"] = offline
        else:
            print(json.dumps({"dashboard_url": dashboard_url, "api_url": api_url, "login_id": "bridge-operations", "temporary_password": password, "writable_state": str(state)}), flush=True)
            print("Local prototype running; Ctrl+C stops both processes.", flush=True)
            while api.poll() is None and dashboard.poll() is None:
                time.sleep(.5)
    except KeyboardInterrupt:
        pass
    finally:
        stop_server(dashboard); stop_server(api)
        result["frozen_source_unchanged"] = file_hashes(source) == before
        result["source_files_hashed"] = len(before)
        (run_dir / "bridge_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    assert result["frozen_source_unchanged"]
    if args.smoke:
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
