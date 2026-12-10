"""여러 모델 버전 운영 이력 합성 + 버전 전환 API 통합 테스트 (실제 PostgreSQL).

WAFERS_TEST_DATABASE_URL (예: postgresql://wafers:pw@127.0.0.1:5433/wafers) 이 있을 때만 실행한다.
그 서버에 임시 DB(wafers_test_<pid>)를 만들어 init SQL 을 실행하고, 버전 3개 릴리스를 적재한 뒤 끝나면 지운다.

시나리오 (01M01, 10분 간격 체크포인트 102000~109800초, 재생 시작점 102000초):
  v1.0 기준(처음부터 활성, p2=0.1)  ·  v1.1 103800초부터 예측(p2=0.9, 판정 promote)  ·  v1.2 106200초부터(p2=0.5, 판정 hold)
"""
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ADMIN_URL = os.environ.get("WAFERS_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not ADMIN_URL, reason="WAFERS_TEST_DATABASE_URL 이 없어 DB 통합 테스트 생략")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "db/ci"))

INIT_SQL = ["core", "models", "predictions", "alarms", "alarm_causes", "alarm_state",
            "feature_subsystem_mapping", "logs", "model_deployments", "model_events"]
BASE, STEP = 102_000, 600
TICKS = [BASE + k * STEP for k in range(14)]          # 102000 ~ 109800
TOOLS = [f"{t:02d}M{m:02d}" for t in range(1, 11) for m in (1, 2)]
TOKEN = "test-token"


def minutes(sec: int) -> int:
    return (sec - BASE) // 60


def build_release(tmp: Path, version: str, *, start: int, p2: float, thr: tuple[float, float], alarms: list,
                  status: str, gate: dict | None, others: bool):
    import json

    import make_seed as ms
    from mlops.release import package_release

    bundle, export = tmp / f"b_{version}", tmp / f"e_{version}"
    bundle.mkdir()
    export.mkdir()
    manifest = {"model_name": f"test_{version}", "config_fingerprint": "1" * 64, "horizons_hours": [3, 12],
                "thresholds": {"thr_p1": thr[0], "thr_p2": thr[1], "debounce_steps": 2, "cooldown_hours": 12.0}}
    (bundle / "final_ensemble_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    preds = [["01M01", t, True, 5.0, 0.01, p2, -4.0, 0.0, False, False] for t in TICKS if t >= start]
    if others:  # 다른 설비는 기준 버전만 예측이 있다 (전환 시 '학습 전' 으로 건너뛰는지 확인)
        preds += [[tool, t, True, 5.0, 0.01, p2, -4.0, 0.0, False, False] for tool in TOOLS[1:] for t in TICKS[:2]]
    ms.write_csv(export / "predictions.csv", ms.PREDICTION_COLUMNS, preds)
    ms.write_csv(export / "alarms.csv", ms.ALARM_COLUMNS, [
        [i + 1, "01M01", version, fired, until, "cooling_loss", tier, False, "", 0.9, thr[1], "P2_12h", -1.0,
         50.0, 50.0, "", False, "", "", i + 1] for i, (fired, until, tier) in enumerate(alarms)])
    ms.write_csv(export / "alarm_causes.csv", ms.CAUSE_COLUMNS, [
        [i + 1, version, "hours_since_fault", 1, "history", "이력", "피처", 1.0, 0.2, "risk", 100.0, 100.0, "점검",
         "tree_shap"] for i in range(len(alarms))])
    ms.write_csv(export / "alarm_state_final.csv", ms.STATE_COLUMNS,
                 [["01M01", version, TICKS[-1], 0, 0, "", "", "", "", ""]])
    return package_release(version, bundle, export, tmp / "releases", available_from_frac=0.7, status=status,
                           parent_version=None if version == "v1.0" else "v1.0", gate=gate,
                           deploy_from_first_prediction=version == "v1.0")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import psycopg
    from sqlalchemy import create_engine
    from sqlalchemy.engine import make_url
    from sqlalchemy.orm import sessionmaker

    name = f"wafers_test_{os.getpid()}"
    admin = make_url(ADMIN_URL).set(drivername="postgresql")
    target = admin.set(database=name)
    plain = target.render_as_string(hide_password=False)
    with psycopg.connect(admin.render_as_string(hide_password=False), autocommit=True) as conn:
        conn.execute(f'DROP DATABASE IF EXISTS "{name}"')
        conn.execute(f'CREATE DATABASE "{name}"')
    engine = None
    try:
        with psycopg.connect(plain, autocommit=True) as conn:
            for f in INIT_SQL:
                conn.execute((ROOT / "db/sql" / f"{f}.sql").read_text(encoding="utf-8"))

        tmp = tmp_path_factory.mktemp("switch")
        from app.jobs.load_release import load_release
        releases = [
            build_release(tmp, "v1.0", start=BASE, p2=0.1, thr=(0.5, 0.3), status="active", gate=None, others=True,
                          alarms=[(103_000, 110_000, "P2_new")]),     # 교대 시각을 넘어가는 경보 → 잘려야 함
            build_release(tmp, "v1.1", start=103_800, p2=0.9, thr=(0.6, 0.35), status="candidate", others=False,
                          gate={"verdict": "promote"}, alarms=[(105_000, 106_000, "P1_new")]),
            build_release(tmp, "v1.2", start=106_200, p2=0.5, thr=(0.7, 0.4), status="candidate", others=False,
                          gate={"verdict": "hold", "reason": "재현율 저하"}, alarms=[]),
        ]
        for r in releases:
            load_release(r, actor="test", conninfo=plain)

        os.environ.setdefault("DATABASE_URL", target.set(drivername="postgresql+psycopg").render_as_string(hide_password=False))
        from fastapi.testclient import TestClient

        from app.database import get_db
        from app.main import app

        engine = create_engine(target.set(drivername="postgresql+psycopg"), pool_pre_ping=True)
        session = sessionmaker(bind=engine, autoflush=False)

        def override():
            db = session()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override
        def query(q):
            with psycopg.connect(plain) as conn:
                return conn.execute(q).fetchall()

        with TestClient(app) as c:
            c.sql = query
            yield c
        app.dependency_overrides.clear()
    finally:
        if engine is not None:
            engine.dispose()
        with psycopg.connect(admin.render_as_string(hide_password=False), autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture()
def control(monkeypatch):
    monkeypatch.setenv("MLOPS_CONTROL_ENABLED", "true")
    monkeypatch.setenv("MLOPS_CONTROL_TOKEN", TOKEN)
    return {"x-mlops-token": TOKEN}


def activate(client, version, headers, **body):
    return client.post(f"/api/v1/models/{version}/activate", json=body, headers=headers)


def test_01_models_list_marks_future_and_gate(client):
    body = client.get("/api/v1/models", params={"replay_minutes": minutes(103_800)}).json()
    models = {m["version"]: m for m in body["models"]}
    assert body["active_version"] == "v1.0" and models["v1.0"]["is_active"] and models["v1.0"]["active_tools"] == 20
    assert models["v1.1"]["can_activate"] and models["v1.1"]["available_tools"] == 1
    assert not models["v1.2"]["can_activate"] and models["v1.2"]["available_tools"] == 0
    assert "미래" in models["v1.2"]["blocked_reason"]
    later = {m["version"]: m for m in client.get("/api/v1/models", params={"replay_minutes": minutes(107_400)}).json()["models"]}
    assert later["v1.2"]["requires_force"] and not later["v1.2"]["can_activate"] and later["v1.2"]["gate_verdict"] == "hold"


def test_02_control_requires_flag_and_token(client, monkeypatch):
    monkeypatch.delenv("MLOPS_CONTROL_ENABLED", raising=False)
    assert client.get("/api/v1/models").json()["control_enabled"] is False
    assert activate(client, "v1.1", {}, replay_minutes=30).status_code == 403
    monkeypatch.setenv("MLOPS_CONTROL_ENABLED", "true")
    assert client.get("/api/v1/models").json()["control_enabled"] is True
    monkeypatch.setenv("MLOPS_CONTROL_ENABLED", "true")
    monkeypatch.setenv("MLOPS_CONTROL_TOKEN", TOKEN)
    r = activate(client, "v1.1", {"x-mlops-token": "wrong"}, replay_minutes=30)
    assert r.status_code == 403 and r.json()["detail"] == "invalid_control_token"


def test_03_future_model_is_rejected(client, control):
    r = activate(client, "v1.2", control, replay_minutes=minutes(103_800), force=True, reason="시험")
    assert r.status_code == 409 and r.json()["detail"] == "model_not_available_at_replay"


def test_04_switch_keeps_graph_continuous(client, control):
    r = activate(client, "v1.1", control, replay_minutes=minutes(103_800), reason="재생 30분 전환")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["action"] == "manual_activate" and body["switched_at_sec"] == 103_801
    assert body["switched_tools"] == ["01M01"] and len(body["skipped_tools"]["not_trained_yet"]) == 19

    g = client.get("/api/tools/01M01/predictions", params={"hours": 168}).json()
    versions = [p["model_version"] for p in g["points"]]
    assert len(g["points"]) == len(TICKS)                       # 빈틈·중복 없이 이어짐
    assert versions == ["v1.0"] * 4 + ["v1.1"] * 10             # 103800 까지 v1.0, 이후 v1.1
    assert [p["p2"] for p in g["points"]][3:5] == [0.1, 0.9]
    assert (g["model_version"], g["thr_p2"]) == ("v1.1", 0.35)
    assert [(s["model_version"], s["source"], s["to_sec"]) for s in g["threshold_segments"]] == \
        [("v1.0", "pipeline", 103_801), ("v1.1", "manual", None)]
    # 교대 시각을 넘는 v1.0 경보는 교대 시각에서 잘리고, v1.1 경보가 이어서 보인다
    markers = {m["model_version"]: m for m in g["alarms"]}
    assert set(markers) == {"v1.0", "v1.1"}
    until = datetime.fromisoformat(markers["v1.0"]["active_until"]).astimezone(timezone.utc)
    assert until == datetime(2018, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=103_801)  # 원래 110000초 → 교대 시각


def test_05_tool_state_uses_active_version(client):
    tools = {t["tool_id"]: t for t in client.get("/api/tools", params={"replay_minutes": minutes(104_400)}).json()["tools"]}
    assert tools["01M01"]["model_version"] == "v1.1" and tools["01M01"]["active_alarm"] is None  # v1.0 경보 잘림
    assert tools["01M02"]["model_version"] == "v1.0"
    tools = {t["tool_id"]: t for t in client.get("/api/tools", params={"replay_minutes": minutes(105_600)}).json()["tools"]}
    assert tools["01M01"]["active_alarm"]["alarm_tier"] == "P1_new" and tools["01M01"]["status"] == "priority"
    before = {t["tool_id"]: t for t in client.get("/api/tools", params={"replay_minutes": minutes(103_200)}).json()["tools"]}
    assert before["01M01"]["model_version"] == "v1.0" and before["01M01"]["active_alarm"]["alarm_tier"] == "P2_new"
    assert client.get("/api/fleet/summary", params={"replay_minutes": minutes(104_400)}).status_code == 200


def test_06_rejected_version_needs_force_and_reason(client, control):
    at = minutes(106_800)
    r = activate(client, "v1.2", control, replay_minutes=at)
    assert r.status_code == 409 and r.json()["detail"] == "promotion_gate_rejected"
    assert activate(client, "v1.2", control, replay_minutes=at, force=True).status_code == 422
    r = activate(client, "v1.2", control, replay_minutes=at, force=True, reason="현장 요청으로 시험 운영")
    assert r.status_code == 200 and r.json()["previous_version"] == "v1.0"  # 설비 다수 기준 활성 버전


def test_07_rollback_and_audit(client, control):
    at = minutes(108_000)
    r = activate(client, "v1.0", control, replay_minutes=at, reason="롤백")
    assert r.status_code == 200 and r.json()["action"] == "rollback"
    assert activate(client, "v1.0", control, replay_minutes=at).json()["detail"] == "already_active"
    rows = client.sql("SELECT model_version, from_sec, to_sec, source FROM model_deployments "
                      "WHERE tool_id = '01M01' ORDER BY from_sec")
    assert rows == [("v1.0", BASE, 103_801, "pipeline"), ("v1.1", 103_801, 106_801, "manual"),
                    ("v1.2", 106_801, 108_001, "manual"), ("v1.0", 108_001, None, "manual")]
    events = [r[0] for r in client.sql("SELECT action FROM model_events WHERE actor = 'dashboard' ORDER BY id")]
    assert events == ["manual_activate", "manual_activate", "rollback"]
    status = dict(client.sql("SELECT model_version, status FROM models"))
    assert status == {"v1.0": "active", "v1.1": "archived", "v1.2": "archived"}
    g = client.get("/api/tools/01M01/predictions", params={"hours": 168}).json()
    assert [p["model_version"] for p in g["points"]] == ["v1.0"] * 4 + ["v1.1"] * 5 + ["v1.2"] * 2 + ["v1.0"] * 3
    kpi = client.get("/api/v1/ops/kpi", params={"replay_minutes": minutes(105_000)}).json()
    assert kpi["model_version"] == "v1.0" and kpi["fresh_ratio"] == 1.0
