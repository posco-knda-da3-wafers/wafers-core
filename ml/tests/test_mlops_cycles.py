"""재생 사이클(ml/mlops/cycles.py)의 경계·버전·판정→릴리스 규칙과 주간 FA·게이트 최소 고장 수."""
import numpy as np
import pandas as pd
import pytest

from mlops import cycles
from mlops.evaluation import alarm_run, integrated_fa, weekly_integrated_fa
from mlops.gate import promotion_gate


def test_default_boundaries_make_two_cycles_with_shadow_windows():
    plan = cycles.plan_cycles(cycles.CYCLE_BOUNDARIES)
    assert [(c["cycle"], c["train_end"], c["ops_window"], c["shadow_window"], c["final"]) for c in plan] == [
        (1, .80, (.70, .80), (.80, .90), False),
        (2, .90, (.80, .90), (.90, 1.0), True),
    ]


def test_one_cycle_rollback_evaluates_rest_of_timeline():
    plan = cycles.plan_cycles(cycles.ONE_CYCLE_BOUNDARIES)
    assert len(plan) == 1
    assert plan[0]["train_end"] == .80 and plan[0]["shadow_window"] == (.80, 1.0) and plan[0]["final"]


@pytest.mark.parametrize("bad", [(.7, .8), (.7, .9, .8, 1.0), (.7, .8, .95), (.1, .15, 1.0)])
def test_invalid_boundaries_rejected(bad):
    with pytest.raises(ValueError):
        cycles.plan_cycles(bad)


def test_train_refs_and_calibration_follow_T():
    # T=.80 은 팀원 1사이클 구현(RETRAIN_REFS .60/.675/.75, 보정 .75~.80)과 같아야 한다.
    assert cycles.train_refs(.80) == (.60, .675, .75)
    assert cycles.calibration_window(.80) == (.75, .80)
    assert cycles.train_refs(.90) == (.70, .775, .85)


@pytest.mark.parametrize("version,step,expected", [
    ("d0_unweighted_v1.0", 1, "d0_unweighted_v1.1"),
    ("d0_unweighted_v1.0", 2, "d0_unweighted_v1.2"),
    ("cooling_3h12h_v1.9", 1, "cooling_3h12h_v1.10"),
])
def test_version_auto_increment(version, step, expected):
    assert cycles.next_version(version, step) == expected


def test_version_without_vxy_suffix_rejected():
    with pytest.raises(ValueError):
        cycles.next_version("baseline")


def test_label_maturity_covers_label_window_and_normal_definition():
    assert cycles.label_maturity_hours(12) == 48      # 3h12h: 48h 정상 판정이 더 길다
    assert cycles.label_maturity_hours(24) == 48
    assert cycles.label_maturity_hours(72) == 72


BOUNDS = {"01M01": (0, 1_000_001), "02M01": (500, 2_000_500)}


def test_release_decision_mapping():
    status, deps = cycles.release_decision("promote", .90, BOUNDS, "v1.1")
    assert status == "active"
    assert deps == [{"tool_id": "01M01", "from_sec": 900_001, "reason": "게이트 승격: v1.1 (90% 시점부터)"},
                    {"tool_id": "02M01", "from_sec": 1_800_500, "reason": "게이트 승격: v1.1 (90% 시점부터)"}]
    assert cycles.release_decision("promote", 1.0, BOUNDS, "v1.2") == ("approved", [])
    assert cycles.release_decision("hold", .90, BOUNDS, "v1.1") == ("rejected", [])
    assert cycles.release_decision("hold", 1.0, BOUNDS, "v1.1") == ("rejected", [])


def metrics(events=40, recall=.7, f2=.6, fa=1.0):
    return {s: {"event_coverage_rate": recall, "f2": f2, "fa_per_tool_week": fa, "observable_events": events}
            for s in ("20_tools", "19_tools")}


def test_gate_min_events_holds_only_when_enabled():
    integrity = {"input": True}
    assert promotion_gate(metrics(), metrics(events=10), integrity, 2.0)["verdict"] == "promote"
    held = promotion_gate(metrics(), metrics(events=10), integrity, 2.0, min_events=30)
    assert held["verdict"] == "hold" and held["checks"]["minimum_evaluated_events"] is False
    assert held["reason"] == "평가 고장 수 부족(10건 < 30)"
    assert promotion_gate(metrics(), metrics(events=30), integrity, 2.0, min_events=30)["verdict"] == "promote"


def test_gate_reason_lists_every_failed_check():
    gate = promotion_gate(metrics(), metrics(recall=.5, fa=3.0), {"input": False, "db": True}, 2.0)
    assert gate["verdict"] == "hold"
    assert gate["reason"] == ("20대 오경보 예산 초과(3.00/주 > 2), 19대 오경보 예산 초과(3.00/주 > 2), "
                              "20대 재현율 퇴행(70.0% → 50.0%), 19대 재현율 퇴행(70.0% → 50.0%), "
                              "파이프라인 무결성 실패(input)")
    assert gate["checks"] == {"integrated_fa_cap": False, "twenty_tool_recall_f2": False,
                              "nineteen_tool_recall_f2": False, "pipeline_integrity": False}


def test_gate_reason_names_only_the_regressed_metric():
    """재현율·F2 묶음이 아니라 실제로 떨어진 지표·집단만 값과 함께 적는다."""
    only_f2 = metrics(f2=.55)
    only_f2["19_tools"]["f2"] = .6                                  # 19대 F2 는 그대로
    gate = promotion_gate(metrics(), only_f2, {"input": True}, 2.0)
    assert gate["reason"] == "20대 F2 퇴행(0.600 → 0.550)"
    assert gate["checks"]["twenty_tool_recall_f2"] is False and gate["checks"]["nineteen_tool_recall_f2"] is True
    assert gate["failures"] == [{"check": "twenty_tool_recall_f2", "group": "20_tools", "metric": "f2",
                                 "active": .6, "candidate": .55}]

    only_recall = metrics(recall=.69)
    assert promotion_gate(metrics(), only_recall, {"input": True}, 2.0)["reason"] == \
        "20대 재현율 퇴행(70.0% → 69.0%), 19대 재현율 퇴행(70.0% → 69.0%)"


def test_gate_fa_budget_follows_given_cap():
    """FA 2.0 기준이면 1.8/주 후보는 통과, 1.5 기준이면 예산 초과."""
    cand = metrics(fa=1.8)
    assert promotion_gate(metrics(), cand, {"input": True}, 2.0)["verdict"] == "promote"
    held = promotion_gate(metrics(), cand, {"input": True}, 1.5)
    assert held["reason"] == "20대 오경보 예산 초과(1.80/주 > 1.5), 19대 오경보 예산 초과(1.80/주 > 1.5)"


def test_weekly_fa_counts_closed_weeks_and_matches_integrated_total():
    week = 7 * 86400
    n = int(3.5 * week / 600)                         # 3.5주 → 닫힌 주 3개
    f = pd.DataFrame({"tool": ["01M01"] * n, "checkpoint_time": np.arange(n) * 600.,
                      "window_age_minutes": np.ones(n), "hours_to_cooling_loss": np.full(n, 1000.)})
    p1 = np.zeros(n)
    p2 = np.zeros(n)
    for start in (100, 1200, 1300, 2200):             # 1주 1008 체크포인트: 주0 1건, 주1 2건, 주2 1건
        p2[start:start + 3] = .9
    state = alarm_run(f, {"p1_prob": p1, "p2_prob": p2}, (.5, .5))
    history = weekly_integrated_fa(f, state, {"01M01": 0.})
    assert len(history) == 3
    np.testing.assert_allclose(history, [1., 2., 1.], rtol=1e-9)
    total = integrated_fa(f, state)
    assert total["false_positives"] == 4


def test_weekly_history_feeds_three_week_rule():
    from mlops.monitor import monitor_drift
    report = monitor_drift(pd.DataFrame(), {}, {"fa_per_tool_week": 2.5}, 1., fa_cap=2.0, weekly_fa_history=[2.1, 2.4, 2.2])
    assert "three_consecutive_closed_weeks_above_fa_cap" in report["reasons"]


def test_predictions_match_detects_missing_rows_and_drift(tmp_path):
    frame = pd.DataFrame({"tool": ["01M01", "01M01"], "checkpoint_time": [600, 1200]})
    preds = {"p1_prob": np.array([.1, .2]), "p2_prob": np.array([.3, .4])}
    csv = tmp_path / "predictions.csv"
    pd.DataFrame({"tool_id": ["01M01", "01M01"], "checkpoint_sec": [600, 1200],
                  "p1_prob": [.1, .2], "p2_prob": [.3, .4]}).to_csv(csv, index=False)
    assert cycles.predictions_match(frame, preds, csv)["passed"]
    assert not cycles.predictions_match(frame, {**preds, "p2_prob": np.array([.3, .5])}, csv)["passed"]
    pd.DataFrame({"tool_id": ["01M01"], "checkpoint_sec": [600], "p1_prob": [.1], "p2_prob": [.3]}).to_csv(csv, index=False)
    assert cycles.predictions_match(frame, preds, csv)["missing"] == 1
    assert cycles.predictions_match(frame, preds, None) == {"checked": False, "passed": True, "note": "대조할 예측 파일 없음"}


def test_frame_cache_reads_only_up_to_requested_fraction(tmp_path, monkeypatch):
    """판정 단계가 요청한 읽기 끝(T_next)보다 먼 미래를 읽지 않는지: compute_frames 에 넘어간 비율을 기록한다."""
    seen = []

    def fake_compute(data_dir, tool_bounds, preprocessors, read_frac, window, start_frac, audit, label=""):
        seen.append((label, read_frac, start_frac))
        return [pd.DataFrame({"tool": [], "checkpoint_time": []})] * 3

    monkeypatch.setattr(cycles, "compute_frames", fake_compute)
    monkeypatch.setattr(cycles, "load_preprocessors", lambda bundle: [None] * 3)
    monkeypatch.setattr(cycles.Version, "window", property(lambda self: 24))
    cache = cycles.FrameCache(tmp_path, BOUNDS)
    v = cycles.Version("v1.0", tmp_path, .70)
    cache.get(v, .90, .55)
    cache.get(v, .90, .80)            # 같은 읽기 끝, 더 늦은 시작 → 재사용
    cache.get(v, .90, .50)            # 더 이른 시작 → 다시 계산
    cache.drop_before(1.0)
    assert seen == [("v1.0", .90, .55), ("v1.0", .90, .50)] and not cache.entries


def test_fa_cap_follows_base_bundle_calibration_target(tmp_path):
    import json
    (tmp_path / "final_ensemble_manifest.json").write_text(json.dumps(
        {"thresholds": {"thr_p1_cal_0p8_fa_wk": .18, "thr_p2_cal_1p5_fa_wk": .27}}), encoding="utf-8")
    assert cycles.bundle_fa_cap(tmp_path) == 1.5
    (tmp_path / "final_ensemble_manifest.json").write_text(json.dumps({"thresholds": {"thr_p2": .1}}), encoding="utf-8")
    assert cycles.bundle_fa_cap(tmp_path) == cycles.FA_CAP


def test_fa_cap_3h12h_uses_recorded_target_not_legacy_key_name(tmp_path):
    """3h12h(FA_2.0) manifest 는 호환용 thr_p2_cal_1p5_fa_wk 키도 갖지만 예산은 기록된 목표 2.0 이다."""
    import json
    path = tmp_path / "final_ensemble_manifest.json"
    thr = {"thr_p2": .128, "thr_p2_cal_1p5_fa_wk": .128}
    path.write_text(json.dumps({"horizons_hours": [3, 12], "thresholds": {**thr, "cal_fa_wk_p2": 2.0}}), encoding="utf-8")
    assert cycles.bundle_fa_cap(tmp_path) == 2.0
    # 목표 기록이 없는 3h12h manifest(팀원 이전 학습본): 키 이름(1.5)을 믿지 않고 기본값 2.0
    path.write_text(json.dumps({"horizons_hours": [3, 12], "thresholds": thr}), encoding="utf-8")
    assert cycles.bundle_fa_cap(tmp_path) == cycles.FA_CAP == 2.0


def test_promotion_switches_champion_and_writes_deployments(tmp_path, monkeypatch):
    """승격 경로 전체: 사이클1 승격 → .90부터 v1.1 운영(배치 기록), 사이클2 챔피언·부모=v1.1, 마지막 승격=approved."""
    base = cycles.Version("m_v1.0", tmp_path / "base", .70, tmp_path / "base.csv")
    calls = {"shadow": [], "monitor": [], "train": [], "db_check": [], "package": []}
    better = {"m_v1.1": metrics(recall=.8, f2=.7, fa=1.0), "m_v1.2": metrics(recall=.9, f2=.8, fa=1.0)}

    monkeypatch.setattr(cycles, "base_version", lambda p: base)
    monkeypatch.setattr(cycles, "bounds", lambda d: BOUNDS)
    monkeypatch.setattr(cycles, "bundle_config", lambda b: {"family_weights": {"6": {}, "24": {}},
                                                            "thresholds": [.1, .2], "split_spec": {"calibration": [.55, .70]}})
    monkeypatch.setattr(cycles, "load_preprocessors", lambda b: [None] * 3)
    monkeypatch.setattr(cycles, "compute_frames", lambda *a, **k: [pd.DataFrame()] * 3)
    monkeypatch.setattr(cycles, "window_slice", lambda frames, *a: frames)
    monkeypatch.setattr(cycles, "predict", lambda bundle, frames: {})

    def monitor(version, frames, tool_bounds, window, fa_cap):
        calls["monitor"].append((version.name, tuple(window)))
        return {"reasons": [], "monitored_version": version.name}

    def train(data_dir, tool_bounds, template, T, out_dir, fa_cap):
        calls["train"].append((template.name, T, fa_cap))
        out_dir.mkdir(parents=True)
        return {"audit": {"passed": True}, "summary": {}, "calibration": {"decision": "candidate"}}

    def shadow(version, frames, fa_cap):
        calls["shadow"].append(version.name)
        m = better.get(version.name, metrics())
        return {"metrics": m, "integrity": {"input": True}}

    def db_check(frame, preds, csv):
        calls["db_check"].append(csv)
        return {"checked": True, "passed": True}

    def package(name, bundle, export_dir, root, **kw):
        calls["package"].append((name, kw["status"], kw["parent_version"], kw["deployments"]))
        return root / name

    monkeypatch.setattr(cycles, "monitor_operations", monitor)
    monkeypatch.setattr(cycles, "train_candidate", train)
    monkeypatch.setattr(cycles, "shadow_evaluate", shadow)
    monkeypatch.setattr(cycles, "predictions_match", db_check)
    monkeypatch.setattr(cycles, "export_release_data", lambda v, f, out: {"counts": {}})
    monkeypatch.setattr(cycles, "package_release", package)

    summary = cycles.run_cycles(tmp_path / "base", tmp_path, tmp_path / "work", tmp_path / "rel", fa_cap=1.5)

    work = tmp_path / "work"
    assert summary["timeline"] == [{"from_frac": .70, "version": "m_v1.0"}, {"from_frac": .90, "version": "m_v1.1"}]
    assert calls["monitor"] == [("m_v1.0", (.70, .80)), ("m_v1.0", (.80, .90))]   # [.80,.90) 은 아직 v1.0 운영
    assert calls["train"] == [("m_v1.0", .80, 1.5), ("m_v1.1", .90, 1.5)]          # 사이클2 템플릿 = 승격된 v1.1
    assert calls["shadow"] == ["m_v1.0", "m_v1.1", "m_v1.1", "m_v1.2"]
    assert calls["db_check"] == [tmp_path / "base.csv", work / "cycle1/export/predictions.csv"]
    (n1, s1, p1, d1), (n2, s2, p2, d2) = calls["package"]
    assert (n1, s1, p1) == ("m_v1.1", "active", "m_v1.0")
    assert [d["tool_id"] for d in d1] == ["01M01", "02M01"] and d1[0]["from_sec"] == 900_001
    assert (n2, s2, p2, d2) == ("m_v1.2", "approved", "m_v1.1", [])

    # 같은 작업 폴더로 다시 돌리면 끝난 사이클을 재사용하고 승격 타임라인도 복원한다.
    calls["train"].clear()
    again = cycles.run_cycles(tmp_path / "base", tmp_path, work, tmp_path / "rel", fa_cap=1.5)
    assert calls["train"] == [] and again["timeline"] == summary["timeline"]

    # 주기 재학습: max_cycles=1 이면 실행마다 다음 사이클 하나 → 결과는 한 번에 돌린 것과 같다.
    calls["train"].clear()
    step = tmp_path / "step"
    first = cycles.run_cycles(tmp_path / "base", tmp_path, step, tmp_path / "rel2", fa_cap=1.5, max_cycles=1)
    assert (first["executed"], first["remaining"]) == (["m_v1.1"], ["m_v1.2"])
    assert calls["train"] == [("m_v1.0", .80, 1.5)]
    second = cycles.run_cycles(tmp_path / "base", tmp_path, step, tmp_path / "rel2", fa_cap=1.5, max_cycles=1)
    assert (second["executed"], second["remaining"]) == (["m_v1.2"], [])
    assert calls["train"][-1] == ("m_v1.1", .90, 1.5)                             # 이전 실행의 승격을 복원해 템플릿으로 씀
    assert second["timeline"] == summary["timeline"]
    third = cycles.run_cycles(tmp_path / "base", tmp_path, step, tmp_path / "rel2", fa_cap=1.5, max_cycles=1)
    assert (third["executed"], third["remaining"]) == ([], []) and len(calls["train"]) == 2
