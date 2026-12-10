"""ML 핵심 규칙 단위 테스트: 설정 상수, 운영 경보 상태머신, 사건 채점, 승격 게이트, 입력 품질 관문.

외부 모델·데이터 파일 없이 합성 체크포인트만으로 돈다(결정론적·오프라인).
대상: ml/scripts/config.py · alarm.py · evaluate.py, ml/mlops/gate.py · validate_input.py
"""
import logging
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import alarm  # noqa: E402
import config as cfg  # noqa: E402
import evaluate as ev  # noqa: E402
from data import fresh_mask  # noqa: E402
from mlops.gate import promotion_gate  # noqa: E402
from mlops.validate_input import validate_input  # noqa: E402

H = 3600.0
STEP = 600.0                 # 10분 체크포인트
T0 = 1_000_000.0
LO, HI = 0.0, 0.99

# 최종 모델 18피처 (이력 8 + 10분 센서·PM 10) — 순서는 manifest 와 1:1
FINAL_FEATURES_18 = (
    "hours_since_fault_any", "hours_since_fault_pressure_low", "hours_since_fault_pressure_high",
    "hours_since_fault_leak", "faults_last_24h", "faults_last_7d", "hours_since_fault_cooling_loss",
    "log1p_hours_since_cooling_loss",
    "ETCHPBNGASREADBACK__std_6h", "ACTUALROTATIONANGLE__std_6h", "etch_hours_since_source_reset",
    "ETCHPBNGASREADBACK__w100_std", "FLOWCOOLPRESSURE__drift_vs_post_reset", "FLOWCOOLFLOWRATE__std_6h",
    "hours_since_aux2_reset", "hours_since_source_reset", "IONGAUGEPRESSURE__frac_below_n3_24h",
    "hours_since_aux_reset",
)


def test_scripts_modules_are_the_repository_copies():
    for mod in (alarm, cfg, ev):
        assert Path(mod.__file__).resolve().parent == SCRIPTS


# ====================================================================== config.py
def test_config_exposes_exactly_the_18_features_in_fixed_order():
    # 피처 튜플은 접미사로 찾는다 (내부 실험 코드명 접두사를 테스트 본문에 쓰지 않음)
    tuples = {k: v for k, v in vars(cfg).items() if k.endswith("_FEATURES") and isinstance(v, tuple)}
    assert [v for v in tuples.values() if len(v) == 18] == [FINAL_FEATURES_18]
    assert [v for v in tuples.values() if len(v) == 8] == [FINAL_FEATURES_18[:8]]
    assert [v for v in tuples.values() if len(v) == 10] == [FINAL_FEATURES_18[8:]]
    assert tuple(cfg.FEATURE_MAP_18) == FINAL_FEATURES_18          # 원인 부위 매핑도 같은 순서
    assert len(set(FINAL_FEATURES_18)) == 18


def test_runtime_config_copy_matches_scripts_config():
    from mlops.runtime import config as runtime_cfg
    assert tuple(runtime_cfg.CORE_FEATURES) == FINAL_FEATURES_18
    for name in ("P1_WINDOW_HOURS", "P2_WINDOW_HOURS", "DEFAULT_THR_P1", "DEFAULT_THR_P2", "ALARM_DEBOUNCE_STEPS",
                 "ALARM_COOLDOWN_HOURS", "STAGE2_STATUS"):
        assert getattr(runtime_cfg, name) == getattr(cfg, name), name


def test_config_horizons_fa_budget_and_alarm_policy():
    assert (cfg.P1_WINDOW_HOURS, cfg.P2_WINDOW_HOURS) == (3, 12)
    assert cfg.LABEL_WINDOW_HOURS == 12.0
    assert (cfg.DEFAULT_THR_P1, cfg.DEFAULT_THR_P2) == (0.081336, 0.127950)
    assert cfg.DEFAULT_CAL_FA_P2 == 2.0                              # 예방(12h) 주간 오경보 2.0/주
    preset = cfg.OPERATING_POINT_PRESETS["FA_2.0"]
    assert (preset["thr_p1"], preset["thr_p2"], preset["p2_fa_target"]) == (0.081336, 0.127950, 2.0)
    assert cfg.ALARM_DEBOUNCE_STEPS == 2
    assert cfg.ALARM_COOLDOWN_HOURS == 12.0
    assert cfg.DEBOUNCE_MAX_STEP_GAP_SEC == 900.0                    # 연속 판정 간격 15분
    assert cfg.FRESH_WINDOW_MAX_MINUTES == 30.0                      # 최근 식각 기록 30분 이내만 판단
    assert cfg.STAGE2_STATUS == "disabled"


def test_operating_presets_lower_thresholds_as_fa_budget_grows():
    presets = sorted(cfg.OPERATING_POINT_PRESETS.values(), key=lambda p: p["p2_fa_target"])
    for key in ("thr_p1", "thr_p2"):
        values = [p[key] for p in presets]
        assert values == sorted(values, reverse=True), key


def test_state_machine_defaults_follow_config():
    sm = alarm.OperationalAlarmStateMachine()
    assert (sm.thr_p1, sm.thr_p2, sm.debounce_steps, sm.cooldown_sec) == (0.081336, 0.127950, 2, 12 * H)


# ====================================================================== alarm.py 상태머신
def frame_of(n=None, *, times=None, ages=None, tool="01M01"):
    times = np.asarray(times if times is not None else T0 + STEP * np.arange(n), dtype=float)
    ages = np.full(len(times), 5.0) if ages is None else np.asarray(ages, dtype=float)
    return pd.DataFrame({"tool": tool, "checkpoint_time": times, "window_age_minutes": ages})


def run_incremental(sm, frame, p1, p2):
    """스트리밍 워커처럼 장비·시각 순서로 step() 을 한 번씩 부른다."""
    fresh = fresh_mask(frame)
    tools = frame["tool"].astype(str).to_numpy()
    times = frame["checkpoint_time"].to_numpy(dtype=float)
    states, events = {}, []
    for i in np.lexsort((times, tools)):
        st = states.get(tools[i], alarm.AlarmState(tool=tools[i]))
        st, event = sm.step(st, times[i], p1[i], p2[i], bool(fresh[i]), row_idx=int(i), next_dispatch_id=len(events) + 1)
        states[tools[i]] = st
        if event is not None:
            events.append(event)
    return events, states


def batch_kinds(sm, frame, p1, p2):
    d = sm.run_batch(frame, np.asarray(p1, float), np.asarray(p2, float))["dispatches_df"]
    return [] if d.empty else list(zip(d["row_idx"], d["kind"]))


def both(sm, frame, p1, p2):
    events, states = run_incremental(sm, frame, np.asarray(p1, float), np.asarray(p2, float))
    inc = [(e.row_idx, e.kind) for e in events]
    assert inc == batch_kinds(sm, frame, p1, p2)        # 배치·증분 같은 결과
    return inc, events, states


def test_single_spike_is_blocked_and_two_consecutive_fire():
    sm = alarm.OperationalAlarmStateMachine()
    assert both(sm, frame_of(5), [LO] * 5, [LO, HI, LO, HI, LO])[0] == []
    assert both(sm, frame_of(4), [LO] * 4, [LO, HI, HI, LO])[0] == [(2, "P2_new")]
    assert both(sm, frame_of(4), [LO, HI, HI, LO], [LO] * 4)[0] == [(2, "P1_new")]


def test_time_gap_breaks_debounce():
    sm = alarm.OperationalAlarmStateMachine()
    gap = frame_of(times=[T0, T0 + 1200, T0 + 1800])          # 20분 간격은 연속 아님, 다음 10분은 연속
    assert both(sm, gap, [LO] * 3, [HI] * 3)[0] == [(2, "P2_new")]
    edge = frame_of(times=[T0, T0 + 900])                     # 15분 이하까지 연속
    assert both(sm, edge, [LO] * 2, [HI] * 2)[0] == [(1, "P2_new")]


@pytest.mark.parametrize("stale_age", [45.0, 30.5, np.nan])
def test_stale_record_holds_and_resets_debounce_without_interpolation(stale_age):
    sm = alarm.OperationalAlarmStateMachine()
    frame = frame_of(ages=[5.0, stale_age, 5.0, 5.0], times=T0 + STEP * np.arange(4))
    before = frame.copy()
    inc, _, _ = both(sm, frame, [LO] * 4, [HI] * 4)
    assert inc == [(3, "P2_new")]                             # 1번(기록 공백) 다음부터 다시 2연속
    assert not fresh_mask(frame)[1]
    pd.testing.assert_frame_equal(frame, before)              # 입력을 채워 넣거나 고치지 않음
    st = alarm.AlarmState(tool="01M01")
    st, _ = sm.step(st, T0, LO, HI, True)
    st, event = sm.step(st, T0 + STEP, LO, HI, False)          # 오래된 기록: 판단 보류(hold)
    assert event is None and st.p2_consec_count == 0


def test_twelve_hour_cooldown_suppresses_repeat_alarms():
    sm = alarm.OperationalAlarmStateMachine()
    n = 80                                                   # 13h20m 동안 계속 높음
    inc, events, _ = both(sm, frame_of(n), [LO] * n, [HI] * n)
    assert inc == [(1, "P2_new"), (73, "P2_new")]            # 1 + 12h/10분(72) 에서만 다시 발령
    assert events[0].t_expire == T0 + STEP + 12 * H


def test_p1_escalation_during_active_p2_cooldown_extends_both():
    sm = alarm.OperationalAlarmStateMachine()
    n = 90
    p2 = [HI] * n
    p1 = [LO] * n
    p1[10] = p1[11] = HI
    inc, events, states = both(sm, frame_of(n), p1, p2)
    assert inc == [(1, "P2_new"), (11, "P1_escalation"), (83, "P2_new")]   # 73 이 아니라 83: 승격이 P2 쿨다운도 연장
    esc = events[1]
    assert esc.is_escalation and esc.is_p1 and esc.severity == "P1"
    assert esc.parent_alarm_id == events[0].dispatch_id
    assert esc.t_expire == T0 + 11 * STEP + 12 * H
    assert states["01M01"].active_alarm_id == events[2].dispatch_id


def test_p1_during_active_p1_is_suppressed_not_escalated():
    sm = alarm.OperationalAlarmStateMachine()
    p1 = [HI] * 10
    assert both(sm, frame_of(10), p1, [HI] * 10)[0] == [(1, "P1_new")]


def test_repeated_or_out_of_order_checkpoint_is_idempotent():
    sm = alarm.OperationalAlarmStateMachine()
    st = alarm.AlarmState(tool="01M01")
    st, _ = sm.step(st, T0, LO, HI, True)
    st, first = sm.step(st, T0 + STEP, LO, HI, True)
    again, dup = sm.step(st, T0 + STEP, LO, HI, True)
    older, old = sm.step(st, T0, HI, HI, True)
    assert first is not None and dup is None and old is None
    assert again == st and older == st


def test_batch_and_incremental_match_on_mixed_stream():
    rng = np.random.default_rng(7)
    parts = []
    for tool in ("01M01", "02M02", "03M03"):
        n = 600
        times = T0 + np.cumsum(rng.choice([STEP, STEP, STEP, 2 * STEP, 6 * STEP], size=n))
        ages = rng.choice([1.0, 5.0, 20.0, 29.0, 31.0, 90.0, np.nan], size=n, p=[.3, .3, .15, .1, .05, .05, .05])
        parts.append(frame_of(times=times, ages=ages, tool=tool))
    frame = pd.concat(parts, ignore_index=True)
    shuffled = frame.sample(frac=1.0, random_state=3).reset_index(drop=True)   # 배치는 입력 순서와 무관해야 함
    p1 = rng.uniform(0, .2, len(shuffled))
    p2 = rng.uniform(0, .3, len(shuffled))
    sm = alarm.OperationalAlarmStateMachine()
    events, _ = run_incremental(sm, shuffled, p1, p2)
    batch = sm.run_batch(shuffled, p1, p2)["dispatches_df"]
    inc = [(e.tool, e.t_fire, e.kind, e.is_escalation, e.row_idx) for e in events]
    bat = list(zip(batch["tool"], batch["t_fire"], batch["kind"], batch["is_escalation"], batch["row_idx"]))
    assert inc == bat
    assert {"P1_new", "P2_new", "P1_escalation"} <= set(batch["kind"])        # 세 종류가 모두 나오는 흐름


# ====================================================================== evaluate.py 채점
@pytest.mark.parametrize("prec, rec, beta, expected", [
    (.5, .5, 2.0, .5),
    (1.0, .5, 2.0, 2.5 / 4.5),
    (.25, .8, 1.0, 2 * .25 * .8 / 1.05),
    (.6, .4, .5, 1.25 * .24 / (.25 * .6 + .4)),
    (.7, .7, 1.0, .7),
])
def test_f_beta_exact_values(prec, rec, beta, expected):
    assert ev.f_beta(prec, rec, beta) == pytest.approx(expected, rel=1e-12)


def test_f_beta_zero_division_and_arrays():
    assert ev.f_beta(0.0, 0.0, 2.0) == 0.0
    assert ev.f_beta(0.0, 1.0, 2.0) == 0.0
    assert ev.f_beta(1.0, 0.0, 2.0) == 0.0
    assert isinstance(ev.f_beta(.5, .5, 2.0), float)
    out = ev.f_beta(np.array([0.0, .5, 1.0]), np.array([0.0, .5, 0.0]), 2.0)
    np.testing.assert_allclose(out, [0.0, .5, 0.0])


EVENT = 200 * H


def event_tool(tool, *, before_h=30, after_rows=6, age=5.0, stale_early=False):
    """EVENT 시각에 냉각 손실 고장 1건이 있는 장비의 10분 체크포인트 (이후는 다음 고장 없음)."""
    t = EVENT - STEP * np.arange(int(before_h * H / STEP), -after_rows - 1, -1)
    h = np.where(t <= EVENT, (EVENT - t) / H, np.nan)
    ages = np.full(len(t), age)
    if stale_early:
        ages[(h >= 1) & (h < 12)] = 60.0                     # 선행 구간 기록이 모두 오래됨 → 관측 불가
    return pd.DataFrame({"tool": tool, "checkpoint_time": t, "window_age_minutes": ages,
                         cfg.HOURS_COOL: h, cfg.ONSET_COOL: h})


def dispatch(frame, tool, hours_before, kind="P2_new", expire_after=12 * H, dispatch_id=0):
    t = EVENT - hours_before * H
    row = int(np.flatnonzero((frame["tool"] == tool).to_numpy() & np.isclose(frame["checkpoint_time"], t))[0])
    return {"dispatch_id": dispatch_id, "row_idx": row, "tool": tool, "t_fire": t, "t_expire": t + expire_after,
            "kind": kind, "is_escalation": kind == "P1_escalation", "is_p1": kind.startswith("P1")}


def score(frame, dispatches, window_hours, **kw):
    state = {"dispatches_df": pd.DataFrame(dispatches)}
    return ev.evaluate_active_interval_track(frame, None, state, window_hours=window_hours, **kw)


def test_event_statuses_new_active_late_missed_unobservable():
    frame = pd.concat([event_tool("T_new"), event_tool("T_cov"), event_tool("T_late"), event_tool("T_miss"),
                       event_tool("T_stale", stale_early=True)], ignore_index=True)
    disp = [dispatch(frame, "T_new", 2.0, dispatch_id=0),          # 선행 1~3h 안의 최근 기록에서 발령
            dispatch(frame, "T_cov", 5.0, dispatch_id=1),          # 창 밖에서 발령, 12h 활성으로 덮음
            dispatch(frame, "T_late", 0.5, dispatch_id=2)]         # 1h 미만 선행 → 늦음
    summary, events = score(frame, disp, window_hours=3)
    status = dict(zip(events["tool"], events["status"]))
    assert status == {"T_new": "new_alarm", "T_cov": "covered_by_active", "T_late": "late", "T_miss": "missed",
                      "T_stale": "unobservable"}
    lead = dict(zip(events["tool"], events["lead_hours_effective"]))
    assert lead["T_new"] == 2.0 and lead["T_cov"] == pytest.approx(3 - STEP / H, abs=.01)
    assert (summary["total_events"], summary["observable_events"], summary["unobservable_events"]) == (5, 4, 1)
    assert (summary["new_alarm"], summary["covered_by_active"], summary["late"], summary["missed"]) == (1, 1, 1, 1)
    assert summary["event_coverage_rate"] == .5
    assert summary["conservative_coverage_rate"] == .4
    assert summary["total_dispatches"] == 3 and summary["covering_unique_dispatches"] == 2
    assert summary["dispatch_hit_rate"] == pytest.approx(round(2 / 3, 4))
    assert summary["f2"] == pytest.approx(round(ev.f_beta(2 / 3, .5, 2.0), 4))
    assert summary["fa_episodes_total"] == 0                       # 고장 직전 발령은 오경보가 아님


def test_tool_filter_mask_scores_only_selected_tools():
    frame = pd.concat([event_tool("T_new"), event_tool("T_miss")], ignore_index=True)
    disp = [dispatch(frame, "T_new", 2.0)]
    keep = (frame["tool"] != "T_miss").to_numpy()
    summary, events = score(frame, disp, window_hours=3, subset_name="19_tools", tool_filter_mask=keep)
    assert list(events["tool"]) == ["T_new"] and summary["event_coverage_rate"] == 1.0
    assert summary["subset"] == "19_tools"


def test_window_upper_bound_is_strict():
    frame = event_tool("T_edge")
    disp = [dispatch(frame, "T_edge", 3.0, expire_after=1.0)]       # 정확히 3h 전 발령, 바로 만료
    _, three = score(frame, disp, window_hours=3)
    _, twelve = score(frame, disp, window_hours=12)
    assert three["status"].tolist() == ["missed"]                   # h_rem == 3 은 3h 창(< 3) 밖
    assert twelve["status"].tolist() == ["new_alarm"]               # 12h 창에서는 선행 3h 발령
    assert twelve["lead_hours_effective"].tolist() == [3.0]
    inside = [dispatch(frame, "T_edge", 3.0 - STEP / H, expire_after=1.0)]
    assert score(frame, inside, window_hours=3)[1]["status"].tolist() == ["new_alarm"]


def test_no_dispatch_and_no_event_edge_cases():
    frame = event_tool("T_miss")
    summary, _ = score(frame, [], window_hours=12)
    assert (summary["missed"], summary["total_dispatches"], summary["dispatch_hit_rate"], summary["f2"]) == (1, 0, 0.0, 0.0)
    quiet = frame.assign(**{cfg.HOURS_COOL: np.nan, cfg.ONSET_COOL: np.nan})
    summary, events = score(quiet, [], window_hours=12)
    assert summary["total_events"] == 0 and events.empty
    assert math.isnan(summary["event_coverage_rate"]) and math.isnan(summary["f2"])


# ====================================================================== gate.py 승격 게이트
def subset_metrics(recall=.70, f2=.60, fa=1.0, events=40):
    return {"event_coverage_rate": recall, "f2": f2, "fa_per_tool_week": fa, "observable_events": events}


ACTIVE = {"20_tools": subset_metrics(), "19_tools": subset_metrics()}
INTEGRITY = {"fit_holdout_isolation": True, "decision_reads_within_window": True}


METRIC_KEYS = {"recall": "event_coverage_rate", "f2": "f2", "fa": "fa_per_tool_week", "events": "observable_events"}


def candidate(**changes):
    """예: candidate(**{"19_tools__fa": 2.01}) → 19대 주간 오경보만 바꾼 후보 지표."""
    out = {"20_tools": subset_metrics(), "19_tools": subset_metrics()}
    for key, value in changes.items():
        subset, metric = key.split("__")
        out[subset][METRIC_KEYS[metric]] = value
    return out


def test_gate_promotes_when_equal_or_better_and_within_fa_cap():
    gate = promotion_gate(ACTIVE, candidate(**{"20_tools__fa": 2.0, "19_tools__fa": 2.0}), INTEGRITY, fa_cap=2.0)
    assert gate["verdict"] == "promote" and all(gate["checks"].values())
    assert gate["reason"] == "모든 승격 조건 충족" and "minimum_evaluated_events" not in gate["checks"]
    better = candidate(**{"20_tools__recall": .75, "19_tools__f2": .65})
    assert promotion_gate(ACTIVE, better, INTEGRITY, fa_cap=2.0)["verdict"] == "promote"


@pytest.mark.parametrize("changes, failed_check, label", [
    ({"19_tools__fa": 2.01}, "integrated_fa_cap", "19대 오경보 예산 초과(2.01/주 > 2)"),
    ({"20_tools__fa": float("nan")}, "integrated_fa_cap", "20대 오경보 예산 초과(값 없음 > 2)"),
    ({"20_tools__recall": .699}, "twenty_tool_recall_f2", "20대 재현율 퇴행(70.0% → 69.9%)"),
    ({"20_tools__recall": .80, "20_tools__f2": .59}, "twenty_tool_recall_f2", "20대 F2 퇴행(0.600 → 0.590)"),
    ({"19_tools__f2": .5999}, "nineteen_tool_recall_f2", "19대 F2 퇴행(0.600 → 0.600)"),
    ({"19_tools__recall": float("nan")}, "nineteen_tool_recall_f2", "19대 재현율 퇴행(70.0% → 값 없음)"),
])
def test_gate_holds_on_fa_cap_or_any_regression(changes, failed_check, label):
    gate = promotion_gate(ACTIVE, candidate(**changes), INTEGRITY, fa_cap=2.0)
    assert gate["verdict"] == "hold"
    assert [k for k, ok in gate["checks"].items() if not ok] == [failed_check]
    assert gate["reason"] == label


@pytest.mark.parametrize("integrity", [{}, {"fit_holdout_isolation": False, "decision_reads_within_window": True},
                                       {"fit_holdout_isolation": "yes"}, None])
def test_gate_holds_when_integrity_not_strictly_true(integrity):
    gate = promotion_gate(ACTIVE, candidate(), integrity, fa_cap=2.0)
    assert gate["verdict"] == "hold" and gate["checks"]["pipeline_integrity"] is False


def test_gate_minimum_events_threshold():
    assert promotion_gate(ACTIVE, candidate(**{"20_tools__events": 30}), INTEGRITY, 2.0, min_events=30)["verdict"] == "promote"
    gate = promotion_gate(ACTIVE, candidate(**{"20_tools__events": 29}), INTEGRITY, 2.0, min_events=30)
    assert gate["verdict"] == "hold" and gate["reason"] == "평가 고장 수 부족(29건 < 30)"


def test_gate_reason_lists_all_failures_and_logs(wafers_caplog):
    caplog = wafers_caplog
    caplog.set_level(logging.INFO, logger="wafers.ml")
    bad = candidate(**{"20_tools__fa": 3.0, "19_tools__recall": .1})
    gate = promotion_gate(ACTIVE, bad, {"fit_holdout_isolation": False}, fa_cap=2.0)
    assert gate["reason"] == ("20대 오경보 예산 초과(3.00/주 > 2), 19대 재현율 퇴행(70.0% → 10.0%), "
                              "파이프라인 무결성 실패(fit_holdout_isolation)")
    assert [(r.name, r.levelname) for r in caplog.records] == [("wafers.ml.mlops.gate", "WARNING")]
    caplog.clear()
    promotion_gate(ACTIVE, candidate(), INTEGRITY, fa_cap=2.0)
    assert [(r.name, r.levelname) for r in caplog.records] == [("wafers.ml.mlops.gate", "INFO")]


# ====================================================================== validate_input.py 입력 품질 관문
def quality_frame(n=10, sensor=None):
    return pd.DataFrame({"tool": "01M01", "checkpoint_time": T0 + STEP * np.arange(n),
                         "window_age_minutes": 5.0, "FLOWCOOLPRESSURE": np.ones(n) if sensor is None else sensor})


REQUIRED = ["tool", "checkpoint_time", "window_age_minutes", "FLOWCOOLPRESSURE"]


def test_validate_input_passes_clean_frame_quietly(wafers_caplog):
    caplog = wafers_caplog
    caplog.set_level(logging.DEBUG, logger="wafers.ml")
    report = validate_input(quality_frame(), REQUIRED, critical_columns=["FLOWCOOLPRESSURE"])
    assert report["decision"] == "pass" and report["errors"] == [] and report["valid_record_ratio"] == 1.0
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_validate_input_holds_on_missing_critical_column_and_warns(wafers_caplog):
    caplog = wafers_caplog
    caplog.set_level(logging.WARNING, logger="wafers.ml")
    frame = quality_frame().drop(columns="FLOWCOOLPRESSURE")
    report = validate_input(frame, REQUIRED, critical_columns=["FLOWCOOLPRESSURE"])
    assert report["decision"] == "hold"
    assert report["required_missing"] == ["FLOWCOOLPRESSURE"]
    assert report["errors"] == ["missing_columns:FLOWCOOLPRESSURE", "valid_record_ratio_below_limit"]
    assert report["valid_record_ratio"] == 0.0
    warn = [r for r in caplog.records if r.name == "wafers.ml.mlops.validate_input"]
    assert len(warn) == 1 and warn[0].levelno == logging.WARNING
    assert "missing_columns:FLOWCOOLPRESSURE" in warn[0].getMessage()


@pytest.mark.parametrize("nan_rows, decision", [(0, "pass"), (1, "pass"), (2, "hold")])
def test_validate_input_valid_ratio_boundary_without_interpolation(nan_rows, decision, wafers_caplog):
    caplog = wafers_caplog
    caplog.set_level(logging.WARNING, logger="wafers.ml")
    sensor = np.ones(10)
    sensor[:nan_rows] = np.nan
    frame = quality_frame(sensor=sensor)
    before = frame.copy()
    report = validate_input(frame, REQUIRED, critical_columns=["FLOWCOOLPRESSURE"])
    assert report["decision"] == decision
    assert report["valid_record_ratio"] == pytest.approx(1 - nan_rows / 10)
    assert report["nan_counts"]["FLOWCOOLPRESSURE"] == nan_rows
    pd.testing.assert_frame_equal(frame, before)              # 결측을 채우지 않고 보고만 함
    assert bool(caplog.records) == (decision == "hold")
    if decision == "hold":
        assert report["errors"] == ["valid_record_ratio_below_limit"]


def test_validate_input_flags_infinite_and_non_monotonic_rows():
    frame = quality_frame()
    frame.loc[3, "FLOWCOOLPRESSURE"] = np.inf
    frame.loc[5, "checkpoint_time"] = frame.loc[4, "checkpoint_time"]
    report = validate_input(frame, REQUIRED)
    assert report["decision"] == "hold"
    assert set(report["errors"]) == {"infinite_values", "non_monotonic_or_duplicate_checkpoint"}
    assert report["inf_counts"]["FLOWCOOLPRESSURE"] == 1 and report["timestamps_monotonic"] is False
