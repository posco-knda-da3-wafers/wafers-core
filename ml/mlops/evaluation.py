"""Production-compatible integrated alarms and event-level evaluation."""
import numpy as np
from .runtime.alarm import OperationalAlarmStateMachine, AlarmState
from .runtime.data import fresh_mask
from .runtime.evaluate import evaluate_active_interval_track
from .runtime.config import HOURS_COOL, NO_FUTURE_FAULT_HOURS, NORMAL_MIN_HOURS


def alarm_run(frame, predictions, thresholds):
    return OperationalAlarmStateMachine(*thresholds).run_batch(frame, predictions["p1_prob"], predictions["p2_prob"])


def integrated_fa(frame, state, exclude_tool=None):
    mask = np.ones(len(frame), dtype=bool)
    if exclude_tool:
        mask &= frame.tool.astype(str).to_numpy() != exclude_tool
    normal = fresh_mask(frame) & (frame[HOURS_COOL].fillna(NO_FUTURE_FAULT_HOURS).to_numpy() >= NORMAL_MIN_HOURS) & mask
    weeks = float(normal.sum() / 1008)
    disp = state["dispatches_df"]
    count = int(normal[disp.row_idx.to_numpy(dtype=int)].sum()) if len(disp) else 0
    return {"false_positives": count, "normal_tool_weeks": weeks, "fa_per_tool_week": count / weeks if weeks else None}


def weekly_integrated_fa(frame, state, starts, week_seconds=7 * 86400):
    """설비별 시작 시각 starts[tool] 부터 7일 단위로 묶은 '닫힌 주'의 통합 FA/주 목록.

    마지막 주가 7일을 다 채우지 못하면 버린다(진행 중인 주는 판단에 쓰지 않는다).
    monitor_drift(weekly_fa_history=...) 의 3주 연속 초과 규칙에 넘긴다.
    """
    tools = frame.tool.astype(str).to_numpy()
    times = frame.checkpoint_time.to_numpy(dtype=float)
    week = np.full(len(frame), -1, dtype=np.int64)
    closed = None
    for tool, start in starts.items():
        m = tools == tool
        if not m.any():
            continue
        week[m] = np.floor((times[m] - start) / week_seconds).astype(np.int64)
        full = int(np.floor((times[m].max() - start) / week_seconds))  # 마지막(미완) 주 번호
        closed = full if closed is None else min(closed, full)
    normal = fresh_mask(frame) & (frame[HOURS_COOL].fillna(NO_FUTURE_FAULT_HOURS).to_numpy() >= NORMAL_MIN_HOURS)
    disp = state["dispatches_df"]
    fired = np.zeros(len(frame), dtype=bool)
    if len(disp):
        fired[disp.row_idx.to_numpy(dtype=int)] = True
    history = []
    for w in range(closed or 0):
        in_week = week == w
        weeks = float((normal & in_week).sum() / 1008)
        history.append(float((fired & normal & in_week).sum()) / weeks if weeks else float("nan"))
    return history


def evaluate(frame, predictions, thresholds, window_hours=12):
    state = alarm_run(frame, predictions, thresholds)
    output, events = {}, {}
    for name, excluded in (("20_tools", None), ("19_tools", "03M02")):
        mask = None if excluded is None else frame.tool.astype(str).to_numpy() != excluded
        summary, ev = evaluate_active_interval_track(frame, np.maximum(predictions["p1_prob"], predictions["p2_prob"]), state, window_hours=window_hours, tool_filter_mask=mask, subset_name=name)
        summary.pop("_hit_dispatch_ids", None)
        summary.update(integrated_fa(frame, state, excluded))
        output[name] = summary
        events[name] = ev
    return output, state, events


def state_machine_equivalence(frame, predictions, thresholds):
    """Compare the incremental API to the original vectorized batch machine."""
    batch = alarm_run(frame, predictions, thresholds)
    machine = OperationalAlarmStateMachine(*thresholds)
    incremental = np.zeros(len(frame), dtype=bool)
    states = {}
    valid = fresh_mask(frame)
    order = np.lexsort((frame.checkpoint_time.to_numpy(), frame.tool.astype(str).to_numpy()))
    for i in order:
        tool = str(frame.tool.iloc[i])
        st, event = machine.step(states.get(tool, AlarmState(tool=tool)), float(frame.checkpoint_time.iloc[i]), float(predictions["p1_prob"][i]), float(predictions["p2_prob"][i]), bool(valid[i]), row_idx=int(i))
        states[tool] = st
        incremental[i] = event is not None
    return bool(np.array_equal(batch["fired"], incremental))
