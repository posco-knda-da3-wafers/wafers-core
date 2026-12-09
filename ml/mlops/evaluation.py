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
