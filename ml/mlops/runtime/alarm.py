from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from .config import ALARM_COOLDOWN_HOURS, ALARM_DEBOUNCE_STEPS, CHECKPOINT_MINUTES, DEBOUNCE_MAX_STEP_GAP_SEC, DEFAULT_THR_P1, DEFAULT_THR_P2, NO_FUTURE_FAULT_HOURS, NORMAL_MIN_HOURS, R2_MAX_RESTART_HOURS, R2_MIN_GAP_HOURS, R4_MAX_PREV_HIGH_HOURS, SECONDS_PER_HOUR
from .data import fresh_mask
_NEG_INF_TS = -1e+18
_UNSET_SENTINEL = -1e+17

@dataclass
class AlarmState:
    tool: str
    last_checkpoint_ts: float | None = None
    p1_consec_count: int = 0
    p2_consec_count: int = 0
    p1_active_until: float = _NEG_INF_TS
    p2_active_until: float = _NEG_INF_TS
    active_alarm_id: int | None = None
    r2_active_until: float = _NEG_INF_TS
    r4_active_until: float = _NEG_INF_TS

    def to_dict(self) -> dict:
        return {'tool': self.tool, 'last_checkpoint_ts': self.last_checkpoint_ts, 'p1_consec_count': int(self.p1_consec_count), 'p2_consec_count': int(self.p2_consec_count), 'p1_active_until': None if self.p1_active_until <= _UNSET_SENTINEL else float(self.p1_active_until), 'p2_active_until': None if self.p2_active_until <= _UNSET_SENTINEL else float(self.p2_active_until), 'active_alarm_id': self.active_alarm_id, 'r2_active_until': None if self.r2_active_until <= _UNSET_SENTINEL else float(self.r2_active_until), 'r4_active_until': None if self.r4_active_until <= _UNSET_SENTINEL else float(self.r4_active_until)}

    @classmethod
    def from_dict(cls, d: dict) -> 'AlarmState':

        def _ts(val) -> float:
            return _NEG_INF_TS if val is None else float(val)
        return cls(tool=str(d['tool']), last_checkpoint_ts=None if d.get('last_checkpoint_ts') is None else float(d['last_checkpoint_ts']), p1_consec_count=int(d.get('p1_consec_count', 0)), p2_consec_count=int(d.get('p2_consec_count', 0)), p1_active_until=_ts(d.get('p1_active_until')), p2_active_until=_ts(d.get('p2_active_until')), active_alarm_id=None if d.get('active_alarm_id') is None else int(d['active_alarm_id']), r2_active_until=_ts(d.get('r2_active_until')), r4_active_until=_ts(d.get('r4_active_until')))

@dataclass
class AlarmEvent:
    dispatch_id: int
    tool: str
    t_fire: float
    t_expire: float
    kind: str
    severity: str
    is_escalation: bool
    is_p1: bool
    p1_prob: float | None = None
    p2_prob: float | None = None
    threshold_used: float | None = None
    parent_alarm_id: int | None = None
    row_idx: int = -1

    def to_dict(self) -> dict:
        return {'dispatch_id': int(self.dispatch_id), 'row_idx': int(self.row_idx), 'tool': self.tool, 't_fire': float(self.t_fire), 't_expire': float(self.t_expire), 'kind': self.kind, 'severity': self.severity, 'is_escalation': bool(self.is_escalation), 'is_p1': bool(self.is_p1), 'p1_prob': None if self.p1_prob is None else float(self.p1_prob), 'p2_prob': None if self.p2_prob is None else float(self.p2_prob), 'threshold_used': None if self.threshold_used is None else float(self.threshold_used), 'parent_alarm_id': self.parent_alarm_id}

def debounce_alarms(frame: pd.DataFrame, raw_alarm: np.ndarray, steps: int=ALARM_DEBOUNCE_STEPS, max_step_gap_sec: float=DEBOUNCE_MAX_STEP_GAP_SEC) -> np.ndarray:
    n = len(frame)
    if n == 0 or steps <= 1:
        return np.asarray(raw_alarm, dtype=bool).copy()
    tools = frame['tool'].astype(str).to_numpy()
    times = frame['checkpoint_time'].to_numpy(dtype=np.float64)
    order = np.lexsort((times, tools))
    tl = tools[order]
    tm = times[order]
    a = np.asarray(raw_alarm, dtype=bool)[order]
    contiguous = np.r_[False, (tl[1:] == tl[:-1]) & (tm[1:] - tm[:-1] <= max_step_gap_sec)]
    if steps == 2:
        deb_ord = a & np.r_[False, a[:-1]] & contiguous
    else:
        is_break = ~a | ~contiguous
        idx = np.arange(n)
        first_in_grp = np.maximum.accumulate(np.where(is_break, idx, 0))
        run_len = np.where(a, idx - first_in_grp + (~is_break[first_in_grp]).astype(int), 0)
        deb_ord = run_len >= steps
    out = np.zeros(n, dtype=bool)
    out[order] = deb_ord
    return out

class OperationalAlarmStateMachine:

    def __init__(self, thr_p1: float=DEFAULT_THR_P1, thr_p2: float=DEFAULT_THR_P2, debounce_steps: int=ALARM_DEBOUNCE_STEPS, cooldown_hours: float=ALARM_COOLDOWN_HOURS, max_step_gap_sec: float=DEBOUNCE_MAX_STEP_GAP_SEC):
        self.thr_p1 = float(thr_p1)
        self.thr_p2 = float(thr_p2)
        self.debounce_steps = int(debounce_steps)
        self.cooldown_hours = float(cooldown_hours)
        self.cooldown_sec = float(cooldown_hours) * SECONDS_PER_HOUR
        self.max_step_gap_sec = float(max_step_gap_sec)

    def step(self, state: AlarmState, checkpoint_time: float, p1_prob: float, p2_prob: float, is_fresh: bool, row_idx: int=-1, next_dispatch_id: int=1) -> tuple[AlarmState, AlarmEvent | None]:
        t = float(checkpoint_time)
        if state.last_checkpoint_ts is not None and t <= state.last_checkpoint_ts:
            return (replace(state), None)
        contiguous = state.last_checkpoint_ts is not None and t - state.last_checkpoint_ts <= self.max_step_gap_sec
        raw_p1 = bool(is_fresh and np.isfinite(p1_prob) and (p1_prob >= self.thr_p1))
        raw_p2 = bool(is_fresh and np.isfinite(p2_prob) and (p2_prob >= self.thr_p2))
        p1_cnt = (state.p1_consec_count + 1 if contiguous else 1) if raw_p1 else 0
        p2_cnt = (state.p2_consec_count + 1 if contiguous else 1) if raw_p2 else 0
        deb_p1 = p1_cnt >= self.debounce_steps
        deb_p2 = p2_cnt >= self.debounce_steps
        p1_until = state.p1_active_until
        p2_until = state.p2_active_until
        active_id = state.active_alarm_id
        event: AlarmEvent | None = None
        if deb_p1:
            if t >= p1_until:
                if t < p2_until:
                    parent_id = active_id
                    p1_until = max(p1_until, t + self.cooldown_sec)
                    p2_until = max(p2_until, t + self.cooldown_sec)
                    active_id = int(next_dispatch_id)
                    event = AlarmEvent(dispatch_id=active_id, tool=state.tool, t_fire=t, t_expire=p1_until, kind='P1_escalation', severity='P1', is_escalation=True, is_p1=True, p1_prob=float(p1_prob), p2_prob=float(p2_prob), threshold_used=self.thr_p1, parent_alarm_id=parent_id, row_idx=int(row_idx))
                else:
                    p1_until = max(p1_until, t + self.cooldown_sec)
                    p2_until = max(p2_until, t + self.cooldown_sec)
                    active_id = int(next_dispatch_id)
                    event = AlarmEvent(dispatch_id=active_id, tool=state.tool, t_fire=t, t_expire=p1_until, kind='P1_new', severity='P1', is_escalation=False, is_p1=True, p1_prob=float(p1_prob), p2_prob=float(p2_prob), threshold_used=self.thr_p1, parent_alarm_id=None, row_idx=int(row_idx))
        elif deb_p2:
            if t >= p2_until:
                p2_until = max(p2_until, t + self.cooldown_sec)
                active_id = int(next_dispatch_id)
                event = AlarmEvent(dispatch_id=active_id, tool=state.tool, t_fire=t, t_expire=p2_until, kind='P2_new', severity='P2', is_escalation=False, is_p1=False, p1_prob=float(p1_prob), p2_prob=float(p2_prob), threshold_used=self.thr_p2, parent_alarm_id=None, row_idx=int(row_idx))
        new_state = AlarmState(tool=state.tool, last_checkpoint_ts=t, p1_consec_count=p1_cnt, p2_consec_count=p2_cnt, p1_active_until=p1_until, p2_active_until=p2_until, active_alarm_id=active_id, r2_active_until=state.r2_active_until, r4_active_until=state.r4_active_until)
        return (new_state, event)

    def run_single_track(self, frame: pd.DataFrame, scores: np.ndarray, thr: float, kind_label: str, is_fresh: np.ndarray | None=None) -> dict:
        fr = fresh_mask(frame) if is_fresh is None else np.asarray(is_fresh, dtype=bool)
        raw = (np.asarray(scores, dtype=np.float64) >= float(thr)) & fr
        deb = debounce_alarms(frame, raw, steps=self.debounce_steps, max_step_gap_sec=self.max_step_gap_sec)
        n = len(frame)
        fired = np.zeros(n, dtype=bool)
        fired_kind = np.full(n, '', dtype=object)
        tools = frame['tool'].astype(str).to_numpy()
        times = frame['checkpoint_time'].to_numpy(dtype=np.float64)
        order = np.lexsort((times, tools))
        tl, tm, da = (tools[order], times[order], deb[order])
        dispatches: list[dict] = []
        last_tool = ''
        active_until = _NEG_INF_TS
        for pos in range(n):
            if not da[pos]:
                continue
            cur_tool = tl[pos]
            cur_t = tm[pos]
            if cur_tool != last_tool:
                last_tool = cur_tool
                active_until = _NEG_INF_TS
            if cur_t >= active_until:
                orig_i = int(order[pos])
                fired[orig_i] = True
                fired_kind[orig_i] = kind_label
                active_until = cur_t + self.cooldown_sec
                dispatches.append({'dispatch_id': len(dispatches), 'row_idx': orig_i, 'tool': cur_tool, 't_fire': float(cur_t), 't_expire': float(active_until), 'kind': kind_label, 'is_escalation': False, 'is_p1': kind_label.startswith('P1')})
        return {'deb': deb, 'fired': fired, 'fired_kind': fired_kind, 'dispatches_df': pd.DataFrame(dispatches)}

    def run_batch(self, frame: pd.DataFrame, p1_scores: np.ndarray, p2_scores: np.ndarray, is_fresh: np.ndarray | None=None) -> dict:
        fr = fresh_mask(frame) if is_fresh is None else np.asarray(is_fresh, dtype=bool)
        deb_p1 = debounce_alarms(frame, (np.asarray(p1_scores, dtype=np.float64) >= self.thr_p1) & fr, steps=self.debounce_steps, max_step_gap_sec=self.max_step_gap_sec)
        deb_p2 = debounce_alarms(frame, (np.asarray(p2_scores, dtype=np.float64) >= self.thr_p2) & fr, steps=self.debounce_steps, max_step_gap_sec=self.max_step_gap_sec)
        n = len(frame)
        fired_all = np.zeros(n, dtype=bool)
        fired_base = np.zeros(n, dtype=bool)
        fired_esc = np.zeros(n, dtype=bool)
        fired_kind = np.full(n, '', dtype=object)
        tools = frame['tool'].astype(str).to_numpy()
        times = frame['checkpoint_time'].to_numpy(dtype=np.float64)
        order = np.lexsort((times, tools))
        tl, tm = (tools[order], times[order])
        d1, d2 = (deb_p1[order], deb_p2[order])
        dispatches: list[dict] = []
        last_tool = ''
        p1_until = _NEG_INF_TS
        p2_until = _NEG_INF_TS
        for pos in range(n):
            if not (d1[pos] or d2[pos]):
                continue
            cur_tool = tl[pos]
            cur_t = tm[pos]
            if cur_tool != last_tool:
                last_tool = cur_tool
                p1_until = _NEG_INF_TS
                p2_until = _NEG_INF_TS
            orig_i = int(order[pos])
            if d1[pos]:
                if cur_t < p1_until:
                    continue
                if cur_t < p2_until:
                    kind = 'P1_escalation'
                    fired_all[orig_i] = True
                    fired_esc[orig_i] = True
                    fired_kind[orig_i] = kind
                    p1_until = cur_t + self.cooldown_sec
                    p2_until = max(p2_until, cur_t + self.cooldown_sec)
                    dispatches.append({'dispatch_id': len(dispatches), 'row_idx': orig_i, 'tool': cur_tool, 't_fire': float(cur_t), 't_expire': float(p1_until), 'kind': kind, 'is_escalation': True, 'is_p1': True})
                else:
                    kind = 'P1_new'
                    fired_all[orig_i] = True
                    fired_base[orig_i] = True
                    fired_kind[orig_i] = kind
                    p1_until = cur_t + self.cooldown_sec
                    p2_until = cur_t + self.cooldown_sec
                    dispatches.append({'dispatch_id': len(dispatches), 'row_idx': orig_i, 'tool': cur_tool, 't_fire': float(cur_t), 't_expire': float(p1_until), 'kind': kind, 'is_escalation': False, 'is_p1': True})
            elif d2[pos]:
                if cur_t < p2_until:
                    continue
                kind = 'P2_new'
                fired_all[orig_i] = True
                fired_base[orig_i] = True
                fired_kind[orig_i] = kind
                p2_until = cur_t + self.cooldown_sec
                dispatches.append({'dispatch_id': len(dispatches), 'row_idx': orig_i, 'tool': cur_tool, 't_fire': float(cur_t), 't_expire': float(p2_until), 'kind': kind, 'is_escalation': False, 'is_p1': False})
        return {'deb': deb_p1 | deb_p2, 'deb_p1': deb_p1, 'deb_p2': deb_p2, 'fired': fired_all, 'fired_base': fired_base, 'fired_escalation': fired_esc, 'fired_kind': fired_kind, 'dispatches_df': pd.DataFrame(dispatches)}

class OperationalFAEvaluator:

    def __init__(self, frame: pd.DataFrame, hours_col: str='hours_to_cooling_loss', debounce_steps: int=ALARM_DEBOUNCE_STEPS, cooldown_hours: float=ALARM_COOLDOWN_HOURS):
        self.debounce_steps = int(debounce_steps)
        self.cooldown_sec = float(cooldown_hours) * SECONDS_PER_HOUR
        tools = frame['tool'].astype(str).to_numpy()
        times = frame['checkpoint_time'].to_numpy(dtype=np.float64)
        order = np.lexsort((times, tools))
        self.order = order
        self.tl = tools[order]
        self.tm = times[order]
        self.contiguous = np.r_[False, (self.tl[1:] == self.tl[:-1]) & (self.tm[1:] - self.tm[:-1] <= DEBOUNCE_MAX_STEP_GAP_SEC)]
        is_fr = fresh_mask(frame)
        h_vals = frame[hours_col].fillna(NO_FUTURE_FAULT_HOURS).to_numpy(dtype=np.float64)
        self.is_fresh_ord = is_fr[order]
        self.is_norm_fresh_ord = (is_fr & (h_vals >= NORMAL_MIN_HOURS))[order]
        self.normal_weeks = float(self.is_norm_fresh_ord.sum() * CHECKPOINT_MINUTES / (7 * 24 * 60))
        change = np.flatnonzero(np.r_[True, self.tl[1:] != self.tl[:-1], True])
        self.tool_slices = [(int(change[i]), int(change[i + 1])) for i in range(len(change) - 1)]

    def count_fa_episodes_operational(self, full_scores: np.ndarray, thr: float) -> tuple[int, float]:
        s_ord = np.asarray(full_scores, dtype=np.float64)[self.order]
        a = (s_ord >= float(thr)) & self.is_fresh_ord
        if self.debounce_steps <= 1:
            deb = a
        elif self.debounce_steps == 2:
            deb = a & np.r_[False, a[:-1]] & self.contiguous
        else:
            is_break = ~a | ~self.contiguous
            idx = np.arange(len(a))
            first_in_grp = np.maximum.accumulate(np.where(is_break, idx, 0))
            run_len = np.where(a, idx - first_in_grp + (~is_break[first_in_grp]).astype(int), 0)
            deb = run_len >= self.debounce_steps
        fa_episodes = 0
        for s_i, e_i in self.tool_slices:
            rel_idx = np.flatnonzero(deb[s_i:e_i])
            if len(rel_idx) == 0:
                continue
            last_t = _NEG_INF_TS
            tm_sub = self.tm[s_i:e_i]
            norm_sub = self.is_norm_fresh_ord[s_i:e_i]
            for r_pos in rel_idx:
                ft = tm_sub[r_pos]
                if ft - last_t >= self.cooldown_sec:
                    last_t = ft
                    if norm_sub[r_pos]:
                        fa_episodes += 1
        fa_wk = float(fa_episodes / self.normal_weeks) if self.normal_weeks > 0 else float('nan')
        return (fa_episodes, fa_wk)

    def fa_per_week_from_full_scores(self, full_scores: np.ndarray, thr: float) -> float:
        return self.count_fa_episodes_operational(full_scores, thr)[1]

    def threshold_for_fa_week(self, full_scores: np.ndarray, target_fa_wk: float) -> float:
        s_ord = np.asarray(full_scores, dtype=np.float64)[self.order]
        norm_s = s_ord[self.is_norm_fresh_ord & np.isfinite(s_ord)]
        if len(norm_s) < 100:
            return 0.5
        q_grid = np.linspace(0.75, 0.9985, 24)
        best_thr = float(np.quantile(norm_s, 0.95))
        best_diff = np.inf
        lo_q, hi_q = (0.75, 0.9985)
        for q in q_grid:
            thr = float(np.quantile(norm_s, q))
            fa_wk = self.fa_per_week_from_full_scores(full_scores, thr)
            if not np.isfinite(fa_wk):
                continue
            diff = abs(fa_wk - target_fa_wk)
            if diff < best_diff:
                best_diff = diff
                best_thr = thr
            if fa_wk > target_fa_wk:
                lo_q = q
            else:
                hi_q = q
                break
        for _ in range(10):
            mid_q = 0.5 * (lo_q + hi_q)
            thr = float(np.quantile(norm_s, mid_q))
            fa_wk = self.fa_per_week_from_full_scores(full_scores, thr)
            if not np.isfinite(fa_wk):
                break
            diff = abs(fa_wk - target_fa_wk)
            if diff < best_diff:
                best_diff = diff
                best_thr = thr
            if fa_wk > target_fa_wk:
                lo_q = mid_q
            else:
                hi_q = mid_q
        return best_thr

def calibrate_threshold_wide(op_fa_ev: OperationalFAEvaluator, scores: np.ndarray, target_fa_wk: float) -> tuple[float, int, float]:
    thr = op_fa_ev.threshold_for_fa_week(scores, target_fa_wk)
    ep, fa_wk = op_fa_ev.count_fa_episodes_operational(scores, thr)
    if abs(fa_wk - target_fa_wk) <= max(0.08, 0.03 * target_fa_wk):
        return (float(thr), int(ep), float(fa_wk))
    s_ord = np.asarray(scores, dtype=np.float64)[op_fa_ev.order]
    norm_s = s_ord[op_fa_ev.is_norm_fresh_ord & np.isfinite(s_ord)]
    q_grid = np.linspace(0.15, 0.9985, 60)
    best_thr, best_ep, best_fa = (thr, ep, fa_wk)
    best_diff = abs(fa_wk - target_fa_wk)
    lo_q, hi_q = (0.15, 0.9985)
    for q in q_grid:
        t_cand = float(np.quantile(norm_s, q))
        c_ep, c_fa = op_fa_ev.count_fa_episodes_operational(scores, t_cand)
        if not np.isfinite(c_fa):
            continue
        diff = abs(c_fa - target_fa_wk)
        if diff < best_diff:
            best_diff, best_thr, best_ep, best_fa = (diff, t_cand, c_ep, c_fa)
        if c_fa > target_fa_wk:
            lo_q = q
        else:
            hi_q = q
            break
    for _ in range(14):
        mid_q = 0.5 * (lo_q + hi_q)
        t_cand = float(np.quantile(norm_s, mid_q))
        c_ep, c_fa = op_fa_ev.count_fa_episodes_operational(scores, t_cand)
        if not np.isfinite(c_fa):
            break
        diff = abs(c_fa - target_fa_wk)
        if diff < best_diff:
            best_diff, best_thr, best_ep, best_fa = (diff, t_cand, c_ep, c_fa)
        if c_fa > target_fa_wk:
            lo_q = mid_q
        else:
            hi_q = mid_q
    return (float(best_thr), int(best_ep), float(best_fa))

def check_pressure_high_r2_r4(last_gap_hours: float | None, hours_since_restart: float | None, hours_since_fault_pressure_high: float | None) -> dict[str, bool]:
    gap = 0.0 if last_gap_hours is None or not np.isfinite(last_gap_hours) else float(last_gap_hours)
    rs = 1000000000.0 if hours_since_restart is None or not np.isfinite(hours_since_restart) else float(hours_since_restart)
    h_hi = 1000000000.0 if hours_since_fault_pressure_high is None or not np.isfinite(hours_since_fault_pressure_high) else float(hours_since_fault_pressure_high)
    r2 = gap >= R2_MIN_GAP_HOURS and rs <= R2_MAX_RESTART_HOURS
    r4 = r2 or h_hi <= R4_MAX_PREV_HIGH_HOURS
    return {'R2': bool(r2), 'R4': bool(r4)}

def evaluate_pressure_high_rules_batch(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    gap = frame['last_gap_hours'].fillna(0.0).to_numpy(dtype=np.float64)
    rs = frame['hours_since_restart'].fillna(1000000000.0).to_numpy(dtype=np.float64)
    h_hi = frame['hours_since_fault_pressure_high'].fillna(1000000000.0).to_numpy(dtype=np.float64)
    r2 = (gap >= R2_MIN_GAP_HOURS) & (rs <= R2_MAX_RESTART_HOURS)
    r4 = r2 | (h_hi <= R4_MAX_PREV_HIGH_HOURS)
    return {'R2': r2, 'R4': r4}
