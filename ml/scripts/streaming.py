"""
streaming.py
============
장비별 10분 체크포인트 단위로 4초 원천 텔레메트리와 고장 이벤트를 증분 수신해
D0 18피처 산출 -> 3-GBDT 앙상블 추론 -> 운영 경보 상태머신 -> 근사 TreeSHAP 원인진단까지
단일 호출로 처리하는 스트리밍 워커 API (PostgreSQL / TimescaleDB 연동 대비).

특징:
  - ToolStreamState: DB JSONB 컬럼에 그대로 영속화 가능한 경량 스칼라 상태 (~1KB/장비).
  - 메모리 내 24h 슬라이딩 식각 버퍼 유지 + 재시작 시 `load_state(..., warmup_raw_df=...)`로 복구.
  - 단일 운영 전처리기(ref<=0.55)와 3-폴드 전처리기 리스트([0.40, 0.475, 0.55]) 모두 지원.
  - 반환 payload가 `ml/docs/db_handoff_model.md`의 `predictions`, `alarms`, `alarm_causes`,
    `alarm_state` 스키마와 직접 대응한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alarm import AlarmState, OperationalAlarmStateMachine, check_pressure_high_r2_r4
from config import (
    ALARM_COOLDOWN_HOURS,
    COUNTER_RESET_DROP_THRESHOLD,
    D0_FEATURES,
    D0_USAGE_COUNTER_COLUMNS,
    FAULT_TYPES,
    FEATURE_HISTORY_DAYS,
    FRESH_WINDOW_MAX_MINUTES,
    GAP_EVENT_MINUTES,
    MIN_ROWS_IN_WINDOW,
    POST_FAULT_EXCLUDE_HOURS,
    ROBUST_Z_CLIP,
    SECONDS_PER_HOUR,
    SHUTTER_COLUMN,
    TIME_COLUMN,
    WINDOW_ROWS,
)
from explain import EnsembleTreeSHAPExplainer, to_alarm_causes_records
from features import FeaturePreprocessor
from model import D0EnsembleModel

_NEG_INF_TS = -1e18


@dataclass
class ToolStreamState:
    """장비 1대의 스트리밍 영속 상태 (JSON 직렬화 가능)."""

    tool_id: str
    alarm_state: AlarmState
    next_dispatch_id: int = 0
    last_raw_ts: float | None = None
    last_counter_vals: dict[str, float] = field(default_factory=dict)
    last_reset_ts: dict[str, float | None] = field(
        default_factory=lambda: {c: None for c in D0_USAGE_COUNTER_COLUMNS}
    )
    etch_rows_since_source_reset: int = 0
    post_reset_p_sums: list[float] = field(default_factory=list)
    post_reset_p_count: int = 0
    post_reset_p_baselines: list[float | None] = field(default_factory=list)
    last_clean_restart_ts: float | None = None
    last_clean_gap_hours: float | None = None
    last_etch_ts: float | None = None
    current_session_start_ts: float | None = None
    last_fault_ts_by_type: dict[str, float | None] = field(
        default_factory=lambda: {"any": None, **{ft: None for ft in FAULT_TYPES}}
    )
    recent_fault_times_7d: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "tool_id": self.tool_id,
            "alarm_state": self.alarm_state.to_dict(),
            "next_dispatch_id": int(self.next_dispatch_id),
            "last_raw_ts": self.last_raw_ts,
            "last_counter_vals": {k: float(v) for k, v in self.last_counter_vals.items()},
            "last_reset_ts": {k: (None if v is None else float(v)) for k, v in self.last_reset_ts.items()},
            "etch_rows_since_source_reset": int(self.etch_rows_since_source_reset),
            "post_reset_p_sums": [float(x) for x in self.post_reset_p_sums],
            "post_reset_p_count": int(self.post_reset_p_count),
            "post_reset_p_baselines": [None if x is None else float(x) for x in self.post_reset_p_baselines],
            "last_clean_restart_ts": self.last_clean_restart_ts,
            "last_clean_gap_hours": self.last_clean_gap_hours,
            "last_etch_ts": self.last_etch_ts,
            "current_session_start_ts": self.current_session_start_ts,
            "last_fault_ts_by_type": {
                k: (None if v is None else float(v)) for k, v in self.last_fault_ts_by_type.items()
            },
            "recent_fault_times_7d": [float(x) for x in self.recent_fault_times_7d],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ToolStreamState":
        return cls(
            tool_id=str(d["tool_id"]),
            alarm_state=AlarmState.from_dict(d["alarm_state"]),
            next_dispatch_id=int(d.get("next_dispatch_id", 0)),
            last_raw_ts=None if d.get("last_raw_ts") is None else float(d["last_raw_ts"]),
            last_counter_vals={k: float(v) for k, v in d.get("last_counter_vals", {}).items()},
            last_reset_ts={
                c: (None if d.get("last_reset_ts", {}).get(c) is None else float(d["last_reset_ts"][c]))
                for c in D0_USAGE_COUNTER_COLUMNS
            },
            etch_rows_since_source_reset=int(d.get("etch_rows_since_source_reset", 0)),
            post_reset_p_sums=[float(x) for x in d.get("post_reset_p_sums", [])],
            post_reset_p_count=int(d.get("post_reset_p_count", 0)),
            post_reset_p_baselines=[
                None if x is None else float(x) for x in d.get("post_reset_p_baselines", [])
            ],
            last_clean_restart_ts=None if d.get("last_clean_restart_ts") is None else float(d["last_clean_restart_ts"]),
            last_clean_gap_hours=None if d.get("last_clean_gap_hours") is None else float(d["last_clean_gap_hours"]),
            last_etch_ts=None if d.get("last_etch_ts") is None else float(d["last_etch_ts"]),
            current_session_start_ts=(
                None if d.get("current_session_start_ts") is None else float(d["current_session_start_ts"])
            ),
            last_fault_ts_by_type={
                k: (None if d.get("last_fault_ts_by_type", {}).get(k) is None else float(d["last_fault_ts_by_type"][k]))
                for k in ("any", *FAULT_TYPES)
            },
            recent_fault_times_7d=[float(x) for x in d.get("recent_fault_times_7d", [])],
        )


class _RollingEtchBuffer:
    """장비 1대의 최근 24h 정규화 식각 버퍼 (최대 ~21,600행/장비)."""

    def __init__(self, n_preps: int):
        self.n_preps = n_preps
        self.times = np.empty(0, dtype=np.float64)
        # fold별 shape: (n_rows, 5) — [pbn_clip, rot_clip, p_clip, flow_clip, ion_below_n3]
        self.vals: list[np.ndarray] = [np.empty((0, 5), dtype=np.float64) for _ in range(n_preps)]
        self.is_const: list[np.ndarray] = [np.zeros(5, dtype=bool) for _ in range(n_preps)]

    def append(
        self,
        new_times: np.ndarray,
        norm_by_prep: list[np.ndarray],
        const_by_prep: list[np.ndarray],
    ) -> None:
        if len(new_times) == 0:
            return
        self.times = np.concatenate([self.times, new_times])
        for k in range(self.n_preps):
            self.vals[k] = np.vstack([self.vals[k], norm_by_prep[k]]) if len(self.vals[k]) else norm_by_prep[k]
            self.is_const[k] = const_by_prep[k]

    def prune_before(self, cutoff_ts: float, keep_min_tail: int = WINDOW_ROWS) -> None:
        if len(self.times) <= keep_min_tail:
            return
        idx = int(np.searchsorted(self.times, cutoff_ts, side="right"))
        idx = min(idx, len(self.times) - keep_min_tail)
        if idx > 0:
            self.times = self.times[idx:]
            for k in range(self.n_preps):
                self.vals[k] = self.vals[k][idx:]


class StreamingWorker:
    """
    10분 체크포인트 단위 증분 추론·경보·SHAP 원인진단 워커.

    사용 예:
      worker = StreamingWorker(ensemble, preprocessor)
      res = worker.process_checkpoint(tool_id="01M02", checkpoint_time=t, raw_chunk_df=chunk, new_fault_events=evs)
    """

    def __init__(
        self,
        ensemble: D0EnsembleModel,
        preprocessors: FeaturePreprocessor | list[FeaturePreprocessor],
        thr_p1: float | None = None,
        thr_p2: float | None = None,
        model_version: str = "d0_unweighted_v1.0",
        compute_shap_on_alarm: bool = True,
        rule_cooldown_hours: float = ALARM_COOLDOWN_HOURS,
    ):
        self.ensemble = ensemble
        self.preprocessors = list(preprocessors) if isinstance(preprocessors, (list, tuple)) else [preprocessors]
        self.n_preps = len(self.preprocessors)
        self.model_version = model_version
        self.compute_shap_on_alarm = bool(compute_shap_on_alarm)
        self.rule_cooldown_sec = float(rule_cooldown_hours) * SECONDS_PER_HOUR

        self.alarm_sm = OperationalAlarmStateMachine(
            thr_p1=ensemble.thr_p1 if thr_p1 is None else float(thr_p1),
            thr_p2=ensemble.thr_p2 if thr_p2 is None else float(thr_p2),
        )
        self.explainer = EnsembleTreeSHAPExplainer(ensemble)
        self._states: dict[str, ToolStreamState] = {}
        self._buffers: dict[str, _RollingEtchBuffer] = {}

    def _get_or_init(self, tool_id: str) -> tuple[ToolStreamState, _RollingEtchBuffer]:
        if tool_id not in self._states:
            self._states[tool_id] = ToolStreamState(
                tool_id=tool_id,
                alarm_state=AlarmState(tool=tool_id),
                post_reset_p_sums=[0.0] * self.n_preps,
                post_reset_p_baselines=[None] * self.n_preps,
            )
            self._buffers[tool_id] = _RollingEtchBuffer(self.n_preps)
        return self._states[tool_id], self._buffers[tool_id]

    def export_state(self, tool_id: str) -> dict:
        """장비의 영속 상태 dict를 반환한다 (DB JSONB 저장용)."""
        st, _ = self._get_or_init(tool_id)
        return st.to_dict()

    def load_state(
        self,
        state_dict: dict,
        warmup_raw_df: pd.DataFrame | None = None,
        warmup_fault_events: pd.DataFrame | list[dict] | None = None,
    ) -> None:
        """저장된 상태 dict를 복원하고, 선택적으로 최근 24h 원천 텔레메트리로 슬라이딩 버퍼를 워밍업한다."""
        st = ToolStreamState.from_dict(state_dict)
        if len(st.post_reset_p_sums) != self.n_preps:
            st.post_reset_p_sums = [0.0] * self.n_preps
            st.post_reset_p_baselines = [None] * self.n_preps
        buf = _RollingEtchBuffer(self.n_preps)
        self._states[st.tool_id] = st
        self._buffers[st.tool_id] = buf
        if warmup_fault_events is not None:
            self._ingest_faults(st, warmup_fault_events, cutoff_ts=st.last_raw_ts or float("inf"))
        if warmup_raw_df is not None and len(warmup_raw_df) > 0:
            self._fill_etch_buffer_only(st.tool_id, buf, warmup_raw_df)

    def _fill_etch_buffer_only(self, tool_id: str, buf: _RollingEtchBuffer, raw_df: pd.DataFrame) -> None:
        etch_df = raw_df.loc[raw_df[SHUTTER_COLUMN] == 1].sort_values(TIME_COLUMN, kind="stable")
        if len(etch_df) == 0:
            return
        etch_t = etch_df[TIME_COLUMN].to_numpy(dtype=np.float64)
        norm_by_prep, const_by_prep = self._transform_etch_chunk(tool_id, etch_df)
        buf.append(etch_t, norm_by_prep, const_by_prep)

    def _transform_etch_chunk(
        self,
        tool_id: str,
        etch_df: pd.DataFrame,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """5개 D0 센서를 각 전처리기로 정규화하고 [pbn, rot, p, flow, ion_below_n3] 행렬 생성."""
        norm_by_prep: list[np.ndarray] = []
        const_by_prep: list[np.ndarray] = []
        for prep in self.preprocessors:
            st_norm = prep.tool_stats[tool_id]
            ch_idx = {c: i for i, c in enumerate(st_norm.channels)}
            raw_norm = prep.normalize_etching(tool_id, etch_df)
            scales = np.asarray(st_norm.tool_scale, dtype=np.float64)
            is_c = np.array([
                not (scales[ch_idx["ETCHPBNGASREADBACK"]] > 1e-6),
                not (scales[ch_idx["ACTUALROTATIONANGLE"]] > 1e-6),
                not (scales[ch_idx["FLOWCOOLPRESSURE"]] > 1e-6),
                not (scales[ch_idx["FLOWCOOLFLOWRATE"]] > 1e-6),
                not (scales[ch_idx["IONGAUGEPRESSURE"]] > 1e-6),
            ], dtype=bool)
            out = np.zeros((len(etch_df), 5), dtype=np.float64)
            for j, ch in enumerate([
                "ETCHPBNGASREADBACK",
                "ACTUALROTATIONANGLE",
                "FLOWCOOLPRESSURE",
                "FLOWCOOLFLOWRATE",
            ]):
                if not is_c[j]:
                    v = np.nan_to_num(raw_norm[:, ch_idx[ch]], nan=0.0)
                    out[:, j] = np.clip(v, -ROBUST_Z_CLIP, ROBUST_Z_CLIP)
            if not is_c[4]:
                ion_v = np.nan_to_num(raw_norm[:, ch_idx["IONGAUGEPRESSURE"]], nan=0.0)
                out[:, 4] = (ion_v < -3.0).astype(np.float64)
            norm_by_prep.append(out)
            const_by_prep.append(is_c)
        return norm_by_prep, const_by_prep

    def _ingest_faults(
        self,
        st: ToolStreamState,
        new_fault_events: pd.DataFrame | list[dict] | None,
        cutoff_ts: float,
    ) -> None:
        if new_fault_events is None:
            return
        if isinstance(new_fault_events, pd.DataFrame):
            if len(new_fault_events) == 0:
                return
            records = new_fault_events[["event_time", "fault_type"]].to_dict("records")
        else:
            records = list(new_fault_events)
        if not records:
            return

        seen = set(st.recent_fault_times_7d)
        for rec in records:
            ft_ts = float(rec["event_time"])
            if ft_ts > cutoff_ts:
                continue
            ftype = str(rec["fault_type"])
            prev_any = st.last_fault_ts_by_type.get("any")
            if prev_any is None or ft_ts > prev_any:
                st.last_fault_ts_by_type["any"] = ft_ts
            if ftype in FAULT_TYPES:
                prev_t = st.last_fault_ts_by_type.get(ftype)
                if prev_t is None or ft_ts > prev_t:
                    st.last_fault_ts_by_type[ftype] = ft_ts
            if ft_ts not in seen:
                seen.add(ft_ts)
                st.recent_fault_times_7d.append(ft_ts)
        st.recent_fault_times_7d.sort()
        if np.isfinite(cutoff_ts):
            min_keep = cutoff_ts - (FEATURE_HISTORY_DAYS * 24.0 + 24.0) * SECONDS_PER_HOUR
            if st.last_raw_ts is not None:
                min_keep = min(min_keep, st.last_raw_ts - POST_FAULT_EXCLUDE_HOURS * SECONDS_PER_HOUR)
            st.recent_fault_times_7d = [x for x in st.recent_fault_times_7d if x >= min_keep]

    def _ingest_raw_chunk(
        self,
        st: ToolStreamState,
        buf: _RollingEtchBuffer,
        raw_chunk_df: pd.DataFrame | None,
        checkpoint_time: float,
    ) -> None:
        if raw_chunk_df is None or len(raw_chunk_df) == 0:
            return
        df = raw_chunk_df[raw_chunk_df[TIME_COLUMN] <= checkpoint_time]
        if st.last_raw_ts is not None:
            df = df[df[TIME_COLUMN] > st.last_raw_ts]
        if len(df) == 0:
            return
        df = df.sort_values(TIME_COLUMN, kind="stable").reset_index(drop=True)

        times = df[TIME_COLUMN].to_numpy(dtype=np.float64)
        shutter = df[SHUTTER_COLUMN].to_numpy()
        counters = {c: df[c].to_numpy(dtype=np.float64) for c in D0_USAGE_COUNTER_COLUMNS}

        # 1) 비고장 공백·재가동 추적 (R2/R4용)
        gap_min_sec = GAP_EVENT_MINUTES * 60.0
        excl_sec = POST_FAULT_EXCLUDE_HOURS * SECONDS_PER_HOUR
        ev_arr = np.asarray(st.recent_fault_times_7d, dtype=np.float64)

        prev_t = st.last_raw_ts
        for i in range(len(times)):
            cur_t = float(times[i])
            if prev_t is not None:
                dt = cur_t - prev_t
                if dt >= gap_min_sec:
                    has_fault_in_gap = False
                    if len(ev_arr) > 0:
                        lo_i = np.searchsorted(ev_arr, prev_t - excl_sec, side="left")
                        hi_i = np.searchsorted(ev_arr, cur_t, side="right")
                        has_fault_in_gap = (hi_i - lo_i) > 0
                    if not has_fault_in_gap:
                        st.last_clean_restart_ts = cur_t
                        st.last_clean_gap_hours = dt / SECONDS_PER_HOUR
            prev_t = cur_t

        # 2) 식각 행 정규화 (버퍼 + post-reset 기준선 계산 공용)
        etch_mask = shutter == 1
        etch_df = df.loc[etch_mask].reset_index(drop=True)
        norm_by_prep, const_by_prep = (
            self._transform_etch_chunk(st.tool_id, etch_df) if len(etch_df) > 0 else ([], [])
        )
        etch_pos_map = np.full(len(times), -1, dtype=np.int64)
        if len(etch_df) > 0:
            etch_pos_map[etch_mask] = np.arange(len(etch_df), dtype=np.int64)

        # 3) 카운터 리셋 및 소스 리셋 이후 식각/24h 압력 기준선 누적
        for i in range(len(times)):
            cur_t = float(times[i])
            for c in D0_USAGE_COUNTER_COLUMNS:
                val = float(counters[c][i])
                prev_v = st.last_counter_vals.get(c)
                if prev_v is not None and np.isfinite(val) and np.isfinite(prev_v):
                    if (val - prev_v) < -COUNTER_RESET_DROP_THRESHOLD:
                        st.last_reset_ts[c] = cur_t
                        if c == "ETCHSOURCEUSAGE":
                            st.etch_rows_since_source_reset = 0
                            st.post_reset_p_sums = [0.0] * self.n_preps
                            st.post_reset_p_count = 0
                            st.post_reset_p_baselines = [None] * self.n_preps
                if np.isfinite(val):
                    st.last_counter_vals[c] = val

            ep = int(etch_pos_map[i])
            if ep >= 0:
                if st.last_etch_ts is None or (cur_t - st.last_etch_ts) >= gap_min_sec:
                    st.current_session_start_ts = cur_t
                st.last_etch_ts = cur_t

                src_r = st.last_reset_ts.get("ETCHSOURCEUSAGE")
                if src_r is not None and cur_t >= src_r:
                    st.etch_rows_since_source_reset += 1
                    if cur_t <= src_r + 24.0 * SECONDS_PER_HOUR:
                        st.post_reset_p_count += 1
                        for k in range(self.n_preps):
                            if not const_by_prep[k][2]:
                                st.post_reset_p_sums[k] += float(norm_by_prep[k][ep, 2])
                        if st.post_reset_p_count >= 100:
                            for k in range(self.n_preps):
                                if not const_by_prep[k][2]:
                                    st.post_reset_p_baselines[k] = st.post_reset_p_sums[k] / st.post_reset_p_count

        if len(etch_df) > 0:
            buf.append(etch_df[TIME_COLUMN].to_numpy(dtype=np.float64), norm_by_prep, const_by_prep)

        st.last_raw_ts = float(times[-1])
        buf.prune_before(checkpoint_time - 24.0 * SECONDS_PER_HOUR)

    def _compute_feature_vectors(
        self,
        st: ToolStreamState,
        buf: _RollingEtchBuffer,
        checkpoint_time: float,
    ) -> tuple[list[np.ndarray], dict[str, float | None], dict[str, float | None]]:
        t = float(checkpoint_time)

        # 1) 고장 이력 8피처 (전 폴드 공통)
        def _h_since(ts: float | None) -> float:
            return float("nan") if ts is None else (t - ts) / SECONDS_PER_HOUR

        h_any = _h_since(st.last_fault_ts_by_type.get("any"))
        h_pl = _h_since(st.last_fault_ts_by_type.get("pressure_low"))
        h_ph = _h_since(st.last_fault_ts_by_type.get("pressure_high"))
        h_lk = _h_since(st.last_fault_ts_by_type.get("leak"))

        ev_arr = np.asarray(st.recent_fault_times_7d, dtype=np.float64)
        if len(ev_arr) > 0:
            f_24h = float(np.searchsorted(ev_arr, t, side="right") - np.searchsorted(ev_arr, t - 24.0 * SECONDS_PER_HOUR, side="right"))
            f_7d = float(np.searchsorted(ev_arr, t, side="right") - np.searchsorted(ev_arr, t - FEATURE_HISTORY_DAYS * 24.0 * SECONDS_PER_HOUR, side="right"))
        else:
            f_24h = f_7d = 0.0

        pl_fill = h_pl if np.isfinite(h_pl) else 1e6
        lk_fill = h_lk if np.isfinite(h_lk) else 1e6
        h_cool_raw = min(pl_fill, lk_fill)
        h_cool = float("nan") if h_cool_raw >= 1e6 else h_cool_raw
        log1p_cool = float(np.log1p(np.clip(h_cool_raw, 0.0, 2000.0)))

        # 2) PM 리셋 4피처 (전 폴드 공통)
        src_r = st.last_reset_ts.get("ETCHSOURCEUSAGE")
        aux_r = st.last_reset_ts.get("ETCHAUXSOURCETIMER")
        aux2_r = st.last_reset_ts.get("ETCHAUX2SOURCETIMER")
        h_src = _h_since(src_r)
        h_aux = _h_since(aux_r)
        h_aux2 = _h_since(aux2_r)
        etch_h_src = float(st.etch_rows_since_source_reset * 4.0 / SECONDS_PER_HOUR) if src_r is not None else float("nan")

        # 3) 센서 6피처 (전처리기 폴드별 계산)
        bt = buf.times
        w6_mask = (bt > t - 6.0 * SECONDS_PER_HOUR) & (bt <= t)
        w24_mask = (bt > t - 24.0 * SECONDS_PER_HOUR) & (bt <= t)
        n6 = int(w6_mask.sum())
        n24 = int(w24_mask.sum())

        if st.current_session_start_ts is not None and len(bt) > 0:
            sess_idx = np.flatnonzero((bt >= st.current_session_start_ts) & (bt <= t))
            w100_idx = sess_idx[-WINDOW_ROWS:] if len(sess_idx) >= MIN_ROWS_IN_WINDOW else np.empty(0, dtype=np.int64)
        else:
            w100_idx = np.empty(0, dtype=np.int64)

        fold_vecs: list[np.ndarray] = []
        last_feat_dict: dict[str, float | None] = {}

        for k in range(self.n_preps):
            vk = buf.vals[k]
            ck = buf.is_const[k]

            def _std6(col_i: int) -> float:
                if ck[col_i] or n6 < MIN_ROWS_IN_WINDOW:
                    return float("nan")
                arr = vk[w6_mask, col_i]
                m = float(arr.mean())
                return float(np.sqrt(max(float(np.mean(arr * arr) - m * m), 0.0)))

            pbn_std6 = _std6(0)
            rot_std6 = _std6(1)
            flow_std6 = _std6(3)

            if ck[0] or len(w100_idx) < MIN_ROWS_IN_WINDOW:
                pbn_w100 = float("nan")
            else:
                arr = vk[w100_idx, 0]
                m = float(arr.mean())
                pbn_w100 = float(np.sqrt(max(float(np.mean(arr * arr) - m * m), 0.0)))

            if ck[4] or n24 < MIN_ROWS_IN_WINDOW:
                ion_frac = float("nan")
            else:
                ion_frac = float(vk[w24_mask, 4].mean())

            bl = st.post_reset_p_baselines[k]
            if ck[2] or bl is None or src_r is None or (t - src_r) < 24.0 * SECONDS_PER_HOUR or n6 < MIN_ROWS_IN_WINDOW:
                p_drift = float("nan")
            else:
                p_drift = float(vk[w6_mask, 2].mean()) - float(bl)

            fdict = {
                "hours_since_fault_any": h_any,
                "hours_since_fault_pressure_low": h_pl,
                "hours_since_fault_pressure_high": h_ph,
                "hours_since_fault_leak": h_lk,
                "faults_last_24h": f_24h,
                "faults_last_7d": f_7d,
                "hours_since_fault_cooling_loss": h_cool,
                "log1p_hours_since_cooling_loss": log1p_cool,
                "ETCHPBNGASREADBACK__std_6h": pbn_std6,
                "ACTUALROTATIONANGLE__std_6h": rot_std6,
                "etch_hours_since_source_reset": etch_h_src,
                "ETCHPBNGASREADBACK__w100_std": pbn_w100,
                "FLOWCOOLPRESSURE__drift_vs_post_reset": p_drift,
                "FLOWCOOLFLOWRATE__std_6h": flow_std6,
                "hours_since_aux2_reset": h_aux2,
                "hours_since_source_reset": h_src,
                "IONGAUGEPRESSURE__frac_below_n3_24h": ion_frac,
                "hours_since_aux_reset": h_aux,
            }
            vec = np.array([fdict[c] for c in D0_FEATURES], dtype=np.float32)[None, :]
            fold_vecs.append(vec)
            last_feat_dict = {c: (None if not np.isfinite(fdict[c]) else float(fdict[c])) for c in D0_FEATURES}

        win_age_min = None if st.last_etch_ts is None else (t - st.last_etch_ts) / 60.0
        h_restart = None if st.last_clean_restart_ts is None else (t - st.last_clean_restart_ts) / SECONDS_PER_HOUR
        meta = {
            "window_age_minutes": win_age_min,
            "last_gap_hours": st.last_clean_gap_hours,
            "hours_since_restart": h_restart,
        }
        return fold_vecs, last_feat_dict, meta

    def process_checkpoint(
        self,
        tool_id: str,
        checkpoint_time: float,
        raw_chunk_df: pd.DataFrame | None = None,
        new_fault_events: pd.DataFrame | list[dict] | None = None,
    ) -> dict:
        """
        장비 1대의 단일 10분 체크포인트를 증분 처리하고 DB 적재용 payload를 반환한다.
        """
        st, buf = self._get_or_init(tool_id)
        t = float(checkpoint_time)

        self._ingest_faults(st, new_fault_events, cutoff_ts=t)
        self._ingest_raw_chunk(st, buf, raw_chunk_df, checkpoint_time=t)

        fold_vecs, feat_dict, meta = self._compute_feature_vectors(st, buf, t)
        win_age = meta["window_age_minutes"]
        is_fresh = bool(win_age is not None and np.isfinite(win_age) and win_age <= FRESH_WINDOW_MAX_MINUTES)

        X_in = fold_vecs if self.n_preps == len(self.ensemble.fold_weights) else fold_vecs[-1]
        out = self.ensemble.predict_proba(X_in)
        p1_prob = float(out["p1_prob"][0])
        p2_prob = float(out["p2_prob"][0])
        p1_logit = float(out["p1_logit"][0])
        p2_logit = float(out["p2_logit"][0])

        # 고압 운영 규칙 R2/R4 판정
        r_flags = check_pressure_high_r2_r4(
            meta["last_gap_hours"],
            meta["hours_since_restart"],
            feat_dict.get("hours_since_fault_pressure_high"),
        )

        # 냉각손실 운영 상태머신 전이
        new_alarm_state, alarm_ev = self.alarm_sm.step(
            state=st.alarm_state,
            checkpoint_time=t,
            p1_prob=p1_prob,
            p2_prob=p2_prob,
            is_fresh=is_fresh,
            next_dispatch_id=st.next_dispatch_id,
        )
        if alarm_ev is not None:
            st.next_dispatch_id += 1

        # 고압 규칙 12h 쿨다운 경보
        rule_alarms: list[dict] = []
        if r_flags["R2"] and t >= new_alarm_state.r2_active_until:
            new_alarm_state.r2_active_until = t + self.rule_cooldown_sec
            rule_alarms.append({
                "tool_id": tool_id,
                "model_version": self.model_version,
                "fired_ts": t,
                "active_until": new_alarm_state.r2_active_until,
                "alarm_domain": "pressure_high_rule",
                "alarm_tier": "PRESSURE_HIGH_R2",
            })
        if r_flags["R4"] and t >= new_alarm_state.r4_active_until:
            new_alarm_state.r4_active_until = t + self.rule_cooldown_sec
            rule_alarms.append({
                "tool_id": tool_id,
                "model_version": self.model_version,
                "fired_ts": t,
                "active_until": new_alarm_state.r4_active_until,
                "alarm_domain": "pressure_high_rule",
                "alarm_tier": "PRESSURE_HIGH_R4",
            })

        st.alarm_state = new_alarm_state

        # 발령 시에만 근사 TreeSHAP 원인 분해 수행
        alarm_payload: dict | None = None
        alarm_causes: list[dict] = []
        shap_detail: dict | None = None

        if alarm_ev is not None:
            w_h = 6 if alarm_ev.is_p1 else 24
            ens_l = p1_logit if alarm_ev.is_p1 else p2_logit
            if self.compute_shap_on_alarm:
                shap_detail = self.explainer.explain_rows(
                    window_hours=w_h, X=X_in, row_indices=[0], ens_logits=np.array([ens_l]),
                )[0]
                alarm_causes = to_alarm_causes_records(alarm_ev.dispatch_id, shap_detail)

            alarm_payload = {
                "alarm_id": alarm_ev.dispatch_id,
                "tool_id": tool_id,
                "model_version": self.model_version,
                "fired_ts": alarm_ev.t_fire,
                "active_until": alarm_ev.t_expire,
                "alarm_domain": "cooling_loss",
                "alarm_tier": alarm_ev.kind,
                "is_escalation": alarm_ev.is_escalation,
                "alarm_prob": alarm_ev.p1_prob if alarm_ev.is_p1 else alarm_ev.p2_prob,
                "threshold_used": alarm_ev.threshold_used,
                "shap_model_track": "P1_6h" if alarm_ev.is_p1 else "P2_24h",
                "base_logit": shap_detail["shap_summary"]["base_logit"] if shap_detail else None,
                "history_abs_share_pct": shap_detail["shap_summary"]["history_abs_share_pct"] if shap_detail else None,
                "sensor_abs_share_pct": shap_detail["shap_summary"]["sensor_abs_share_pct"] if shap_detail else None,
            }

        prediction_payload = {
            "tool_id": tool_id,
            "checkpoint_ts": t,
            "model_version": self.model_version,
            "is_fresh": is_fresh,
            "window_age_minutes": win_age,
            "p1_prob": p1_prob,
            "p2_prob": p2_prob,
            "p1_logit": p1_logit,
            "p2_logit": p2_logit,
            "r2_triggered": r_flags["R2"],
            "r4_triggered": r_flags["R4"],
        }

        return {
            "prediction": prediction_payload,
            "alarm": alarm_payload,
            "rule_alarms": rule_alarms,
            "alarm_causes": alarm_causes,
            "shap_detail": shap_detail,
            "features": feat_dict,
            "alarm_state": st.alarm_state.to_dict(),
            "stream_state": st.to_dict(),
        }
