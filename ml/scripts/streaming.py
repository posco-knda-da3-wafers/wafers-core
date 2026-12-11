"""
streaming.py
============
장비별 10분 체크포인트 단위로 4초 원천 텔레메트리와 고장 이벤트를 증분 수신해
폴드별(ref<=0.40/0.475/0.55) D0 18피처 산출 -> 3-GBDT 앙상블 추론 ->
운영 경보 상태머신 -> 근사 TreeSHAP 원인진단까지 단일 호출로 처리하는 스트리밍 워커 API.

핵심 안전장치 (DB `db/sql/` 스키마 정합 및 프로덕션 방어):
  - P1-1: 폴드별 3개 `FeaturePreprocessor`([0.40, 0.475, 0.55]) 필수 — 단일 전처리기 복제 금지.
  - P1-2: `t <= last_checkpoint_ts` 동일 시각 재입력·역순 시각을 진입부에서 skip(완전 멱등).
  - P2-1: 재시작 후 6h/24h 센서 이력(`warmup_raw_df`) 복원 전에는 발령 및 상태머신 전이 차단
          (`warmup_ready=False`, `require_warmup=True`로 즉시 예외 강제도 지원).
  - P2-2: 전역 고유 `bigint` 호환 양의 정수 `alarm_id` 할당 (외부 시퀀스 `alarm_id_generator`
          주입 지원, `parent_alarm_id` 연계, 장비별 0 충돌 원천 차단).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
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
    LF_FOLDS,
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

WARMUP_HISTORY_HOURS = 24.0


@dataclass
class ToolStreamState:
    """장비 1대의 스트리밍 영속 상태 (DB JSONB 직렬화 가능)."""

    tool_id: str
    alarm_state: AlarmState
    last_checkpoint_ts: float | None = None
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
            "last_checkpoint_ts": self.last_checkpoint_ts,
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
        alarm_st = AlarmState.from_dict(d["alarm_state"])
        raw_last_cp = d.get("last_checkpoint_ts")
        last_cp = alarm_st.last_checkpoint_ts if raw_last_cp is None else float(raw_last_cp)
        return cls(
            tool_id=str(d["tool_id"]),
            alarm_state=alarm_st,
            last_checkpoint_ts=last_cp,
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
    """장비 1대의 최근 24h 정규화 식각 버퍼 및 24h 워밍업 커버리지 추적기."""

    def __init__(self, n_preps: int, required_warmup_sec: float = WARMUP_HISTORY_HOURS * SECONDS_PER_HOUR):
        self.n_preps = n_preps
        self.required_warmup_sec = float(required_warmup_sec)
        self.coverage_start_ts: float | None = None
        self.times = np.empty(0, dtype=np.float64)
        # fold별 shape: (n_rows, 5) — [pbn_clip, rot_clip, p_clip, flow_clip, ion_below_n3]
        self.vals: list[np.ndarray] = [np.empty((0, 5), dtype=np.float64) for _ in range(n_preps)]
        self.is_const: list[np.ndarray] = [np.zeros(5, dtype=bool) for _ in range(n_preps)]

    def mark_coverage(self, start_ts: float) -> None:
        ts = float(start_ts)
        if self.coverage_start_ts is None or ts < self.coverage_start_ts:
            self.coverage_start_ts = ts

    def is_warmup_ready(self, now_ts: float) -> bool:
        if self.coverage_start_ts is None:
            return False
        return (float(now_ts) - self.coverage_start_ts) >= (self.required_warmup_sec - 1e-6)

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


def _validate_fold_preprocessors(
    preprocessors: Sequence[FeaturePreprocessor],
    expected_n_folds: int,
) -> list[FeaturePreprocessor]:
    """폴드별 3개 전처리기(0.40/0.475/0.55) 필수 조건 검증 (단일 전처리기 복제 금지)."""
    if isinstance(preprocessors, FeaturePreprocessor) or not isinstance(preprocessors, Sequence):
        raise ValueError(
            f"폴드별 {expected_n_folds}개 FeaturePreprocessor 시퀀스(ref<=0.40/0.475/0.55)가 필수입니다 "
            "(단일 전처리기 복제 fallback 금지)."
        )
    prep_list = list(preprocessors)
    if len(prep_list) != expected_n_folds:
        raise ValueError(
            f"전처리기 개수 불일치: 받은 개수={len(prep_list)}, 기대 폴드 수={expected_n_folds} "
            "(ref<=0.40/0.475/0.55 3개 필수)."
        )
    expected_refs = [f[1] for f in LF_FOLDS]
    for idx, prep in enumerate(prep_list):
        if not isinstance(prep, FeaturePreprocessor):
            raise TypeError(f"preprocessors[{idx}]는 FeaturePreprocessor여야 합니다: {type(prep)}")
        if prep.ref_frac is not None and idx < len(expected_refs):
            if abs(float(prep.ref_frac) - expected_refs[idx]) > 1e-6:
                raise ValueError(
                    f"폴드 {idx + 1} 전처리기 ref_frac 불일치: got={prep.ref_frac}, expected={expected_refs[idx]}"
                )
    return prep_list


class StreamingWorker:
    """
    10분 체크포인트 단위 증분 추론·경보·SHAP 원인진단 워커.

    사용 예:
      preps = [FeaturePreprocessor.load_json(p) for p in (p1, p2, p3)]
      worker = StreamingWorker(ensemble, preps, alarm_id_generator=db_nextval_fn)
      res = worker.process_checkpoint(tool_id="01M02", checkpoint_time=t, raw_chunk_df=chunk, new_fault_events=evs)
    """

    def __init__(
        self,
        ensemble: D0EnsembleModel,
        preprocessors: Sequence[FeaturePreprocessor],
        thr_p1: float | None = None,
        thr_p2: float | None = None,
        model_version: str = "cooling_3h12h_v1.0",
        compute_shap_on_alarm: bool = True,
        rule_cooldown_hours: float = ALARM_COOLDOWN_HOURS,
        alarm_id_generator: Callable[[], int] | None = None,
        initial_alarm_id: int = 1,
        warmup_hours: float = WARMUP_HISTORY_HOURS,
    ):
        self.ensemble = ensemble
        self.preprocessors = _validate_fold_preprocessors(preprocessors, len(ensemble.fold_weights))
        self.n_preps = len(self.preprocessors)
        self.model_version = model_version
        self.compute_shap_on_alarm = bool(compute_shap_on_alarm)
        self.rule_cooldown_sec = float(rule_cooldown_hours) * SECONDS_PER_HOUR
        self.warmup_sec = float(warmup_hours) * SECONDS_PER_HOUR

        if int(initial_alarm_id) < 1:
            raise ValueError(f"initial_alarm_id는 1 이상의 양의 정수여야 합니다 (DB bigserial 호환): {initial_alarm_id}")
        self._alarm_id_generator = alarm_id_generator
        self._next_alarm_id = int(initial_alarm_id)
        self._issued_alarm_ids: set[int] = set()

        self.alarm_sm = OperationalAlarmStateMachine(
            thr_p1=ensemble.thr_p1 if thr_p1 is None else float(thr_p1),
            thr_p2=ensemble.thr_p2 if thr_p2 is None else float(thr_p2),
        )
        self.explainer = EnsembleTreeSHAPExplainer(ensemble)
        self._states: dict[str, ToolStreamState] = {}
        self._buffers: dict[str, _RollingEtchBuffer] = {}

    def _allocate_alarm_id(self) -> int:
        """전역 고유 양의 정수 alarm_id를 발급한다 (`db/sql/alarms.sql`의 `alarms.id` bigint PK 호환)."""
        if self._alarm_id_generator is not None:
            aid = int(self._alarm_id_generator())
        else:
            aid = self._next_alarm_id
            self._next_alarm_id += 1
        if aid < 1:
            raise ValueError(f"alarm_id는 1 이상의 양의 정수여야 합니다: {aid}")
        if aid in self._issued_alarm_ids:
            raise ValueError(f"중복 alarm_id 발급 감지: {aid}")
        self._issued_alarm_ids.add(aid)
        if aid >= self._next_alarm_id:
            self._next_alarm_id = aid + 1
        return aid

    def _get_or_init(self, tool_id: str) -> tuple[ToolStreamState, _RollingEtchBuffer]:
        if tool_id not in self._states:
            self._states[tool_id] = ToolStreamState(
                tool_id=tool_id,
                alarm_state=AlarmState(tool=tool_id),
                post_reset_p_sums=[0.0] * self.n_preps,
                post_reset_p_baselines=[None] * self.n_preps,
            )
            self._buffers[tool_id] = _RollingEtchBuffer(self.n_preps, required_warmup_sec=self.warmup_sec)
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
        *,
        warmup_window_start_ts: float | None = None,
        require_warmup: bool = False,
    ) -> None:
        """
        저장된 상태 dict를 복원하고, 최근 24h 원천 텔레메트리(`warmup_raw_df`)로 슬라이딩 버퍼를 복원한다.
        - `require_warmup=True`: 24h 센서 이력이 부족하면 즉시 ValueError 발생.
        - `require_warmup=False`(기본): 버퍼 이력이 24h 미만이면 이후 체크포인트에서
          24h 이력이 충족될 때까지 경보 발령과 상태머신 전이를 자동 차단(`warmup_ready=False`).
        """
        st = ToolStreamState.from_dict(state_dict)
        if len(st.post_reset_p_sums) != self.n_preps:
            raise ValueError(
                f"저장된 상태의 폴드 수({len(st.post_reset_p_sums)})가 워커 폴드 수({self.n_preps})와 불일치합니다."
            )
        if st.alarm_state.active_alarm_id is not None:
            aid_existing = int(st.alarm_state.active_alarm_id)
            self._issued_alarm_ids.add(aid_existing)
            if aid_existing >= self._next_alarm_id:
                self._next_alarm_id = aid_existing + 1

        buf = _RollingEtchBuffer(self.n_preps, required_warmup_sec=self.warmup_sec)
        if warmup_window_start_ts is not None:
            buf.mark_coverage(float(warmup_window_start_ts))
        if warmup_fault_events is not None:
            self._ingest_faults(st, warmup_fault_events, cutoff_ts=st.last_raw_ts or float("inf"))
        if warmup_raw_df is not None and len(warmup_raw_df) > 0:
            raw_min_t = float(warmup_raw_df[TIME_COLUMN].min())
            buf.mark_coverage(raw_min_t)
            self._fill_etch_buffer_only(st.tool_id, buf, warmup_raw_df)

        if require_warmup:
            ref_ts = st.last_checkpoint_ts if st.last_checkpoint_ts is not None else st.last_raw_ts
            # 다음 10분 체크포인트(ref_ts + 600s) 기준으로 24h 커버리지 확보 여부 검사
            check_ts = (float(ref_ts) + 600.0) if ref_ts is not None else None
            if buf.coverage_start_ts is None or (check_ts is not None and not buf.is_warmup_ready(check_ts)):
                raise ValueError(
                    f"장비 {st.tool_id} 재시작 복원에 최소 {self.warmup_sec / SECONDS_PER_HOUR:.0f}h "
                    "센서 이력(warmup_raw_df)이 필요합니다."
                )

        self._states[st.tool_id] = st
        self._buffers[st.tool_id] = buf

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
        """5개 D0 센서를 3개 폴드 전처리기로 정규화하고 [pbn, rot, p, flow, ion_below_n3] 행렬 생성."""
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
        buf.mark_coverage(float(times[0]))
        shutter = df[SHUTTER_COLUMN].to_numpy()
        counters = {c: df[c].to_numpy(dtype=np.float64) for c in D0_USAGE_COUNTER_COLUMNS}

        # 1) 비고장 공백·재가동 추적 (R2/R4용 — 벡터화)
        gap_min_sec = GAP_EVENT_MINUTES * 60.0
        excl_sec = POST_FAULT_EXCLUDE_HOURS * SECONDS_PER_HOUR
        ev_arr = np.asarray(st.recent_fault_times_7d, dtype=np.float64)

        if st.last_raw_ts is not None:
            t_ext = np.concatenate([[st.last_raw_ts], times])
        else:
            t_ext = times
        dt_all = np.diff(t_ext)
        gap_pos = np.flatnonzero(dt_all >= gap_min_sec)
        for gp in gap_pos:
            g_start = float(t_ext[gp])
            g_end = float(t_ext[gp + 1])
            has_fault_in_gap = False
            if len(ev_arr) > 0:
                lo_i = np.searchsorted(ev_arr, g_start - excl_sec, side="left")
                hi_i = np.searchsorted(ev_arr, g_end, side="right")
                has_fault_in_gap = (hi_i - lo_i) > 0
            if not has_fault_in_gap:
                st.last_clean_restart_ts = g_end
                st.last_clean_gap_hours = (g_end - g_start) / SECONDS_PER_HOUR

        # 2) 카운터 리셋 추적 (벡터화)
        for c in D0_USAGE_COUNTER_COLUMNS:
            vals = counters[c]
            prev_v = st.last_counter_vals.get(c)
            if prev_v is not None:
                v_ext = np.concatenate([[prev_v], vals])
                drops = np.flatnonzero(np.diff(v_ext) < -COUNTER_RESET_DROP_THRESHOLD)
            else:
                drops = np.flatnonzero(np.diff(vals) < -COUNTER_RESET_DROP_THRESHOLD) + 1
            if len(drops) > 0:
                new_r_ts = float(times[drops[-1]])
                st.last_reset_ts[c] = new_r_ts
                if c == "ETCHSOURCEUSAGE":
                    st.etch_rows_since_source_reset = 0
                    st.post_reset_p_sums = [0.0] * self.n_preps
                    st.post_reset_p_count = 0
                    st.post_reset_p_baselines = [None] * self.n_preps
            fin_idx = np.flatnonzero(np.isfinite(vals))
            if len(fin_idx) > 0:
                st.last_counter_vals[c] = float(vals[fin_idx[-1]])

        # 3) 식각 행 정규화 + 세션 시작 + 소스 리셋 이후 식각/24h 압력 기준선 누적 (벡터화)
        etch_mask = shutter == 1
        etch_df = df.loc[etch_mask].reset_index(drop=True)
        if len(etch_df) > 0:
            etch_t = etch_df[TIME_COLUMN].to_numpy(dtype=np.float64)
            norm_by_prep, const_by_prep = self._transform_etch_chunk(st.tool_id, etch_df)

            if st.last_etch_ts is not None:
                et_ext = np.concatenate([[st.last_etch_ts], etch_t])
                s_breaks = np.flatnonzero(np.diff(et_ext) >= gap_min_sec)
                if len(s_breaks) > 0:
                    st.current_session_start_ts = float(etch_t[s_breaks[-1]])
            else:
                st.current_session_start_ts = float(etch_t[0])
                s_breaks = np.flatnonzero(np.diff(etch_t) >= gap_min_sec)
                if len(s_breaks) > 0:
                    st.current_session_start_ts = float(etch_t[s_breaks[-1] + 1])
            st.last_etch_ts = float(etch_t[-1])

            src_r = st.last_reset_ts.get("ETCHSOURCEUSAGE")
            if src_r is not None:
                after_r = etch_t >= src_r
                st.etch_rows_since_source_reset += int(after_r.sum())
                in_24h = after_r & (etch_t <= src_r + 24.0 * SECONDS_PER_HOUR)
                n_in = int(in_24h.sum())
                if n_in > 0:
                    st.post_reset_p_count += n_in
                    for k in range(self.n_preps):
                        if not const_by_prep[k][2]:
                            st.post_reset_p_sums[k] += float(norm_by_prep[k][in_24h, 2].sum())
                            if st.post_reset_p_count >= 100:
                                st.post_reset_p_baselines[k] = st.post_reset_p_sums[k] / st.post_reset_p_count

            buf.append(etch_t, norm_by_prep, const_by_prep)

        st.last_raw_ts = float(times[-1])
        buf.prune_before(checkpoint_time - 24.0 * SECONDS_PER_HOUR)

    def _compute_feature_vectors(
        self,
        st: ToolStreamState,
        buf: _RollingEtchBuffer,
        checkpoint_time: float,
    ) -> tuple[list[np.ndarray], dict[str, float | None], dict[str, float | None]]:
        t = float(checkpoint_time)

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

        src_r = st.last_reset_ts.get("ETCHSOURCEUSAGE")
        aux_r = st.last_reset_ts.get("ETCHAUXSOURCETIMER")
        aux2_r = st.last_reset_ts.get("ETCHAUX2SOURCETIMER")
        h_src = _h_since(src_r)
        h_aux = _h_since(aux_r)
        h_aux2 = _h_since(aux2_r)
        etch_h_src = float(st.etch_rows_since_source_reset * 4.0 / SECONDS_PER_HOUR) if src_r is not None else float("nan")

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
        - `checkpoint_time <= last_checkpoint_ts`이면 상태를 변경하지 않고 즉시 skip(멱등).
        - 24h 센서 워밍업 이력이 복원되지 않은 경우 경보 발령을 차단한다(`warmup_ready=False`).
        """
        st, buf = self._get_or_init(tool_id)
        t = float(checkpoint_time)

        # P1-2: 멱등성·역순 방어 — 진입부에서 t <= last_checkpoint_ts 즉시 차단
        last_candidates = [x for x in (st.last_checkpoint_ts, st.alarm_state.last_checkpoint_ts) if x is not None]
        last_cp = max(last_candidates) if last_candidates else None
        if last_cp is not None and t <= last_cp:
            return {
                "skipped": True,
                "skip_reason": "duplicate_checkpoint" if t == last_cp else "out_of_order_checkpoint",
                "warmup_ready": buf.is_warmup_ready(last_cp),
                "alarm_suppressed_reason": None,
                "prediction": None,
                "alarm": None,
                "rule_alarms": [],
                "alarm_causes": [],
                "shap_detail": None,
                "features": None,
                "alarm_state": st.alarm_state.to_dict(),
                "stream_state": st.to_dict(),
            }

        self._ingest_faults(st, new_fault_events, cutoff_ts=t)
        self._ingest_raw_chunk(st, buf, raw_chunk_df, checkpoint_time=t)
        st.last_checkpoint_ts = t

        fold_vecs, feat_dict, meta = self._compute_feature_vectors(st, buf, t)
        win_age = meta["window_age_minutes"]
        is_fresh = bool(win_age is not None and np.isfinite(win_age) and win_age <= FRESH_WINDOW_MAX_MINUTES)

        # P1-1: 반드시 폴드별 3개 피처 벡터 그대로 추론
        out = self.ensemble.predict_proba(fold_vecs)
        p1_prob = float(out["p1_prob"][0])
        p2_prob = float(out["p2_prob"][0])
        p1_logit = float(out["p1_logit"][0])
        p2_logit = float(out["p2_logit"][0])

        r_flags = check_pressure_high_r2_r4(
            meta["last_gap_hours"],
            meta["hours_since_restart"],
            feat_dict.get("hours_since_fault_pressure_high"),
        )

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

        # P2-1: 6h/24h 센서 이력 워밍업 미충족 시 경보 발령 및 상태머신 전이 차단
        warmup_ready = buf.is_warmup_ready(t)
        if not warmup_ready:
            return {
                "skipped": False,
                "skip_reason": None,
                "warmup_ready": False,
                "alarm_suppressed_reason": "warmup_incomplete",
                "prediction": prediction_payload,
                "alarm": None,
                "rule_alarms": [],
                "alarm_causes": [],
                "shap_detail": None,
                "features": feat_dict,
                "alarm_state": st.alarm_state.to_dict(),
                "stream_state": st.to_dict(),
            }

        # 냉각손실 운영 상태머신 전이 (실제 발령 시에만 전역 고유 alarm_id 발급)
        new_alarm_state, alarm_ev = self.alarm_sm.step(
            state=st.alarm_state,
            checkpoint_time=t,
            p1_prob=p1_prob,
            p2_prob=p2_prob,
            is_fresh=is_fresh,
            next_dispatch_id=-1,
        )
        if alarm_ev is not None:
            aid = self._allocate_alarm_id()
            alarm_ev.dispatch_id = aid
            new_alarm_state.active_alarm_id = aid

        # 고압 규칙 12h 쿨다운 경보
        rule_alarms: list[dict] = []
        if r_flags["R2"] and t >= new_alarm_state.r2_active_until:
            new_alarm_state.r2_active_until = t + self.rule_cooldown_sec
            rule_alarms.append({
                "alarm_id": self._allocate_alarm_id(),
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
                "alarm_id": self._allocate_alarm_id(),
                "tool_id": tool_id,
                "model_version": self.model_version,
                "fired_ts": t,
                "active_until": new_alarm_state.r4_active_until,
                "alarm_domain": "pressure_high_rule",
                "alarm_tier": "PRESSURE_HIGH_R4",
            })

        st.alarm_state = new_alarm_state

        alarm_payload: dict | None = None
        alarm_causes: list[dict] = []
        shap_detail: dict | None = None

        if alarm_ev is not None:
            w_h = self.ensemble.horizons[0] if alarm_ev.is_p1 else self.ensemble.horizons[1]
            ens_l = p1_logit if alarm_ev.is_p1 else p2_logit
            if self.compute_shap_on_alarm:
                shap_detail = self.explainer.explain_rows(
                    window_hours=w_h, X=fold_vecs, row_indices=[0], ens_logits=np.array([ens_l]),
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
                "parent_alarm_id": alarm_ev.parent_alarm_id,
                "alarm_prob": alarm_ev.p1_prob if alarm_ev.is_p1 else alarm_ev.p2_prob,
                "threshold_used": alarm_ev.threshold_used,
                "shap_model_track": f"P1_{self.ensemble.horizons[0]}h" if alarm_ev.is_p1 else f"P2_{self.ensemble.horizons[1]}h",
                "base_logit": shap_detail["shap_summary"]["base_logit"] if shap_detail else None,
                "history_abs_share_pct": shap_detail["shap_summary"]["history_abs_share_pct"] if shap_detail else None,
                "sensor_abs_share_pct": shap_detail["shap_summary"]["sensor_abs_share_pct"] if shap_detail else None,
            }

        return {
            "skipped": False,
            "skip_reason": None,
            "warmup_ready": True,
            "alarm_suppressed_reason": None,
            "prediction": prediction_payload,
            "alarm": alarm_payload,
            "rule_alarms": rule_alarms,
            "alarm_causes": alarm_causes,
            "shap_detail": shap_detail,
            "features": feat_dict,
            "alarm_state": st.alarm_state.to_dict(),
            "stream_state": st.to_dict(),
        }
