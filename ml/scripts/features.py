"""
features.py
===========
최종 확정 18피처 전용 산출 모듈 (이력 8 + 10분 센서/PM 10).
236피처·4초 HF·FLOWCOOL_RESIDUAL 회귀·미사용 7센서 코드는 일절 포함하지 않고,
오직 최종 18피처와 운영 필수 메타(window_age_minutes, R2/R4용 last_gap_hours·hours_since_restart)만
최소 비용으로 정확하게 계산한다.

P0 핵심 구현:
  - FeaturePreprocessor: 폴드 학습구간(t <= ref_end, 미래라벨 0)에서만
    5개 물리센서의 계층 강건 정규화((recipe, recipe_step) -> recipe -> tool)
    중앙값/스케일을 fit하고, JSON으로 직렬화(save_json/load_json)해
    실시간·배치 추론 시 동일 기준을 재현한다.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    COUNTER_RESET_DROP_THRESHOLD,
    D0_FEATURES,
    D0_REQUIRED_RAW_COLUMNS,
    D0_SENSOR_CHANNELS,
    D0_USAGE_COUNTER_COLUMNS,
    FAULT_TYPES,
    FEATURE_HISTORY_DAYS,
    FOLD_CACHE_DIR,
    GAP_EVENT_MINUTES,
    INTERIM_DIR,
    IQR_TO_STD,
    LF_FOLDS,
    MAD_TO_STD,
    MIN_REGIME_ROWS,
    MIN_ROWS_IN_WINDOW,
    MIN_SCALE_EPS,
    POST_FAULT_EXCLUDE_HOURS,
    ROBUST_Z_CLIP,
    SECONDS_PER_HOUR,
    SHUTTER_COLUMN,
    TIME_COLUMN,
    WINDOW_ROWS,
)
from data import (
    build_checkpoint_times,
    build_labels,
    hours_since_previous_event,
    list_tool_ids,
    load_fault_events,
    load_faults,
    load_tool,
)


# ---------------------------------------------------------------------------
# 1. 강건 통계 및 전처리 적합 상태 (JSON 직렬화 가능 — P0 핵심)
# ---------------------------------------------------------------------------
def robust_loc_scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """채널별 중앙값과 강건 표준편차(IQR/1.349 -> MAD*1.4826 -> (p99-p01)/4.6527)."""
    q01, q25, med, q75, q99 = np.nanpercentile(values, [1, 25, 50, 75, 99], axis=0)
    scale = (q75 - q25) / IQR_TO_STD
    zero_mask = ~(scale > MIN_SCALE_EPS)
    if np.any(zero_mask):
        mad = np.nanmedian(np.abs(values[:, zero_mask] - med[zero_mask]), axis=0) * MAD_TO_STD
        scale[zero_mask] = mad
        still_zero = ~(scale > MIN_SCALE_EPS)
        if np.any(still_zero):
            wide = (q99[still_zero] - q01[still_zero]) / 4.6527
            scale[still_zero] = np.where(wide > MIN_SCALE_EPS, wide, 0.0)
    return med.astype(np.float64), scale.astype(np.float64)


def leakfree_reference_mask(
    etching_times: np.ndarray,
    all_event_times: np.ndarray,
    ref_end_time: float,
) -> np.ndarray:
    """
    누수 차단 정상기준 선택 마스크 (미래 고장 라벨 0):
    오직 row_times <= ref_end_time AND 과거 고장 직후 복구(1h) 제외만 적용한다.
    """
    past_events = all_event_times[all_event_times <= ref_end_time]
    h_after = hours_since_previous_event(etching_times, past_events)
    not_recovering = np.isnan(h_after) | (h_after >= POST_FAULT_EXCLUDE_HOURS)
    mask = (etching_times <= ref_end_time) & not_recovering
    if np.any(mask):
        assert float(etching_times[mask].max()) <= ref_end_time + 1e-6, "reference_mask 시간 경계 위반!"
    return mask


@dataclass
class ToolNormStats:
    """단일 장비의 5개 입력 물리센서 계층 강건 정규화 기준 및 PM 기준선."""

    tool_id: str
    ref_end_time: float
    channels: list[str]
    tool_med: list[float]
    tool_scale: list[float]
    recipe_stats: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    step_stats: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    n_reference_rows: int = 0
    pm_baseline: dict[str, object] | None = None

    def to_dict(self) -> dict:
        return {
            "tool_id": self.tool_id,
            "ref_end_time": self.ref_end_time,
            "channels": self.channels,
            "tool_med": self.tool_med,
            "tool_scale": self.tool_scale,
            "recipe_stats": self.recipe_stats,
            "step_stats": self.step_stats,
            "n_reference_rows": self.n_reference_rows,
            "pm_baseline": self.pm_baseline,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ToolNormStats":
        return cls(
            tool_id=str(d["tool_id"]),
            ref_end_time=float(d["ref_end_time"]),
            channels=list(d["channels"]),
            tool_med=[float(x) for x in d["tool_med"]],
            tool_scale=[float(x) for x in d["tool_scale"]],
            recipe_stats=d.get("recipe_stats", {}),
            step_stats=d.get("step_stats", {}),
            n_reference_rows=int(d.get("n_reference_rows", 0)),
            pm_baseline=d.get("pm_baseline"),
        )


class FeaturePreprocessor:
    """
    입력 물리센서 5개 계층 강건 정규화기의 fit/transform 및 JSON 저장/로드 클래스.
    각 폴드(ref<=0.40 / 0.475 / 0.55) 또는 배포 고정 기준을 JSON 파일 1개로 영속화한다.
    """

    def __init__(
        self,
        channels: tuple[str, ...] = D0_SENSOR_CHANNELS,
        min_regime_rows: int = MIN_REGIME_ROWS,
        ref_frac: float | None = None,
    ):
        self.channels = list(channels)
        self.min_regime_rows = int(min_regime_rows)
        self.ref_frac = ref_frac
        self.tool_stats: dict[str, ToolNormStats] = {}

    def fit_tool(
        self,
        tool_id: str,
        etching_df: pd.DataFrame,
        all_event_times: np.ndarray,
        ref_end_time: float,
    ) -> ToolNormStats:
        """장비 1대의 식각 행에서 ref_end_time 이하 구간만으로 정규화 기준을 적합한다."""
        etch_times = etching_df[TIME_COLUMN].to_numpy(dtype=np.float64)
        is_ref = leakfree_reference_mask(etch_times, all_event_times, ref_end_time)
        ch_vals = etching_df[self.channels].to_numpy(dtype=np.float64)
        recipes = etching_df["recipe"].to_numpy()
        steps = etching_df["recipe_step"].fillna(-1).to_numpy(dtype=np.int64)
        ref_vals = ch_vals[is_ref]

        tool_med, tool_scale = robust_loc_scale(ref_vals)

        # 1단계: recipe 기준 (표본 >= min_regime_rows)
        ref_recipes = recipes[is_ref]
        rec_ids, rec_cnts = np.unique(ref_recipes, return_counts=True)
        recipe_stats: dict[str, dict[str, list[float]]] = {}
        recipe_scale_map: dict[int, np.ndarray] = {}
        for rid in rec_ids[rec_cnts >= self.min_regime_rows]:
            r_med, r_scale = robust_loc_scale(ref_vals[ref_recipes == rid])
            eff_scale = np.where(r_scale > MIN_SCALE_EPS, r_scale, tool_scale)
            recipe_stats[str(int(rid))] = {"med": r_med.tolist(), "scale": eff_scale.tolist()}
            recipe_scale_map[int(rid)] = eff_scale

        # 2단계: (recipe, recipe_step) 기준
        step_keys = recipes.astype(np.int64) * 10_000 + steps
        ref_skeys = step_keys[is_ref]
        ukeys, kcnts = np.unique(ref_skeys, return_counts=True)
        step_stats: dict[str, dict[str, list[float]]] = {}
        for sk in ukeys[kcnts >= self.min_regime_rows]:
            s_med, s_scale = robust_loc_scale(ref_vals[ref_skeys == sk])
            parent_scale = recipe_scale_map.get(int(sk // 10_000), tool_scale)
            eff_scale = np.where(s_scale > MIN_SCALE_EPS, s_scale, parent_scale)
            step_stats[str(int(sk))] = {"med": s_med.tolist(), "scale": eff_scale.tolist()}

        st = ToolNormStats(
            tool_id=tool_id,
            ref_end_time=float(ref_end_time),
            channels=list(self.channels),
            tool_med=tool_med.tolist(),
            tool_scale=tool_scale.tolist(),
            recipe_stats=recipe_stats,
            step_stats=step_stats,
            n_reference_rows=int(is_ref.sum()),
        )
        self.tool_stats[tool_id] = st
        return st

    def fit_pm_baseline(
        self,
        tool_id: str,
        tool_df: pd.DataFrame,
        ref_end_time: float,
    ) -> dict[str, object]:
        """
        장비 1대의 ref_end_time 이하 원천 구간만으로 PM 카운터 리셋 이력 및
        소스 리셋 직후 24h 냉각압력 정상 기준선을 적합해 ToolNormStats.pm_baseline에 저장한다.
        """
        if tool_id not in self.tool_stats:
            raise KeyError(f"정규화 기준이 먼저 적합되어야 합니다: {tool_id}")
        ref_end = float(ref_end_time)
        ref_tool_df = tool_df.loc[tool_df[TIME_COLUMN] <= ref_end]
        resets = detect_counter_resets(ref_tool_df)
        src_resets = resets["ETCHSOURCEUSAGE"]
        aux_resets = resets["ETCHAUXSOURCETIMER"]
        aux2_resets = resets["ETCHAUX2SOURCETIMER"]

        ref_etch_df = ref_tool_df.loc[ref_tool_df[SHUTTER_COLUMN] == 1].reset_index(drop=True)
        etch_times = ref_etch_df[TIME_COLUMN].to_numpy(dtype=np.float64)
        st = self.tool_stats[tool_id]
        ch_idx = {c: i for i, c in enumerate(st.channels)}

        if len(ref_etch_df) > 0 and "FLOWCOOLPRESSURE" in ch_idx:
            norm = self.normalize_etching(tool_id, ref_etch_df)
            p_raw = norm[:, ch_idx["FLOWCOOLPRESSURE"]]
            p_const = bool(np.isnan(p_raw).all())
            p_clip = np.zeros(len(p_raw), dtype=np.float64) if p_const else np.clip(np.nan_to_num(p_raw, nan=0.0), -ROBUST_Z_CLIP, ROBUST_Z_CLIP)
        else:
            p_const = True
            p_clip = np.empty(0, dtype=np.float64)

        csum_p = _prefix_sums(p_clip, 1) if not p_const else None
        reset_baselines: list[dict[str, object]] = []
        for r_t in src_resets:
            r_tf = float(r_t)
            win_end = min(r_tf + 24.0 * SECONDS_PER_HOUR, ref_end)
            s_i = int(np.searchsorted(etch_times, r_tf, side="left"))
            e_i = int(np.searchsorted(etch_times, win_end, side="right"))
            cnt = e_i - s_i
            p_sum = float(csum_p[e_i] - csum_p[s_i]) if (csum_p is not None and cnt > 0) else 0.0
            bl = float(p_sum / cnt) if (not p_const and cnt >= 100) else None
            reset_baselines.append({
                "reset_ts": r_tf,
                "n_rows": cnt,
                "pressure_sum": round(p_sum, 6),
                "pressure_baseline": bl,
                "window_complete": bool(ref_end >= r_tf + 24.0 * SECONDS_PER_HOUR),
            })

        last_src = float(src_resets[-1]) if len(src_resets) > 0 else None
        last_aux = float(aux_resets[-1]) if len(aux_resets) > 0 else None
        last_aux2 = float(aux2_resets[-1]) if len(aux2_resets) > 0 else None
        etch_rows_since_src = (
            int(len(etch_times) - np.searchsorted(etch_times, last_src, side="left"))
            if (last_src is not None and len(etch_times) > 0)
            else 0
        )
        last_entry = reset_baselines[-1] if reset_baselines else None
        pm_info: dict[str, object] = {
            "ref_end_time": ref_end,
            "last_source_reset_ts": last_src,
            "last_aux_reset_ts": last_aux,
            "last_aux2_reset_ts": last_aux2,
            "etch_rows_since_source_reset": etch_rows_since_src,
            "post_reset_pressure_count": int(last_entry["n_rows"]) if last_entry else 0,
            "post_reset_pressure_sum": float(last_entry["pressure_sum"]) if last_entry else 0.0,
            "post_reset_pressure_baseline": last_entry["pressure_baseline"] if last_entry else None,
            "post_reset_window_complete": bool(last_entry["window_complete"]) if last_entry else False,
            "source_reset_count": len(reset_baselines),
            "source_reset_baselines": reset_baselines,
        }
        st.pm_baseline = pm_info
        return pm_info

    def normalize_etching(self, tool_id: str, etching_df: pd.DataFrame) -> np.ndarray:
        """저장된 계층 기준을 적용해 식각 행의 5개 입력 센서를 비클리핑 z-점수로 변환한다."""
        if tool_id not in self.tool_stats:
            raise KeyError(f"정규화 기준이 적합되지 않은 장비: {tool_id}")
        st = self.tool_stats[tool_id]
        n = len(etching_df)
        if n == 0:
            return np.empty((0, len(st.channels)), dtype=np.float64)

        ch_vals = etching_df[st.channels].to_numpy(dtype=np.float64)
        recipes = etching_df["recipe"].to_numpy()
        steps = etching_df["recipe_step"].fillna(-1).to_numpy(dtype=np.int64)

        tool_med = np.asarray(st.tool_med, dtype=np.float64)
        tool_scale = np.asarray(st.tool_scale, dtype=np.float64)
        row_med = np.tile(tool_med, (n, 1))
        row_scale = np.tile(tool_scale, (n, 1))

        for rid_s, rstat in st.recipe_stats.items():
            m = recipes == int(rid_s)
            if np.any(m):
                row_med[m] = rstat["med"]
                row_scale[m] = rstat["scale"]

        step_keys = recipes.astype(np.int64) * 10_000 + steps
        for sk_s, sstat in st.step_stats.items():
            m = step_keys == int(sk_s)
            if np.any(m):
                row_med[m] = sstat["med"]
                row_scale[m] = sstat["scale"]

        with np.errstate(divide="ignore", invalid="ignore"):
            norm = (ch_vals - row_med) / row_scale
        norm[:, ~(tool_scale > MIN_SCALE_EPS)] = np.nan
        return norm

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "channels": self.channels,
            "min_regime_rows": self.min_regime_rows,
            "ref_frac": self.ref_frac,
            "tools": {tid: st.to_dict() for tid, st in sorted(self.tool_stats.items())},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FeaturePreprocessor":
        obj = cls(
            channels=tuple(d["channels"]),
            min_regime_rows=int(d.get("min_regime_rows", MIN_REGIME_ROWS)),
            ref_frac=d.get("ref_frac"),
        )
        for tid, td in d.get("tools", {}).items():
            obj.tool_stats[tid] = ToolNormStats.from_dict(td)
        return obj

    def save_json(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path | str) -> "FeaturePreprocessor":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# 2. 최종 18피처 전용 저수준 집계 함수 (필요 연산만 최소 구현)
# ---------------------------------------------------------------------------
def _prefix_sums(values: np.ndarray, power: int = 1) -> np.ndarray:
    arr = values if power == 1 else values * values
    return np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])


def _time_window_mean_std(
    values: np.ndarray,
    row_times: np.ndarray,
    cp_times: np.ndarray,
    window_hours: float,
) -> tuple[np.ndarray, np.ndarray]:
    w_end = np.searchsorted(row_times, cp_times, side="right")
    w_start = np.searchsorted(row_times, cp_times - window_hours * SECONDS_PER_HOUR, side="right")
    cnt = (w_end - w_start).astype(np.float64)
    s1 = _prefix_sums(values, 1)
    s2 = _prefix_sums(values, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = (s1[w_end] - s1[w_start]) / cnt
        var = np.clip((s2[w_end] - s2[w_start]) / cnt - mean * mean, 0.0, None)
    ok = cnt >= MIN_ROWS_IN_WINDOW
    return np.where(ok, mean, np.nan), np.where(ok, np.sqrt(var), np.nan)


def _session_w100_std(
    clipped_values: np.ndarray,
    session_starts: np.ndarray,
    window_end: np.ndarray,
) -> np.ndarray:
    last_idx = window_end - 1
    has_row = last_idx >= 0
    n_v = len(clipped_values)
    safe_last = np.clip(last_idx, 0, max(n_v - 1, 0))
    sess_start = np.where(has_row, session_starts[safe_last], 0) if n_v else np.zeros(len(window_end), dtype=np.int64)
    win_start = np.maximum(window_end - WINDOW_ROWS, sess_start)
    cnt = (window_end - win_start).astype(np.float64)
    valid = has_row & (cnt >= MIN_ROWS_IN_WINDOW)

    s_start = np.where(valid, win_start, 0)
    s_end = np.where(valid, window_end, 0)
    s1 = _prefix_sums(clipped_values, 1)
    s2 = _prefix_sums(clipped_values, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = (s1[s_end] - s1[s_start]) / cnt
        var = np.clip((s2[s_end] - s2[s_start]) / cnt - mean * mean, 0.0, None)
    return np.where(valid, np.sqrt(var), np.nan)


def _time_window_fraction(
    indicator: np.ndarray,
    row_times: np.ndarray,
    cp_times: np.ndarray,
    window_hours: float,
) -> np.ndarray:
    w_end = np.searchsorted(row_times, cp_times, side="right")
    w_start = np.searchsorted(row_times, cp_times - window_hours * SECONDS_PER_HOUR, side="right")
    cnt = (w_end - w_start).astype(np.float64)
    cs = _prefix_sums(indicator.astype(np.float64), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = (cs[w_end] - cs[w_start]) / cnt
    return np.where(cnt >= MIN_ROWS_IN_WINDOW, frac, np.nan)


def _count_events_between(event_times: np.ndarray, start_t: np.ndarray, end_t: np.ndarray) -> np.ndarray:
    if len(event_times) == 0:
        return np.zeros(len(start_t), dtype=np.int64)
    return np.searchsorted(event_times, end_t, side="right") - np.searchsorted(event_times, start_t, side="left")


def detect_counter_resets(tool_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """3개 사용량 카운터의 톱니형 급감(< -0.5) 리셋 시각을 추출한다."""
    row_times = tool_df[TIME_COLUMN].to_numpy(dtype=np.float64)
    resets: dict[str, np.ndarray] = {}
    for col in D0_USAGE_COUNTER_COLUMNS:
        vals = tool_df[col].to_numpy(dtype=np.float64)
        drops = np.flatnonzero(np.diff(vals) < -COUNTER_RESET_DROP_THRESHOLD) + 1
        resets[col] = row_times[drops]
    return resets


# ---------------------------------------------------------------------------
# 3. 최종 18피처 통합 생성 (배치/폴드별 추론·학습 공용)
# ---------------------------------------------------------------------------
def compute_d0_features_for_tool(
    tool_id: str,
    tool_df: pd.DataFrame,
    events_df: pd.DataFrame,
    preprocessor: FeaturePreprocessor,
    checkpoint_times: np.ndarray | None = None,
    include_labels: bool = False,
) -> pd.DataFrame:
    """
    단일 장비의 원천 4초 텔레메트리와 병합 고장 사건에서 최종 18피처만 정확히 산출한다.
    운영에 필요한 메타(window_age_minutes, 고압 R2/R4용 last_gap_hours·hours_since_restart)를 함께 반환한다.
    """
    row_times = tool_df[TIME_COLUMN].to_numpy(dtype=np.float64)
    etching_df = tool_df.loc[tool_df[SHUTTER_COLUMN] == 1].reset_index(drop=True)
    etch_times = etching_df[TIME_COLUMN].to_numpy(dtype=np.float64)
    all_ev = (
        np.sort(events_df["event_time"].to_numpy(dtype=np.float64))
        if len(events_df)
        else np.array([], dtype=np.float64)
    )

    cp_times = checkpoint_times if checkpoint_times is not None else build_checkpoint_times(row_times, all_ev)
    cp_times = np.asarray(cp_times, dtype=np.float64)
    n_cp = len(cp_times)

    # --- A. 5개 입력 물리센서 정규화 및 6개 센서 통계 피처 ---
    norm = preprocessor.normalize_etching(tool_id, etching_df)
    ch_names = preprocessor.tool_stats[tool_id].channels
    ch_idx = {c: i for i, c in enumerate(ch_names)}

    w_end_etch = np.searchsorted(etch_times, cp_times, side="right")
    if len(etch_times):
        is_new_sess = np.r_[True, np.diff(etch_times) >= GAP_EVENT_MINUTES * 60.0]
        sess_starts = np.maximum.accumulate(np.where(is_new_sess, np.arange(len(etch_times), dtype=np.int64), 0))
    else:
        sess_starts = np.array([], dtype=np.int64)

    def _clean_clipped(ch: str) -> tuple[np.ndarray, np.ndarray, bool]:
        raw = norm[:, ch_idx[ch]] if len(norm) else np.array([], dtype=np.float64)
        is_const = len(raw) == 0 or bool(np.isnan(raw).all())
        if is_const:
            z = np.zeros(len(raw), dtype=np.float64)
            return z, z, True
        rc = np.nan_to_num(raw, nan=0.0)
        return rc, np.clip(rc, -ROBUST_Z_CLIP, ROBUST_Z_CLIP), False

    feats: dict[str, np.ndarray] = {}

    # 1~2) ETCHPBNGASREADBACK__std_6h, ETCHPBNGASREADBACK__w100_std
    _, pbn_clip, pbn_const = _clean_clipped("ETCHPBNGASREADBACK")
    if pbn_const:
        feats["ETCHPBNGASREADBACK__std_6h"] = np.full(n_cp, np.nan)
        feats["ETCHPBNGASREADBACK__w100_std"] = np.full(n_cp, np.nan)
    else:
        _, feats["ETCHPBNGASREADBACK__std_6h"] = _time_window_mean_std(pbn_clip, etch_times, cp_times, 6.0)
        feats["ETCHPBNGASREADBACK__w100_std"] = _session_w100_std(pbn_clip, sess_starts, w_end_etch)

    # 3) ACTUALROTATIONANGLE__std_6h
    _, rot_clip, rot_const = _clean_clipped("ACTUALROTATIONANGLE")
    if rot_const:
        feats["ACTUALROTATIONANGLE__std_6h"] = np.full(n_cp, np.nan)
    else:
        _, feats["ACTUALROTATIONANGLE__std_6h"] = _time_window_mean_std(rot_clip, etch_times, cp_times, 6.0)

    # 4) FLOWCOOLFLOWRATE__std_6h
    _, flow_clip, flow_const = _clean_clipped("FLOWCOOLFLOWRATE")
    if flow_const:
        feats["FLOWCOOLFLOWRATE__std_6h"] = np.full(n_cp, np.nan)
    else:
        _, feats["FLOWCOOLFLOWRATE__std_6h"] = _time_window_mean_std(flow_clip, etch_times, cp_times, 6.0)

    # 5) IONGAUGEPRESSURE__frac_below_n3_24h (비클리핑 raw_clean < -3.0 비율)
    ion_raw, _, ion_const = _clean_clipped("IONGAUGEPRESSURE")
    if ion_const:
        feats["IONGAUGEPRESSURE__frac_below_n3_24h"] = np.full(n_cp, np.nan)
    else:
        feats["IONGAUGEPRESSURE__frac_below_n3_24h"] = _time_window_fraction(ion_raw < -3.0, etch_times, cp_times, 24.0)

    # 6) FLOWCOOLPRESSURE__drift_vs_post_reset + PM 리셋 4피처
    resets = detect_counter_resets(tool_df)
    src_resets = resets["ETCHSOURCEUSAGE"]
    _, p_clip, p_const = _clean_clipped("FLOWCOOLPRESSURE")
    post_reset_drift = np.full(n_cp, np.nan, dtype=np.float64)
    if not p_const and len(src_resets) > 0 and len(etch_times) > 0:
        p_mean_6h, _ = _time_window_mean_std(p_clip, etch_times, cp_times, 6.0)
        prev_r_idx = np.searchsorted(src_resets, cp_times, side="right") - 1
        csum_p = _prefix_sums(p_clip, 1)
        reset_bl = np.full(len(src_resets), np.nan, dtype=np.float64)
        for r_i, r_t in enumerate(src_resets):
            s_i = np.searchsorted(etch_times, r_t, side="left")
            e_i = np.searchsorted(etch_times, r_t + 24.0 * SECONDS_PER_HOUR, side="right")
            if e_i - s_i >= 100:
                reset_bl[r_i] = (csum_p[e_i] - csum_p[s_i]) / (e_i - s_i)
        valid_pos = np.flatnonzero(prev_r_idx >= 0)
        if len(valid_pos):
            r_idx = prev_r_idx[valid_pos]
            elapsed_ok = (cp_times[valid_pos] - src_resets[r_idx]) >= 24.0 * SECONDS_PER_HOUR
            bl = np.where(elapsed_ok, reset_bl[r_idx], np.nan)
            post_reset_drift[valid_pos] = p_mean_6h[valid_pos] - bl
    feats["FLOWCOOLPRESSURE__drift_vs_post_reset"] = post_reset_drift

    # --- B. PM 카운터 리셋 4피처 ---
    feats["hours_since_source_reset"] = hours_since_previous_event(cp_times, src_resets)
    feats["hours_since_aux_reset"] = hours_since_previous_event(cp_times, resets["ETCHAUXSOURCETIMER"])
    feats["hours_since_aux2_reset"] = hours_since_previous_event(cp_times, resets["ETCHAUX2SOURCETIMER"])

    etch_since_src = np.full(n_cp, np.nan, dtype=np.float64)
    if len(src_resets) > 0 and len(etch_times) > 0:
        prev_idx = np.searchsorted(src_resets, cp_times, side="right") - 1
        has_prev = prev_idx >= 0
        if np.any(has_prev):
            r_t = src_resets[prev_idx[has_prev]]
            rows_since = np.searchsorted(etch_times, cp_times[has_prev], side="right") - np.searchsorted(etch_times, r_t, side="left")
            etch_since_src[has_prev] = rows_since * 4.0 / SECONDS_PER_HOUR
    feats["etch_hours_since_source_reset"] = etch_since_src

    # --- C. 고장 이력 8피처 ---
    feats["hours_since_fault_any"] = hours_since_previous_event(cp_times, all_ev)
    for ftype in FAULT_TYPES:
        t_ev = (
            np.sort(events_df.loc[events_df["fault_type"] == ftype, "event_time"].to_numpy(dtype=np.float64))
            if len(events_df)
            else np.array([], dtype=np.float64)
        )
        feats[f"hours_since_fault_{ftype}"] = hours_since_previous_event(cp_times, t_ev)

    for days, col_name in [(1, "faults_last_24h"), (FEATURE_HISTORY_DAYS, f"faults_last_{FEATURE_HISTORY_DAYS}d")]:
        sec = days * 24.0 * SECONDS_PER_HOUR
        feats[col_name] = (
            np.searchsorted(all_ev, cp_times, side="right")
            - np.searchsorted(all_ev, cp_times - sec, side="right")
        ).astype(np.float64)

    h_pl = np.where(np.isfinite(feats["hours_since_fault_pressure_low"]), feats["hours_since_fault_pressure_low"], 1e6)
    h_lk = np.where(np.isfinite(feats["hours_since_fault_leak"]), feats["hours_since_fault_leak"], 1e6)
    h_cool = np.minimum(h_pl, h_lk)
    feats["hours_since_fault_cooling_loss"] = np.where(h_cool >= 1e6, np.nan, h_cool)
    feats["log1p_hours_since_cooling_loss"] = np.log1p(np.clip(h_cool, 0.0, 2000.0))

    # --- D. 운영 필수 메타 (freshness + 고압 R2/R4 공백·재가동) ---
    last_etch_idx = w_end_etch - 1
    window_age_min = (
        np.where(last_etch_idx >= 0, (cp_times - etch_times[np.clip(last_etch_idx, 0, len(etch_times) - 1)]) / 60.0, np.nan)
        if len(etch_times)
        else np.full(n_cp, np.nan)
    )

    gap_sec = np.diff(row_times)
    is_gap = gap_sec >= GAP_EVENT_MINUTES * 60.0
    gap_starts = row_times[:-1][is_gap]
    gap_ends = row_times[1:][is_gap]
    gap_hours_all = gap_sec[is_gap] / SECONDS_PER_HOUR
    excl_sec = POST_FAULT_EXCLUDE_HOURS * SECONDS_PER_HOUR
    is_fault_gap = _count_events_between(all_ev, gap_starts - excl_sec, gap_ends) > 0
    clean_ends = gap_ends[~is_fault_gap]
    clean_hours = gap_hours_all[~is_fault_gap]

    if len(clean_ends) > 0:
        prev_g = np.searchsorted(clean_ends, cp_times, side="right") - 1
        has_g = prev_g >= 0
        safe_g = np.clip(prev_g, 0, len(clean_ends) - 1)
        hours_since_restart = np.where(has_g, (cp_times - clean_ends[safe_g]) / SECONDS_PER_HOUR, np.nan)
        last_gap_hours = np.where(has_g, clean_hours[safe_g], np.nan)
    else:
        hours_since_restart = np.full(n_cp, np.nan)
        last_gap_hours = np.full(n_cp, np.nan)

    # 정확히 D0_FEATURES 18개 순서로 조립
    out_dict: dict[str, object] = {
        "tool": tool_id,
        "checkpoint_time": cp_times.astype(np.int64),
        "window_age_minutes": window_age_min.astype(np.float32),
        "last_gap_hours": last_gap_hours.astype(np.float32),
        "hours_since_restart": hours_since_restart.astype(np.float32),
    }
    for col in D0_FEATURES:
        out_dict[col] = np.asarray(feats[col], dtype=np.float32)

    out_df = pd.DataFrame(out_dict)
    if include_labels:
        labels_df = build_labels(cp_times, events_df)
        out_df = pd.concat([out_df, labels_df], axis=1)
    return out_df


# ---------------------------------------------------------------------------
# 4. 폴드 피처 캐시 저장 및 interim 자동 산출 fallback
# ---------------------------------------------------------------------------
def save_fold_cache(fold_frames: dict[float, pd.DataFrame], cache_dir: Path) -> list[Path]:
    """폴드별 피처 DataFrame을 ref_{0.400,0.475,0.550}.parquet로 저장한다."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for _, rf, _ in LF_FOLDS:
        out_path = cache_dir / f"ref_{rf:.3f}.parquet"
        fold_frames[rf].to_parquet(out_path, index=False)
        saved.append(out_path)
    return saved


def resolve_preprocessors_dir(models_dir: Path, preprocessors_dir: Path | None = None) -> Path:
    """전처리기 JSON 디렉터리 탐색: 명시 인자 > 환경변수 > <models-dir>/preprocessors."""
    if preprocessors_dir is not None:
        return preprocessors_dir
    env_dir = os.environ.get("WAFERS_PREPROCESSORS_DIR")
    if env_dir:
        return Path(env_dir)
    return models_dir / "preprocessors"


def load_or_build_fold_frames(
    fold_cache_dir: Path | None,
    interim_dir: Path | None,
    models_dir: Path,
    preprocessors_dir: Path | None = None,
    save_cache: bool = True,
    include_labels: bool = True,
) -> dict[float, pd.DataFrame]:
    """
    폴드 피처 캐시(ref_{0.400,0.475,0.550}.parquet)를 로드한다.
    캐시 파일이 없으면 interim 원천 parquet과 저장된 폴드별 전처리기 JSON으로
    18피처를 직접 산출하고(선택적으로 fold_cache_dir에 자동 저장) 반환한다.
    """
    cache_dir = fold_cache_dir if fold_cache_dir is not None else FOLD_CACHE_DIR
    ref_fracs = [rf for _, rf, _ in LF_FOLDS]
    cache_paths = {rf: cache_dir / f"ref_{rf:.3f}.parquet" for rf in ref_fracs}

    if all(p.exists() for p in cache_paths.values()):
        return {rf: pd.read_parquet(cache_paths[rf]) for rf in ref_fracs}

    missing_cache = [str(p) for p in cache_paths.values() if not p.exists()]
    src_interim = interim_dir if interim_dir is not None else INTERIM_DIR
    faults_path = src_interim / "faults.parquet"
    tool_ids = list_tool_ids(src_interim)
    if not faults_path.exists() or not tool_ids:
        raise FileNotFoundError(
            "폴드 피처 캐시(ref_*.parquet)를 찾을 수 없고, 대체할 interim 데이터도 없습니다.\n"
            f"  - 누락된 캐시: {', '.join(missing_cache)}\n"
            f"  - 확인한 interim 경로: {src_interim}\n"
            "해결 방법:\n"
            "  1) gh release download mlops-data-v1 --dir ml/data/interim 으로 원천 데이터를 받은 뒤 다시 실행하거나\n"
            "  2) python ml/scripts/01_train.py --interim-dir ml/data/interim 로 폴드 캐시를 먼저 생성하세요."
        )

    prep_dir = resolve_preprocessors_dir(models_dir, preprocessors_dir)
    preps: dict[float, FeaturePreprocessor] = {}
    for f_i, rf in enumerate(ref_fracs, start=1):
        p_json = prep_dir / f"preprocessor_fold{f_i}_ref{rf:.3f}.json"
        if not p_json.exists():
            raise FileNotFoundError(
                f"폴드 전처리기 JSON이 없습니다: {p_json}\n"
                "01_train.py 로 학습했거나 모델 묶음(model-cooling_3h12h_v1.0 릴리스의 bundle/)을 outputs/models/ 에 두었는지 확인하세요."
            )
        preps[rf] = FeaturePreprocessor.load_json(p_json)

    print(
        f"[폴드 캐시 자동 생성] {cache_dir}에 ref_*.parquet가 없어 "
        f"{src_interim} ({len(tool_ids)}대) + {prep_dir} 기준으로 18피처를 산출합니다...",
        flush=True,
    )
    faults_df = load_faults(faults_path)
    frames_by_ref: dict[float, list[pd.DataFrame]] = {rf: [] for rf in ref_fracs}
    for tid in tool_ids:
        t0 = time.time()
        tool_df = load_tool(tid, columns=D0_REQUIRED_RAW_COLUMNS, interim_dir=src_interim)
        etch_t = tool_df.loc[tool_df[SHUTTER_COLUMN] == 1, TIME_COLUMN].to_numpy(dtype=np.float64)
        events_df = load_fault_events(tid, etching_times=etch_t, faults_df=faults_df)
        for rf in ref_fracs:
            feat_df = compute_d0_features_for_tool(
                tid,
                tool_df,
                events_df,
                preps[rf],
                include_labels=include_labels,
            )
            frames_by_ref[rf].append(feat_df)
        print(f"  [피처 산출] {tid} 완료 ({time.time() - t0:.1f}초)", flush=True)

    fold_frames = {rf: pd.concat(frames_by_ref[rf], ignore_index=True) for rf in ref_fracs}
    if save_cache:
        saved = save_fold_cache(fold_frames, cache_dir)
        print(f"[폴드 캐시 저장 완료] {cache_dir} ({len(saved)}개 파일)", flush=True)
    return fold_frames
