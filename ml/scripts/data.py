"""
data.py
=======
원천 4초 텔레메트리 로드, 고장 이력 정제(1h/20분 무가동 연타 병합 · 초발/관측가능 표시),
10분 체크포인트 격자 생성, fresh 게이트 및 누수 차단 경계 라벨 절단/72h purge 유틸.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    CHECKPOINT_MINUTES,
    COOLING_LOSS_TYPES,
    EPISODE_MIN_ETCHING_HOURS,
    EPISODE_MIN_WALL_HOURS,
    FAULT_MERGE_HOURS,
    FAULT_MIN_ETCHING_MINUTES,
    FAULT_TYPES,
    FAULTS_PATH,
    FRESH_WINDOW_MAX_MINUTES,
    GAP_LOOKBACK_HOURS,
    HOURS_TO_COLS,
    INTERIM_DIR,
    INTERIM_MANIFEST_PATH,
    LABEL_WINDOW_HOURS,
    NORMAL_MIN_HOURS,
    OBSERVABLE_MIN_ETCHING_ROWS,
    POST_FAULT_EXCLUDE_HOURS,
    SECONDS_PER_HOUR,
    SHUTTER_COLUMN,
    SPLIT_PURGE_HOURS,
    TIME_COLUMN,
    TOOL_COLUMN,
)


def list_tool_ids(interim_dir: Path = INTERIM_DIR) -> list[str]:
    """변환된 interim parquet 장비 ID 목록을 정렬 반환한다."""
    if not interim_dir.exists():
        return []
    return sorted(
        p.stem for p in interim_dir.glob("*.parquet") if p.stem != FAULTS_PATH.stem
    )


def load_tool(
    tool_id: str,
    columns: list[str] | tuple[str, ...] | None = None,
    interim_dir: Path = INTERIM_DIR,
) -> pd.DataFrame:
    """장비 하나의 4초 텔레메트리 parquet을 로드한다."""
    path = interim_dir / f"{tool_id}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"장비 텔레메트리 파일 없음: {path}")
    cols = list(columns) if columns is not None else None
    return pd.read_parquet(path, columns=cols)


def load_faults(faults_path: Path = FAULTS_PATH) -> pd.DataFrame:
    """전체 장비 고장 기록 합본을 로드한다."""
    if not faults_path.exists():
        raise FileNotFoundError(f"고장 기록 파일 없음: {faults_path}")
    return pd.read_parquet(faults_path)


def hours_since_previous_event(query_times: np.ndarray, event_times: np.ndarray) -> np.ndarray:
    """각 시점 이전(시점 포함) 마지막 사건 이후 경과 시간(h). 없으면 NaN."""
    if len(event_times) == 0:
        return np.full(len(query_times), np.nan, dtype=np.float64)
    prev_idx = np.searchsorted(event_times, query_times, side="right") - 1
    has_prev = prev_idx >= 0
    out = np.full(len(query_times), np.nan, dtype=np.float64)
    out[has_prev] = (query_times[has_prev] - event_times[prev_idx[has_prev]]) / SECONDS_PER_HOUR
    return out


def hours_to_next_event(query_times: np.ndarray, event_times: np.ndarray) -> np.ndarray:
    """각 시점 이후(시점 미포함) 첫 사건까지 남은 시간(h). 없으면 NaN."""
    if len(event_times) == 0:
        return np.full(len(query_times), np.nan, dtype=np.float64)
    next_idx = np.searchsorted(event_times, query_times, side="right")
    has_next = next_idx < len(event_times)
    out = np.full(len(query_times), np.nan, dtype=np.float64)
    out[has_next] = (event_times[next_idx[has_next]] - query_times[has_next]) / SECONDS_PER_HOUR
    return out


def merge_fault_records(
    tool_faults: pd.DataFrame,
    etching_times: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    동일 유형 고장 기록이 FAULT_MERGE_HOURS(1h) 이내에 이어지거나,
    두 기록 사이 식각 가동이 FAULT_MIN_ETCHING_MINUTES(20분=300행) 미만이면 1건으로 병합한다.
    """
    merge_sec = FAULT_MERGE_HOURS * SECONDS_PER_HOUR
    min_etch_rows = int(FAULT_MIN_ETCHING_MINUTES * 60 / 4)
    event_frames: list[pd.DataFrame] = []

    for fault_type, grp in tool_faults.groupby("fault_type"):
        rec_times = np.sort(grp[TIME_COLUMN].to_numpy())
        is_new = np.ones(len(rec_times), dtype=bool)
        if len(rec_times) > 1:
            dt_ok = np.diff(rec_times.astype(np.float64)) > merge_sec
            if etching_times is not None and len(etching_times) > 0:
                r_idx = np.searchsorted(etching_times, rec_times[1:], side="right")
                l_idx = np.searchsorted(etching_times, rec_times[:-1], side="right")
                etch_ok = (r_idx - l_idx) >= min_etch_rows
                is_new[1:] = dt_ok & etch_ok
            else:
                is_new[1:] = dt_ok
        ev_num = np.cumsum(is_new)
        type_ev = (
            pd.DataFrame({TIME_COLUMN: rec_times, "event_number": ev_num})
            .groupby("event_number")[TIME_COLUMN]
            .agg(event_time="min", last_record_time="max", record_count="size")
            .reset_index(drop=True)
        )
        type_ev.insert(0, "fault_type", fault_type)
        event_frames.append(type_ev)

    if not event_frames:
        return pd.DataFrame(columns=["fault_type", "event_time", "last_record_time", "record_count"])
    return pd.concat(event_frames, ignore_index=True).sort_values("event_time", kind="stable").reset_index(drop=True)


def mark_fault_episodes(
    events_df: pd.DataFrame,
    etching_times: np.ndarray | None = None,
) -> pd.DataFrame:
    """각 병합 고장 사건에 독립 초발(is_onset), episode_id, 관측가능(is_observable) 태그를 부여한다."""
    if events_df.empty:
        return events_df.assign(
            is_onset=pd.Series(dtype=bool),
            episode_id=pd.Series(dtype="int64"),
            is_observable=pd.Series(dtype=bool),
        )
    events = events_df.sort_values("event_time", kind="stable").reset_index(drop=True).copy()
    min_wall_sec = EPISODE_MIN_WALL_HOURS * SECONDS_PER_HOUR
    min_etch_rows = int(EPISODE_MIN_ETCHING_HOURS * SECONDS_PER_HOUR / 4)
    has_etch = etching_times is not None and len(etching_times) > 0

    is_onset = np.zeros(len(events), dtype=bool)
    episode_id = np.zeros(len(events), dtype=np.int64)
    next_ep = 0
    for _, group_idx in events.groupby("fault_type").groups.items():
        idx = np.sort(np.asarray(group_idx))
        times = events.loc[idx, "event_time"].to_numpy(dtype=np.float64)
        last_times = events.loc[idx, "last_record_time"].to_numpy(dtype=np.float64)
        for pos, row_i in enumerate(idx):
            if pos == 0:
                new_ep = True
            else:
                wall_gap = times[pos] - last_times[pos - 1]
                if has_etch:
                    etch_between = (
                        np.searchsorted(etching_times, times[pos], side="right")
                        - np.searchsorted(etching_times, last_times[pos - 1], side="right")
                    )
                    new_ep = (wall_gap >= min_wall_sec) and (etch_between >= min_etch_rows)
                else:
                    new_ep = wall_gap >= min_wall_sec
            if new_ep:
                next_ep += 1
                is_onset[row_i] = True
            episode_id[row_i] = next_ep

    if has_etch:
        ev_times = events["event_time"].to_numpy(dtype=np.float64)
        rows_in_window = (
            np.searchsorted(etching_times, ev_times, side="right")
            - np.searchsorted(etching_times, ev_times - LABEL_WINDOW_HOURS * SECONDS_PER_HOUR, side="left")
        )
        is_observable = rows_in_window >= OBSERVABLE_MIN_ETCHING_ROWS
    else:
        is_observable = np.ones(len(events), dtype=bool)

    events["is_onset"] = is_onset
    events["episode_id"] = episode_id
    events["is_observable"] = is_observable
    return events


def load_fault_events(
    tool_id: str,
    etching_times: np.ndarray | None = None,
    faults_df: pd.DataFrame | None = None,
    faults_path: Path = FAULTS_PATH,
) -> pd.DataFrame:
    """장비 하나의 정제된 고장 사건 테이블을 반환한다."""
    src = faults_df if faults_df is not None else load_faults(faults_path)
    tool_faults = src[src[TOOL_COLUMN] == tool_id].drop_duplicates([TIME_COLUMN, "fault_type"])
    events = merge_fault_records(tool_faults, etching_times=etching_times)
    return mark_fault_episodes(events, etching_times=etching_times)


def build_checkpoint_times(
    row_times: np.ndarray,
    all_event_times: np.ndarray,
) -> np.ndarray:
    """10분 간격 체크포인트 격자를 생성하고, 고장 직후 1시간 복구 구간을 제외한다."""
    t_min, t_max = float(row_times[0]), float(row_times[-1])
    cp_sec = CHECKPOINT_MINUTES * 60.0
    first_cp = np.ceil((t_min + GAP_LOOKBACK_HOURS * SECONDS_PER_HOUR) / cp_sec) * cp_sec
    cp_times = np.arange(first_cp, t_max - LABEL_WINDOW_HOURS * SECONDS_PER_HOUR, cp_sec)
    h_after = hours_since_previous_event(cp_times, all_event_times)
    keep = np.isnan(h_after) | (h_after >= POST_FAULT_EXCLUDE_HOURS)
    return cp_times[keep]


def fresh_mask(frame: pd.DataFrame, max_age_minutes: float = FRESH_WINDOW_MAX_MINUTES) -> np.ndarray:
    """마지막 식각 기록이 max_age_minutes(30분) 이내인 가동 시점 마스크."""
    age = frame["window_age_minutes"].to_numpy(dtype=np.float64)
    return np.isfinite(age) & (age <= max_age_minutes)


def load_tool_time_bounds(manifest_path: Path = INTERIM_MANIFEST_PATH) -> dict[str, tuple[float, float]]:
    """interim manifest.json에서 장비별 (time_min, time_max) 경계를 읽는다."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {tid: (float(info["time_min"]), float(info["time_max"])) for tid, info in raw.items()}


def build_labels(checkpoint_times: np.ndarray, events_df: pd.DataFrame) -> pd.DataFrame:
    """체크포인트별 다음 고장/초발까지 남은 시간 라벨을 생성한다."""
    all_ev = np.sort(events_df["event_time"].to_numpy(dtype=np.float64)) if len(events_df) else np.array([], dtype=np.float64)
    all_ons = np.sort(events_df.loc[events_df["is_onset"], "event_time"].to_numpy(dtype=np.float64)) if len(events_df) else np.array([], dtype=np.float64)

    out: dict[str, np.ndarray] = {
        "hours_to_fault": hours_to_next_event(checkpoint_times, all_ev),
        "hours_to_onset_fault": hours_to_next_event(checkpoint_times, all_ons),
    }
    for ftype in FAULT_TYPES:
        sub = events_df[events_df["fault_type"] == ftype]
        ft = np.sort(sub["event_time"].to_numpy(dtype=np.float64)) if len(sub) else np.array([], dtype=np.float64)
        fo = np.sort(sub.loc[sub["is_onset"], "event_time"].to_numpy(dtype=np.float64)) if len(sub) else np.array([], dtype=np.float64)
        out[f"hours_to_{ftype}"] = hours_to_next_event(checkpoint_times, ft)
        out[f"hours_to_onset_{ftype}"] = hours_to_next_event(checkpoint_times, fo)

    cool_sub = events_df[events_df["fault_type"].isin(COOLING_LOSS_TYPES)]
    ct = np.sort(cool_sub["event_time"].to_numpy(dtype=np.float64)) if len(cool_sub) else np.array([], dtype=np.float64)
    co = np.sort(cool_sub.loc[cool_sub["is_onset"], "event_time"].to_numpy(dtype=np.float64)) if len(cool_sub) else np.array([], dtype=np.float64)
    out["hours_to_cooling_loss"] = hours_to_next_event(checkpoint_times, ct)
    out["hours_to_onset_cooling_loss"] = hours_to_next_event(checkpoint_times, co)
    return pd.DataFrame(out)


def slice_and_truncate_labels(
    df: pd.DataFrame,
    tool_bounds: dict[str, tuple[float, float]],
    start_frac: float,
    end_frac: float | None,
    purge_hours: float = SPLIT_PURGE_HOURS,
    truncate_at_end: bool = True,
) -> pd.DataFrame:
    """
    누수 차단 분할: 장비별 [start_frac, end_frac] 구간을 슬라이싱하고,
    end_frac 직전 purge_hours(72h)를 제거하며, end_frac 이후 사건을 참조하는
    모든 hours_to_* 미래 라벨을 NaN으로 절단한다.
    """
    tools = df["tool"].astype(str).to_numpy()
    times = df["checkpoint_time"].to_numpy(dtype=np.float64)
    keep = np.zeros(len(df), dtype=bool)
    end_time_arr = np.full(len(df), np.inf, dtype=np.float64)
    purge_sec = float(purge_hours) * SECONDS_PER_HOUR

    for tid, (t_min, t_max) in tool_bounds.items():
        m = tools == tid
        if not np.any(m):
            continue
        t_start = t_min + start_frac * (t_max - t_min)
        if end_frac is None:
            keep[m] = times[m] >= t_start
        else:
            t_end = t_min + end_frac * (t_max - t_min)
            end_time_arr[m] = t_end
            keep[m] = (times[m] >= t_start) & (times[m] <= t_end - purge_sec)

    sub = df.loc[keep].copy().reset_index(drop=True)
    if truncate_at_end and end_frac is not None:
        sub_t = sub["checkpoint_time"].to_numpy(dtype=np.float64)
        sub_end = end_time_arr[keep]
        for col in HOURS_TO_COLS:
            if col not in sub.columns:
                continue
            h_vals = sub[col].to_numpy(dtype=np.float64)
            ev_t = sub_t + h_vals * SECONDS_PER_HOUR
            past = np.isfinite(ev_t) & (ev_t > sub_end)
            if np.any(past):
                h_vals = h_vals.copy()
                h_vals[past] = np.nan
                sub[col] = h_vals
    return sub


def prepare_train_indices(
    frame: pd.DataFrame,
    fresh_only: bool = True,
    stride: int = 6,
    window_hours: int = 12,
) -> np.ndarray:
    """가동 중(fresh) 필터 + 장비별 시간순 균일 스트라이드(자기상관 완화) 학습 인덱스를 반환한다."""
    keep = np.ones(len(frame), dtype=bool)
    if fresh_only and "window_age_minutes" in frame.columns:
        keep &= fresh_mask(frame)

    eff_stride = min(max(int(stride), 1), max(int(window_hours), 1))
    if eff_stride > 1:
        order = np.lexsort((frame["checkpoint_time"].to_numpy(), frame["tool"].astype(str).to_numpy()))
        kept_ordered = order[keep[order]]
        tool_codes = frame["tool"].astype(str).to_numpy()[kept_ordered]
        is_new_tool = np.r_[True, tool_codes[1:] != tool_codes[:-1]]
        within_tool_pos = np.arange(len(kept_ordered)) - np.maximum.accumulate(
            np.where(is_new_tool, np.arange(len(kept_ordered)), 0)
        )
        return np.sort(kept_ordered[within_tool_pos % eff_stride == 0])
    return np.flatnonzero(keep)
