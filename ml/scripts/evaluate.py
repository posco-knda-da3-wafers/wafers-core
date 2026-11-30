"""
evaluate.py
===========
사건 4분류(new_alarm / covered_by_active / late / missed + unobservable) 평가,
정밀도(출동적중률)·재현율·F1/F2/F0.5·FA/wk·PR-AUC·ROC-AUC·Brier·비용절감률 및
장비 클러스터 부트스트랩 95% CI 산출 모듈 겸 CLI.

CLI 예시:
  python ml/scripts/evaluate.py --models-dir outputs/all_tools/final_system/models ^
      --fold-cache-dir outputs/all_tools/feature_reduction/_fold_cache ^
      --manifest-path ml/data/interim/manifest.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from alarm import OperationalAlarmStateMachine
from config import (
    CHECKPOINT_MINUTES,
    EXCLUDED_TOOL,
    FINAL_MODELS_DIR,
    HOURS_COOL,
    HOURS_LEAK,
    HOURS_LOW,
    INTERIM_MANIFEST_PATH,
    MIN_LEAD_HOURS,
    NO_FUTURE_FAULT_HOURS,
    NORMAL_MIN_HOURS,
    ONSET_COOL,
    OPERATING_POINT_PRESETS,
    SECONDS_PER_HOUR,
    TEST_START_FRAC,
)
from data import fresh_mask, load_tool_time_bounds, slice_and_truncate_labels
from model import D0EnsembleModel


# ---------------------------------------------------------------------------
# 1. 기본 통계 및 비용·F-beta 지표
# ---------------------------------------------------------------------------
def compute_calendar_days(frame: pd.DataFrame) -> float:
    """장비별 평균 달력 관측 일수."""
    spans = frame.groupby("tool")["checkpoint_time"].agg(lambda s: (s.max() - s.min()) / 86400.0)
    return float(spans.mean()) if len(spans) else 1.0


def per_tool_pr_auc_median(frame: pd.DataFrame, labels: np.ndarray, scores: np.ndarray) -> float:
    """양성이 존재하는 장비들의 PR-AUC 중앙값 (다발 장비 쏠림 배제)."""
    values = []
    for _, idx in frame.groupby("tool").indices.items():
        y = labels[idx]
        if 0 < y.sum() < len(y):
            values.append(float(average_precision_score(y, scores[idx])))
    return round(float(np.median(values)), 4) if values else float("nan")


def f_beta(prec: np.ndarray | float, rec: np.ndarray | float, beta: float) -> np.ndarray | float:
    """F-beta 점수 (beta=1: F1, beta=2: F2, beta=0.5: F0.5)."""
    b2 = float(beta) * float(beta)
    num = (1.0 + b2) * prec * rec
    den = b2 * prec + rec
    if np.ndim(num) == 0:
        return float(num / den) if den > 1e-12 else 0.0
    return np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)


def cost_savings_rate(
    fn: np.ndarray | float,
    fp: np.ndarray | float,
    n_events: np.ndarray | float,
    r_ratio: float,
) -> np.ndarray | float:
    """비용 절감률 = 1 - (미탐 * R + 헛출동) / (전체사건 * R)."""
    denom = n_events * float(r_ratio)
    cost = fn * float(r_ratio) + fp
    if np.ndim(denom) == 0:
        return float(1.0 - cost / denom) if denom > 0 else float("nan")
    return np.where(denom > 0, 1.0 - cost / np.maximum(denom, 1e-12), np.nan)


def brier_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    """Brier Score, 양성 기본율, Brier Skill Score(BSS) 산출."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return {"brier": float("nan"), "base_rate": float("nan"), "bss": float("nan")}
    brier = float(np.mean((p - y) ** 2))
    base = float(np.mean(y))
    ref = base * (1.0 - base)
    bss = float(1.0 - brier / ref) if ref > 1e-12 else float("nan")
    return {"brier": brier, "base_rate": base, "bss": bss}


# ---------------------------------------------------------------------------
# 2. matched onset 및 사건 4분류 통합 채점기 (20/25/26번과 100% 동일)
# ---------------------------------------------------------------------------
def compute_matched_onset_mask(
    frame: pd.DataFrame,
    hours_col: str = HOURS_COOL,
    onset_col: str = ONSET_COOL,
    tol_sec: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """행의 다음 고장 시각과 다음 초발 고장 시각이 ±tol_sec 이내로 일치할 때만 True."""
    t_cp = frame["checkpoint_time"].to_numpy(dtype=np.float64)
    h_cool = frame[hours_col].to_numpy(dtype=np.float64)
    h_onset = frame[onset_col].to_numpy(dtype=np.float64)
    ev_time = np.where(np.isfinite(h_cool), np.round(t_cp + h_cool * SECONDS_PER_HOUR), np.nan)
    onset_ev_time = np.where(np.isfinite(h_onset), np.round(t_cp + h_onset * SECONDS_PER_HOUR), np.nan)
    matched_onset = np.isfinite(ev_time) & np.isfinite(onset_ev_time) & (np.abs(onset_ev_time - ev_time) <= tol_sec)
    return ev_time, onset_ev_time, matched_onset


def evaluate_active_interval_track(
    frame: pd.DataFrame,
    scores: np.ndarray | None,
    state_out: dict,
    window_hours: int = 24,
    subset_name: str = "all_20_tools",
    track_name: str = "P1_OR_P2",
    thr_desc: str = "",
    hours_col: str = HOURS_COOL,
    onset_col: str = ONSET_COOL,
    tool_filter_mask: np.ndarray | None = None,
) -> tuple[dict, pd.DataFrame]:
    """
    사건 4분류(new_alarm / covered_by_active / late / missed + unobservable) 및
    고유 발령 단위 정밀도(출동적중률)·재현율·F1/F2/F0.5·FA/wk·PR-AUC·Brier 통합 채점기.
    """
    sub_mask = np.ones(len(frame), dtype=bool) if tool_filter_mask is None else np.asarray(tool_filter_mask, dtype=bool)
    sub_df = frame.loc[sub_mask].reset_index(drop=True)
    allowed_tools = set(sub_df["tool"].astype(str).unique())

    is_fresh = fresh_mask(sub_df)
    h_raw = sub_df[hours_col].to_numpy(dtype=np.float64)
    h_fill = np.nan_to_num(h_raw, nan=NO_FUTURE_FAULT_HOURS)
    is_norm_fresh = is_fresh & (h_fill >= NORMAL_MIN_HOURS)

    pr_auc = roc_auc = tool_med = brier = bss = float("nan")
    if scores is not None:
        sub_scores = np.asarray(scores, dtype=np.float64)[sub_mask]
        f_df = sub_df.loc[is_fresh].reset_index(drop=True)
        f_sc = np.nan_to_num(sub_scores[is_fresh], nan=0.0)
        f_y = (h_fill[is_fresh] < window_hours).astype("int8")
        if 0 < f_y.sum() < len(f_y):
            pr_auc = float(average_precision_score(f_y, f_sc))
            roc_auc = float(roc_auc_score(f_y, f_sc))
            tool_med = per_tool_pr_auc_median(f_df, f_y, f_sc)
        bm = brier_metrics(f_y, f_sc)
        brier, bss = bm["brier"], bm["bss"]

    full_disp_df = state_out["dispatches_df"]
    if len(full_disp_df) > 0:
        disp_df = full_disp_df[full_disp_df["tool"].isin(allowed_tools)].copy().reset_index(drop=True)
        full_is_fresh = fresh_mask(frame)
        full_h_fill = frame[hours_col].fillna(NO_FUTURE_FAULT_HOURS).to_numpy(dtype=np.float64)
        full_is_norm = full_is_fresh & (full_h_fill >= NORMAL_MIN_HOURS)
        disp_df["is_norm_fresh"] = full_is_norm[disp_df["row_idx"].to_numpy()]
    else:
        disp_df = pd.DataFrame(columns=[
            "dispatch_id", "row_idx", "tool", "t_fire", "t_expire",
            "kind", "is_escalation", "is_p1", "is_norm_fresh",
        ])

    disp_by_tool: dict[str, pd.DataFrame] = {
        tid: g.sort_values("t_fire", kind="stable").reset_index(drop=True)
        for tid, g in disp_df.groupby("tool", sort=False)
    }

    ev_time_all, _, matched_onset_all = compute_matched_onset_mask(sub_df, hours_col=hours_col, onset_col=onset_col)
    te_h_low = sub_df[HOURS_LOW].fillna(NO_FUTURE_FAULT_HOURS).to_numpy(dtype=np.float64) if HOURS_LOW in sub_df else np.full(len(sub_df), NO_FUTURE_FAULT_HOURS)
    te_h_leak = sub_df[HOURS_LEAK].fillna(NO_FUTURE_FAULT_HOURS).to_numpy(dtype=np.float64) if HOURS_LEAK in sub_df else np.full(len(sub_df), NO_FUTURE_FAULT_HOURS)
    is_leak_row = ((te_h_leak < 24.0) & (te_h_leak <= te_h_low)).astype("int8")

    in_w = np.isfinite(h_raw) & (h_raw < window_hours)
    ev_table_rows: list[dict] = []
    early_covering_dispatch_ids: set[int] = set()
    early_covering_base_dispatch_ids: set[int] = set()

    if np.any(in_w):
        sub_orig_idx = np.flatnonzero(sub_mask)
        t_cp = sub_df["checkpoint_time"].to_numpy(dtype=np.float64)
        tools_arr = sub_df["tool"].astype(str).to_numpy()
        w_df = pd.DataFrame({
            "orig_idx": sub_orig_idx[in_w],
            "tool": tools_arr[in_w],
            "event_time": ev_time_all[in_w],
            "t_cp": t_cp[in_w],
            "h_rem": h_raw[in_w],
            "is_fresh": is_fresh[in_w],
            "is_onset": matched_onset_all[in_w],
            "is_leak": is_leak_row[in_w],
        })
        for (tid, ev_t), g in w_df.groupby(["tool", "event_time"], sort=False):
            early_g = g[(g["h_rem"] >= MIN_LEAD_HOURS) & (g["h_rem"] < window_hours)]
            early_fresh_g = early_g[early_g["is_fresh"]]
            is_obs = len(early_fresh_g) > 0
            is_ons = bool(g["is_onset"].any())
            is_lk = bool(g["is_leak"].any())

            if not is_obs:
                ev_table_rows.append({
                    "subset": subset_name,
                    "track": track_name,
                    "eval_window_h": window_hours,
                    "tool": tid,
                    "event_time": float(ev_t),
                    "is_observable": False,
                    "is_onset": is_ons,
                    "fault_type": "leak" if is_lk else "pressure_low",
                    "status": "unobservable",
                    "covering_dispatch_id": -1,
                    "covering_row_idx": -1,
                    "covering_kind": "",
                    "is_p1_covering": False,
                    "lead_hours_effective": np.nan,
                    "dispatch_fire_lead_hours": np.nan,
                })
                continue

            late_g = g[(g["h_rem"] >= 0.0) & (g["h_rem"] < MIN_LEAD_HOURS)]
            late_fresh_g = late_g[late_g["is_fresh"]]
            t_early_all = early_g["t_cp"].to_numpy(dtype=np.float64)
            t_early_fresh_set = set(early_fresh_g["t_cp"].to_numpy(dtype=np.float64).tolist())
            t_late_all = late_g["t_cp"].to_numpy(dtype=np.float64)
            t_late_fresh_set = set(late_fresh_g["t_cp"].to_numpy(dtype=np.float64).tolist())

            td = disp_by_tool.get(tid)
            new_hits, active_hits, late_hits = [], [], []
            if td is not None and len(td) > 0:
                t_fires = td["t_fire"].to_numpy(dtype=np.float64)
                t_exps = td["t_expire"].to_numpy(dtype=np.float64)
                d_ids = td["dispatch_id"].to_numpy(dtype=np.int64)
                d_rows = td["row_idx"].to_numpy(dtype=np.int64)
                d_kinds = td["kind"].to_numpy()
                d_esc = td["is_escalation"].to_numpy(dtype=bool)
                d_p1 = td["is_p1"].to_numpy(dtype=bool)

                ev_min_t = float(t_early_all.min())
                cand = (t_fires <= float(ev_t)) & (t_exps > ev_min_t)
                for k in np.flatnonzero(cand):
                    tf, te_exp = float(t_fires[k]), float(t_exps[k])
                    did, r_idx, d_kind = int(d_ids[k]), int(d_rows[k]), str(d_kinds[k])
                    is_es, is_p1_d = bool(d_esc[k]), bool(d_p1[k])

                    if tf in t_early_fresh_set:
                        lead_h = (float(ev_t) - tf) / SECONDS_PER_HOUR
                        new_hits.append((lead_h, lead_h, did, r_idx, d_kind, is_es, is_p1_d))
                    else:
                        cov_m = (t_early_all >= tf) & (t_early_all < te_exp)
                        if np.any(cov_m):
                            cov_t = t_early_all[cov_m]
                            eff_lead = (float(ev_t) - float(cov_t.min())) / SECONDS_PER_HOUR
                            fire_lead = (float(ev_t) - tf) / SECONDS_PER_HOUR
                            active_hits.append((eff_lead, fire_lead, did, r_idx, d_kind, is_es, is_p1_d))
                        elif tf in t_late_fresh_set:
                            lead_h = (float(ev_t) - tf) / SECONDS_PER_HOUR
                            late_hits.append((lead_h, lead_h, did, r_idx, d_kind, is_es, is_p1_d))
                        elif len(t_late_all) > 0:
                            cov_lm = (t_late_all >= tf) & (t_late_all < te_exp)
                            if np.any(cov_lm):
                                eff_lead = (float(ev_t) - float(t_late_all[cov_lm].min())) / SECONDS_PER_HOUR
                                fire_lead = (float(ev_t) - tf) / SECONDS_PER_HOUR
                                late_hits.append((eff_lead, fire_lead, did, r_idx, d_kind, is_es, is_p1_d))

            if new_hits:
                status = "new_alarm"
                best = max(new_hits, key=lambda x: x[0])
                for item in new_hits + active_hits:
                    early_covering_dispatch_ids.add(item[2])
                    if not item[5]:
                        early_covering_base_dispatch_ids.add(item[2])
            elif active_hits:
                status = "covered_by_active"
                best = max(active_hits, key=lambda x: x[0])
                for item in active_hits:
                    early_covering_dispatch_ids.add(item[2])
                    if not item[5]:
                        early_covering_base_dispatch_ids.add(item[2])
            elif late_hits:
                status = "late"
                best = max(late_hits, key=lambda x: x[0])
            else:
                status = "missed"
                best = None

            ev_table_rows.append({
                "subset": subset_name,
                "track": track_name,
                "eval_window_h": window_hours,
                "tool": tid,
                "event_time": float(ev_t),
                "is_observable": True,
                "is_onset": is_ons,
                "fault_type": "leak" if is_lk else "pressure_low",
                "status": status,
                "covering_dispatch_id": best[2] if best else -1,
                "covering_row_idx": best[3] if best else -1,
                "covering_kind": best[4] if best else "",
                "is_p1_covering": best[6] if best else False,
                "lead_hours_effective": round(float(best[0]), 2) if best else np.nan,
                "dispatch_fire_lead_hours": round(float(best[1]), 2) if best else np.nan,
            })

    ev_df = pd.DataFrame(ev_table_rows)
    obs_df = ev_df[ev_df["is_observable"]] if len(ev_df) else ev_df
    ons_df = obs_df[obs_df["is_onset"]] if len(obs_df) else obs_df

    n_total_ev = int(len(ev_df))
    n_obs = int(len(obs_df))
    n_unobs = n_total_ev - n_obs
    n_new = int((obs_df["status"] == "new_alarm").sum()) if n_obs else 0
    n_active = int((obs_df["status"] == "covered_by_active").sum()) if n_obs else 0
    n_late = int((obs_df["status"] == "late").sum()) if n_obs else 0
    n_missed = int((obs_df["status"] == "missed").sum()) if n_obs else 0
    n_covered = n_new + n_active

    n_ons_obs = int(len(ons_df))
    n_ons_new = int((ons_df["status"] == "new_alarm").sum()) if n_ons_obs else 0
    n_ons_active = int((ons_df["status"] == "covered_by_active").sum()) if n_ons_obs else 0
    n_ons_covered = n_ons_new + n_ons_active

    cov_df = obs_df[obs_df["status"].isin(["new_alarm", "covered_by_active"])] if n_obs else obs_df
    med_lead = float(cov_df["lead_hours_effective"].median()) if len(cov_df) else float("nan")

    total_notifications = int(len(disp_df))
    escalation_count = int(disp_df["is_escalation"].sum()) if total_notifications else 0
    base_dispatches = total_notifications - escalation_count

    fa_total = int(disp_df["is_norm_fresh"].sum()) if total_notifications else 0
    fa_esc = int((disp_df["is_norm_fresh"] & disp_df["is_escalation"]).sum()) if total_notifications else 0
    fa_base = fa_total - fa_esc

    normal_weeks = float(is_norm_fresh.sum() * CHECKPOINT_MINUTES / (7 * 24 * 60))
    fa_wk_total = float(fa_total / normal_weeks) if normal_weeks > 0 else float("nan")
    fa_wk_base = float(fa_base / normal_weeks) if normal_weeks > 0 else float("nan")

    cal_days = compute_calendar_days(sub_df)
    n_hit_disp_all = len(early_covering_dispatch_ids)
    n_hit_disp_base = len(early_covering_base_dispatch_ids)
    dispatch_hit_rate = float(n_hit_disp_all / total_notifications) if total_notifications > 0 else 0.0
    base_dispatch_hit_rate = float(n_hit_disp_base / base_dispatches) if base_dispatches > 0 else 0.0

    rec_obs = float(n_covered / n_obs) if n_obs else float("nan")
    rec_cons = float(n_covered / n_total_ev) if n_total_ev else float("nan")
    f1 = f_beta(dispatch_hit_rate, rec_obs, 1.0) if np.isfinite(rec_obs) else float("nan")
    f2 = f_beta(dispatch_hit_rate, rec_obs, 2.0) if np.isfinite(rec_obs) else float("nan")
    f05 = f_beta(dispatch_hit_rate, rec_obs, 0.5) if np.isfinite(rec_obs) else float("nan")

    summary = {
        "subset": subset_name,
        "track": track_name,
        "eval_window_h": window_hours,
        "threshold": thr_desc,
        "pr_auc": round(pr_auc, 4) if np.isfinite(pr_auc) else np.nan,
        "roc_auc": round(roc_auc, 4) if np.isfinite(roc_auc) else np.nan,
        "per_tool_pr_auc_median": tool_med,
        "brier": round(brier, 5) if np.isfinite(brier) else np.nan,
        "bss": round(bss, 4) if np.isfinite(bss) else np.nan,
        "total_events": n_total_ev,
        "observable_events": n_obs,
        "unobservable_events": n_unobs,
        "new_alarm": n_new,
        "covered_by_active": n_active,
        "late": n_late,
        "missed": n_missed,
        "event_coverage_rate": round(rec_obs, 4) if np.isfinite(rec_obs) else np.nan,
        "conservative_coverage_rate": round(rec_cons, 4) if np.isfinite(rec_cons) else np.nan,
        "new_alarm_rate": round(n_new / n_obs, 4) if n_obs else np.nan,
        "onset_observable_matched": n_ons_obs,
        "onset_new_alarm": n_ons_new,
        "onset_covered_by_active": n_ons_active,
        "onset_coverage_rate": round(n_ons_covered / n_ons_obs, 4) if n_ons_obs else np.nan,
        "median_lead_hours": round(med_lead, 2) if np.isfinite(med_lead) else np.nan,
        "total_dispatches": total_notifications,
        "base_dispatches": base_dispatches,
        "p1_escalations": escalation_count,
        "covering_unique_dispatches": n_hit_disp_all,
        "non_hit_dispatches": total_notifications - n_hit_disp_all,
        "dispatch_hit_rate": round(dispatch_hit_rate, 4),
        "base_dispatch_hit_rate": round(base_dispatch_hit_rate, 4),
        "f1": round(f1, 4) if np.isfinite(f1) else np.nan,
        "f2": round(f2, 4) if np.isfinite(f2) else np.nan,
        "f05": round(f05, 4) if np.isfinite(f05) else np.nan,
        "fa_episodes_total": fa_total,
        "fa_episodes_base": fa_base,
        "fa_episodes_escalation": fa_esc,
        "fa_per_tool_week": round(fa_wk_total, 2) if np.isfinite(fa_wk_total) else np.nan,
        "fa_per_tool_week_base": round(fa_wk_base, 2) if np.isfinite(fa_wk_base) else np.nan,
        "line_fa_per_day": round(fa_total / cal_days, 2) if cal_days > 0 else np.nan,
        "total_dispatches_per_day": round(total_notifications / cal_days, 2) if cal_days > 0 else np.nan,
        "base_dispatches_per_day": round(base_dispatches / cal_days, 2) if cal_days > 0 else np.nan,
        "escalations_per_day": round(escalation_count / cal_days, 2) if cal_days > 0 else np.nan,
        "_hit_dispatch_ids": early_covering_dispatch_ids,
    }
    return summary, ev_df


# ---------------------------------------------------------------------------
# 3. 장비 클러스터 부트스트랩 95% CI (B=2,000)
# ---------------------------------------------------------------------------
def tool_cluster_bootstrap_ci(
    frame: pd.DataFrame,
    state_out: dict,
    ev_df: pd.DataFrame,
    hit_dispatch_ids: set[int],
    n_boot: int = 2000,
    seed: int = 20260402,
    hours_col: str = HOURS_COOL,
    tool_filter_mask: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """장비 단위 클러스터 리샘플링으로 주요 운영 지표의 95% CI를 산출한다."""
    sub_mask = np.ones(len(frame), dtype=bool) if tool_filter_mask is None else np.asarray(tool_filter_mask, dtype=bool)
    sub_df = frame.loc[sub_mask].reset_index(drop=True)
    unique_tools = sorted(sub_df["tool"].astype(str).unique())
    n_tools = len(unique_tools)
    t2i = {t: i for i, t in enumerate(unique_tools)}

    ev_sub = ev_df[ev_df["tool"].isin(t2i)]
    ev_tidx = np.array([t2i[str(t)] for t in ev_sub["tool"]], dtype=np.int32)
    ev_obs = ev_sub["is_observable"].to_numpy(dtype=bool)
    ev_ons = ev_sub["is_onset"].to_numpy(dtype=bool)
    ev_cov = ev_sub["status"].isin(["new_alarm", "covered_by_active"]).to_numpy(dtype=bool)

    t_obs = np.bincount(ev_tidx, weights=ev_obs.astype(float), minlength=n_tools)
    t_tot = np.bincount(ev_tidx, minlength=n_tools).astype(float)
    t_cov = np.bincount(ev_tidx, weights=ev_cov.astype(float), minlength=n_tools)
    t_ons_obs = np.bincount(ev_tidx, weights=(ev_obs & ev_ons).astype(float), minlength=n_tools)
    t_ons_cov = np.bincount(ev_tidx, weights=(ev_cov & ev_ons).astype(float), minlength=n_tools)

    full_fr = fresh_mask(frame)
    full_h = frame[hours_col].fillna(NO_FUTURE_FAULT_HOURS).to_numpy(dtype=np.float64)
    full_norm = full_fr & (full_h >= NORMAL_MIN_HOURS)

    disp_df = state_out["dispatches_df"]
    if len(disp_df) > 0:
        dsub = disp_df[disp_df["tool"].isin(t2i)]
        d_tidx = np.array([t2i[str(t)] for t in dsub["tool"]], dtype=np.int32)
        d_hit = dsub["dispatch_id"].isin(hit_dispatch_ids).to_numpy(dtype=float)
        d_fa = full_norm[dsub["row_idx"].to_numpy(dtype=np.int64)].astype(float)
        t_disp = np.bincount(d_tidx, minlength=n_tools).astype(float)
        t_hit = np.bincount(d_tidx, weights=d_hit, minlength=n_tools)
        t_fa = np.bincount(d_tidx, weights=d_fa, minlength=n_tools)
    else:
        t_disp = np.zeros(n_tools)
        t_hit = np.zeros(n_tools)
        t_fa = np.zeros(n_tools)

    sub_tidx = np.array([t2i[str(t)] for t in sub_df["tool"]], dtype=np.int32)
    sub_norm = fresh_mask(sub_df) & (sub_df[hours_col].fillna(NO_FUTURE_FAULT_HOURS).to_numpy(dtype=np.float64) >= NORMAL_MIN_HOURS)
    wk_per_row = float(CHECKPOINT_MINUTES / (7 * 24 * 60))
    t_nwk = np.bincount(sub_tidx, weights=sub_norm.astype(float) * wk_per_row, minlength=n_tools)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_tools, size=(n_boot, n_tools))
    W = np.zeros((n_tools, n_boot), dtype=np.float64)
    for b in range(n_boot):
        W[:, b] = np.bincount(draws[b], minlength=n_tools)

    b_obs, b_tot, b_cov = t_obs @ W, t_tot @ W, t_cov @ W
    b_oo, b_oc = t_ons_obs @ W, t_ons_cov @ W
    b_disp, b_hit, b_fa, b_nwk = t_disp @ W, t_hit @ W, t_fa @ W, t_nwk @ W

    rec_obs = np.where(b_obs > 0, b_cov / np.maximum(b_obs, 1e-12), np.nan)
    rec_cons = np.where(b_tot > 0, b_cov / np.maximum(b_tot, 1e-12), np.nan)
    rec_ons = np.where(b_oo > 0, b_oc / np.maximum(b_oo, 1e-12), np.nan)
    prec = np.where(b_disp > 0, b_hit / np.maximum(b_disp, 1e-12), np.nan)
    fa_wk = np.where(b_nwk > 0, b_fa / np.maximum(b_nwk, 1e-12), np.nan)
    f1_arr = f_beta(np.nan_to_num(prec, nan=0.0), np.nan_to_num(rec_obs, nan=0.0), 1.0)
    f2_arr = f_beta(np.nan_to_num(prec, nan=0.0), np.nan_to_num(rec_obs, nan=0.0), 2.0)

    def _ci(arr: np.ndarray) -> dict[str, float]:
        valid = arr[np.isfinite(arr)]
        if len(valid) == 0:
            return {"lo": float("nan"), "hi": float("nan")}
        return {"lo": round(float(np.quantile(valid, 0.025)), 4), "hi": round(float(np.quantile(valid, 0.975)), 4)}

    return {
        "obs_cov": _ci(rec_obs),
        "cons_cov": _ci(rec_cons),
        "onset_cov": _ci(rec_ons),
        "dispatch_hit": _ci(prec),
        "f1": _ci(f1_arr),
        "f2": _ci(f2_arr),
        "fa_wk": _ci(fa_wk),
    }


# ---------------------------------------------------------------------------
# 4. 얇은 CLI 진입점
# ---------------------------------------------------------------------------
def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="최종 D0 모델 테스트 평가 CLI")
    ap.add_argument("--models-dir", type=Path, default=FINAL_MODELS_DIR)
    ap.add_argument("--fold-cache-dir", type=Path, required=True, help="ref_{0.400,0.475,0.550}.parquet 위치")
    ap.add_argument("--manifest-path", type=Path, default=INTERIM_MANIFEST_PATH)
    ap.add_argument("--preset", type=str, default=None, choices=sorted(OPERATING_POINT_PRESETS.keys()))
    ap.add_argument("--thr-p1", type=float, default=None)
    ap.add_argument("--thr-p2", type=float, default=None)
    ap.add_argument("--with-ci", action="store_true", help="장비 클러스터 95%% CI(B=2,000) 함께 산출")
    ap.add_argument("--out-json", type=Path, default=None)
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    ens = D0EnsembleModel.load(args.models_dir)
    thr_p1 = ens.thr_p1
    thr_p2 = ens.thr_p2
    if args.preset:
        thr_p1 = OPERATING_POINT_PRESETS[args.preset]["thr_p1"]
        thr_p2 = OPERATING_POINT_PRESETS[args.preset]["thr_p2"]
    if args.thr_p1 is not None:
        thr_p1 = args.thr_p1
    if args.thr_p2 is not None:
        thr_p2 = args.thr_p2

    bounds = load_tool_time_bounds(args.manifest_path)
    te_dfs = [
        slice_and_truncate_labels(
            pd.read_parquet(args.fold_cache_dir / f"ref_{ref:.3f}.parquet"),
            bounds,
            TEST_START_FRAC,
            None,
            purge_hours=0.0,
            truncate_at_end=False,
        )
        for ref in (0.40, 0.475, 0.55)
    ]
    base_df = te_dfs[-1]
    preds = ens.predict_proba(te_dfs)

    sm = OperationalAlarmStateMachine(thr_p1=thr_p1, thr_p2=thr_p2)
    st_comb = sm.run_batch(base_df, preds["p1_prob"], preds["p2_prob"])
    st_p1 = sm.run_single_track(base_df, preds["p1_prob"], thr_p1, "P1_only")
    st_p2 = sm.run_single_track(base_df, preds["p2_prob"], thr_p2, "P2_only")

    results: list[dict] = []
    for sub_name, tmask in [
        ("all_20_tools", np.ones(len(base_df), dtype=bool)),
        ("excl_03M02", base_df["tool"].astype(str).to_numpy() != EXCLUDED_TOOL),
    ]:
        for tname, win_h, sc, st_out, tdesc in [
            ("P1_6h", 6, preds["p1_prob"], st_p1, f"P1>={thr_p1:.6f}"),
            ("P2_24h", 24, preds["p2_prob"], st_p2, f"P2>={thr_p2:.6f}"),
            ("P1_OR_P2", 24, None, st_comb, f"P1>={thr_p1:.6f} OR P2>={thr_p2:.6f}"),
        ]:
            summ, ev_df = evaluate_active_interval_track(
                base_df, sc, st_out, window_hours=win_h, subset_name=sub_name,
                track_name=tname, thr_desc=tdesc, tool_filter_mask=tmask,
            )
            hit_ids = summ.pop("_hit_dispatch_ids")
            if args.with_ci:
                summ["ci_95_tool_cluster"] = tool_cluster_bootstrap_ci(
                    base_df, st_out, ev_df, hit_ids, tool_filter_mask=tmask,
                )
            results.append(summ)
            print(
                f"[{sub_name:12s} | {tname:8s}] rec={summ['event_coverage_rate']*100:5.1f}% "
                f"(new={summ['new_alarm']}, act={summ['covered_by_active']}, late={summ['late']}, miss={summ['missed']}) | "
                f"prec={summ['dispatch_hit_rate']*100:5.1f}% ({summ['covering_unique_dispatches']}/{summ['total_dispatches']}) | "
                f"F2={summ['f2']:.3f} | FA/wk={summ['fa_per_tool_week']:.2f}"
            )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
