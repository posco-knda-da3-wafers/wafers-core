"""
explain.py
==========
최종 D0(18피처) 3-GBDT×3폴드 앙상블의 근사 TreeSHAP 원인 진단 모듈.

기능:
  - EnsembleTreeSHAPExplainer: 저장된 네이티브 모델(18개)에서 XGBoost iteration_range를
    강제한 exact TreeSHAP을 폴드·패밀리 가중합산(Σa_f·Σb_k·TreeSHAP(M_fk, X_k)).
  - 18피처 -> 6개 설비 부위(이력 1 + 센서/PM 5) 분해, 음수(보호요인) 원값 보존,
    Top-k 원인 추출 및 DB `alarm_causes` 적재용 레코드 변환.
  - 근사 SHAP 합산 로짓 vs 실제 앙상블 로짓 잔차·임계값 경계 일치율 검증.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (
    BOUNDARY_LOGIT_BAND,
    D0_FEATURES,
    FAMILIES,
    FEATURE_MAP_18,
    HISTORY_SUBSYSTEM,
    SUBSYSTEM_ACTIONS,
)
from model import D0EnsembleModel


def decompose_shap_row(
    phi_row: np.ndarray,
    base_logit: float,
    row_vals: np.ndarray,
    ens_logit: float,
    feature_names: list[str] | tuple[str, ...] = D0_FEATURES,
    top_k_sensors: int = 3,
    top_k_history: int = 3,
) -> dict:
    """
    단일 경보 시점의 18피처 근사 앙상블 TreeSHAP 벡터를
    이력 vs 5개 센서 부위로 분해한다 (음수·보호요인 원값 보존, 25번과 100% 동일).
    """
    fcols = list(feature_names)
    phi = np.asarray(phi_row, dtype=np.float64)
    rvals = np.asarray(row_vals, dtype=np.float64)

    total_net = float(phi.sum())
    total_pos = float(phi[phi > 0].sum())
    total_neg = float(phi[phi < 0].sum())
    total_abs = float(np.abs(phi).sum())
    pred_logit_approx = float(base_logit + total_net)

    hist_mask = np.array([FEATURE_MAP_18[c][0] == "history" for c in fcols], dtype=bool)
    h_phi = phi[hist_mask]
    s_phi = phi[~hist_mask]

    h_net = float(h_phi.sum())
    h_pos = float(h_phi[h_phi > 0].sum())
    h_neg = float(h_phi[h_phi < 0].sum())
    h_abs = float(np.abs(h_phi).sum())

    s_net = float(s_phi.sum())
    s_pos = float(s_phi[s_phi > 0].sum())
    s_neg = float(s_phi[s_phi < 0].sum())
    s_abs = float(np.abs(s_phi).sum())

    denom_pos = total_pos if total_pos > 1e-12 else 1.0
    denom_abs = total_abs if total_abs > 1e-12 else 1.0
    denom_sen_pos = s_pos if s_pos > 1e-12 else 1.0
    denom_sen_abs = s_abs if s_abs > 1e-12 else 1.0

    sub_feats: dict[str, list[tuple[str, float, float | None]]] = {ss: [] for ss in SUBSYSTEM_ACTIONS}
    for fname, sval, rval in zip(fcols, phi, rvals):
        ss = FEATURE_MAP_18[fname][1]
        rv_clean = round(float(rval), 3) if np.isfinite(rval) else None
        sub_feats[ss].append((fname, float(sval), rv_clean))

    all_subsystems: list[dict] = []
    sensor_causes: list[dict] = []
    history_top_features: list[dict] = []

    for ss, flist in sub_feats.items():
        vals = np.array([x[1] for x in flist], dtype=np.float64)
        ss_net = float(vals.sum())
        ss_pos = float(vals[vals > 0].sum())
        ss_neg = float(vals[vals < 0].sum())
        ss_abs = float(np.abs(vals).sum())
        pos_flist = [x for x in flist if x[1] > 0]
        top_f, top_v, top_rv = max(pos_flist, key=lambda x: x[1]) if pos_flist else max(flist, key=lambda x: abs(x[1]))

        rec = {
            "subsystem": ss,
            "group": "history" if ss == HISTORY_SUBSYSTEM else "sensor",
            "action": SUBSYSTEM_ACTIONS[ss],
            "net_shap_logit": round(ss_net, 4),
            "pos_shap_logit": round(ss_pos, 4),
            "neg_shap_logit": round(ss_neg, 4),
            "abs_shap_logit": round(ss_abs, 4),
            "abs_share_pct": round(ss_abs / denom_abs * 100.0, 1),
            "pos_share_pct": round(ss_pos / denom_pos * 100.0, 1),
            "top_feature": top_f,
            "top_feature_kr": FEATURE_MAP_18[top_f][2],
            "top_feature_shap_logit": round(float(top_v), 4),
            "top_value": top_rv,
        }
        all_subsystems.append(rec)
        if ss != HISTORY_SUBSYSTEM:
            sensor_causes.append({
                **rec,
                "sensor_pos_share_pct": round(ss_pos / denom_sen_pos * 100.0, 1),
                "sensor_abs_share_pct": round(ss_abs / denom_sen_abs * 100.0, 1),
            })
        else:
            for hf, hv, hrv in sorted(flist, key=lambda x: abs(x[1]), reverse=True)[:top_k_history]:
                history_top_features.append({
                    "feature": hf,
                    "feature_kr": FEATURE_MAP_18[hf][2],
                    "shap_logit": round(float(hv), 4),
                    "value": hrv,
                })

    all_subsystems.sort(key=lambda x: abs(x["net_shap_logit"]), reverse=True)
    sensor_causes_sorted = sorted(sensor_causes, key=lambda x: (x["net_shap_logit"], x["pos_shap_logit"]), reverse=True)
    sensor_protective = sorted([x for x in sensor_causes if x["net_shap_logit"] < 0], key=lambda x: x["net_shap_logit"])[:2]

    return {
        "shap_summary": {
            "shap_method": "approx_ensemble_fold_logit_shap",
            "base_logit": round(float(base_logit), 4),
            "total_shap_logit": round(total_net, 4),
            "approx_pred_logit_from_shap": round(pred_logit_approx, 4),
            "actual_ensemble_logit": round(float(ens_logit), 4),
            "approx_residual_logit": round(float(pred_logit_approx - ens_logit), 5),
            "total_pos_shap_logit": round(total_pos, 4),
            "total_neg_shap_logit": round(total_neg, 4),
            "total_abs_shap_logit": round(total_abs, 4),
            "history_net_shap_logit": round(h_net, 4),
            "history_pos_shap_logit": round(h_pos, 4),
            "history_neg_shap_logit": round(h_neg, 4),
            "history_abs_shap_logit": round(h_abs, 4),
            "history_pos_share_pct": round(h_pos / denom_pos * 100.0, 1),
            "history_abs_share_pct": round(h_abs / denom_abs * 100.0, 1),
            "sensor_net_shap_logit": round(s_net, 4),
            "sensor_pos_shap_logit": round(s_pos, 4),
            "sensor_neg_shap_logit": round(s_neg, 4),
            "sensor_abs_shap_logit": round(s_abs, 4),
            "sensor_pos_share_pct": round(s_pos / denom_pos * 100.0, 1),
            "sensor_abs_share_pct": round(s_abs / denom_abs * 100.0, 1),
        },
        "history_causes": {
            "subsystem": HISTORY_SUBSYSTEM,
            "action": SUBSYSTEM_ACTIONS[HISTORY_SUBSYSTEM],
            "net_shap_logit": round(h_net, 4),
            "pos_shap_logit": round(h_pos, 4),
            "neg_shap_logit": round(h_neg, 4),
            "abs_share_pct": round(h_abs / denom_abs * 100.0, 1),
            "pos_share_pct": round(h_pos / denom_pos * 100.0, 1),
            "top_features": history_top_features,
        },
        "sensor_causes": sensor_causes_sorted[:top_k_sensors],
        "sensor_protective_causes": sensor_protective,
        "all_subsystems_raw_shap": all_subsystems,
    }


def to_alarm_causes_records(
    alarm_id: int,
    decomposed: dict,
    top_k_subsystems: int = 6,
) -> list[dict]:
    """분해된 SHAP 결과를 DB `alarm_causes` 테이블 적재용 레코드 리스트로 변환한다."""
    rows: list[dict] = []
    for rank, item in enumerate(decomposed["all_subsystems_raw_shap"][:top_k_subsystems], start=1):
        rows.append({
            "alarm_id": int(alarm_id),
            "rank": rank,
            "group": item["group"],
            "subsystem": item["subsystem"],
            "net_shap_logit": item["net_shap_logit"],
            "pos_shap_logit": item["pos_shap_logit"],
            "neg_shap_logit": item["neg_shap_logit"],
            "abs_shap_logit": item["abs_shap_logit"],
            "abs_share_pct": item["abs_share_pct"],
            "top_feature": item["top_feature"],
            "top_feature_kr": item["top_feature_kr"],
            "top_feature_shap_logit": item["top_feature_shap_logit"],
            "top_value": item["top_value"],
            "action": item["action"],
        })
    return rows


def evaluate_shap_approximation_quality(
    ens_logit: np.ndarray,
    approx_logit: np.ndarray,
    is_fresh: np.ndarray,
    thr_prob: float,
    logit_band: float = BOUNDARY_LOGIT_BAND,
) -> dict:
    """근사 SHAP 합산 로짓 vs 실제 앙상블 로짓 잔차 및 경보 경계 일치율을 산출한다."""
    thr_p = float(np.clip(thr_prob, 1e-5, 1.0 - 1e-5))
    thr_logit = float(np.log(thr_p / (1.0 - thr_p)))

    e_l = np.asarray(ens_logit, dtype=np.float64)[is_fresh]
    a_l = np.asarray(approx_logit, dtype=np.float64)[is_fresh]
    resid = np.abs(a_l - e_l)

    pred_ens = e_l >= thr_logit
    pred_app = a_l >= thr_logit
    all_agree = float((pred_ens == pred_app).mean()) if len(e_l) else float("nan")
    all_corr = float(np.corrcoef(a_l, e_l)[0, 1]) if len(e_l) > 1 else 1.0

    bnd_m = np.abs(e_l - thr_logit) <= float(logit_band)
    bnd_n = int(bnd_m.sum())
    if bnd_n > 0:
        bnd_resid = resid[bnd_m]
        bnd_agree = float((pred_ens[bnd_m] == pred_app[bnd_m]).mean())
        bnd_max = float(bnd_resid.max())
        bnd_p99 = float(np.quantile(bnd_resid, 0.99))
        bnd_mae = float(bnd_resid.mean())
    else:
        bnd_agree = bnd_max = bnd_p99 = bnd_mae = float("nan")

    return {
        "thr_prob": round(thr_p, 6),
        "thr_logit": round(thr_logit, 4),
        "boundary_logit_band": float(logit_band),
        "all_fresh_n": int(len(e_l)),
        "all_fresh_corr": round(all_corr, 6),
        "all_fresh_mae_logit": round(float(resid.mean()), 5) if len(e_l) else float("nan"),
        "all_fresh_max_abs_residual_logit": round(float(resid.max()), 5) if len(e_l) else float("nan"),
        "all_fresh_decision_agreement_pct": round(all_agree * 100.0, 3) if np.isfinite(all_agree) else float("nan"),
        "boundary_n": bnd_n,
        "boundary_mae_logit": round(bnd_mae, 5) if np.isfinite(bnd_mae) else float("nan"),
        "boundary_p99_abs_residual_logit": round(bnd_p99, 5) if np.isfinite(bnd_p99) else float("nan"),
        "boundary_max_abs_residual_logit": round(bnd_max, 5) if np.isfinite(bnd_max) else float("nan"),
        "boundary_decision_agreement_pct": round(bnd_agree * 100.0, 2) if np.isfinite(bnd_agree) else float("nan"),
    }


class EnsembleTreeSHAPExplainer:
    """저장된 D0EnsembleModel(18개 네이티브 모델)의 근사 앙상블 TreeSHAP 계산기."""

    def __init__(self, ensemble: D0EnsembleModel):
        self.ensemble = ensemble

    def compute_shap(
        self,
        window_hours: int,
        X: list[np.ndarray] | tuple[np.ndarray, ...] | list[pd.DataFrame] | tuple[pd.DataFrame, ...],
        row_indices: np.ndarray | list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        지정 트랙(6 또는 24)의 근사 앙상블 TreeSHAP (phi [N, 18], base_logit [N]) 반환.
        폴드별(ref<=0.40/0.475/0.55) 3개 입력 시퀀스가 필수이다.
        """
        mats = self.ensemble._resolve_fold_matrices(X)
        n_total = mats[0].shape[0]
        idx = np.arange(n_total, dtype=np.int64) if row_indices is None else np.asarray(row_indices, dtype=np.int64)
        n_rows = len(idx)
        n_feats = len(self.ensemble.features)
        if n_rows == 0:
            return np.zeros((0, n_feats), dtype=np.float64), np.zeros((0,), dtype=np.float64)

        fw = np.asarray([self.ensemble.fam_weights_by_w[window_hours][f] for f in FAMILIES], dtype=np.float64)
        fw /= fw.sum()
        bw = np.asarray(self.ensemble.fold_weights, dtype=np.float64)
        bw /= bw.sum()

        ens_contrib = np.zeros((n_rows, n_feats + 1), dtype=np.float64)
        for f_idx, fam in enumerate(FAMILIES):
            w_fam = float(fw[f_idx])
            for k_idx, wrapped in enumerate(self.ensemble.models_by_w[window_hours][fam]):
                w = w_fam * float(bw[k_idx])
                ens_contrib += w * wrapped.predict_logit_shap(mats[k_idx][idx])
        return ens_contrib[:, :-1], ens_contrib[:, -1]

    def explain_rows(
        self,
        window_hours: int,
        X: list[np.ndarray] | tuple[np.ndarray, ...] | list[pd.DataFrame] | tuple[pd.DataFrame, ...],
        row_indices: np.ndarray | list[int] | None = None,
        ens_logits: np.ndarray | None = None,
        display_fold_idx: int = -1,
        top_k_sensors: int = 3,
        top_k_history: int = 3,
    ) -> list[dict]:
        """선택 행들에 대해 근사 TreeSHAP 계산 및 6개 설비 부위 분해 딕셔너리 리스트 반환."""
        mats = self.ensemble._resolve_fold_matrices(X)
        n_total = mats[0].shape[0]
        idx = np.arange(n_total, dtype=np.int64) if row_indices is None else np.asarray(row_indices, dtype=np.int64)
        if len(idx) == 0:
            return []

        phi, base = self.compute_shap(window_hours, mats, row_indices=idx)
        if ens_logits is None:
            sub_mats = [m[idx] for m in mats]
            _, logits_arr = self.ensemble.predict_track(window_hours, sub_mats)
        else:
            logits_arr = np.asarray(ens_logits, dtype=np.float64)
            if len(logits_arr) == n_total and len(idx) != n_total:
                logits_arr = logits_arr[idx]

        disp_mat = mats[display_fold_idx][idx]
        results = []
        for i in range(len(idx)):
            results.append(
                decompose_shap_row(
                    phi_row=phi[i],
                    base_logit=float(base[i]),
                    row_vals=disp_mat[i],
                    ens_logit=float(logits_arr[i]),
                    feature_names=self.ensemble.features,
                    top_k_sensors=top_k_sensors,
                    top_k_history=top_k_history,
                )
            )
        return results
