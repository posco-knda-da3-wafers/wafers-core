"""
04_export_for_db.py — 4단계: DB 적재용 테스트 구간 CSV 4종 생성
===============================================================

[무슨 일을 하나요?]
- 저장된 최종 모델(18피처, 18개 파일)로 20대 장비의 테스트 구간(70~100%)을 추론하고,
  PostgreSQL DB(`db/sql/`의 predictions·alarms·alarm_causes·alarm_state 테이블)에 맞춘 규격 CSV 4종을 만듭니다.
- `03_predict.py`와 달리 DB 스키마 제약(전역 `alarm_id`, `parent_alarm_id`, 그룹별 SHAP 순위,
  종료 시점 `alarm_state` 스냅샷)을 100% 맞춘 DB 백필 전용 출력을 생성합니다.

[실행 전 준비]
- `outputs/models_3h12h/`: 모델 18개 + `preprocessors/` JSON 3개. 구형 모델은 `--models-dir outputs/models`로 읽습니다.
- `outputs/fold_cache/`의 `ref_{0.400,0.475,0.550}.parquet` (없으면 `ml/data/interim/`에서 자동 계산 후 캐시 저장)

[실행 방법] (저장소 루트 `wafers-core/`에서 실행)
  python ml/scripts/04_export_for_db.py --out-dir outputs/db_export_3h12h

[어디에 무엇이 저장되나요?] (`--out-dir`, 예시 `outputs/db_export_3h12h/` 안에 CSV 4개 생성)
  1) `predictions.csv`       — 20대 테스트 구간 10분 예측 시계열 (377,421행) → DB `predictions` 테이블용
  2) `alarms.csv`            — 오경보 포함 전체 발령 경보 (564건) + 승격 부모 연결 → DB `alarms` 테이블용
  3) `alarm_causes.csv`      — 전 경보 × 18피처 근사 TreeSHAP (10,152행) → DB `alarm_causes` 테이블용
  4) `alarm_state_final.csv` — 테스트 종료 시점 20대별 쿨다운·카운터 스냅샷 (20행) → DB `alarm_state` 테이블용

[다음 단계]
- 기존 Docker DB 자동 적재 경로는 `outputs/db_export/`입니다. 새 결과는 별도 검토 후 연결하며
  기존 CSV를 자동 덮어쓰지 않습니다. (DB 초기화 순서: `db/README.md`,
  전체 산출물 설명: `outputs/README.md`)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from alarm import AlarmState, OperationalAlarmStateMachine, evaluate_pressure_high_rules_batch
from config import (
    ALARM_COOLDOWN_HOURS,
    D0_FEATURES,
    FEATURE_MAP_18,
    FINAL_MODELS_DIR,
    FOLD_CACHE_DIR,
    HOURS_COOL,
    INTERIM_DIR,
    INTERIM_MANIFEST_PATH,
    LF_FOLDS,
    MIN_LEAD_HOURS,
    NO_FUTURE_FAULT_HOURS,
    NORMAL_MIN_HOURS,
    ONSET_COOL,
    SECONDS_PER_HOUR,
    SUBSYSTEM_ACTIONS,
    TEST_START_FRAC,
)
from data import fresh_mask, load_tool_time_bounds, slice_and_truncate_labels
from evaluate import compute_matched_onset_mask
from explain import EnsembleTreeSHAPExplainer
from features import load_or_build_fold_frames
from model import D0EnsembleModel

# 공용 진단 로그 설정 (ml/mlops/logging_config.py): 로그는 stderr, --log-level 로 수준 조절
_ML_DIR = str(Path(__file__).resolve().parents[1])
if _ML_DIR not in sys.path:
    sys.path.append(_ML_DIR)
from mlops.logging_config import add_log_level_argument, configure_logging, get_logger  # noqa: E402

LOGGER = get_logger("scripts.04_export_for_db")

_UNSET_SENTINEL = -1e17


def _classify_dispatches(
    base_df: pd.DataFrame,
    disp_df: pd.DataFrame,
    window_hours: int = 12,
) -> dict[int, dict]:
    """
    evaluate_active_interval_track과 동일한 사건-발령 매칭 로직으로
    모든 발령(dispatch_id)의 사후 매칭 상태(new_alarm/covered_by_active/late/false_alarm)와
    선행시간(dispatch_fire_lead_hours, lead_hours_effective)을 산출한다.
    """
    is_fresh = fresh_mask(base_df)
    h_raw = base_df[HOURS_COOL].to_numpy(dtype=np.float64)
    ev_time_all, _, _ = compute_matched_onset_mask(base_df, hours_col=HOURS_COOL, onset_col=ONSET_COOL)
    in_w = np.isfinite(h_raw) & (h_raw < window_hours)

    disp_by_tool = {
        tid: g.sort_values("t_fire", kind="stable").reset_index(drop=True)
        for tid, g in disp_df.groupby("tool", sort=False)
    }

    # priority: new_alarm (3) > covered_by_active (2) > late (1) > false_alarm (0)
    prio = {"false_alarm": 0, "late": 1, "covered_by_active": 2, "new_alarm": 3}
    info: dict[int, dict] = {
        int(did): {"status": "false_alarm", "fire_lead": None, "eff_lead": None}
        for did in disp_df["dispatch_id"].to_numpy(dtype=np.int64)
    }

    if np.any(in_w):
        t_cp = base_df["checkpoint_time"].to_numpy(dtype=np.float64)
        tools_arr = base_df["tool"].astype(str).to_numpy()
        w_df = pd.DataFrame({
            "tool": tools_arr[in_w],
            "event_time": ev_time_all[in_w],
            "t_cp": t_cp[in_w],
            "h_rem": h_raw[in_w],
            "is_fresh": is_fresh[in_w],
        })
        for (tid, ev_t), g in w_df.groupby(["tool", "event_time"], sort=False):
            early_g = g[(g["h_rem"] >= MIN_LEAD_HOURS) & (g["h_rem"] < window_hours)]
            early_fresh_g = early_g[early_g["is_fresh"]]
            if len(early_fresh_g) == 0:
                continue
            td = disp_by_tool.get(tid)
            if td is None or len(td) == 0:
                continue

            late_g = g[(g["h_rem"] >= 0.0) & (g["h_rem"] < MIN_LEAD_HOURS)]
            late_fresh_g = late_g[late_g["is_fresh"]]
            t_early_all = early_g["t_cp"].to_numpy(dtype=np.float64)
            t_early_fresh_set = set(early_fresh_g["t_cp"].to_numpy(dtype=np.float64).tolist())
            t_late_all = late_g["t_cp"].to_numpy(dtype=np.float64)
            t_late_fresh_set = set(late_fresh_g["t_cp"].to_numpy(dtype=np.float64).tolist())

            t_fires = td["t_fire"].to_numpy(dtype=np.float64)
            t_exps = td["t_expire"].to_numpy(dtype=np.float64)
            d_ids = td["dispatch_id"].to_numpy(dtype=np.int64)

            cand = (t_fires <= float(ev_t)) & (t_exps > float(t_early_all.min()))
            for k in np.flatnonzero(cand):
                tf, te_exp, did = float(t_fires[k]), float(t_exps[k]), int(d_ids[k])
                cand_status = None
                fire_lead = (float(ev_t) - tf) / SECONDS_PER_HOUR
                eff_lead = fire_lead

                if tf in t_early_fresh_set:
                    cand_status = "new_alarm"
                else:
                    cov_m = (t_early_all >= tf) & (t_early_all < te_exp)
                    if np.any(cov_m):
                        cand_status = "covered_by_active"
                        eff_lead = (float(ev_t) - float(t_early_all[cov_m].min())) / SECONDS_PER_HOUR
                    elif tf in t_late_fresh_set:
                        cand_status = "late"
                    elif len(t_late_all) > 0:
                        cov_lm = (t_late_all >= tf) & (t_late_all < te_exp)
                        if np.any(cov_lm):
                            cand_status = "late"
                            eff_lead = (float(ev_t) - float(t_late_all[cov_lm].min())) / SECONDS_PER_HOUR

                if cand_status is not None:
                    cur = info[did]
                    if prio[cand_status] > prio[cur["status"]] or (
                        prio[cand_status] == prio[cur["status"]]
                        and (cur["eff_lead"] is None or eff_lead > cur["eff_lead"])
                    ):
                        info[did] = {
                            "status": cand_status,
                            "fire_lead": round(fire_lead, 4),
                            "eff_lead": round(eff_lead, 4),
                        }
    return info


def export_test_for_db(
    models_dir: Path,
    fold_cache_dir: Path | None,
    manifest_path: Path,
    out_dir: Path,
    model_version: str = "d0_unweighted_v1.0",
    interim_dir: Path | None = INTERIM_DIR,
    preprocessors_dir: Path | None = None,
    save_fold_cache: bool = True,
) -> dict[str, int]:
    """70~100% 테스트 구간을 추론하고 DB 적재용 CSV 4종을 out_dir에 출력한다."""
    ens = D0EnsembleModel.load(models_dir)
    bounds = load_tool_time_bounds(manifest_path)
    fold_frames = load_or_build_fold_frames(
        fold_cache_dir=fold_cache_dir,
        interim_dir=interim_dir,
        models_dir=models_dir,
        preprocessors_dir=preprocessors_dir,
        save_cache=save_fold_cache,
        include_labels=True,
    )

    te_dfs = [
        slice_and_truncate_labels(
            fold_frames[rf],
            bounds,
            TEST_START_FRAC,
            None,
            purge_hours=0.0,
            truncate_at_end=False,
        )
        for _, rf, _ in LF_FOLDS
    ]
    return export_frames_for_db(ens, te_dfs, out_dir, model_version)


def export_frames_for_db(
    ens: D0EnsembleModel,
    te_dfs: list[pd.DataFrame],
    out_dir: Path,
    model_version: str,
) -> dict[str, int]:
    """이미 만든 폴드별 피처 프레임 3개(같은 행 순서)로 DB 적재용 CSV 4종을 만든다.

    재학습 사이클(ml/mlops/cycles.py)은 후보 모델의 전처리기로 계산한 프레임을 넘긴다.
    폴드 캐시(ref_*.parquet)는 기준 모델 전처리기로 만든 것이라 후보에 쓰면 안 되기 때문이다.
    """
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_df = te_dfs[-1]
    preds = ens.predict_proba(te_dfs)

    is_fr = fresh_mask(base_df)
    r_rules = evaluate_pressure_high_rules_batch(base_df)
    r2_arr, r4_arr = r_rules["R2"], r_rules["R4"]

    # ------------------------------------------------------------------
    # 1. predictions.csv
    # ------------------------------------------------------------------
    tools_arr = base_df["tool"].astype(str).to_numpy()
    cp_sec_arr = base_df["checkpoint_time"].to_numpy(dtype=np.int64)
    win_age_arr = base_df["window_age_minutes"].to_numpy(dtype=np.float64)
    win_age_clean = np.where(np.isfinite(win_age_arr), np.maximum(win_age_arr, 0.0), np.nan)

    pred_df = pd.DataFrame({
        "tool_id": tools_arr,
        "checkpoint_sec": cp_sec_arr,
        "is_fresh": is_fr,
        "window_age_minutes": win_age_clean,
        "p1_prob": np.clip(preds["p1_prob"], 0.0, 1.0),
        "p2_prob": np.clip(preds["p2_prob"], 0.0, 1.0),
        "p1_logit": preds["p1_logit"],
        "p2_logit": preds["p2_logit"],
        "r2_triggered": r2_arr,
        "r4_triggered": r4_arr,
    })
    pred_df.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8")
    LOGGER.info("[1/4] predictions.csv 저장: %s행 (%.1f초)", f"{len(pred_df):,}", time.time() - t0)

    # ------------------------------------------------------------------
    # 2. 증분 step() 순회로 전체 발령 + parent_alarm_id + 최종 alarm_state 확보
    # ------------------------------------------------------------------
    sm = OperationalAlarmStateMachine(thr_p1=ens.thr_p1, thr_p2=ens.thr_p2)
    order = np.lexsort((cp_sec_arr, tools_arr))
    rule_cd_sec = ALARM_COOLDOWN_HOURS * SECONDS_PER_HOUR

    states: dict[str, AlarmState] = {}
    active_p2_alarm_id_by_tool: dict[str, int | None] = {}
    dispatches: list[dict] = []
    next_alarm_id = 1  # 1-based DB PK 친화적 ID

    p1_arr = preds["p1_prob"]
    p2_arr = preds["p2_prob"]
    l1_arr = preds["p1_logit"]
    l2_arr = preds["p2_logit"]

    for pos in order:
        tid = str(tools_arr[pos])
        t_sec = int(cp_sec_arr[pos])
        t_f = float(t_sec)
        st = states.get(tid, AlarmState(tool=tid))

        prev_p2_until = st.p2_active_until
        new_st, ev = sm.step(
            state=st,
            checkpoint_time=t_f,
            p1_prob=float(p1_arr[pos]),
            p2_prob=float(p2_arr[pos]),
            is_fresh=bool(is_fr[pos]),
            row_idx=int(pos),
            next_dispatch_id=next_alarm_id,
        )

        # 고압 R2/R4 12h 쿨다운 만료 시각 갱신 (alarm_state_final용)
        if r2_arr[pos] and t_f >= new_st.r2_active_until:
            new_st.r2_active_until = t_f + rule_cd_sec
        if r4_arr[pos] and t_f >= new_st.r4_active_until:
            new_st.r4_active_until = t_f + rule_cd_sec

        states[tid] = new_st
        if ev is not None:
            aid = next_alarm_id
            next_alarm_id += 1
            parent_id: int | None = None
            if ev.is_escalation and t_f < prev_p2_until:
                parent_id = active_p2_alarm_id_by_tool.get(tid)
            if ev.kind in ("P2_new", "P1_new", "P1_escalation"):
                active_p2_alarm_id_by_tool[tid] = aid

            dispatches.append({
                "alarm_id": aid,
                "dispatch_id": aid - 1,  # 0-based 내부 dispatch_id 대응
                "row_idx": int(pos),
                "tool": tid,
                "t_fire": t_f,
                "t_expire": float(ev.t_expire),
                "fired_sec": t_sec,
                "active_until_sec": int(round(ev.t_expire)),
                "tier": ev.kind,
                "is_escalation": ev.is_escalation,
                "is_p1": ev.is_p1,
                "parent_alarm_id": parent_id,
                "alarm_prob": float(ev.p1_prob if ev.is_p1 else ev.p2_prob),
                "threshold_used": float(ev.threshold_used),
                "shap_model_track": f"P1_{ens.horizons[0]}h" if ev.is_p1 else f"P2_{ens.horizons[1]}h",
                "ens_logit": float(l1_arr[pos] if ev.is_p1 else l2_arr[pos]),
            })

    disp_df = pd.DataFrame(dispatches)
    # 배치 상태머신과 건수 100% 일치 검증
    batch_disp = sm.run_batch(base_df, p1_arr, p2_arr, is_fresh=is_fr)["dispatches_df"]
    assert len(disp_df) == len(batch_disp), f"step vs batch 발령 수 불일치: {len(disp_df)} vs {len(batch_disp)}"

    # 사후 고장 매칭 상태 (new_alarm / covered_by_active / late / false_alarm)
    match_info = _classify_dispatches(base_df, disp_df, window_hours=ens.horizons[1])

    # ------------------------------------------------------------------
    # 3. 전 경보 × 18피처 근사 TreeSHAP -> alarm_causes.csv + alarms.csv 요약 부착
    # ------------------------------------------------------------------
    explainer = EnsembleTreeSHAPExplainer(ens)
    shap_phi_by_aid: dict[int, tuple[np.ndarray, float, np.ndarray]] = {}
    X_disp_mat = base_df[list(D0_FEATURES)].to_numpy(dtype=np.float64)

    for is_p1_flag, w_h in [(True, ens.horizons[0]), (False, ens.horizons[1])]:
        sub = disp_df[disp_df["is_p1"] == is_p1_flag]
        if len(sub) == 0:
            continue
        r_idxs = sub["row_idx"].to_numpy(dtype=np.int64)
        a_ids = sub["alarm_id"].to_numpy(dtype=np.int64)
        phi, base_l = explainer.compute_shap(w_h, te_dfs, row_indices=r_idxs)
        for i, aid in enumerate(a_ids):
            shap_phi_by_aid[int(aid)] = (phi[i], float(base_l[i]), X_disp_mat[int(r_idxs[i])])

    h_cool_full = base_df[HOURS_COOL].fillna(NO_FUTURE_FAULT_HOURS).to_numpy(dtype=np.float64)
    is_norm_full = is_fr & (h_cool_full >= NORMAL_MIN_HOURS)
    hist_mask = np.array([FEATURE_MAP_18[c][0] == "history" for c in D0_FEATURES], dtype=bool)

    alarm_rows: list[dict] = []
    cause_rows: list[dict] = []

    for row in disp_df.itertuples(index=False):
        aid = int(row.alarm_id)
        did = int(row.dispatch_id)
        phi_r, base_l, feat_vals = shap_phi_by_aid[aid]

        abs_phi = np.abs(phi_r)
        tot_abs = float(abs_phi.sum())
        hist_abs = float(abs_phi[hist_mask].sum())
        sen_abs = float(abs_phi[~hist_mask].sum())

        h_share = float(np.clip(hist_abs / tot_abs * 100.0, 0.0, 100.0)) if tot_abs > 1e-12 else 0.0
        s_share = float(np.clip(sen_abs / tot_abs * 100.0, 0.0, 100.0)) if tot_abs > 1e-12 else 0.0

        mi = match_info[did]
        alarm_rows.append({
            "alarm_id": aid,
            "tool_id": row.tool,
            "model_version": model_version,
            "fired_sec": int(row.fired_sec),
            "active_until_sec": int(row.active_until_sec),
            "alarm_domain": "cooling_loss",
            "tier": row.tier,
            "is_escalation": bool(row.is_escalation),
            "parent_alarm_id": "" if pd.isna(row.parent_alarm_id) else int(row.parent_alarm_id),
            "alarm_prob": round(float(row.alarm_prob), 6),
            "threshold_used": round(float(row.threshold_used), 6),
            "shap_model_track": row.shap_model_track,
            "base_logit": round(base_l, 6),
            "history_abs_share_pct": round(h_share, 2),
            "sensor_abs_share_pct": round(s_share, 2),
            "eval_match_status": mi["status"],
            "is_normal_48h_fa": bool(is_norm_full[int(row.row_idx)]),
            "dispatch_fire_lead_hours": "" if mi["fire_lead"] is None else mi["fire_lead"],
            "lead_hours_effective": "" if mi["eff_lead"] is None else mi["eff_lead"],
            "source_dispatch_id": did,
        })

        # 18피처 개별 SHAP (그룹별 rank_in_group 및 alarm_causes.direction risk/protective 규격 준수)
        items = []
        for fi, fname in enumerate(D0_FEATURES):
            grp, ss, kr_name, _ = FEATURE_MAP_18[fname]
            sval = round(float(phi_r[fi]), 6)
            aval = abs(sval)
            g_denom = hist_abs if grp == "history" else sen_abs
            a_pct = round(float(np.clip(abs(phi_r[fi]) / tot_abs * 100.0, 0.0, 100.0)), 4) if tot_abs > 1e-12 else 0.0
            g_pct = round(float(np.clip(abs(phi_r[fi]) / g_denom * 100.0, 0.0, 100.0)), 4) if g_denom > 1e-12 else 0.0
            direction = "risk" if sval > 0.0 else ("protective" if sval < 0.0 else "neutral")
            fval = "" if not np.isfinite(feat_vals[fi]) else round(float(feat_vals[fi]), 6)
            items.append((grp, aval, {
                "alarm_id": aid,
                "model_version": model_version,
                "feature": fname,
                "feature_group": grp,
                "subsystem": ss,
                "feature_kr": kr_name,
                "feature_value": fval,
                "shap_logit": sval,
                "direction": direction,
                "abs_share_pct": a_pct,
                "group_abs_share_pct": g_pct,
                "recommended_action": SUBSYSTEM_ACTIONS[ss],
                "shap_method": "approx_ensemble_fold_logit_shap",
            }))

        # 그룹별 |SHAP| 내림차순 순위 부여
        items.sort(key=lambda x: -x[1])
        grp_ranks = {"history": 0, "sensor": 0}
        for grp, _, rec in items:
            grp_ranks[grp] += 1
            rec["rank_in_group"] = grp_ranks[grp]
            cause_rows.append(rec)

    alarms_out = pd.DataFrame(alarm_rows)
    alarms_out.to_csv(out_dir / "alarms.csv", index=False, encoding="utf-8")
    LOGGER.info("[2/4] alarms.csv 저장: %s행 (%.1f초)", f"{len(alarms_out):,}", time.time() - t0)

    cause_cols = [
        "alarm_id", "model_version", "feature", "rank_in_group", "feature_group",
        "subsystem", "feature_kr", "feature_value", "shap_logit", "direction",
        "abs_share_pct", "group_abs_share_pct", "recommended_action", "shap_method",
    ]
    causes_out = pd.DataFrame(cause_rows)[cause_cols]
    causes_out.to_csv(out_dir / "alarm_causes.csv", index=False, encoding="utf-8")
    LOGGER.info("[3/4] alarm_causes.csv 저장: %s행 (%.1f초)", f"{len(causes_out):,}", time.time() - t0)

    # ------------------------------------------------------------------
    # 4. alarm_state_final.csv (20대 최종 상태)
    # ------------------------------------------------------------------
    def _opt_sec(val: float) -> str | int:
        return "" if val <= _UNSET_SENTINEL else int(round(val))

    state_rows = []
    for tid in sorted(states.keys()):
        st = states[tid]
        state_rows.append({
            "tool_id": tid,
            "model_version": model_version,
            "last_checkpoint_sec": "" if st.last_checkpoint_ts is None else int(round(st.last_checkpoint_ts)),
            "p1_consec_count": int(st.p1_consec_count),
            "p2_consec_count": int(st.p2_consec_count),
            "p1_active_until_sec": _opt_sec(st.p1_active_until),
            "p2_active_until_sec": _opt_sec(st.p2_active_until),
            "active_alarm_id": "" if st.active_alarm_id is None else int(st.active_alarm_id),
            "r2_active_until_sec": _opt_sec(st.r2_active_until),
            "r4_active_until_sec": _opt_sec(st.r4_active_until),
        })
    state_out = pd.DataFrame(state_rows)
    state_out.to_csv(out_dir / "alarm_state_final.csv", index=False, encoding="utf-8")
    LOGGER.info("[4/4] alarm_state_final.csv 저장: %s행 (총 %.1f초)", f"{len(state_out):,}", time.time() - t0)

    return {
        "predictions": len(pred_df),
        "alarms": len(alarms_out),
        "alarm_causes": len(causes_out),
        "alarm_state_final": len(state_out),
    }


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="최종 모델 70~100%% 테스트 DB 적재용 CSV 4종 출력 CLI")
    ap.add_argument("--models-dir", type=Path, default=FINAL_MODELS_DIR)
    ap.add_argument(
        "--fold-cache-dir",
        type=Path,
        default=FOLD_CACHE_DIR,
        help="ref_{0.400,0.475,0.550}.parquet 위치 (없으면 --interim-dir에서 자동 산출 후 저장)",
    )
    ap.add_argument("--interim-dir", type=Path, default=INTERIM_DIR, help="폴드 캐시 부재 시 사용할 interim parquet 위치")
    ap.add_argument("--preprocessors-dir", type=Path, default=None, help="전처리기 JSON 위치 (미지정 시 <models-dir>/preprocessors)")
    ap.add_argument("--no-save-fold-cache", action="store_true", help="interim 자동 산출 시 폴드 캐시 저장 생략")
    ap.add_argument("--manifest-path", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-version", type=str, default="cooling_3h12h_v1.0")
    add_log_level_argument(ap)
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    configure_logging(args.log_level)
    manifest_p = args.manifest_path or (
        args.interim_dir / "manifest.json"
        if (args.interim_dir / "manifest.json").exists()
        else INTERIM_MANIFEST_PATH
    )
    export_test_for_db(
        models_dir=args.models_dir,
        fold_cache_dir=args.fold_cache_dir,
        manifest_path=manifest_p,
        out_dir=args.out_dir,
        model_version=args.model_version,
        interim_dir=args.interim_dir,
        preprocessors_dir=args.preprocessors_dir,
        save_fold_cache=not args.no_save_fold_cache,
    )


if __name__ == "__main__":
    main()
