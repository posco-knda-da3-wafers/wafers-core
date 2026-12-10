"""
01_train.py — 1단계: 모델 학습 · 임계값 보정 · 저장
===================================================

[무슨 일을 하나요?]
- 20대 장비의 4초 원천 센서 데이터에서 최종 18개 피처(고장 이력 8 + 10분 센서·PM 10)를 만들고,
  LightGBM · XGBoost · CatBoost × 3폴드(3h 긴급 9개 + 12h 예방 9개 = 총 18개 모델)를 학습합니다.
- 학습에 쓰지 않은 보정 구간(55~70%)에서 오경보 목표(예방 주 2회)에 맞는 경보 임계값을 확정합니다.
- 기존 6h/24h 동결 모델은 `outputs/models/`에 유지합니다. 구형 모델을 평가할 때는
  `02_evaluate.py --models-dir outputs/models`로 저장 경로를 명시합니다.

[실행 전 준비]
- `ml/data/interim/` 폴더에 장비 parquet 20개 + `faults.parquet` + `manifest.json`
  (팀 공유 드라이브의 `interim_raw.zip` 압축 해제)

[실행 방법] (저장소 루트 `wafers-core/`에서 둘 중 하나 선택)
  # 방법 1 (기본 · 처음 실행): 원천 parquet에서 피처 생성 + 18모델 학습 + 폴드 캐시 저장
  python ml/scripts/01_train.py

  # 방법 2 (빠른 재학습): 이미 만들어진 outputs/fold_cache/ 를 재사용해 모델만 재학습 + 테스트 요약 출력
  python ml/scripts/01_train.py --fold-cache-dir outputs/fold_cache --evaluate

[어디에 무엇이 저장되나요?]
  1) `outputs/models_3h12h/` (기본 `--out-dir`, 기존 동결 폴더와 분리)
     - `p1_3h_*.{txt,json,cbm}` (9개), `p2_12h_*.{txt,json,cbm}` (9개): 학습 완료 모델 18개
     - `final_ensemble_manifest.json`: 가중치 · 임계값 · 피처 순서 · 트리 수 설정 파일
     - `preprocessors/preprocessor_fold{1,2,3}_ref{0.400,0.475,0.550}.json`: 폴드별 정규화·PM 기준선
  2) `outputs/fold_cache/` (기본 `--save-fold-cache-dir`, 생략하려면 `--no-save-fold-cache`)
     - `ref_0.400.parquet`, `ref_0.475.parquet`, `ref_0.550.parquet`: 02·03·04에서 재사용할 18피처 캐시

[다음 단계]
- `python ml/scripts/02_evaluate.py --with-ci` 로 70~100% 테스트 성능을 확인합니다.
- 전체 산출물 설명은 `outputs/README.md`를 참고하세요.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from alarm import OperationalAlarmStateMachine, OperationalFAEvaluator
from config import (
    CAL_END_FRAC,
    CAL_START_FRAC,
    D0_FEATURES,
    DEFAULT_CAL_FA_P1,
    DEFAULT_CAL_FA_P2,
    EXCLUDED_TOOL,
    FAMILIES,
    FINAL_MODELS_DIR,
    FOLD_CACHE_DIR,
    FOLD_WEIGHTS,
    HOURS_COOL,
    P1_WINDOW_HOURS,
    P2_WINDOW_HOURS,
    INTERIM_DIR,
    LF_FOLDS,
    RANDOM_SEED,
    TEST_START_FRAC,
)
from data import (
    list_tool_ids,
    load_fault_events,
    load_faults,
    load_tool,
    load_tool_time_bounds,
    slice_and_truncate_labels,
)
from evaluate import evaluate_active_interval_track
from features import FeaturePreprocessor, compute_d0_features_for_tool, save_fold_cache
from model import (
    D0EnsembleModel,
    combine_fold_and_fam_logits,
    compute_fam_weights_on_tune,
    compute_model_fingerprint,
    fit_gbdt_unweighted,
    get_best_num_trees,
    wrap_fitted_model,
)

# 공용 진단 로그 설정 (ml/mlops/logging_config.py): 로그는 stderr, --log-level 로 수준 조절
_ML_DIR = str(Path(__file__).resolve().parents[1])
if _ML_DIR not in sys.path:
    sys.path.append(_ML_DIR)
from mlops.logging_config import add_log_level_argument, configure_logging, get_logger  # noqa: E402

LOGGER = get_logger("scripts.01_train")


def _build_fold_frames_from_interim(
    interim_dir: Path,
    bounds: dict[str, tuple[float, float]],
    out_dir: Path,
) -> dict[float, pd.DataFrame]:
    """원천 interim parquet에서 폴드별(0.40/0.475/0.55) 전처리기 fit/JSON 저장 및 최종 모델 18피처 산출."""
    faults_df = load_faults(interim_dir / "faults.parquet")
    tool_ids = list_tool_ids(interim_dir)
    ref_fracs = [f[1] for f in LF_FOLDS]
    preps = {rf: FeaturePreprocessor(ref_frac=rf) for rf in ref_fracs}
    frames_by_ref: dict[float, list[pd.DataFrame]] = {rf: [] for rf in ref_fracs}

    LOGGER.info("[피처 산출] 장비 %d대 시작 (폴드 기준 %s, 장비별 진행은 --log-level DEBUG)", len(tool_ids), ref_fracs)
    for tid in tool_ids:
        t0 = time.time()
        tool_df = load_tool(tid, interim_dir=interim_dir)
        etch_df = tool_df.loc[tool_df["FIXTURESHUTTERPOSITION"] == 1].reset_index(drop=True)
        etch_t = etch_df["time"].to_numpy(dtype=np.float64)
        events_df = load_fault_events(tid, etching_times=etch_t, faults_df=faults_df)
        all_ev = np.sort(events_df["event_time"].to_numpy(dtype=np.float64)) if len(events_df) else np.array([], dtype=np.float64)
        t_min, t_max = bounds[tid]

        for rf in ref_fracs:
            ref_end = t_min + rf * (t_max - t_min)
            preps[rf].fit_tool(tid, etch_df, all_ev, ref_end_time=ref_end)
            preps[rf].fit_pm_baseline(tid, tool_df, ref_end_time=ref_end)
            feat_df = compute_d0_features_for_tool(tid, tool_df, events_df, preps[rf], include_labels=True)
            frames_by_ref[rf].append(feat_df)
        LOGGER.debug("[피처 산출] %s 완료 (%.1f초)", tid, time.time() - t0)

    prep_dir = out_dir / "preprocessors"
    for f_i, rf in enumerate(ref_fracs, start=1):
        preps[rf].save_json(prep_dir / f"preprocessor_fold{f_i}_ref{rf:.3f}.json")

    return {rf: pd.concat(frames_by_ref[rf], ignore_index=True) for rf in ref_fracs}


def _load_fold_frames_from_cache(fold_cache_dir: Path) -> dict[float, pd.DataFrame]:
    return {rf: pd.read_parquet(fold_cache_dir / f"ref_{rf:.3f}.parquet") for _, rf, _ in LF_FOLDS}


def train_d0_ensemble(
    fold_frames: dict[float, pd.DataFrame],
    bounds: dict[str, tuple[float, float]],
    cal_fa_p1: float = DEFAULT_CAL_FA_P1,
    cal_fa_p2: float = DEFAULT_CAL_FA_P2,
    seed: int = RANDOM_SEED,
) -> tuple[D0EnsembleModel, dict[str, pd.DataFrame | list[pd.DataFrame]]]:
    """누수 제거 분할(0~40/40~55/55~70/70~100, 72h purge)로 18개 무가중 모델 학습 및 보정."""
    fcols = list(D0_FEATURES)
    fold_splits = []
    cal_dfs, te_dfs, tune_dfs = [], [], []

    for f_idx, (fname, tr_end, va_end) in enumerate(LF_FOLDS):
        full_df = fold_frames[tr_end]
        tr_df = slice_and_truncate_labels(full_df, bounds, 0.0, tr_end)
        va_df = slice_and_truncate_labels(full_df, bounds, tr_end, va_end) if va_end is not None else None
        cal_df = slice_and_truncate_labels(full_df, bounds, CAL_START_FRAC, CAL_END_FRAC)
        te_df = slice_and_truncate_labels(full_df, bounds, TEST_START_FRAC, None, purge_hours=0.0, truncate_at_end=False)
        fold_splits.append((f_idx, fname, tr_df, va_df))
        cal_dfs.append(cal_df)
        te_dfs.append(te_df)
        if va_df is not None:
            tune_dfs.append(va_df)

    tune_df = pd.concat(tune_dfs, ignore_index=True)
    X_cal = [df[fcols].to_numpy(dtype=np.float32) for df in cal_dfs]

    models_by_w = {w: {f: [] for f in FAMILIES} for w in (P1_WINDOW_HOURS, P2_WINDOW_HOURS)}
    fam_weights_by_w = {}
    locked_trees_by_w = {}
    cal_ens_probs = {}

    for w_h in (P1_WINDOW_HOURS, P2_WINDOW_HOURS):
        t0 = time.time()
        tune_preds = {fam: [] for fam in FAMILIES}
        cal_preds = {fam: [] for fam in FAMILIES}
        best_iters = {fam: [] for fam in FAMILIES}
        locked_trees_by_w[w_h] = {}

        for fam in FAMILIES:
            for f_idx, fname, tr_df, va_df in fold_splits:
                f_seed = seed + f_idx * 19
                fixed_t = None
                if va_df is None:
                    fixed_t = int(round(float(np.mean(best_iters[fam]))))
                    locked_trees_by_w[w_h][fam] = fixed_t
                mdl = fit_gbdt_unweighted(
                    family=fam,
                    tr_df=tr_df,
                    va_df=va_df,
                    feature_columns=fcols,
                    hours_col=HOURS_COOL,
                    window_hours=w_h,
                    seed=f_seed,
                    fixed_trees=fixed_t,
                )
                wrapped = wrap_fitted_model(fam, mdl)
                models_by_w[w_h][fam].append(wrapped)

                if va_df is not None:
                    best_iters[fam].append(get_best_num_trees(fam, mdl))
                    tune_preds[fam].append(wrapped.predict_proba(va_df[fcols].to_numpy(dtype=np.float32)))
                cal_preds[fam].append(wrapped.predict_proba(X_cal[f_idx]))

        tune_cat = {fam: np.concatenate(tune_preds[fam]) for fam in FAMILIES}
        fw = compute_fam_weights_on_tune(tune_df, tune_cat, hours_col=HOURS_COOL, window_hours=w_h)
        fam_weights_by_w[w_h] = fw
        cal_prob, _ = combine_fold_and_fam_logits(cal_preds, FOLD_WEIGHTS, fw, FAMILIES)
        cal_ens_probs[w_h] = cal_prob
        LOGGER.info(
            "[학습 완료] w=%sh (%.1f초) | fam_w=%s | locked_trees=%s",
            w_h, time.time() - t0, {k: round(v, 4) for k, v in fw.items()}, locked_trees_by_w[w_h],
        )

    # 55~70% 미노출 보정 구간에서 운영 일치 FA/wk 임계값 산출
    op_fa = OperationalFAEvaluator(cal_dfs[-1], hours_col=HOURS_COOL)
    thr_p1 = op_fa.threshold_for_fa_week(cal_ens_probs[P1_WINDOW_HOURS], cal_fa_p1)
    thr_p2 = op_fa.threshold_for_fa_week(cal_ens_probs[P2_WINDOW_HOURS], cal_fa_p2)
    _, cal_fa1 = op_fa.count_fa_episodes_operational(cal_ens_probs[P1_WINDOW_HOURS], thr_p1)
    _, cal_fa2 = op_fa.count_fa_episodes_operational(cal_ens_probs[P2_WINDOW_HOURS], thr_p2)
    LOGGER.info("[임계값 보정 55~70%%] P1>=%.6f (cal FA=%.2f) | P2>=%.6f (cal FA=%.2f)", thr_p1, cal_fa1, thr_p2, cal_fa2)

    ens = D0EnsembleModel(
        features=fcols,
        models_by_w=models_by_w,
        fam_weights_by_w=fam_weights_by_w,
        fold_weights=list(FOLD_WEIGHTS),
        thr_p1=thr_p1,
        thr_p2=thr_p2,
        locked_trees_by_w=locked_trees_by_w,
        config_fingerprint=compute_model_fingerprint(fcols),
    )
    return ens, {"te_dfs": te_dfs, "cal_dfs": cal_dfs}


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="최종 모델 (18피처, 무가중) 18모델 학습 CLI")
    ap.add_argument("--interim-dir", type=Path, default=INTERIM_DIR)
    ap.add_argument("--fold-cache-dir", type=Path, default=None, help="기존 ref_{0.400,0.475,0.550}.parquet 캐시 재사용 시 지정")
    ap.add_argument("--save-fold-cache-dir", type=Path, default=FOLD_CACHE_DIR, help="interim 산출 시 폴드 캐시 저장 경로 (기본: outputs/fold_cache)")
    ap.add_argument("--no-save-fold-cache", action="store_true", help="interim 산출 시 폴드 캐시 parquet 저장 생략")
    ap.add_argument("--manifest-path", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=FINAL_MODELS_DIR)
    ap.add_argument("--cal-fa-p1", type=float, default=DEFAULT_CAL_FA_P1)
    ap.add_argument("--cal-fa-p2", type=float, default=DEFAULT_CAL_FA_P2)
    ap.add_argument("--evaluate", action="store_true", help="학습 직후 70~100%% 테스트 평가 출력")
    add_log_level_argument(ap)
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    configure_logging(args.log_level)
    t0 = time.time()
    manifest_p = args.manifest_path or (args.interim_dir / "manifest.json")
    bounds = load_tool_time_bounds(manifest_p)

    if args.fold_cache_dir is not None:
        fold_frames = _load_fold_frames_from_cache(args.fold_cache_dir)
    else:
        fold_frames = _build_fold_frames_from_interim(args.interim_dir, bounds, args.out_dir)
        if not args.no_save_fold_cache:
            saved = save_fold_cache(fold_frames, args.save_fold_cache_dir)
            LOGGER.info("[폴드 캐시 저장 완료] %s (%d개 파일)", args.save_fold_cache_dir, len(saved))

    ens, splits = train_d0_ensemble(fold_frames, bounds, cal_fa_p1=args.cal_fa_p1, cal_fa_p2=args.cal_fa_p2)
    mpath = ens.save(args.out_dir)
    # 임계값을 맞춘 주간 오경보 목표를 명시한다. 재학습 사이클(ml/mlops/cycles.bundle_fa_cap)이 이 값을
    # 승격 게이트·후보 보정의 예산으로 쓴다 (호환용 키 thr_p2_cal_1p5_fa_wk 는 이름과 달리 목표를 담지 않음).
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["thresholds"].update({"cal_fa_wk_p1": float(args.cal_fa_p1), "cal_fa_wk_p2": float(args.cal_fa_p2)})
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("[저장 완료] %s (총 %.1f초, 보정 목표 P1 %s/주 · P2 %s/주)", mpath, time.time() - t0, args.cal_fa_p1, args.cal_fa_p2)

    if args.evaluate:
        te_dfs = splits["te_dfs"]
        base_df = te_dfs[-1]
        preds = ens.predict_proba(te_dfs)
        sm = OperationalAlarmStateMachine(thr_p1=ens.thr_p1, thr_p2=ens.thr_p2)
        st_comb = sm.run_batch(base_df, preds["p1_prob"], preds["p2_prob"])
        for sub_name, tmask in [
            ("all_20_tools", np.ones(len(base_df), dtype=bool)),
            ("excl_03M02", base_df["tool"].astype(str).to_numpy() != EXCLUDED_TOOL),
        ]:
            summ, _ = evaluate_active_interval_track(
                base_df, None, st_comb, window_hours=P2_WINDOW_HOURS, subset_name=sub_name,
                track_name="P1_OR_P2", tool_filter_mask=tmask,
            )
            LOGGER.info(
                f"[TEST {sub_name:12s}] rec={summ['event_coverage_rate']*100:.1f}% "
                f"(new={summ['new_alarm']}, act={summ['covered_by_active']}, late={summ['late']}, miss={summ['missed']}) | "
                f"prec={summ['dispatch_hit_rate']*100:.1f}% ({summ['covering_unique_dispatches']}/{summ['total_dispatches']}) | "
                f"F2={summ['f2']:.3f} | FA/wk={summ['fa_per_tool_week']:.2f}"
            )


if __name__ == "__main__":
    main()
