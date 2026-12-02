"""
02_evaluate.py
==============
저장된 최종 18피처 앙상블 모델의 70~100% 테스트 구간 성능 평가 CLI.
사건 4분류(new_alarm / covered_by_active / late / missed + unobservable),
정밀도·재현율·F2·FA/wk·PR-AUC·Brier 및 장비 클러스터 부트스트랩 95% CI를 산출한다.

실행 예:
  # 1) 폴드 캐시(outputs/fold_cache)가 있으면 즉시 평가, 없으면 ml/data/interim에서 자동 산출·캐시
  python ml/scripts/02_evaluate.py --with-ci

  # 2) 경로를 직접 지정할 때
  python ml/scripts/02_evaluate.py --models-dir outputs/models ^
      --fold-cache-dir outputs/fold_cache ^
      --interim-dir ml/data/interim --with-ci
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alarm import OperationalAlarmStateMachine
from config import (
    EXCLUDED_TOOL,
    FINAL_MODELS_DIR,
    FOLD_CACHE_DIR,
    INTERIM_DIR,
    INTERIM_MANIFEST_PATH,
    LF_FOLDS,
    OPERATING_POINT_PRESETS,
    TEST_START_FRAC,
)
from data import load_tool_time_bounds, slice_and_truncate_labels
from evaluate import evaluate_active_interval_track, tool_cluster_bootstrap_ci
from features import load_or_build_fold_frames
from model import D0EnsembleModel


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="최종 모델 테스트 평가 CLI (02_evaluate.py)")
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

    manifest_p = args.manifest_path or (
        args.interim_dir / "manifest.json"
        if (args.interim_dir / "manifest.json").exists()
        else INTERIM_MANIFEST_PATH
    )
    bounds = load_tool_time_bounds(manifest_p)
    fold_frames = load_or_build_fold_frames(
        fold_cache_dir=args.fold_cache_dir,
        interim_dir=args.interim_dir,
        models_dir=args.models_dir,
        preprocessors_dir=args.preprocessors_dir,
        save_cache=not args.no_save_fold_cache,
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
