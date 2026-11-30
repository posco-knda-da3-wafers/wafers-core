"""
predict.py
==========
저장된 D0 18피처 앙상블 모델(18개 네이티브 파일)로 배치 추론·경보 발령·근사 TreeSHAP 원인진단을
수행하고 `predictions` / `alarms` / `alarm_causes` 산출물을 저장하는 얇은 CLI.

실행 예:
  # 1) 피처 parquet(단일 또는 3폴드) 직접 추론
  python ml/scripts/predict.py --models-dir outputs/all_tools/final_system/models ^
      --features-parquet outputs/d0_features.parquet --out-dir outputs/inference_run

  # 2) 단일 장비 4초 원천 parquet + 전처리기 JSON으로 피처 산출 + 추론 + SHAP
  python ml/scripts/predict.py --models-dir outputs/all_tools/final_system/models ^
      --raw-tool-parquet ml/data/interim/01M02.parquet --tool-id 01M02 ^
      --faults-parquet ml/data/interim/faults.parquet ^
      --preprocessor-json outputs/d0_retrained/preprocessors/preprocessor_fold3_ref0.550.json ^
      --out-dir outputs/inference_01M02
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alarm import OperationalAlarmStateMachine, evaluate_pressure_high_rules_batch
from config import FINAL_MODELS_DIR, OPERATING_POINT_PRESETS
from data import fresh_mask, load_fault_events
from explain import EnsembleTreeSHAPExplainer, to_alarm_causes_records
from features import FeaturePreprocessor, compute_d0_features_for_tool
from model import D0EnsembleModel


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="최종 D0 모델 배치 추론·경보·SHAP CLI")
    ap.add_argument("--models-dir", type=Path, default=FINAL_MODELS_DIR)
    ap.add_argument("--features-parquet", type=Path, default=None, help="D0 18피처 parquet 파일")
    ap.add_argument("--raw-tool-parquet", type=Path, default=None, help="단일 장비 4초 원천 parquet")
    ap.add_argument("--tool-id", type=str, default=None)
    ap.add_argument("--faults-parquet", type=Path, default=None)
    ap.add_argument("--preprocessor-json", type=Path, default=None)
    ap.add_argument("--preset", type=str, default=None, choices=sorted(OPERATING_POINT_PRESETS.keys()))
    ap.add_argument("--thr-p1", type=float, default=None)
    ap.add_argument("--thr-p2", type=float, default=None)
    ap.add_argument("--no-shap", action="store_true", help="발령 경보의 근사 TreeSHAP 계산 생략")
    ap.add_argument("--out-dir", type=Path, required=True)
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    ens = D0EnsembleModel.load(args.models_dir)
    thr_p1, thr_p2 = ens.thr_p1, ens.thr_p2
    if args.preset:
        thr_p1 = OPERATING_POINT_PRESETS[args.preset]["thr_p1"]
        thr_p2 = OPERATING_POINT_PRESETS[args.preset]["thr_p2"]
    if args.thr_p1 is not None:
        thr_p1 = args.thr_p1
    if args.thr_p2 is not None:
        thr_p2 = args.thr_p2

    if args.features_parquet is not None:
        feat_df = pd.read_parquet(args.features_parquet)
    elif args.raw_tool_parquet is not None:
        if not args.tool_id or args.preprocessor_json is None:
            raise ValueError("--raw-tool-parquet 사용 시 --tool-id와 --preprocessor-json이 필요합니다.")
        raw_df = pd.read_parquet(args.raw_tool_parquet)
        etch_t = raw_df.loc[raw_df["FIXTURESHUTTERPOSITION"] == 1, "time"].to_numpy(dtype=np.float64)
        events_df = (
            load_fault_events(args.tool_id, etching_times=etch_t, faults_path=args.faults_parquet)
            if args.faults_parquet is not None
            else pd.DataFrame(columns=["event_time", "last_record_time", "fault_type", "is_onset", "episode_id", "is_observable"])
        )
        prep = FeaturePreprocessor.load_json(args.preprocessor_json)
        feat_df = compute_d0_features_for_tool(args.tool_id, raw_df, events_df, prep, include_labels=False)
    else:
        raise ValueError("--features-parquet 또는 --raw-tool-parquet 중 하나를 지정해야 합니다.")

    preds = ens.predict_proba(feat_df)
    is_fr = fresh_mask(feat_df)
    r_rules = evaluate_pressure_high_rules_batch(feat_df) if "last_gap_hours" in feat_df.columns else None

    sm = OperationalAlarmStateMachine(thr_p1=thr_p1, thr_p2=thr_p2)
    st_out = sm.run_batch(feat_df, preds["p1_prob"], preds["p2_prob"], is_fresh=is_fr)
    disp_df = st_out["dispatches_df"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame({
        "tool_id": feat_df["tool"].astype(str),
        "checkpoint_ts": feat_df["checkpoint_time"].to_numpy(dtype=np.int64),
        "is_fresh": is_fr,
        "window_age_minutes": feat_df["window_age_minutes"].to_numpy(dtype=np.float32),
        "p1_prob": preds["p1_prob"],
        "p2_prob": preds["p2_prob"],
        "p1_logit": preds["p1_logit"],
        "p2_logit": preds["p2_logit"],
        "r2_triggered": r_rules["R2"] if r_rules is not None else False,
        "r4_triggered": r_rules["R4"] if r_rules is not None else False,
    })
    pred_df.to_parquet(args.out_dir / "predictions.parquet", index=False)
    disp_df.to_csv(args.out_dir / "alarms.csv", index=False, encoding="utf-8-sig")

    causes_all: list[dict] = []
    if not args.no_shap and len(disp_df) > 0:
        explainer = EnsembleTreeSHAPExplainer(ens)
        for is_p1_flag, w_h, l_key in [(True, 6, "p1_logit"), (False, 24, "p2_logit")]:
            sub_d = disp_df[disp_df["is_p1"] == is_p1_flag]
            if len(sub_d) == 0:
                continue
            r_idxs = sub_d["row_idx"].to_numpy(dtype=np.int64)
            decomps = explainer.explain_rows(w_h, feat_df, row_indices=r_idxs, ens_logits=preds[l_key])
            for did, dec in zip(sub_d["dispatch_id"].to_numpy(dtype=np.int64), decomps):
                causes_all.extend(to_alarm_causes_records(int(did), dec))
        (args.out_dir / "alarm_causes.json").write_text(
            json.dumps(causes_all, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(
        f"[추론 완료] 행={len(pred_df):,}, 발령={len(disp_df)}건 "
        f"(P1={int(disp_df['is_p1'].sum()) if len(disp_df) else 0}, "
        f"승격={int(disp_df['is_escalation'].sum()) if len(disp_df) else 0}), "
        f"SHAP 원인행={len(causes_all)} -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
