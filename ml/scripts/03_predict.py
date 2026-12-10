"""
03_predict.py — 3단계: 배치 추론 · 경보 발령 · 원인 진단(TreeSHAP)
==================================================================

[무슨 일을 하나요?]
- 저장된 모델(18피처, 18개 파일)로 10분마다 3h 긴급(P1)·12h 예방(P2) 고장 확률을 예측합니다.
- 운영 규칙(최근 식각 기록 + 2회 연속 임계 초과 + 12시간 쿨다운 + 긴급 승격)을 적용해 실제 경보를 발령하고,
  각 경보마다 어떤 설비 부위·피처가 위험을 높였는지 근사 TreeSHAP 원인 진단을 함께 저장합니다.

[실행 전 준비]
- `outputs/models_3h12h/`: 모델 18개 + `preprocessors/` JSON 3개. 구형 모델은 `--models-dir outputs/models`로 읽습니다.
- 입력 데이터는 아래 **방법 1 또는 방법 2 중 하나**만 준비하면 됩니다. (※ 순서대로 실행하는 것이 아니라 선택입니다!)
- 주의: 인자 없이 `python ml/scripts/03_predict.py`만 실행하면 필수 경로(`--out-dir`, 입력 경로) 누락 에러가 납니다.

[실행 방법] (저장소 루트 `wafers-core/`에서 **가진 파일에 따라 둘 중 하나만 선택**)
  # 방법 1 (20대 전체 추론): 01 또는 02가 만든 outputs/fold_cache/ 가 있을 때
  python ml/scripts/03_predict.py --fold-cache-dir outputs/fold_cache --out-dir outputs/inference_run

  # 방법 2 (장비 1대 빠른 테스트): 캐시 없이 ml/data/interim/ 원천 parquet만 있을 때
  python ml/scripts/03_predict.py --raw-tool-parquet ml/data/interim/01M02.parquet --tool-id 01M02 ^
      --faults-parquet ml/data/interim/faults.parquet --out-dir outputs/inference_01M02

[어디에 무엇이 저장되나요?] (`--out-dir`로 지정한 폴더 안에 최대 3개 파일 생성)
  1) `predictions.parquet`: 10분 체크포인트별 전체 예측 결과
     - `p1_prob`/`p2_prob`(저장된 P1/P2 구간 확률), `p1_logit`/`p2_logit`(확률 변환 전 원점수, SHAP 검산용),
       `is_fresh`(최근 30분 내 가동 여부), `r2_triggered`/`r4_triggered`(고압 재가동 규칙)
  2) `alarms.csv`: 2연속 초과 + 12h 쿨다운 규칙을 통과해 실제 발령된 경보 목록 (`alarm_id`, 등급, 발령 시각 등)
  3) `alarm_causes.json`: 발령 경보별 18피처 근사 TreeSHAP 기여도 + 6개 설비 부위·권장 점검 조치
     *(발령이 0건이거나 `--no-shap` 옵션을 주면 생성되지 않습니다.)*

[다음 단계]
- PostgreSQL DB에 적재할 CSV 4종이 필요하면 `python ml/scripts/04_export_for_db.py --out-dir outputs/db_export_3h12h` 실행.
- 전체 산출물과 컬럼 설명은 `outputs/README.md`를 참고하세요.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from alarm import OperationalAlarmStateMachine, evaluate_pressure_high_rules_batch
from config import FINAL_MODELS_DIR, LF_FOLDS, OPERATING_POINT_PRESETS
from data import fresh_mask, load_fault_events
from explain import EnsembleTreeSHAPExplainer, to_alarm_causes_records
from features import FeaturePreprocessor, compute_d0_features_for_tool
from model import D0EnsembleModel

# 공용 진단 로그 설정 (ml/mlops/logging_config.py): 로그는 stderr, --log-level 로 수준 조절
_ML_DIR = str(Path(__file__).resolve().parents[1])
if _ML_DIR not in sys.path:
    sys.path.append(_ML_DIR)
from mlops.logging_config import add_log_level_argument, configure_logging, get_logger  # noqa: E402

LOGGER = get_logger("scripts.03_predict")


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="최종 모델 (18피처) 배치 추론·경보·SHAP CLI (폴드별 3전처리기 필수)")
    ap.add_argument(
        "--models-dir",
        type=Path,
        default=FINAL_MODELS_DIR,
        help="18개 모델·manifest 위치 (기본: outputs/models, 환경변수 WAFERS_MODELS_DIR 우선)",
    )
    ap.add_argument("--fold-cache-dir", type=Path, default=None, help="ref_{0.400,0.475,0.550}.parquet 위치")
    ap.add_argument(
        "--fold-features-parquets",
        type=Path,
        nargs=3,
        default=None,
        metavar=("FOLD1", "FOLD2", "FOLD3"),
        help="폴드별 18피처 parquet 3개 경로 (0.40/0.475/0.55 순)",
    )
    ap.add_argument("--raw-tool-parquet", type=Path, default=None, help="단일 장비 4초 원천 parquet")
    ap.add_argument("--tool-id", type=str, default=None)
    ap.add_argument("--faults-parquet", type=Path, default=None)
    ap.add_argument(
        "--preprocessors-dir",
        type=Path,
        default=None,
        help="preprocessor_fold{1,2,3}_ref{0.400,0.475,0.550}.json 위치 (미지정 시 WAFERS_PREPROCESSORS_DIR 또는 <models-dir>/preprocessors 탐색)",
    )
    ap.add_argument(
        "--preprocessor-jsons",
        type=Path,
        nargs=3,
        default=None,
        metavar=("PREP1", "PREP2", "PREP3"),
        help="폴드별 전처리기 JSON 3개 경로 (0.40/0.475/0.55 순)",
    )
    ap.add_argument("--preset", type=str, default=None, choices=sorted(OPERATING_POINT_PRESETS.keys()))
    ap.add_argument("--thr-p1", type=float, default=None)
    ap.add_argument("--thr-p2", type=float, default=None)
    ap.add_argument("--no-shap", action="store_true", help="발령 경보의 근사 TreeSHAP 계산 생략")
    ap.add_argument("--out-dir", type=Path, required=True)
    add_log_level_argument(ap)
    return ap.parse_args()


def _load_three_fold_preprocessors(
    preprocessors_dir: Path | None,
    preprocessor_jsons: list[Path] | None,
) -> list[FeaturePreprocessor]:
    if preprocessor_jsons is not None:
        paths = list(preprocessor_jsons)
    elif preprocessors_dir is not None:
        paths = [
            preprocessors_dir / f"preprocessor_fold{idx}_ref{rf:.3f}.json"
            for idx, (_, rf, _) in enumerate(LF_FOLDS, start=1)
        ]
    else:
        raise ValueError(
            "원천 parquet 추론 시 폴드별 3개 전처리기(--preprocessors-dir 또는 --preprocessor-jsons 3개)가 필수입니다."
        )

    if len(paths) != len(LF_FOLDS):
        raise ValueError(f"폴드별 전처리기 JSON은 정확히 {len(LF_FOLDS)}개여야 합니다: {len(paths)}")

    preps: list[FeaturePreprocessor] = []
    for idx, (path, (_, expected_rf, _)) in enumerate(zip(paths, LF_FOLDS), start=1):
        if not path.exists():
            raise FileNotFoundError(f"폴드 {idx} 전처리기 JSON 없음: {path}")
        prep = FeaturePreprocessor.load_json(path)
        if prep.ref_frac is not None and abs(float(prep.ref_frac) - expected_rf) > 1e-6:
            raise ValueError(f"폴드 {idx} 전처리기 ref_frac 불일치: got={prep.ref_frac}, expected={expected_rf}")
        preps.append(prep)
    return preps


def _resolve_fold_feature_frames(args: argparse.Namespace) -> list[pd.DataFrame]:
    if args.fold_features_parquets is not None:
        paths = list(args.fold_features_parquets)
        for p in paths:
            if not p.exists():
                raise FileNotFoundError(f"피처 parquet 없음: {p}")
        return [pd.read_parquet(p) for p in paths]

    if args.fold_cache_dir is not None:
        paths = [args.fold_cache_dir / f"ref_{rf:.3f}.parquet" for _, rf, _ in LF_FOLDS]
        for p in paths:
            if not p.exists():
                raise FileNotFoundError(f"폴드 캐시 parquet 없음: {p}")
        return [pd.read_parquet(p) for p in paths]

    if args.raw_tool_parquet is not None:
        if not args.tool_id:
            raise ValueError("--raw-tool-parquet 사용 시 --tool-id가 필요합니다.")
        prep_dir = args.preprocessors_dir
        if prep_dir is None and args.preprocessor_jsons is None:
            env_prep = os.environ.get("WAFERS_PREPROCESSORS_DIR")
            if env_prep:
                prep_dir = Path(env_prep)
            elif (args.models_dir / "preprocessors").is_dir():
                prep_dir = args.models_dir / "preprocessors"
        preps = _load_three_fold_preprocessors(prep_dir, args.preprocessor_jsons)
        raw_df = pd.read_parquet(args.raw_tool_parquet)
        etch_t = raw_df.loc[raw_df["FIXTURESHUTTERPOSITION"] == 1, "time"].to_numpy(dtype=np.float64)
        events_df = (
            load_fault_events(args.tool_id, etching_times=etch_t, faults_path=args.faults_parquet)
            if args.faults_parquet is not None
            else pd.DataFrame(columns=["event_time", "last_record_time", "fault_type", "is_onset", "episode_id", "is_observable"])
        )
        return [
            compute_d0_features_for_tool(args.tool_id, raw_df, events_df, prep, include_labels=False)
            for prep in preps
        ]

    raise ValueError(
        "--fold-cache-dir, --fold-features-parquets(3개), 또는 --raw-tool-parquet(+3개 전처리기) 중 하나가 필요합니다."
    )


def main() -> None:
    args = _parse_args()
    configure_logging(args.log_level)
    ens = D0EnsembleModel.load(args.models_dir)
    thr_p1, thr_p2 = ens.thr_p1, ens.thr_p2
    if args.preset:
        thr_p1 = OPERATING_POINT_PRESETS[args.preset]["thr_p1"]
        thr_p2 = OPERATING_POINT_PRESETS[args.preset]["thr_p2"]
    if args.thr_p1 is not None:
        thr_p1 = args.thr_p1
    if args.thr_p2 is not None:
        thr_p2 = args.thr_p2

    fold_dfs = _resolve_fold_feature_frames(args)
    base_df = fold_dfs[-1]

    preds = ens.predict_proba(fold_dfs)
    is_fr = fresh_mask(base_df)
    r_rules = evaluate_pressure_high_rules_batch(base_df) if "last_gap_hours" in base_df.columns else None

    sm = OperationalAlarmStateMachine(thr_p1=thr_p1, thr_p2=thr_p2)
    st_out = sm.run_batch(base_df, preds["p1_prob"], preds["p2_prob"], is_fresh=is_fr)
    disp_df = st_out["dispatches_df"].copy()
    if len(disp_df) > 0:
        # db/sql/alarms.sql bigint PK(alarms.id) 호환 전역 1-based alarm_id 부여
        disp_df.insert(0, "alarm_id", np.arange(1, len(disp_df) + 1, dtype=np.int64))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame({
        "tool_id": base_df["tool"].astype(str),
        "checkpoint_ts": base_df["checkpoint_time"].to_numpy(dtype=np.int64),
        "is_fresh": is_fr,
        "window_age_minutes": base_df["window_age_minutes"].to_numpy(dtype=np.float32),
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
        for is_p1_flag, w_h, l_key in [(True, ens.horizons[0], "p1_logit"), (False, ens.horizons[1], "p2_logit")]:
            sub_d = disp_df[disp_df["is_p1"] == is_p1_flag]
            if len(sub_d) == 0:
                continue
            r_idxs = sub_d["row_idx"].to_numpy(dtype=np.int64)
            decomps = explainer.explain_rows(w_h, fold_dfs, row_indices=r_idxs, ens_logits=preds[l_key])
            for aid, dec in zip(sub_d["alarm_id"].to_numpy(dtype=np.int64), decomps):
                causes_all.extend(to_alarm_causes_records(int(aid), dec))
        (args.out_dir / "alarm_causes.json").write_text(
            json.dumps(causes_all, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    LOGGER.info(
        f"[추론 완료] 행={len(pred_df):,}, 발령={len(disp_df)}건 "
        f"(P1={int(disp_df['is_p1'].sum()) if len(disp_df) else 0}, "
        f"승격={int(disp_df['is_escalation'].sum()) if len(disp_df) else 0}), "
        f"SHAP 원인행={len(causes_all)} -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
