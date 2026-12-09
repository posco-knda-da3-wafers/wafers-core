"""
model.py
========
최종 D0 (18피처 + 무가중) 3-GBDT(LightGBM/XGBoost/CatBoost) × 3폴드 로짓 가중 앙상블의
학습, 네이티브 포맷 저장/로드 및 추론 모듈.

핵심 안전장치:
  - 불균형 처리 none (학습 및 조기종료 검증 모두 sample_weight=1 무가중 통일).
  - XGBoost 네이티브 로드 시 저장된 best_iteration 기준 iteration_range=(0, bi+1) 강제 적용
    (누락 시 과적합 후속 트리까지 평가되어 기준 모델 결과와 불일치 발생).
  - 예측식: sigmoid(Σ a_f · logit(Σ b_k · p_{f,k})), 기준 산출물과 1e-6 이내 일치.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import xgboost
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score

from config import (
    ALARM_COOLDOWN_HOURS,
    ALARM_DEBOUNCE_STEPS,
    BUFFER_MAX_HOURS,
    CAL_END_FRAC,
    CAL_START_FRAC,
    D0_FEATURES,
    DEFAULT_THR_P1,
    DEFAULT_THR_P2,
    EXCLUDED_TOOL,
    FAMILIES,
    FINAL_MODELS_DIR,
    FOLD_WEIGHTS,
    HOURS_COOL,
    LF_FOLDS,
    NO_FUTURE_FAULT_HOURS,
    PRESSURE_HIGH_OPERATIONAL_RULES,
    RANDOM_SEED,
    SPLIT_PURGE_HOURS,
    STAGE2_STATUS,
    TEST_START_FRAC,
    TRAIN_STRIDE_STEPS,
)
from data import fresh_mask, prepare_train_indices


# ---------------------------------------------------------------------------
# 1. 단일 모델 네이티브 래퍼 (XGB iteration_range 강제)
# ---------------------------------------------------------------------------
@dataclass
class LoadedBaseModel:
    """네이티브 저장 포맷에서 로드된 단일 GBDT 모델 래퍼."""

    family: str
    model: object
    xgb_iteration_range: tuple[int, int] | None = None
    source_file: str = ""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        x32 = np.asarray(X, dtype=np.float32)
        if self.family == "lgb":
            if isinstance(self.model, lightgbm.Booster):
                return np.asarray(self.model.predict(x32), dtype=np.float64)
            return np.asarray(self.model.predict_proba(x32)[:, 1], dtype=np.float64)
        if self.family == "xgb":
            dmat = xgboost.DMatrix(x32)
            booster = self.model if isinstance(self.model, xgboost.Booster) else self.model.get_booster()
            if self.xgb_iteration_range is not None:
                return np.asarray(booster.predict(dmat, iteration_range=self.xgb_iteration_range), dtype=np.float64)
            return np.asarray(booster.predict(dmat), dtype=np.float64)
        if self.family == "cat":
            return np.asarray(self.model.predict_proba(x32)[:, 1], dtype=np.float64)
        raise ValueError(f"지원하지 않는 모델 패밀리: {self.family}")

    def predict_logit_shap(self, X: np.ndarray) -> np.ndarray:
        """Exact TreeSHAP on raw logit margin (shape: [N, F+1], 마지막 열 = base_logit)."""
        x32 = np.asarray(X, dtype=np.float32)
        if self.family == "lgb":
            if isinstance(self.model, lightgbm.Booster):
                return np.asarray(self.model.predict(x32, pred_contrib=True), dtype=np.float64)
            return np.asarray(self.model.predict(x32, pred_contrib=True), dtype=np.float64)
        if self.family == "xgb":
            dmat = xgboost.DMatrix(x32)
            booster = self.model if isinstance(self.model, xgboost.Booster) else self.model.get_booster()
            if self.xgb_iteration_range is not None:
                return np.asarray(
                    booster.predict(dmat, pred_contribs=True, iteration_range=self.xgb_iteration_range),
                    dtype=np.float64,
                )
            return np.asarray(booster.predict(dmat, pred_contribs=True), dtype=np.float64)
        if self.family == "cat":
            return np.asarray(self.model.get_feature_importance(Pool(x32), type="ShapValues"), dtype=np.float64)
        raise ValueError(f"지원하지 않는 모델 패밀리: {self.family}")


def load_native_model(family: str, model_path: Path | str) -> LoadedBaseModel:
    """네이티브 모델(.txt/.json/.cbm)을 로드하고 XGBoost best_iteration 범위를 자동 강제한다."""
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"모델 파일 없음: {p}")
    if family == "lgb":
        booster = lightgbm.Booster(model_file=str(p))
        return LoadedBaseModel(family="lgb", model=booster, source_file=p.name)
    if family == "xgb":
        booster = xgboost.Booster()
        booster.load_model(str(p))
        bi_attr = booster.attr("best_iteration")
        iter_range = (0, int(bi_attr) + 1) if bi_attr is not None else None
        return LoadedBaseModel(family="xgb", model=booster, xgb_iteration_range=iter_range, source_file=p.name)
    if family == "cat":
        cb = CatBoostClassifier()
        cb.load_model(str(p))
        return LoadedBaseModel(family="cat", model=cb, source_file=p.name)
    raise ValueError(f"지원하지 않는 모델 패밀리: {family}")


def wrap_fitted_model(family: str, fitted_model: object, source_file: str = "") -> LoadedBaseModel:
    """학습 직후 인메모리 GBDT 객체를 LoadedBaseModel로 래핑한다."""
    iter_range = None
    if family == "xgb":
        bi = getattr(fitted_model, "best_iteration", None)
        if bi is not None:
            iter_range = (0, int(bi) + 1)
    return LoadedBaseModel(family=family, model=fitted_model, xgb_iteration_range=iter_range, source_file=source_file)


def get_best_num_trees(family: str, fitted_model: object) -> int:
    """조기종료된 모델의 최적 트리 수를 추출한다 (Fold 3 고정 트리수 산출용)."""
    if family == "lgb":
        bi = getattr(fitted_model, "best_iteration_", None)
        return max(int(bi) if bi and bi > 0 else int(fitted_model.n_estimators), 25)
    if family == "xgb":
        bi = getattr(fitted_model, "best_iteration", None)
        return max(int(bi) + 1 if bi is not None else int(fitted_model.n_estimators), 25)
    if family == "cat":
        bi = fitted_model.get_best_iteration()
        return max(int(bi) + 1 if bi is not None and bi >= 0 else int(fitted_model.tree_count_), 25)
    raise ValueError(family)


# ---------------------------------------------------------------------------
# 2. 무가중 3-GBDT 학습기 및 앙상블 결합식
# ---------------------------------------------------------------------------
def fit_gbdt_unweighted(
    family: str,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame | None,
    feature_columns: list[str] | tuple[str, ...] = D0_FEATURES,
    hours_col: str = HOURS_COOL,
    window_hours: int = 12,
    seed: int = RANDOM_SEED,
    fixed_trees: int | None = None,
):
    """
    최종 확정 학습기 (D0 18피처, 불균형처리 none — 학습·ES 검증 모두 sample_weight=1 무가중 통일).
    """
    fcols = list(feature_columns)
    tr_h = tr_df[hours_col].fillna(NO_FUTURE_FAULT_HOURS).to_numpy(dtype=np.float64)
    keep_tr = np.array(fresh_mask(tr_df), dtype=bool, copy=True)
    if BUFFER_MAX_HOURS > window_hours:
        keep_tr &= ~((tr_h >= window_hours) & (tr_h < BUFFER_MAX_HOURS))
    tr_cand = tr_df.loc[keep_tr]
    tr_rel_idx = prepare_train_indices(tr_cand, fresh_only=False, stride=TRAIN_STRIDE_STEPS, window_hours=window_hours)
    tr_sub = tr_cand.iloc[tr_rel_idx]
    tr_y = (tr_sub[hours_col].fillna(NO_FUTURE_FAULT_HOURS).to_numpy(dtype=np.float64) < window_hours).astype("int8")
    X_tr = tr_sub[fcols].to_numpy(dtype=np.float32)
    w_tr = np.ones(len(tr_y), dtype=np.float64)

    X_va, va_y, w_va = None, None, None
    if va_df is not None:
        va_sub = va_df.loc[fresh_mask(va_df)]
        va_y = (va_sub[hours_col].fillna(NO_FUTURE_FAULT_HOURS).to_numpy(dtype=np.float64) < window_hours).astype("int8")
        X_va = va_sub[fcols].to_numpy(dtype=np.float32)
        w_va = np.ones(len(va_y), dtype=np.float64)

    n_feat = len(fcols)
    colsample = 0.35 if n_feat > 10 else 0.8
    rsm = 0.4 if n_feat > 10 else 0.8

    if family == "lgb":
        min_child = max(120, min(350, len(tr_y) // 180))
        n_est = max(int(fixed_trees), 25) if fixed_trees is not None else 700
        model = lightgbm.LGBMClassifier(
            n_estimators=n_est, learning_rate=0.02, max_depth=4, num_leaves=12,
            min_child_samples=min_child, min_split_gain=1.2,
            subsample=0.7, subsample_freq=1, colsample_bytree=colsample,
            reg_alpha=10.0, reg_lambda=50.0,
            random_state=seed, n_jobs=-1, verbose=-1,
        )
        if fixed_trees is None and X_va is not None:
            model.fit(
                X_tr, tr_y, sample_weight=w_tr,
                eval_set=[(X_va, va_y)], eval_sample_weight=[w_va],
                eval_metric="binary_logloss", callbacks=[lightgbm.early_stopping(55, verbose=False)],
            )
        else:
            model.fit(X_tr, tr_y, sample_weight=w_tr)
        return model

    if family == "xgb":
        n_est = max(int(fixed_trees), 25) if fixed_trees is not None else 700
        kw = dict(
            n_estimators=n_est, learning_rate=0.02, max_depth=4, min_child_weight=60.0,
            gamma=1.0, subsample=0.7, colsample_bytree=colsample,
            reg_alpha=10.0, reg_lambda=50.0, tree_method="hist", device="cpu",
            n_jobs=-1, eval_metric="logloss", random_state=seed,
        )
        if fixed_trees is None and X_va is not None:
            kw["early_stopping_rounds"] = 55
        model = xgboost.XGBClassifier(**kw)
        if fixed_trees is None and X_va is not None:
            model.fit(X_tr, tr_y, sample_weight=w_tr, eval_set=[(X_va, va_y)], sample_weight_eval_set=[w_va], verbose=False)
        else:
            model.fit(X_tr, tr_y, sample_weight=w_tr, verbose=False)
        return model

    if family == "cat":
        n_est = max(int(fixed_trees), 25) if fixed_trees is not None else 600
        tr_pool = Pool(X_tr, tr_y, weight=w_tr)
        kw = dict(
            iterations=n_est, learning_rate=0.035, depth=4, l2_leaf_reg=35.0,
            random_strength=1.5, rsm=rsm, subsample=0.7, bootstrap_type="Bernoulli",
            loss_function="Logloss", random_seed=seed, thread_count=-1,
            verbose=False, allow_writing_files=False,
        )
        if fixed_trees is None and X_va is not None:
            kw["eval_metric"] = "Logloss"
            kw["early_stopping_rounds"] = 45
            va_pool = Pool(X_va, va_y, weight=w_va)
            model = CatBoostClassifier(**kw)
            model.fit(tr_pool, eval_set=va_pool, use_best_model=True, verbose=False)
        else:
            model = CatBoostClassifier(**kw)
            model.fit(tr_pool, verbose=False)
        return model

    raise ValueError(f"지원하지 않는 모델 패밀리: {family}")


def compute_fam_weights_on_tune(
    tune_df: pd.DataFrame,
    tune_preds_by_fam: dict[str, np.ndarray],
    hours_col: str = HOURS_COOL,
    window_hours: int = 12,
    families: tuple[str, ...] = FAMILIES,
) -> dict[str, float]:
    """40~55% 튜닝 OOF 구간(03M02 제외 19대 fresh PR-AUC 기준)으로 패밀리 가중치를 산출한다."""
    fr = fresh_mask(tune_df)
    ex_fr = fr & (tune_df["tool"].astype(str).to_numpy() != EXCLUDED_TOOL)
    y = (tune_df[hours_col].fillna(NO_FUTURE_FAULT_HOURS).to_numpy(dtype=np.float64) < window_hours).astype("int8")
    ws = []
    for fam in families:
        p = np.clip(tune_preds_by_fam[fam], 1e-5, 1.0 - 1e-5)
        sc = float(average_precision_score(y[ex_fr], p[ex_fr])) if int(y[ex_fr].sum()) > 0 else 0.05
        ws.append(max(sc if np.isfinite(sc) else 0.05, 0.02))
    arr = np.asarray(ws, dtype=np.float64)
    arr /= arr.sum()
    return {fam: float(w) for fam, w in zip(families, arr)}


def combine_fold_and_fam_logits(
    fold_preds_by_fam: dict[str, list[np.ndarray]],
    fold_weights: list[float] | tuple[float, ...] | np.ndarray,
    fam_weights: dict[str, float],
    families: tuple[str, ...] = FAMILIES,
) -> tuple[np.ndarray, np.ndarray]:
    """
    최종 앙상블 예측식:
      ens_logit = Σ a_f · logit(clip(Σ b_k · p_{f,k}, 1e-5, 1-1e-5))
      ens_prob  = sigmoid(ens_logit)
    """
    fw = np.asarray([fam_weights[f] for f in families], dtype=np.float64)
    fw /= fw.sum()
    bw = np.asarray(fold_weights, dtype=np.float64)
    bw /= bw.sum()

    fam_logits = []
    for fam in families:
        mat = np.vstack(fold_preds_by_fam[fam]).astype(np.float64)
        p_fam = np.clip(np.average(mat, axis=0, weights=bw), 1e-5, 1.0 - 1e-5)
        fam_logits.append(np.log(p_fam / (1.0 - p_fam)))
    ens_logit = np.average(np.vstack(fam_logits), axis=0, weights=fw)
    ens_prob = 1.0 / (1.0 + np.exp(-ens_logit))
    return ens_prob, ens_logit


def compute_model_fingerprint(features: list[str] | tuple[str, ...] = D0_FEATURES) -> str:
    """피처 목록·무가중 설정·분할·학습함수 해시 기반 SHA-256 fingerprint."""
    payload = {
        "features": list(features),
        "imbalance_method": "none",
        "es_weighted": False,
        "folds": [list(f) for f in LF_FOLDS],
        "fold_weights": list(FOLD_WEIGHTS),
        "cal_window": [CAL_START_FRAC, CAL_END_FRAC],
        "test_start": TEST_START_FRAC,
        "purge_hours": SPLIT_PURGE_HOURS,
        "buffer_max_hours": BUFFER_MAX_HOURS,
        "seed": RANDOM_SEED,
        "train_code_sha": hashlib.sha256(inspect.getsource(fit_gbdt_unweighted).encode("utf-8")).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 3. 18모델 앙상블 컨테이너 (저장 · 로드 · 추론 통합)
# ---------------------------------------------------------------------------
@dataclass
class D0EnsembleModel:
    """두 예측 구간의 18개 모델을 묶는다. 저장된 구간에 맞춰 구형 모델도 읽는다."""

    features: list[str]
    models_by_w: dict[int, dict[str, list[LoadedBaseModel]]]
    fam_weights_by_w: dict[int, dict[str, float]]
    fold_weights: list[float] = field(default_factory=lambda: list(FOLD_WEIGHTS))
    thr_p1: float = DEFAULT_THR_P1
    thr_p2: float = DEFAULT_THR_P2
    locked_trees_by_w: dict[int, dict[str, int]] = field(default_factory=dict)
    config_fingerprint: str = ""
    model_name: str = "cooling_early_warning"

    @property
    def horizons(self) -> tuple[int, int]:
        windows = tuple(sorted(self.models_by_w))
        if windows not in {(3, 12), (6, 24)}:
            raise ValueError(f"Unsupported model horizons: {windows}")
        return windows

    def _resolve_fold_matrices(self, X: list[np.ndarray] | tuple[np.ndarray, ...] | list[pd.DataFrame] | tuple[pd.DataFrame, ...]) -> list[np.ndarray]:
        """폴드별(ref<=0.40/0.475/0.55) 3개 입력 행렬을 검증·변환한다 (단일 입력 복제 fallback 금지)."""
        n_folds = len(self.fold_weights)
        if not isinstance(X, (list, tuple)):
            raise ValueError(
                f"폴드별 {n_folds}개 입력(list/tuple)이 필요합니다 (단일 전처리기·단일 행렬 복제 fallback 금지)."
            )
        if len(X) != n_folds:
            raise ValueError(f"폴드 입력 수 불일치: 받은 개수={len(X)}, 기대 개수={n_folds}")

        mats: list[np.ndarray] = []
        n_rows: int | None = None
        for k_idx, item in enumerate(X):
            if isinstance(item, pd.DataFrame):
                arr = item[self.features].to_numpy(dtype=np.float32)
            else:
                arr = np.asarray(item, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, :]
            if arr.ndim != 2 or arr.shape[1] != len(self.features):
                raise ValueError(
                    f"폴드 {k_idx + 1} 입력 차원 오류: shape={arr.shape}, 기대 열 수={len(self.features)}"
                )
            if n_rows is None:
                n_rows = arr.shape[0]
            elif arr.shape[0] != n_rows:
                raise ValueError(f"폴드 간 행 수 불일치: fold1={n_rows} vs fold{k_idx + 1}={arr.shape[0]}")
            mats.append(arr)
        return mats

    def predict_track(
        self,
        window_hours: int,
        X: list[np.ndarray] | tuple[np.ndarray, ...] | list[pd.DataFrame] | tuple[pd.DataFrame, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        """저장된 예측 구간의 확률과 로짓을 반환한다. 폴드별 입력 3개가 필요하다."""
        mats = self._resolve_fold_matrices(X)
        fold_preds: dict[str, list[np.ndarray]] = {fam: [] for fam in FAMILIES}
        for fam in FAMILIES:
            for k_idx, wrapped in enumerate(self.models_by_w[window_hours][fam]):
                fold_preds[fam].append(wrapped.predict_proba(mats[k_idx]))
        return combine_fold_and_fam_logits(fold_preds, self.fold_weights, self.fam_weights_by_w[window_hours], FAMILIES)

    def predict_proba(
        self,
        X: list[np.ndarray] | tuple[np.ndarray, ...] | list[pd.DataFrame] | tuple[pd.DataFrame, ...],
    ) -> dict[str, np.ndarray]:
        """모델에 저장된 P1·P2 구간의 확률과 로짓을 함께 반환한다."""
        p1, l1 = self.predict_track(self.horizons[0], X)
        p2, l2 = self.predict_track(self.horizons[1], X)
        return {"p1_prob": p1, "p1_logit": l1, "p2_prob": p2, "p2_logit": l2}

    def save(self, models_dir: Path | str) -> Path:
        """18개 구성 모델을 네이티브 포맷(.txt/.json/.cbm)과 manifest JSON으로 저장한다."""
        out_dir = Path(models_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved_files: dict[str, dict[str, list[str]]] = {}

        for track, w_h in enumerate(self.horizons, 1):
            w_tag = f"p{track}_{w_h}h"
            saved_files[w_tag] = {}
            for fam in FAMILIES:
                saved_files[w_tag][fam] = []
                for f_i, wrapped in enumerate(self.models_by_w[w_h][fam]):
                    stem = f"{w_tag}_{fam}_fold{f_i + 1}"
                    mdl = wrapped.model
                    if fam == "lgb":
                        fp = out_dir / f"{stem}.txt"
                        booster = mdl if isinstance(mdl, lightgbm.Booster) else mdl.booster_
                        booster.save_model(str(fp))
                    elif fam == "xgb":
                        fp = out_dir / f"{stem}.json"
                        booster = mdl if isinstance(mdl, xgboost.Booster) else mdl.get_booster()
                        booster.save_model(str(fp))
                    elif fam == "cat":
                        fp = out_dir / f"{stem}.cbm"
                        mdl.save_model(str(fp))
                    else:
                        raise ValueError(fam)
                    saved_files[w_tag][fam].append(fp.name)

        manifest = {
            "model_name": self.model_name,
            "config_fingerprint": self.config_fingerprint or compute_model_fingerprint(self.features),
            "features": list(self.features),
            "imbalance_method": "none",
            "es_weighted": False,
            "folds": [list(f) for f in LF_FOLDS],
            "fold_weights": list(self.fold_weights),
            f"fam_weights_p1_{self.horizons[0]}h": {k: float(v) for k, v in self.fam_weights_by_w[self.horizons[0]].items()},
            f"fam_weights_p2_{self.horizons[1]}h": {k: float(v) for k, v in self.fam_weights_by_w[self.horizons[1]].items()},
            f"locked_trees_p1_{self.horizons[0]}h": self.locked_trees_by_w.get(self.horizons[0], {}),
            f"locked_trees_p2_{self.horizons[1]}h": self.locked_trees_by_w.get(self.horizons[1], {}),
            "horizons_hours": list(self.horizons),
            "thresholds": {
                "thr_p1": float(self.thr_p1),
                "thr_p2": float(self.thr_p2),
                # 기존 DB 적재 코드가 읽는 키도 유지한다. 실제 값은 현재 보정 결과다.
                "thr_p1_cal_0p8_fa_wk": float(self.thr_p1),
                "thr_p2_cal_1p5_fa_wk": float(self.thr_p2),
                "debounce_steps": ALARM_DEBOUNCE_STEPS,
                "cooldown_hours": ALARM_COOLDOWN_HOURS,
                "p1_escalation_during_p2_cooldown": True,
            },
            "stage2_status": STAGE2_STATUS,
            "pressure_high_operational_rules": list(PRESSURE_HIGH_OPERATIONAL_RULES),
            "model_files": saved_files,
        }
        mpath = out_dir / "final_ensemble_manifest.json"
        mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return mpath

    @classmethod
    def load(cls, models_dir: Path | str | None = None) -> "D0EnsembleModel":
        """저장된 manifest와 18개 네이티브 모델 파일을 로드한다 (XGB iteration_range 강제 적용)."""
        mdir = Path(os.environ.get("WAFERS_MODELS_DIR", FINAL_MODELS_DIR)) if models_dir is None else Path(models_dir)
        manifest = json.loads((mdir / "final_ensemble_manifest.json").read_text(encoding="utf-8"))
        files = manifest["model_files"]
        windows = (3, 12) if "p1_3h" in files and "p2_12h" in files else (6, 24)
        if tuple(manifest.get("horizons_hours", windows)) != windows:
            raise ValueError("Manifest horizons do not match model files")
        models_by_w = {w: {} for w in windows}
        for track, window in enumerate(windows, 1):
            for family in FAMILIES:
                models_by_w[window][family] = [load_native_model(family, mdir / name) for name in files[f"p{track}_{window}h"][family]]
        thrs = manifest.get("thresholds", {})
        return cls(
            features=list(manifest["features"]),
            models_by_w=models_by_w,
            fam_weights_by_w={w: {k: float(v) for k, v in manifest[f"fam_weights_p{track}_{w}h"].items()} for track, w in enumerate(windows, 1)},
            fold_weights=[float(x) for x in manifest["fold_weights"]],
            thr_p1=float(thrs.get("thr_p1", thrs.get("thr_p1_cal_0p8_fa_wk", .180233 if windows == (6, 24) else DEFAULT_THR_P1))),
            thr_p2=float(thrs.get("thr_p2", thrs.get("thr_p2_cal_1p5_fa_wk", .273669 if windows == (6, 24) else DEFAULT_THR_P2))),
            locked_trees_by_w={w: manifest.get(f"locked_trees_p{track}_{w}h", {}) for track, w in enumerate(windows, 1)},
            config_fingerprint=str(manifest.get("config_fingerprint", "")),
            model_name=str(manifest.get("model_name", "cooling_early_warning")))
