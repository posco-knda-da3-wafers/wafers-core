"""재생(replay) 기반 재학습 사이클: 운영 감시 → 재학습 → 그림자 평가 → 판정 → 릴리스.

장비별 시간축을 비율(0~1)로 보고, CYCLE_BOUNDARIES 의 각 경계를 '그 시각까지 데이터가 들어왔다'고 가정한다.

    경계 (.70, .80, .90, 1.0)  — 기본: 재학습 2회·판정 2회
      .80 재학습① 후보 v1.1 (.80 이전 데이터만)   → [.80,.90) 그림자 → .90 판정 (승격 시 .90 부터 운영)
      .90 재학습② 후보 v1.2 (.90 이전 데이터만)   → [.90,1.0) 그림자 → 1.0 판정 (승인 기록만, 이후 운영 구간 없음)
    경계 (.70, .80, 1.0)       — 1사이클로 되돌릴 때: .80 재학습 → [.80,1.0) 평가 → 승인/거절

누수 방지 규칙
  - 학습·전처리 통계·임계값 보정은 T 이전 데이터만 읽는다(read_tool 이 파일을 읽을 때부터 시간 필터).
  - 학습 폴드 끝 (T-.20, T-.125, T-.05), 각 경계 72시간 제외, 보정 [T-.05, T). 트리 수·가중치는 기존 값 고정.
  - 판정은 [T, T_next) 만, T_next 까지만 읽어서 한다. 라벨 성숙: T_next 직전 max(예측 구간, 48h) 체크포인트는 제외하고
    T_next 이후 고장은 라벨에서 지운다.
  - DB 적재용 예측(T~100%)은 판정을 파일로 남긴 뒤에만 계산한다(판정이 미래 구간을 보지 못하게).

한계: 18피처·트리 수 설계는 과거 70~100% 결과를 본 상태에서 정했으므로 재생 성능은 다소 낙관적이다.
"""
from __future__ import annotations

import gc
import importlib
import json
import logging
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .demo import clean_json
from .evaluation import alarm_run, evaluate, state_machine_equivalence, weekly_integrated_fa
from .gate import promotion_gate
from .logging_config import get_logger
from .monitor import make_reference, monitor_drift
from .pipeline import (alignment_check, bounds, bundle_config, integer_cut, load_preprocessors, predict, read_tool,
                       set_thresholds, subset)
from .recalibrate import recalibrate_thresholds
from .release import package_release, verify_release
from .runtime.config import CORE_FEATURES, CORE_SENSOR_FEATURES, NORMAL_MIN_HOURS, SHUTTER_COLUMN
from .runtime.data import build_checkpoint_times
from .runtime.features import FeaturePreprocessor, compute_core_features_for_tool
from .runtime.model import FAMILIES, COREEnsembleModel, fit_gbdt_unweighted, wrap_fitted_model
from .storage import FileStorageAdapter
from .validate_input import validate_input

LOGGER = get_logger(__name__)

# 사이클 경계. 1사이클(팀원 구현: 70~80% 운영 → .80 재학습 → 80~100% 평가)로 되돌리려면 ONE_CYCLE_BOUNDARIES 를 쓴다.
CYCLE_BOUNDARIES = (.70, .80, .90, 1.0)
ONE_CYCLE_BOUNDARIES = (.70, .80, 1.0)
TRAIN_REF_OFFSETS = (.20, .125, .05)   # 학습 폴드 끝 = T - offset
CALIBRATION_SPAN = .05                  # 임계값 보정 [T-.05, T)
PURGE_HOURS = 72
MIN_EVAL_EVENTS = 30
FA_CAP = 2.0                            # 기준 번들에 보정 목표가 없을 때만 쓰는 기본값
FA_TARGET_KEY = re.compile(r"^thr_p2_cal_(?P<a>\d+)p(?P<b>\d+)_fa_wk$")
REQUIRED_EXPORT_COLUMNS = ("last_gap_hours", "hours_since_restart", "hours_since_fault_pressure_high",
                           "hours_to_cooling_loss", "hours_to_onset_cooling_loss", "window_age_minutes")
VERSION_PATTERN = re.compile(r"^(?P<prefix>.*v)(?P<major>\d+)\.(?P<minor>\d+)$")


# ---------------------------------------------------------------- 순수 계산 (단위 테스트 대상)

def validate_boundaries(boundaries) -> tuple[float, ...]:
    b = tuple(float(x) for x in boundaries)
    if len(b) < 3:
        raise ValueError("경계는 최소 3개(운영 시작, 재학습 시각, 끝)여야 합니다")
    if any(y <= x for x, y in zip(b, b[1:])):
        raise ValueError(f"경계는 증가해야 합니다: {b}")
    if b[-1] != 1.0:
        raise ValueError("마지막 경계는 1.0 이어야 합니다")
    if b[1] - max(TRAIN_REF_OFFSETS) <= 0:
        raise ValueError("첫 재학습 시각이 너무 이릅니다")
    return b


def plan_cycles(boundaries) -> list[dict]:
    """경계 → 사이클 목록. 사이클 k 는 b[k] 에 재학습하고 [b[k], b[k+1]) 에서 그림자 평가 후 b[k+1] 에 판정한다."""
    b = validate_boundaries(boundaries)
    return [{"cycle": k, "train_end": b[k], "ops_window": (b[k - 1], b[k]), "shadow_window": (b[k], b[k + 1]),
             "final": b[k + 1] >= 1.0} for k in range(1, len(b) - 1)]


def train_refs(T: float) -> tuple[float, float, float]:
    return tuple(round(T - d, 6) for d in TRAIN_REF_OFFSETS)


def calibration_window(T: float) -> tuple[float, float]:
    return round(T - CALIBRATION_SPAN, 6), T


def next_version(version: str, step: int = 1) -> str:
    """'d0_unweighted_v1.0' → 'd0_unweighted_v1.1'. 버전 끝이 vX.Y 가 아니면 거부한다."""
    m = VERSION_PATTERN.fullmatch(version)
    if not m:
        raise ValueError(f"버전 끝이 vX.Y 형식이어야 자동 증가할 수 있습니다: {version}")
    return f"{m['prefix']}{m['major']}.{int(m['minor']) + step}"


def bundle_fa_cap(bundle, default: float = FA_CAP) -> float:
    """기준 모델이 보정된 P2 주간 오경보 목표 = 승격 게이트·후보 보정의 예산.

    후보를 챔피언과 다른 운영점(더 많은 오경보)으로 보정하면 F2 비교가 공정하지 않으므로,
    트리 수·가중치처럼 오경보 예산도 기준 모델 것을 그대로 쓴다.
      1) thresholds.cal_fa_wk_p2 (01_train 이 실제 보정 목표를 기록, 예 3h12h FA_2.0 → 2.0)
      2) 구형 6h24h manifest(horizons_hours 없음)의 키 이름 thr_p2_cal_1p5_fa_wk → 1.5
         (3h12h 이후 manifest 는 이 키를 호환용으로만 남겨 이름이 목표와 다를 수 있어 읽지 않는다)
      3) 기본값 FA_CAP
    """
    manifest = json.loads((Path(bundle) / "final_ensemble_manifest.json").read_text(encoding="utf-8"))
    thresholds = manifest.get("thresholds", {})
    if thresholds.get("cal_fa_wk_p2") is not None:
        return float(thresholds["cal_fa_wk_p2"])
    if "horizons_hours" not in manifest:
        for key in thresholds:
            m = FA_TARGET_KEY.fullmatch(key)
            if m:
                return float(f"{m['a']}.{m['b']}")
    return float(default)


def label_maturity_hours(window_hours: int) -> float:
    """평가 끝 직전 이 시간 안의 체크포인트는 라벨(고장 여부·48h 정상 판정)이 아직 확정되지 않았다."""
    return float(max(window_hours, NORMAL_MIN_HOURS))


def cut_sec(bound, frac: float) -> int:
    lo, hi = bound
    return integer_cut(lo + frac * (hi - lo))


def release_decision(verdict: str, shadow_end: float, tool_bounds: dict, version: str) -> tuple[str, list[dict]]:
    """판정 → (릴리스 status, 설비별 활성 시작). 마지막 사이클은 이후 운영 구간이 없어 승인 기록만 남는다."""
    if verdict != "promote":
        return "rejected", []
    if shadow_end >= 1.0:
        return "approved", []
    return "active", [{"tool_id": tool, "from_sec": cut_sec(b, shadow_end),
                       "reason": f"게이트 승격: {version} ({shadow_end:.0%} 시점부터)"}
                      for tool, b in sorted(tool_bounds.items())]


# ---------------------------------------------------------------- 데이터·모델 단계

@dataclass
class Version:
    name: str
    bundle: Path
    available_from: float
    predictions_csv: Path | None = None   # DB 에 올라가는(또는 올라갈) 예측. 평가한 값과 같은지 대조한다.

    @property
    def window(self) -> int:
        return max(map(int, bundle_config(self.bundle)["family_weights"]))

    @property
    def thresholds(self) -> list[float]:
        return bundle_config(self.bundle)["thresholds"]

    @property
    def calibration(self) -> tuple[float, float]:
        return tuple(bundle_config(self.bundle)["split_spec"]["calibration"])


@dataclass
class FrameCache:
    """(버전, 읽은 끝 비율) → 폴드 프레임 3개. 다음 사이클 감시가 직전 그림자 평가의 챔피언 프레임을 다시 쓴다."""
    data_dir: Path
    tool_bounds: dict
    entries: dict = field(default_factory=dict)
    reads: list = field(default_factory=list)

    def get(self, version: Version, read_frac: float, start_frac: float) -> list[pd.DataFrame]:
        key = (version.name, read_frac)
        hit = self.entries.get(key)
        if hit is not None and hit[0] <= start_frac:
            return hit[1]
        frames = compute_frames(self.data_dir, self.tool_bounds, load_preprocessors(version.bundle), read_frac,
                                version.window, start_frac, self.reads, label=version.name)
        self.entries[key] = (start_frac, frames)
        return frames

    def drop_before(self, read_frac: float) -> None:
        for key in [k for k in self.entries if k[1] < read_frac]:
            del self.entries[key]
        gc.collect()


def compute_frames(data_dir, tool_bounds, preprocessors, read_frac, window, start_frac, audit, label="") -> list[pd.DataFrame]:
    """read_frac 이전 원천만 읽어 폴드별 피처를 만들고 start_frac 이후 행만 남긴다(라벨 그대로, 경계 제외 없음)."""
    t0 = time.time()
    frames = [[] for _ in preprocessors]
    for tool, b in sorted(tool_bounds.items()):
        raw, events = read_tool(data_dir, tool, b, read_frac, audit, label_window_hours=window)
        cp = build_checkpoint_times(raw.time.to_numpy(dtype=float), events.event_time.to_numpy(dtype=float),
                                    label_window_hours=window)
        for i, pp in enumerate(preprocessors):
            f = compute_core_features_for_tool(tool, raw, events, pp, checkpoint_times=cp, include_labels=True)
            frames[i].append(subset(f, {tool: b}, start_frac, None, purge=0))
        del raw, events
    out = [pd.concat(parts, ignore_index=True) for parts in frames]
    alignment_check(out)
    LOGGER.info("피처 %s 읽기<%.2f 시작≥%.3f: %s행 (%.0f초)", label, read_frac, start_frac, f"{len(out[0]):,}", time.time() - t0)
    return out


def window_slice(frames, tool_bounds, start, end, purge_hours):
    """[start, end) 평가용: end 직전 purge 시간 제외 + end 이후 고장은 라벨에서 지움."""
    out = [subset(f, tool_bounds, start, end, purge=purge_hours) for f in frames]
    alignment_check(out)
    return out


def quality(frame):
    return validate_input(frame, ["tool", "checkpoint_time", "window_age_minutes"] + list(CORE_FEATURES),
                          critical_columns=["tool", "checkpoint_time"], min_valid_ratio=.90)


def train_candidate(data_dir, tool_bounds, template: Version, T: float, out_dir: Path, fa_cap: float) -> dict:
    """T 이전 데이터만으로 전처리기 3개·모델 18개를 새로 맞추고 [T-.05, T) 로 임계값을 보정한다."""
    template_model = COREEnsembleModel.load(template.bundle)
    window = max(template_model.horizons)
    refs = train_refs(T)
    preprocessors = [FeaturePreprocessor(ref_frac=r) for r in refs]
    frames = [[] for _ in refs]
    reads, fits = [], []
    t0 = time.time()
    for tool, b in sorted(tool_bounds.items()):
        raw, events = read_tool(data_dir, tool, b, T, reads, label_window_hours=window)
        etch = raw.loc[raw[SHUTTER_COLUMN] == 1].reset_index(drop=True)
        ev = events.event_time.to_numpy(dtype=float)
        for i, ref in enumerate(refs):
            # 정규화 통계도 폴드 끝 72시간 전까지만 본다.
            end = np.nextafter(b[0] + ref * (b[1] - b[0]) - PURGE_HOURS * 3600, -np.inf)
            preprocessors[i].fit_tool(tool, etch, ev, end)
            preprocessors[i].fit_pm_baseline(tool, raw, end)
            fits.append({"tool": tool, "fold": i + 1, "ref": ref, "fit_end_time": float(end),
                         "passed": bool(end < b[0] + T * (b[1] - b[0]))})
        cp = build_checkpoint_times(raw.time.to_numpy(dtype=float), ev, label_window_hours=window)
        for i, pp in enumerate(preprocessors):
            frames[i].append(compute_core_features_for_tool(tool, raw, events, pp, checkpoint_times=cp, include_labels=True))
        del raw, etch, events
    frames = [pd.concat(parts, ignore_index=True) for parts in frames]
    alignment_check(frames)
    LOGGER.info("학습 피처 T=%.2f: %s행 (%.0f초)", T, f"{len(frames[0]):,}", time.time() - t0)

    models = {w: {family: [] for family in FAMILIES} for w in template_model.horizons}
    folds = []
    cal_start = calibration_window(T)[0]
    for i, ref in enumerate(refs):
        train = subset(frames[i], tool_bounds, 0., ref, purge=PURGE_HOURS)
        if train.empty:
            raise ValueError(f"학습 폴드 {i + 1} 가 비었습니다")
        boundaries = []
        for tool, group in train.groupby("tool", sort=False):
            lo, hi = tool_bounds[str(tool)]
            max_train = float(group.checkpoint_time.max())
            ok = max_train <= lo + ref * (hi - lo) - PURGE_HOURS * 3600 and max_train < lo + cal_start * (hi - lo)
            if not ok:
                raise AssertionError(f"학습 체크포인트가 경계를 넘었습니다: {tool} fold{i + 1}")
            boundaries.append({"tool": str(tool), "max_train_time": max_train, "passed": True})
        for w in template_model.horizons:
            for family in FAMILIES:
                trees = int(template_model.locked_trees_by_w[w][family])
                fitted = fit_gbdt_unweighted(family, train, None, window_hours=w, seed=42, fixed_trees=trees)
                models[w][family].append(wrap_fitted_model(family, fitted))
        folds.append({"fold": i + 1, "ref": ref, "rows": len(train), "per_tool_boundaries": boundaries})
        LOGGER.info("학습 fold%d (끝 %.3f): %s행", i + 1, ref, f"{len(train):,}")
        del train
    candidate = COREEnsembleModel(features=list(CORE_FEATURES), models_by_w=models,
                                  fam_weights_by_w=template_model.fam_weights_by_w, fold_weights=template_model.fold_weights,
                                  locked_trees_by_w=template_model.locked_trees_by_w, model_name="cooling_early_warning",
                                  thr_p1=template_model.thr_p1, thr_p2=template_model.thr_p2)
    out_dir = Path(out_dir)
    candidate.save(out_dir)
    for i, ref in enumerate(refs):
        preprocessors[i].save_json(out_dir / f"preprocessors/preprocessor_fold{i + 1}_ref{ref:.3f}.json")
    store = FileStorageAdapter(out_dir)
    manifest = store.read_json("final_ensemble_manifest.json")
    manifest["folds"] = [[f"fold{i + 1}", r, None] for i, r in enumerate(refs)]
    manifest["rolling_split"] = {"fold_train_end": list(refs), "purge_hours": PURGE_HOURS,
                                 "calibration": list(calibration_window(T)), "available_from": T,
                                 "tree_count_selection": "기존 운영 트리 수·가중치 고정, 탐색·조기종료 없음"}
    for key in ("cal_start_frac", "cal_end_frac", "test_start_frac", "stage2_status"):
        manifest.pop(key, None)
    # 보정 목표(오경보 예산)를 물려준다: 이 후보가 승격돼 다음 사이클의 기준이 돼도 같은 예산으로 판정한다.
    manifest["thresholds"].update({"cal_fa_wk_p2": float(fa_cap)})
    template_thr = json.loads((Path(template.bundle) / "final_ensemble_manifest.json").read_text(encoding="utf-8")).get("thresholds", {})
    if template_thr.get("cal_fa_wk_p1") is not None:
        manifest["thresholds"]["cal_fa_wk_p1"] = float(template_thr["cal_fa_wk_p1"])
    store.write_json("final_ensemble_manifest.json", manifest)

    # 임계값 보정: [T-.05, T) (T 직전 72시간 제외). 기존(챔피언) 임계값 주변의 사전 고정 경로에서만 고른다.
    cal = [subset(f, tool_bounds, cal_start, T, purge=PURGE_HOURS) for f in frames]
    alignment_check(cal)
    q = quality(cal[0])
    preds = predict(out_dir, cal)
    calibration = recalibrate_thresholds(cal[0], preds, template.thresholds, fa_cap)
    thresholds = calibration["thresholds"] if calibration["decision"] == "candidate" else template.thresholds
    set_thresholds(out_dir, thresholds)
    reads_ok = all(r["max_loaded_time"] < r["cut_time"] and r["read_fraction_exclusive"] <= T for r in reads)
    audit = {"T": T, "refs": list(refs), "calibration": list(calibration_window(T)), "purge_hours": PURGE_HOURS,
             "raw_reads": reads, "preprocessor_fits": fits, "folds": folds, "calibration_input": q["decision"],
             "calibration_decision": calibration["decision"], "thresholds": list(map(float, thresholds)),
             "initial_thresholds": list(map(float, template.thresholds)),
             "passed": bool(reads_ok and all(f["passed"] for f in fits))}
    store_audit = {k: v for k, v in audit.items() if k != "raw_reads"}
    del frames, cal
    gc.collect()
    return {"audit": audit, "summary": store_audit, "calibration": calibration}


def shadow_evaluate(version: Version, frames, fa_cap) -> dict:
    """한 버전을 같은 평가 창에서 돌려 지표·무결성을 낸다(모델·임계값은 고정, 다시 맞추지 않음)."""
    q = quality(frames[0])
    preds = predict(version.bundle, frames)
    again = predict(version.bundle, [f.iloc[:200].copy() for f in frames])
    determinism = all(np.array_equal(preds[k][:200], again[k]) for k in preds)
    metrics, state, _ = evaluate(frames[0], preds, version.thresholds, window_hours=version.window)
    integrity = {"input": q["decision"] == "pass",
                 "probabilities": all(np.isfinite(v).all() for v in preds.values()),
                 "determinism": bool(determinism),
                 "state_machine": state_machine_equivalence(frames[0], preds, version.thresholds)}
    return {"metrics": metrics, "integrity": integrity, "thresholds": list(map(float, version.thresholds)),
            "predictions": preds, "rows": len(frames[0])}


def predictions_match(frame, preds, predictions_csv: Path | None, atol=1e-6) -> dict:
    """평가에 쓴 예측이 DB 적재 예측과 같은지: 같은 (설비, 시각) 행이 모두 있고 확률 차이가 atol 이하."""
    if predictions_csv is None or not Path(predictions_csv).is_file():
        return {"checked": False, "passed": True, "note": "대조할 예측 파일 없음"}
    ref = pd.read_csv(predictions_csv, usecols=["tool_id", "checkpoint_sec", "p1_prob", "p2_prob"])
    mine = pd.DataFrame({"tool_id": frame.tool.astype(str).to_numpy(),
                         "checkpoint_sec": frame.checkpoint_time.to_numpy(dtype=np.int64),
                         "a1": np.clip(preds["p1_prob"], 0, 1), "a2": np.clip(preds["p2_prob"], 0, 1)})
    joined = mine.merge(ref, on=["tool_id", "checkpoint_sec"], how="left")
    missing = int(joined.p1_prob.isna().sum())
    diff = float(np.nanmax(np.abs(np.r_[joined.a1 - joined.p1_prob, joined.a2 - joined.p2_prob]))) if len(joined) > missing else 0.
    return {"checked": True, "rows": len(mine), "missing": missing, "max_abs_diff": diff,
            "passed": bool(missing == 0 and diff <= atol)}


def monitor_operations(version: Version, frames, tool_bounds, window, fa_cap) -> dict:
    """운영 구간 [start, end) 의 활성 버전 감시: 성숙 라벨 지표, 닫힌 주별 FA, 보정 구간 대비 센서 PSI."""
    start, end = window
    matured = window_slice(frames, tool_bounds, start, end, label_maturity_hours(version.window))
    full = [subset(f, tool_bounds, start, end, purge=0, ) for f in frames]
    ref_start, ref_end = version.calibration
    reference = subset(frames[0], tool_bounds, ref_start, ref_end, purge=0)
    preds = predict(version.bundle, matured)
    metrics, state, _ = evaluate(matured[0], preds, version.thresholds, window_hours=version.window)
    weekly = weekly_integrated_fa(matured[0], state, {t: b[0] + start * (b[1] - b[0]) for t, b in tool_bounds.items()})
    q = quality(full[0])
    ref = make_reference(reference, list(CORE_SENSOR_FEATURES))
    drift = monitor_drift(full[0], ref, metrics["20_tools"], q["valid_record_ratio"], fa_cap, weekly_fa_history=weekly)
    top_psi = dict(list(drift["sensor_psi"].items())[:5])
    return {"monitored_version": version.name, "ops_window": [start, end], "reference_window": [ref_start, ref_end],
            "status": drift["status"], "reasons": drift["reasons"], "warnings": drift["warnings"],
            "closed_weekly_fa_history": weekly, "fa_cap_per_week": fa_cap, "sensor_psi_top": top_psi,
            "valid_record_ratio": q["valid_record_ratio"], "label_maturity_hours": label_maturity_hours(version.window),
            "metrics": {k: {m: metrics[k].get(m) for m in ("event_coverage_rate", "f2", "fa_per_tool_week", "observable_events")}
                        for k in metrics}}


def load_scripts_export():
    """scripts/04_export_for_db.py (팀원 DB 적재 CSV 생성기)를 모듈로 불러온다."""
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    return importlib.import_module("04_export_for_db"), importlib.import_module("model")


def export_release_data(version: Version, frames, out_dir: Path) -> dict:
    """후보 전처리기로 만든 T~100% 프레임으로 DB 적재 CSV 4종을 만들고, mlops 추론과 같은 값인지 대조한다."""
    exporter, scripts_model = load_scripts_export()
    missing = [c for c in REQUIRED_EXPORT_COLUMNS if c not in frames[-1]]
    if missing:
        raise ValueError(f"DB 적재 CSV 에 필요한 열이 피처 프레임에 없습니다: {missing}")
    ens = scripts_model.D0EnsembleModel.load(version.bundle)
    counts = exporter.export_frames_for_db(ens, frames, Path(out_dir), version.name)
    preds = predict(version.bundle, frames)
    check = predictions_match(frames[0], preds, Path(out_dir) / "predictions.csv")
    if not check["passed"]:
        raise AssertionError(f"DB 적재 예측과 파이프라인 예측이 다릅니다: {check}")
    return {"counts": counts, "pipeline_match": check}


# ---------------------------------------------------------------- 오케스트레이션

def base_version(base_release: Path) -> Version:
    meta = verify_release(base_release)
    return Version(meta["model_version"], base_release / "bundle", float(meta["available_from_frac"]),
                   base_release / "data/predictions.csv")


def run_cycles(base_release, data_dir, work_dir, releases_root, *, boundaries=CYCLE_BOUNDARIES, fa_cap=None,
               min_events=MIN_EVAL_EVENTS, overwrite=False, package=True, max_cycles=None) -> dict:
    """max_cycles: 이번 실행에서 새로 돌릴 사이클 수 상한(None=전부). 주기 재학습은 1 → 실행마다 다음 사이클 하나."""
    base_release, data_dir, work_dir, releases_root = map(lambda p: Path(p).resolve(),
                                                          (base_release, data_dir, work_dir, releases_root))
    cycles = plan_cycles(boundaries)
    base = base_version(base_release)
    if fa_cap is None:
        fa_cap = bundle_fa_cap(base.bundle)
    tool_bounds = bounds(data_dir)
    names = [next_version(base.name, c["cycle"]) for c in cycles]
    store = FileStorageAdapter(work_dir)
    if package and not overwrite:
        taken = [n for c, n in zip(cycles, names)
                 if (releases_root / n).exists() and not store.path(f"cycle{c['cycle']}/done.json").exists()]
        if taken:
            raise FileExistsError(f"릴리스 폴더가 이미 있습니다: {taken} (--overwrite 로 다시 만들기)")
    plan = {"base_version": base.name, "boundaries": list(validate_boundaries(boundaries)), "cycles": cycles,
            "versions": names, "fa_cap": fa_cap, "min_eval_events": min_events, "purge_hours": PURGE_HOURS,
            "train_ref_offsets": list(TRAIN_REF_OFFSETS), "calibration_span": CALIBRATION_SPAN}
    if store.path("plan.json").exists() and store.read_json("plan.json") != clean_json(plan):
        raise ValueError(f"작업 폴더 {work_dir} 의 계획이 다릅니다. 새 폴더를 쓰세요")
    store.write_json("plan.json", clean_json(plan))

    cache = FrameCache(data_dir, tool_bounds)
    timeline = [(boundaries[0], base)]           # (활성 시작 비율, 버전)
    versions = {base.name: base}
    results = []
    executed, remaining = [], []

    def active_at(frac):
        return [v for f, v in timeline if f <= frac][-1]

    for cyc, name in zip(cycles, names):
        k, T = cyc["cycle"], cyc["train_end"]
        s0, s1 = cyc["shadow_window"]
        cdir = store.path(f"cycle{k}")
        champion = active_at(T)                   # T 시점 운영 버전 = 후보의 부모·비교 대상
        done = cdir / "done.json"
        if done.exists():
            prev = json.loads(done.read_text(encoding="utf-8"))
            cand = Version(name, cdir / "candidate", T, cdir / "export/predictions.csv")
            versions[name] = cand
            if prev["gate"]["verdict"] == "promote" and not cyc["final"]:
                timeline.append((s1, cand))
            results.append(prev)
            LOGGER.info("[사이클 %s] 완료된 결과 재사용: %s → %s", k, name, prev["status"])
            continue
        if max_cycles is not None and len(executed) >= max_cycles:
            remaining.append(name)               # 다음 실행에서 이어 함 (끝난 사이클 결과로 타임라인 복원)
            continue
        executed.append(name)
        LOGGER.info("[사이클 %s] T=%.2f 재학습 → [%.2f,%.2f) 그림자 → %.2f 판정", k, T, s0, s1, s1)

        # 1) 운영 감시: [b(k-1), T) 동안 운영된 버전 (재학습 사유 기록)
        operated = active_at(cyc["ops_window"][0])
        ops_frames = cache.get(operated, T, min(operated.calibration[0], cyc["ops_window"][0]))
        monitor = monitor_operations(operated, ops_frames, tool_bounds, cyc["ops_window"], fa_cap)
        trigger = {"kind": "scheduled_cycle",
                   "reason": "정기 재학습 주기 도래" + (f" + 감시 권고({', '.join(monitor['reasons'])})" if monitor["reasons"] else ""),
                   "monitor": monitor}
        cache.drop_before(T)

        # 2) 재학습: T 이전만
        cdir.mkdir(parents=True, exist_ok=True)
        if (cdir / "candidate").exists():   # 중단된 사이클의 반쯤 만든 후보는 버리고 다시 학습
            shutil.rmtree(cdir / "candidate")
        trained = train_candidate(data_dir, tool_bounds, champion, T, cdir / "candidate", fa_cap)
        FileStorageAdapter(cdir).write_json("training_audit.json", clean_json(trained["summary"]))
        cand = Version(name, cdir / "candidate", T, cdir / "export/predictions.csv")
        versions[name] = cand

        # 3) 그림자 평가: [T, T_next) — T_next 까지만 읽는다
        maturity = label_maturity_hours(max(champion.window, cand.window))
        phase_start = len(cache.reads)
        champ_frames = cache.get(champion, s1, min(champion.calibration[0], s0))
        cand_frames = cache.get(cand, s1, s0)
        # 이번 판정 단계에서 새로 읽은 원천(캐시 재사용분은 키가 같은 읽기 끝 s1 이라 따로 볼 필요 없음)
        read_limit_ok = all(r["read_fraction_exclusive"] <= s1 and r["max_loaded_time"] < r["cut_time"]
                            for r in cache.reads[phase_start:])
        champ_eval = shadow_evaluate(champion, window_slice(champ_frames, tool_bounds, s0, s1, maturity), fa_cap)
        cand_slice = window_slice(cand_frames, tool_bounds, s0, s1, maturity)
        cand_eval = shadow_evaluate(cand, cand_slice, fa_cap)
        champ_slice = window_slice(champ_frames, tool_bounds, s0, s1, 0)
        champ_db = predictions_match(champ_slice[0], predict(champion.bundle, champ_slice), champion.predictions_csv)
        integrity = {**cand_eval["integrity"], "fit_holdout_isolation": trained["audit"]["passed"],
                     "decision_reads_within_window": read_limit_ok, "champion_matches_db_predictions": champ_db["passed"]}
        gate = promotion_gate(champ_eval["metrics"], cand_eval["metrics"], integrity, fa_cap, min_events=min_events)
        gate.update({"champion_version": champion.name, "eval_window": [s0, s1], "label_maturity_hours": maturity,
                     "champion_metrics": champ_eval["metrics"], "champion_integrity": champ_eval["integrity"],
                     "champion_db_check": champ_db, "calibration": {k2: trained["calibration"].get(k2) for k2 in ("decision", "thresholds", "logit_shift", "fa_per_tool_week")}})
        status, deployments = release_decision(gate["verdict"], s1, tool_bounds, name)
        verdict = {"cycle": k, "model_version": name, "parent_version": champion.name, "train_end": T,
                   "eval_window": [s0, s1], "status": status, "gate": gate, "trigger": trigger,
                   "metrics": cand_eval["metrics"], "deployments": deployments}
        # 판정은 미래(T_next 이후)를 읽기 전에 파일로 고정한다.
        FileStorageAdapter(cdir).write_json("verdict.json", clean_json(verdict))
        LOGGER.log(logging.INFO if gate["verdict"] == "promote" else logging.WARNING,
                   "판정 %s: %s (%s) → %s", name, gate["verdict"], gate["reason"], status)
        if gate["verdict"] == "promote" and not cyc["final"]:
            timeline.append((s1, cand))
        del champ_frames, cand_frames, cand_slice, champ_slice
        cache.drop_before(s1)

        # 4) DB 적재 데이터: 후보의 T~100% (판정 이후에만 계산)
        export_frames = cache.get(cand, 1.0, T)
        export = export_release_data(cand, export_frames, cdir / "export")
        verdict["export"] = export
        cache.entries.pop((cand.name, 1.0), None)
        del export_frames
        gc.collect()
        if package:
            root = package_release(name, cand.bundle, cdir / "export", releases_root, available_from_frac=T, status=status,
                                   cycle=k, parent_version=champion.name, eval_window=(s0, s1),
                                   metrics=clean_json(cand_eval["metrics"]), gate=clean_json(gate), trigger=clean_json(trigger),
                                   deployments=deployments, overwrite=overwrite,
                                   note=f"재생 사이클 {k}: T={T:.2f} 재학습, [{s0:.2f},{s1:.2f}) 그림자 평가 → {gate['verdict']}")
            verdict["release_dir"] = str(root)
        FileStorageAdapter(cdir).write_json("done.json", clean_json(verdict))
        results.append(clean_json(verdict))

    summary = {"base_version": base.name, "boundaries": list(boundaries),
               "executed": executed, "remaining": remaining,
               "timeline": [{"from_frac": f, "version": v.name} for f, v in timeline],
               "cycles": [{k: r.get(k) for k in ("cycle", "model_version", "parent_version", "status", "eval_window", "release_dir")}
                          | {"verdict": r["gate"]["verdict"], "reason": r["gate"]["reason"],
                             "candidate": {m: r["metrics"]["20_tools"].get(m) for m in ("event_coverage_rate", "f2", "fa_per_tool_week", "observable_events")},
                             "champion": {m: r["gate"]["champion_metrics"]["20_tools"].get(m) for m in ("event_coverage_rate", "f2", "fa_per_tool_week", "observable_events")}}
                          for r in results]}
    store.write_json("summary.json", clean_json(summary))
    return summary
