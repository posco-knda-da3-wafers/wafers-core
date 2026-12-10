"""원천 기록 → 폴드별 피처 → 운영 재생·후보 학습·미래 평가를 잇는 파이프라인.

파일을 읽을 때부터 시간 필터를 걸고 최대 읽은 시각을 감사 기록에 남긴다.
후보 학습·보정 구간과 미래 평가 구간을 나눠 미래 정보의 유입을 막는다.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .storage import FileStorageAdapter, fingerprint, tree_sha
from .runtime.config import CORE_REQUIRED_RAW_COLUMNS, CORE_FEATURES, SHUTTER_COLUMN, HOURS_TO_COLS
from .runtime.data import load_tool_time_bounds, load_fault_events, slice_and_truncate_labels, hours_since_previous_event, build_checkpoint_times
from .runtime.features import FeaturePreprocessor, compute_core_features_for_tool
from .runtime.model import COREEnsembleModel, FAMILIES, fit_gbdt_unweighted, wrap_fitted_model
from .logging_config import get_logger

LOGGER = get_logger(__name__)


RETRAIN_REFS = (.60, .675, .75)


def integer_cut(cut):
    # 정수 초에서 '실수 경계 미만'은 '올림한 정수 경계 미만'과 같다. 큰 시각 값의 변환 오차도 피한다.
    return int(np.ceil(cut))


def operational_checkpoints(raw, events, cut):
    start = np.ceil((float(raw.time.iloc[0]) + 24 * 3600) / 600) * 600
    cp = np.arange(start, cut, 600)
    elapsed = hours_since_previous_event(cp, events.event_time.to_numpy(dtype=float))
    return cp[np.isnan(elapsed) | (elapsed >= 1.)]


def public_config(manifest, preprocessor_names):
    """구형 등록 정보의 지문을 유지하면서 새 모델의 예측 구간도 설정에 담는다."""
    windows = manifest.get("horizons_hours", [3, 12] if "p1_3h" in manifest.get("model_files", {}) else [6, 24])
    thresholds = manifest["thresholds"]
    config = {"model_name": "cooling_early_warning", "features": manifest["features"], "fold_weights": manifest["fold_weights"],
              "family_weights": {str(w): manifest[f"fam_weights_p{i}_{w}h"] for i, w in enumerate(windows, 1)},
              "locked_trees": {str(w): manifest[f"locked_trees_p{i}_{w}h"] for i, w in enumerate(windows, 1)},
              "thresholds": [thresholds.get("thr_p1", thresholds.get("thr_p1_cal_0p8_fa_wk")),
                             thresholds.get("thr_p2", thresholds.get("thr_p2_cal_1p5_fa_wk"))],
              "preprocessors": preprocessor_names, "split_spec": manifest.get("rolling_split", {"fold_train_end": [.40, .475, .55], "calibration": [.55, .70]}),
              "alarm": {"debounce_steps": 2, "cooldown_hours": 12, "escalation": True}, "schema_version": 1}
    if windows != [6, 24]:
        config["horizons_hours"] = windows
    return config


def bundle_config(directory):
    p = Path(directory)
    m = json.loads((p / "final_ensemble_manifest.json").read_text(encoding="utf-8"))
    names = [f.name for f in sorted((p / "preprocessors").glob("*.json"))]
    if len(names) != 3:
        raise ValueError("Exactly three persisted fold preprocessors required")
    return public_config(m, names)


def bounds(data_dir):
    return load_tool_time_bounds(Path(data_dir) / "manifest.json")


def read_tool(data_dir, tool, bound, fraction, audit, label_window_hours=12):
    """장비별 허용 시각 이전 행만 읽고, 원천·고장 기록 모두 경계를 지켰는지 확인한다."""
    cut = bound[0] + fraction * (bound[1] - bound[0])
    # 정답·고장까지 남은 시간 열은 원천 입력으로 읽지 않는다.
    frame = pq.read_table(Path(data_dir) / f"{tool}.parquet", columns=list(CORE_REQUIRED_RAW_COLUMNS), filters=[("time", "<", integer_cut(cut))]).to_pandas()
    faults = pq.read_table(Path(data_dir) / "faults.parquet", columns=["time", "Tool", "fault_type"], filters=[("Tool", "=", tool), ("time", "<", integer_cut(cut))]).to_pandas()
    max_time = float(frame.time.max())
    if not max_time < cut or (len(faults) and not float(faults.time.max()) < cut):
        raise AssertionError("Raw/fault read boundary violated")
    if not frame.time.is_monotonic_increasing:
        raise ValueError("Raw telemetry not sorted")
    audit.append({"tool": tool, "read_fraction_exclusive": fraction, "cut_time": cut, "max_loaded_time": max_time,
                  "max_loaded_fault_time": float(faults.time.max()) if len(faults) else None, "rows": len(frame), "passed": True})
    etch = frame.loc[frame[SHUTTER_COLUMN] == 1, "time"].to_numpy(dtype=float)
    events = load_fault_events(tool, etching_times=etch, faults_df=faults, label_window_hours=label_window_hours)
    return frame, events


def load_preprocessors(bundle):
    return [FeaturePreprocessor.load_json(p) for p in sorted((Path(bundle) / "preprocessors").glob("*.json"))]


def subset(frame, tool_bounds, start, end, purge=72):
    """시간 구간을 자르고 기본 72시간 경계 제외 및 정답 잘라내기를 적용한다."""
    return slice_and_truncate_labels(frame, tool_bounds, start, end, purge_hours=purge, truncate_at_end=end is not None)


def prepare_operations(data_dir, active_bundle, state_dir):
    """80% 이전 기록만 읽어 운영 재생용 폴드 피처를 별도 실행 폴더에 저장한다."""
    state = FileStorageAdapter(state_dir)
    state.path("cache").mkdir(parents=True, exist_ok=True)
    tool_bounds = bounds(data_dir)
    label_window = max(map(int, bundle_config(active_bundle)["family_weights"]))
    active_pp = load_preprocessors(active_bundle)
    candidate_pp = [FeaturePreprocessor(ref_frac=r) for r in RETRAIN_REFS]
    active_frames = [[] for _ in range(3)]
    candidate_frames = [[] for _ in range(3)]
    audit, fit_audit = [], []
    LOGGER.info("prepare operations <80%%: %d tools", len(tool_bounds))
    for tool, bound in sorted(tool_bounds.items()):
        LOGGER.debug("prepare <80%% %s", tool)
        raw, events = read_tool(data_dir, tool, bound, .80, audit, label_window_hours=label_window)
        etch = raw.loc[raw[SHUTTER_COLUMN] == 1].reset_index(drop=True)
        ev = events.event_time.to_numpy(dtype=float)
        for i, ref in enumerate(RETRAIN_REFS):
            # Purge applies to every fitted statistic, not only supervised rows.
            end = bound[0] + ref * (bound[1] - bound[0]) - 72 * 3600
            end = np.nextafter(end, -np.inf)
            candidate_pp[i].fit_tool(tool, etch, ev, end)
            candidate_pp[i].fit_pm_baseline(tool, raw, end)
            fit_audit.append({"tool": tool, "fold": i + 1, "reference_end_fraction": ref, "fit_end_time": float(end),
                              "holdout_start": bound[0] + .8 * (bound[1] - bound[0]), "purge_hours": 72,
                              "reference_rows": candidate_pp[i].tool_stats[tool].n_reference_rows})
            cp_candidate = build_checkpoint_times(raw.time.to_numpy(dtype=float), ev, label_window_hours=label_window)
            frame = compute_core_features_for_tool(tool, raw, events, candidate_pp[i], checkpoint_times=cp_candidate, include_labels=True)
            candidate_frames[i].append(frame)
            # Existing production preprocessing is used unmodified.
            cp = operational_checkpoints(raw, events, bound[0] + .8 * (bound[1] - bound[0]))
            active_frame = compute_core_features_for_tool(tool, raw, events, active_pp[i], checkpoint_times=cp, include_labels=True)
            active_frames[i].append(subset(active_frame, {tool: bound}, .55, .80, purge=0))
        del raw, etch, events
        gc.collect()
    for i in range(3):
        for name, chunks in (("active_ops", active_frames[i]), ("candidate_dev", candidate_frames[i])):
            pd.concat(chunks, ignore_index=True).to_parquet(state.path(f"cache/{name}_fold{i+1}.parquet"), index=False)
        candidate_pp[i].save_json(state.path(f"candidate/preprocessors/preprocessor_fold{i+1}_ref{RETRAIN_REFS[i]:.3f}.json"))
    result = {"raw_reads": audit, "preprocessor_fits": fit_audit, "holdout_loaded": False, "tools": len(tool_bounds), "operations_include_unmatured_tail": True}
    state.write_json("fit_isolation_audit.json", result)
    return result


def extend_operations_tail(data_dir, active_bundle, state_dir):
    """Resume an interrupted preparation without repeating any fitted statistics."""
    state = FileStorageAdapter(state_dir)
    audit = state.read_json("fit_isolation_audit.json")
    if audit.get("operations_include_unmatured_tail"):
        return
    pp = load_preprocessors(active_bundle)
    label_window = max(map(int, bundle_config(active_bundle)["family_weights"]))
    additions = [[] for _ in range(3)]
    existing = [pq.read_table(state.path(f"cache/active_ops_fold{i+1}.parquet")).to_pandas() for i in range(3)]
    tail_reads = []
    LOGGER.info("resume operating tail <80%%")
    for tool, b in sorted(bounds(data_dir).items()):
        LOGGER.debug("resume operating tail <80%% %s", tool)
        raw, events = read_tool(data_dir, tool, b, .8, tail_reads, label_window_hours=label_window)
        cut = b[0] + .8 * (b[1] - b[0])
        cp = operational_checkpoints(raw, events, cut)
        for i in range(3):
            last = float(existing[i].loc[existing[i].tool == tool, "checkpoint_time"].max())
            extra = cp[cp > last]
            additions[i].append(compute_core_features_for_tool(tool, raw, events, pp[i], checkpoint_times=extra, include_labels=True))
        del raw, events
        gc.collect()
    for i in range(3):
        out = pd.concat([existing[i], *additions[i]], ignore_index=True).sort_values(["tool", "checkpoint_time"], kind="stable").reset_index(drop=True)
        out.to_parquet(state.path(f"cache/active_ops_fold{i+1}.parquet"), index=False)
    audit["operations_include_unmatured_tail"] = True
    audit["resume_tail_raw_reads"] = tail_reads
    state.write_json("fit_isolation_audit.json", audit)


def read_cached_folds(state_dir, name, data_dir, start, end, purge=72):
    """Explicit per-tool filters prevent a future cache expansion leaking rows."""
    tool_bounds = bounds(data_dir)
    frames = []
    for i in range(3):
        parts = []
        for tool, (lo, hi) in sorted(tool_bounds.items()):
            cut = lo + (end if end is not None else 1.) * (hi - lo)
            f = pq.read_table(Path(state_dir) / f"cache/{name}_fold{i+1}.parquet", filters=[("tool", "=", tool), ("checkpoint_time", "<", integer_cut(cut))]).to_pandas()
            parts.append(subset(f, {tool: (lo, hi)}, start, end, purge))
        frames.append(pd.concat(parts, ignore_index=True))
    alignment_check(frames)
    return frames


def alignment_check(frames):
    """폴드별 행·장비·시각·정답 정렬이 같은지 확인한 뒤 예측을 결합한다."""
    cols = ["tool", "checkpoint_time"] + [c for c in HOURS_TO_COLS if c in frames[0]]
    for f in frames[1:]:
        if not frames[0][cols].equals(f[cols]):
            raise AssertionError("Fold row/label alignment mismatch")
    return True


def predict(bundle, folds):
    alignment_check(folds)
    model = COREEnsembleModel.load(bundle)
    result = model.predict_proba(folds)
    if not all(np.isfinite(v).all() for v in result.values()) or not all(((result[k] >= 0) & (result[k] <= 1)).all() for k in ("p1_prob", "p2_prob")):
        raise ValueError("Probability or logit quality failure")
    return result


def train_expanded(data_dir, active_bundle, state_dir):
    """확장 후보를 각 폴드의 과거 구간으로 학습한다. 활성 동결 모델은 덮어쓰지 않는다."""
    state = FileStorageAdapter(state_dir)
    original = COREEnsembleModel.load(active_bundle)
    models = {w: {family: [] for family in FAMILIES} for w in original.horizons}
    rows = []
    for i, ref in enumerate(RETRAIN_REFS):
        # 정답도 해당 폴드의 종료 시각에서 자른다. 이후 고장을 학습에 끌어오지 않는다.
        parts = []
        for tool, b in sorted(bounds(data_dir).items()):
            cut = b[0] + ref * (b[1] - b[0])
            f = pq.read_table(state.path(f"cache/candidate_dev_fold{i+1}.parquet"), filters=[("tool", "=", tool), ("checkpoint_time", "<", integer_cut(cut))]).to_pandas()
            parts.append(subset(f, {tool: b}, 0., ref))
        train = pd.concat(parts, ignore_index=True)
        if train.empty:
            raise ValueError("Empty expanding training fold")
        for w in original.horizons:
            for family in FAMILIES:
                trees = int(original.locked_trees_by_w[w][family])
                LOGGER.info("fit fold=%d horizon=%s family=%s trees=%d rows=%d", i + 1, w, family, trees, len(train))
                fitted = fit_gbdt_unweighted(family, train, None, window_hours=w, seed=42, fixed_trees=trees)
                models[w][family].append(wrap_fitted_model(family, fitted))
        per_tool = []
        for tool, group in train.groupby("tool", sort=False):
            lo, hi = bounds(data_dir)[str(tool)]
            end = lo + ref * (hi - lo)
            max_train = float(group.checkpoint_time.max())
            if not max_train <= end - 72 * 3600 or not max_train < lo + .75 * (hi - lo):
                raise AssertionError("Training checkpoint crosses its purged boundary")
            per_tool.append({"tool": str(tool), "max_train_time": max_train, "fold_end_time": end, "passed": True})
        rows.append({"fold": i+1, "reference_fraction": ref, "rows_before_native_sampling": len(train), "no_early_stopping": True, "per_tool_boundaries": per_tool})
        del train
        gc.collect()
    candidate = COREEnsembleModel(features=list(CORE_FEATURES), models_by_w=models, fam_weights_by_w=original.fam_weights_by_w,
                                  fold_weights=original.fold_weights, locked_trees_by_w=original.locked_trees_by_w,
                                  model_name="cooling_early_warning", thr_p1=original.thr_p1, thr_p2=original.thr_p2)
    path = state.path("candidate")
    candidate.save(path)
    manifest = json.loads((path / "final_ensemble_manifest.json").read_text(encoding="utf-8"))
    manifest["folds"] = [[f"fold{i+1}", r, None] for i, r in enumerate(RETRAIN_REFS)]
    manifest["rolling_split"] = {"fold_train_end": list(RETRAIN_REFS), "purge_hours": 72, "calibration": [.75, .80], "future_evaluation": [.80, 1.], "tree_count_selection": "Frozen production counts; no search or outer early stopping"}
    # Remove inherited descriptive fields whose old split boundaries are stale.
    for key in ("cal_start_frac", "cal_end_frac", "test_start_frac", "stage2_status"):
        manifest.pop(key, None)
    state.write_json("candidate/final_ensemble_manifest.json", manifest)
    state.write_json("training_report.json", {"native_models": 18, "folds": rows, "families": list(FAMILIES), "holdout_used": False})
    return path


def set_thresholds(bundle, thresholds):
    bundle = Path(bundle)
    store = FileStorageAdapter(bundle)
    manifest = store.read_json("final_ensemble_manifest.json")
    manifest["model_name"] = "cooling_early_warning"
    manifest["thresholds"]["thr_p1"] = float(thresholds[0])
    manifest["thresholds"]["thr_p1_cal_0p8_fa_wk"] = float(thresholds[0])
    manifest["thresholds"]["thr_p2"] = float(thresholds[1])
    manifest["thresholds"]["thr_p2_cal_1p5_fa_wk"] = float(thresholds[1])
    config = public_config(manifest, [p.name for p in sorted((bundle / "preprocessors").glob("*.json"))])
    manifest["config_fingerprint"] = fingerprint(config)
    store.write_json("final_ensemble_manifest.json", manifest)
    return config


def prepare_future(data_dir, bundles, state_dir):
    """후보 파일을 동결 기록과 대조한 뒤 미래 평가를 준비한다. 이 구간에서 다시 학습하지 않는다."""
    state = FileStorageAdapter(state_dir)
    freeze = state.read_json("freeze_before_future.json")
    for name, bundle in bundles.items():
        if tree_sha(bundle) != freeze["artifacts"][name]:
            raise ValueError("Frozen model was altered before future evaluation")
    pp = {name: load_preprocessors(bundle) for name, bundle in bundles.items()}
    windows = {name: max(map(int, bundle_config(bundle)["family_weights"])) for name, bundle in bundles.items()}
    frames = {name: [[] for _ in range(3)] for name in bundles}
    audit = []
    LOGGER.info("shadow future: %s", ", ".join(bundles))
    for tool, b in sorted(bounds(data_dir).items()):
        LOGGER.debug("shadow future %s", tool)
        raw, events = read_tool(data_dir, tool, b, 1., audit, label_window_hours=max(windows.values()))
        for name in bundles:
            for i in range(3):
                cp = build_checkpoint_times(raw.time.to_numpy(dtype=float), events.event_time.to_numpy(dtype=float), label_window_hours=windows[name])
                frame = compute_core_features_for_tool(tool, raw, events, pp[name][i], checkpoint_times=cp, include_labels=True)
                frames[name][i].append(subset(frame, {tool: b}, .8, None, purge=0))
        del raw, events
        gc.collect()
    for name in bundles:
        frames[name] = [pd.concat(parts, ignore_index=True) for parts in frames[name]]
        alignment_check(frames[name])
        for i, frame in enumerate(frames[name]):
            frame.to_parquet(state.path(f"cache/future_{name}_fold{i+1}.parquet"), index=False)
    state.write_json("future_read_audit.json", {"freeze_sha256": fingerprint(freeze), "raw_reads": audit, "purpose": "evaluation_only_after_freeze"})
    return frames
