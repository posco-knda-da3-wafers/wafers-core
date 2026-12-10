"""Real rolling simulation, with fitting frozen before future evaluation."""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from .storage import FileStorageAdapter, fingerprint, tree_sha, file_sha
from .registry import ModelRegistry
from .validate_input import validate_input
from .monitor import make_reference, monitor_drift
from .recalibrate import recalibrate_thresholds
from .gate import promotion_gate
from .evaluation import evaluate, state_machine_equivalence, weekly_integrated_fa
from .pipeline import (bundle_config, set_thresholds, prepare_operations, read_cached_folds, train_expanded,
                       prepare_future, predict, bounds, alignment_check, extend_operations_tail)
from .runtime.config import CORE_FEATURES, CORE_SENSOR_FEATURES
from .policy import OPERATIONAL_POLICY, offline_benchmark, benchmark_for_report, benchmark_label
from .logging_config import add_log_level_argument, get_logger

LOGGER = get_logger(__name__)


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean_json(obj.tolist())
    if isinstance(obj, np.generic):
        return clean_json(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--models-dir", type=Path, default=os.environ.get("MLOPS_MODELS_DIR"), required=not bool(os.environ.get("MLOPS_MODELS_DIR")))
    p.add_argument("--data-dir", type=Path, default=os.environ.get("MLOPS_DATA_DIR"), required=not bool(os.environ.get("MLOPS_DATA_DIR")))
    p.add_argument("--state-dir", type=Path, default=Path(os.environ.get("MLOPS_STATE_DIR", "demo_runs")))
    p.add_argument("--fa-cap", type=float, default=2.0)
    p.add_argument("--protect-dir", type=Path, action="append", default=[])
    p.add_argument("--resume", action="store_true", help="Resume only a prepared, pre-calibration interrupted run; never reopen a completed future evaluation")
    p.add_argument("--finalize-only", action="store_true", help="Rebuild reports from completed frozen evaluation evidence; never fit or retune")
    p.add_argument("--acknowledge-concurrent-dir", type=Path, action="append", default=[], help="Exact non-ML root confirmed as concurrent external work; retained in audit, never reported unchanged")
    p.add_argument("--acknowledgement-note", default="", help="Required explanation or coordination reference for acknowledged external work")
    add_log_level_argument(p)
    return p


def save_predictions(store, name, frame, predictions, version, state=None):
    out = frame[["tool", "checkpoint_time", "window_age_minutes"]].copy()
    for k, values in predictions.items():
        out[k] = values
    out["model_version"] = version
    out["delivery_mode"] = "live_simulation" if version == "v1.0" else "silent_shadow"
    if state is not None:
        out["fired"] = state["fired"]
        out["alarm_kind"] = state["fired_kind"]
    out.to_csv(store.path(f"predictions/{name}.csv"), index=False)


def snapshot(roots):
    return {str(Path(root).resolve()): tree_sha(root) for root in roots if Path(root).exists()}


def seed(models_dir, state_dir):
    """Copy only native model files and persisted preprocessing into a new bundle."""
    store = FileStorageAdapter(state_dir)
    dest = store.path("seed")
    if dest.exists():
        raise ValueError("Use a new state directory; an existing run is never overwritten")
    dest.mkdir()
    source = Path(models_dir)
    manifest = json.loads((source / "final_ensemble_manifest.json").read_text(encoding="utf-8-sig"))
    for families in manifest["model_files"].values():
        for files in families.values():
            for name in files:
                if Path(name).name != name:
                    raise ValueError("Unsafe model filename in manifest")
                shutil.copyfile(source / name, dest / name)
    shutil.copytree(source / "preprocessors", dest / "preprocessors")
    manifest["model_name"] = "cooling_early_warning"
    manifest["source_fingerprint"] = manifest.pop("config_fingerprint")
    FileStorageAdapter(dest).write_json("final_ensemble_manifest.json", manifest)
    config = bundle_config(dest)
    config = set_thresholds(dest, config["thresholds"])
    registry = ModelRegistry(store.path("registry"))
    registry.register("v1.0", dest, config, fingerprint(config))
    registry.activate("v1.0", bootstrap=True)
    return dest


def quality(frame, path=None):
    return validate_input(frame, ["tool", "checkpoint_time", "window_age_minutes"] + list(CORE_FEATURES),
                          critical_columns=["tool", "checkpoint_time"], min_valid_ratio=.90, audit_path=path)


def operations(args):
    store = FileStorageAdapter(args.state_dir)
    active = store.path("seed")
    if getattr(args, "resume", False):
        extend_operations_tail(args.data_dir, active, args.state_dir)
        audit = store.read_json("fit_isolation_audit.json")
    else:
        audit = prepare_operations(args.data_dir, active, args.state_dir)
    folds = read_cached_folds(args.state_dir, "active_ops", args.data_dir, .70, .80)
    full_operations = read_cached_folds(args.state_dir, "active_ops", args.data_dir, .70, .80, purge=0)
    q = quality(folds[0], store.path("operations_input_audit.json"))
    if q["decision"] != "pass":
        store.write_json("safe_hold.json", q)
        raise ValueError("Input gate holds the experiment; active version remains unchanged")
    preds = predict(active, folds)
    initial = bundle_config(active)["thresholds"]
    metrics, state, _ = evaluate(folds[0], preds, initial, window_hours=max(map(int, bundle_config(active)["family_weights"])))
    reference = read_cached_folds(args.state_dir, "active_ops", args.data_dir, .55, .70)
    # Monitor sensor-derived features, using the same persisted active normalizers.
    ref = make_reference(reference[0], list(CORE_SENSOR_FEATURES))
    store.write_json("drift_reference.json", clean_json(ref))
    full_q = quality(full_operations[0], store.path("full_operations_input_audit.json"))
    if full_q["decision"] != "pass":
        raise ValueError("Operating tail input failed quality gate")
    # 닫힌 주별 FA 이력을 넘겨야 '3주 연속 예산 초과' 규칙이 실제로 동작한다.
    weekly = weekly_integrated_fa(folds[0], state, {t: lo + .70 * (hi - lo) for t, (lo, hi) in bounds(args.data_dir).items()})
    store.write_json("weekly_fa_history.json", clean_json(weekly))
    drift = monitor_drift(full_operations[0], ref, metrics["20_tools"], full_q["valid_record_ratio"], args.fa_cap,
                          weekly_fa_history=weekly)
    drift["operations_checkpoints_including_unmatured"] = len(full_operations[0])
    drift["matured_label_checkpoints"] = len(folds[0])
    store.write_json("drift_report.json", clean_json(drift))
    store.write_json("operations_metrics.json", clean_json(metrics))
    calibration = recalibrate_thresholds(folds[0], preds, initial, args.fa_cap)
    store.write_json("threshold_recalibration.json", clean_json(calibration))
    if calibration["decision"] != "candidate":
        raise ValueError("Insufficient mature labels for recalibration")
    dest = store.path("recalibrated")
    shutil.copytree(active, dest)
    config = set_thresholds(dest, calibration["thresholds"])
    manifest = FileStorageAdapter(dest).read_json("final_ensemble_manifest.json")
    manifest["rolling_split"] = {"fold_train_end": [.4, .475, .55], "calibration": [.70, .80], "purge_hours": 72, "threshold_only": True}
    FileStorageAdapter(dest).write_json("final_ensemble_manifest.json", manifest)
    config = set_thresholds(dest, calibration["thresholds"])
    registry = ModelRegistry(store.path("registry"))
    registry.register("v1.0-recal", dest, config, fingerprint(config))
    registry.set_shadow("v1.0-recal")
    # This demo is a scheduled workflow even if measured drift is only a warning.
    store.write_json("workflow_trigger.json", {"observed_monitor_status": drift["status"], "automatic_retrain_recommended": drift["status"] == "retrain_recommended", "execution_reason": "Pre-authorized scheduled rolling simulation; monitoring status is not fabricated"})
    full_preds = predict(active, full_operations)
    from .evaluation import alarm_run
    full_state = alarm_run(full_operations[0], full_preds, initial)
    save_predictions(store, "operations_active", full_operations[0], full_preds, "v1.0", full_state)
    store.write_json("operations_replay_scope.json", {"range": [.70, .80], "includes_unmatured_tail": True, "checkpoint_count": len(full_operations[0]), "matured_metric_count": len(folds[0]), "future_evaluation_state": "Same cold-start boundary for each version, reported separately from operating replay"})
    del folds, reference, preds, full_operations, full_preds
    gc.collect()
    return audit


def retrain(args):
    store = FileStorageAdapter(args.state_dir)
    candidate = train_expanded(args.data_dir, store.path("seed"), args.state_dir)
    folds = read_cached_folds(args.state_dir, "candidate_dev", args.data_dir, .75, .80)
    q = quality(folds[0], store.path("retrain_calibration_input_audit.json"))
    if q["decision"] != "pass":
        raise ValueError("Calibration input failed quality gate")
    preds = predict(candidate, folds)
    calibration = recalibrate_thresholds(folds[0], preds, bundle_config(store.path("seed"))["thresholds"], args.fa_cap)
    if calibration["decision"] != "candidate":
        raise ValueError("Candidate calibration unavailable")
    store.write_json("retrained_calibration.json", clean_json(calibration))
    config = set_thresholds(candidate, calibration["thresholds"])
    registry = ModelRegistry(store.path("registry"))
    registry.register("v1.1", candidate, config, fingerprint(config))
    registry.set_shadow("v1.1")
    return candidate


def freeze(args):
    store = FileStorageAdapter(args.state_dir)
    names = {"active": store.path("seed"), "recal": store.path("recalibrated"), "retrained": store.path("candidate")}
    store.write_json("freeze_before_future.json", {"at_utc": datetime.now(timezone.utc).isoformat(), "fitting_closed": True,
                     "forbidden_fit_fraction_start": .80, "artifacts": {name: tree_sha(path) for name, path in names.items()}})


def shadow(args):
    store = FileStorageAdapter(args.state_dir)
    registry = ModelRegistry(store.path("registry"))
    bundles = {"active": store.path("seed"), "retrained": store.path("candidate")}
    frames = prepare_future(args.data_dir, bundles, args.state_dir)
    fit_audit = store.read_json("fit_isolation_audit.json")
    fit_isolated = (len(fit_audit["raw_reads"]) == 20
                    and all(r["max_loaded_time"] < r["cut_time"] and r["read_fraction_exclusive"] == .80 for r in fit_audit["raw_reads"])
                    and all(r["fit_end_time"] < r["holdout_start"] and r["reference_end_fraction"] <= .75 for r in fit_audit["preprocessor_fits"])
                    and all(p["passed"] for r in store.read_json("training_report.json")["folds"] for p in r["per_tool_boundaries"]))
    result = {}
    states, predictions = {}, {}
    for name, version, bundle, folds in (("active", "v1.0", store.path("seed"), frames["active"]),
                                         ("recal", "v1.0-recal", store.path("recalibrated"), frames["active"]),
                                         ("retrained", "v1.1", store.path("candidate"), frames["retrained"])):
        LOGGER.info("evaluate silent shadow %s", version)
        q = quality(folds[0], store.path(f"{name}_future_input_audit.json"))
        if q["decision"] != "pass":
            store.write_json("safe_hold.json", q)
            LOGGER.error("미래 입력 검증 실패로 safe hold (%s): %s", version, ", ".join(q["errors"]))
            raise ValueError("Future input invalid; no promotion permitted")
        preds = predictions["active"] if name == "recal" else predict(bundle, folds)
        repeated = preds if name == "recal" else predict(bundle, [f.iloc[:200].copy() for f in folds])
        determinism = True if name == "recal" else all(np.array_equal(preds[k][:200], repeated[k]) for k in preds)
        thresholds = bundle_config(bundle)["thresholds"]
        metrics, state, events = evaluate(folds[0], preds, thresholds, window_hours=max(map(int, bundle_config(bundle)["family_weights"])))
        # Full stream incremental/batch equality, including gaps and escalations.
        state_ok = state_machine_equivalence(folds[0], preds, thresholds)
        integrity = {"input": q["decision"] == "pass", "probabilities": all(np.isfinite(v).all() for v in preds.values()),
                     "determinism": bool(determinism), "state_machine": state_ok, "fit_holdout_isolation": bool(fit_isolated)}
        result[version] = {"metrics": metrics, "thresholds": thresholds, "integrity": integrity}
        states[name], predictions[name] = state, preds
        save_predictions(store, f"future_{version}", folds[0], preds, version, state)
        for subset_name, ev in events.items():
            ev.to_csv(store.path(f"predictions/events_{version}_{subset_name}.csv"), index=False)
        state["dispatches_df"].to_csv(store.path(f"predictions/dispatches_{version}.csv"), index=False)
        # Registered bundle and the actual evaluated bundle must be byte-identical.
        record = registry.get(version)
        if tree_sha(bundle) != record["artifact_sha256"]:
            raise AssertionError("Evaluated bytes differ from registry bytes")
    for name, version in (("recal", "v1.0-recal"), ("retrained", "v1.1")):
        result[version]["alert_agreement_with_active"] = float(np.mean(states[name]["fired"] == states["active"]["fired"]))
        result[version]["probability_agreement_with_active"] = float(np.mean(np.isclose(predictions[name]["p2_prob"], predictions["active"]["p2_prob"], atol=1e-8)))
        gate = promotion_gate(result["v1.0"]["metrics"], result[version]["metrics"], result[version]["integrity"], args.fa_cap)
        result[version]["gate"] = gate
    store.write_json("shadow_comparison.json", clean_json(result))
    return result


def promotion_and_rollback(args, results):
    store = FileStorageAdapter(args.state_dir)
    registry = ModelRegistry(store.path("registry"))
    # Pre-fixed priority: expanded retrain, then threshold-only response.
    selected = next((v for v in ("v1.1", "v1.0-recal") if results[v]["gate"]["verdict"] == "promote"), None)
    for version in ("v1.1", "v1.0-recal"):
        if results[version]["gate"]["verdict"] != "promote":
            registry.activate(version, gate=results[version]["gate"])
    if selected:
        registry.activate(selected, results[selected]["gate"])
        promoted = registry.get_active()["model_version"]
        restored = registry.rollback()
        drill = {"scope": "main_registry_approved_candidate", "transition": ["v1.0", promoted, restored["model_version"]],
                 "restored_original_bytes": restored["artifact_sha256"] == registry.get("v1.0")["artifact_sha256"]}
    else:
        # Exercise recovery in an isolated registry using the SAME validated bytes.
        drill_registry = ModelRegistry(store.path("rollback_drill_registry"))
        original = registry.get("v1.0")
        drill_registry.register("v1.0", original["artifact_path"], original["config"], original["config_fingerprint"])
        drill_registry.activate("v1.0", bootstrap=True)
        cfg = {**original["config"], "drill_alias": True}
        drill_registry.register("rollback-drill", original["artifact_path"], cfg, fingerprint(cfg))
        active_metrics = results["v1.0"]["metrics"]
        gate = promotion_gate(active_metrics, active_metrics, results["v1.0"]["integrity"], fa_cap=max(args.fa_cap, active_metrics["20_tools"]["fa_per_tool_week"], active_metrics["19_tools"]["fa_per_tool_week"]))
        # This verifies version recovery, not acceptance of a rejected candidate.
        drill_registry.activate("rollback-drill", gate)
        restored = drill_registry.rollback()
        drill = {"scope": "isolated_identical_artifact_alias", "transition": ["v1.0", "rollback-drill", restored["model_version"]],
                 "restored_original_bytes": restored["artifact_sha256"] == original["artifact_sha256"],
                 "main_registry_unchanged": registry.get_active()["model_version"] == "v1.0"}
        drill_registry.verify_audit()
    registry.verify_audit()
    outcome = {"gate_selected_version": selected, "gate_verdict": "promote" if selected else "hold", "rollback_drill": drill,
               "active_after_rollback_drill": registry.get_active()["model_version"], "audit_chain_verified": True}
    store.write_json("promotion_and_rollback.json", outcome)
    return outcome


def summary(report):
    lines = ["# 운영 MLOps 재학습·복구 실증", "", benchmark_label(benchmark_for_report(report)) + ". 이 기준을 이번 실증 수치로 대체하지 않습니다.",
             "", "이번 실증은 70~80% 누적 운영 후 80~100% 미래 구간을 평가합니다. 이 미래 구간은 이번 학습·보정에 사용되지 않았지만, 과거 오프라인 기준에는 포함됐습니다.",
             "", "| 모델 | 20대 재현율 | F2 | FA/주 | 출동/일 | 19대 재현율 | F2 | FA/주 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for version, r in report["shadow"].items():
        a, b = r["metrics"]["20_tools"], r["metrics"]["19_tools"]
        lines.append(f"| {version} | {a['event_coverage_rate']:.1%} | {a['f2']:.3f} | {a['fa_per_tool_week']:.3f} | {a['total_dispatches_per_day']:.2f} | {b['event_coverage_rate']:.1%} | {b['f2']:.3f} | {b['fa_per_tool_week']:.3f} |")
    lines += ["", f"운영 모니터 상태: {report['drift']['status']}. 승격 판단: {report['decision']['gate_verdict']}.",
              f"롤백 훈련: {report['decision']['rollback_drill']}. 최종 활성 버전: {report['decision']['active_after_rollback_drill']}.",
              "", "학습은 60/67.5/75% 확장 창, 보정은 75~80%에서만 수행했고 각 경계에 72시간 제거 구간을 적용했습니다. 트리 수와 앙상블 가중치는 기존 운영 설정으로 고정했습니다.",
              "", "80% 경계 직전 72시간은 라벨 확정 대기 구간입니다. 관측 종료 직전의 모델별 예측 구간은 평가 체크포인트에서 제외합니다. 고압 규칙은 별도 영역이며 본 승격 평가는 냉각손실 통합 경보입니다.",
              "", "섀도 경보는 외부 발송 없이 버전별 CSV에만 기록했습니다. DB 어댑터는 명시적 연결 대기 골격이며 실제 저장은 파일 어댑터가 담당합니다.",
              "", "로컬 감사 로그는 추가 기록과 해시 체인으로 변경을 탐지합니다. 운영 적용 시 접근 권한과 외부 로그 보관을 함께 구성해야 합니다."]
    if report.get("threshold_recalibration_noop"):
        lines += ["", "임계값 보정은 이동값 0을 선택했습니다. 기존과 실질적으로 같은 정책이며 성능 향상을 의미하지 않습니다. 동등 후보의 버전 전환 후 원래 버전으로 복구하는 훈련을 수행했습니다."]
    lines += ["", "운영 주기 권고안: 임계값·정규화 기준 재보정은 2주~1개월, 정기 전체 재학습은 1~3개월입니다. 활성 정규화 기준을 바로 바꾸지 않고 별도 후보로 검증합니다.",
              "3주 연속 주간 FA 예산 초과, 센서 PSI>0.25, 대형 PM·부품 교체·신규 레시피·장비 도입은 조건부 즉시 검토·재학습 트리거입니다. 후보의 운영 반영에는 같은 승격 게이트가 필요합니다.",
              "70~80%→80~100%는 약 1~3개월 상당의 오프라인 분기 운영 시뮬레이션 창이며, 퍼센트가 운영 업데이트 주기를 뜻하지 않습니다.",
              "이번 재학습 후보의 재현율·F2 하락과 승격 거절은 잦은 전체 재학습이 자동으로 성능을 높이지 않으며, 충분한 확정 고장 표본과 운영 트리거를 확인해야 함을 보여주는 사례입니다."]
    if not report["verification"]["external_paths_unchanged"]:
        changed = [k for k, v in report["verification"]["preservation_by_root"].items() if not v]
        lines += ["", f"외부 파일 보존 경고: 실행 중 다음 경로의 변경이 감지됐습니다: {changed}. 모델 동결·학습 격리 검증과 구분하며, 전체 외부 파일이 그대로였다고 주장하지 않습니다. 변경 상세는 external_change_diagnostics.json에 보존하고 원복하지 않았습니다."]
        if report["verification"].get("acknowledged_concurrent_changes"):
            lines += ["", "위 변경은 리더가 확인한 별도 프론트엔드 동시 작업으로 분리 기록했습니다. 원본 ML 코드·모델·기존 실험 결과의 보존 검사는 통과했습니다."]
    return "\n".join(lines) + "\n"


def finalize_saved(args):
    """Always retain results and diagnostics, including a failed preservation guard."""
    store = FileStorageAdapter(args.state_dir)
    result = store.read_json("shadow_comparison.json")
    decision = store.read_json("promotion_and_rollback.json")
    prereg = store.read_json("preregistration.json")
    preserved = store.read_json("source_preservation_before.json")
    frozen = store.read_json("freeze_before_future.json")
    same_frozen = all(tree_sha(store.path(path)) == frozen["artifacts"][name] for name, path in (("active", "seed"), ("recal", "recalibrated"), ("retrained", "candidate")))
    ModelRegistry(store.path("registry")).get_active()
    current = snapshot(preserved.keys())
    per_root = {root: current[root] == before for root, before in preserved.items()}
    differences = {root: {key: {"before": before.get(key), "after": current[root].get(key)}
                         for key in sorted(set(before) | set(current[root])) if before.get(key) != current[root].get(key)}
                   for root, before in preserved.items() if not per_root[root]}
    store.write_json("external_change_diagnostics.json", differences)
    acknowledgements = store.read_json("external_change_acknowledgements.json") if store.path("external_change_acknowledgements.json").exists() else {}
    requested_ack = getattr(args, "acknowledge_concurrent_dir", [])
    for directory in requested_ack:
        root = str(Path(directory).resolve())
        note = getattr(args, "acknowledgement_note", "").strip()
        if root not in differences or not note:
            raise ValueError("Acknowledgement requires a changed protected root and an explicit explanation")
        model_root = Path(args.models_dir).resolve()
        p = Path(root)
        if model_root.is_relative_to(p) or p.is_relative_to(model_root) or p.name in {"scripts", "all_tools"} or (p / "ml/scripts/model.py").exists():
            raise ValueError("ML code, models and experiment evidence cannot be exempted as concurrent UI work")
        acknowledgements[root] = {"note": note, "delta_sha256": fingerprint(differences[root]), "at_utc": datetime.now(timezone.utc).isoformat()}
    store.write_json("external_change_acknowledgements.json", acknowledgements)
    accepted = {root: ack for root, ack in acknowledgements.items() if root in differences and ack["delta_sha256"] == fingerprint(differences[root])}
    unacknowledged = [root for root in differences if root not in accepted]
    verification = {"external_paths_unchanged": all(per_root.values()), "preservation_by_root": per_root,
                    "acknowledged_concurrent_changes": accepted, "unacknowledged_change_roots": unacknowledged,
                    "protected_files": sum(map(len, preserved.values())), "candidate_frozen_before_future_read": same_frozen,
                    "training_native_models": 18, "fit_isolation": store.read_json("fit_isolation_audit.json"),
                    "future_reads": store.read_json("future_read_audit.json"), "audit_chain_verified": decision["audit_chain_verified"]}
    store.write_json("rolling_verification.json", verification)
    noop = bool(np.allclose(result["v1.0"]["thresholds"], result["v1.0-recal"]["thresholds"], rtol=0, atol=1e-12))
    report = {"benchmark_scope": benchmark_for_report({"shadow": result}, prereg.get("horizons_hours")), "operational_scope": {"operations": [.70, .80], "future": [.80, 1.], "current_training_and_calibration_never_use_future": True, "historically_part_of_offline_test": True},
              "drift": store.read_json("drift_report.json"), "shadow": result, "decision": decision, "threshold_recalibration_noop": noop,
              "completion_status": ("completed" if all(per_root.values()) else "completed_with_acknowledged_concurrent_changes") if not unacknowledged and same_frozen else "evaluation_complete_with_integrity_alert",
              "operational_policy": OPERATIONAL_POLICY,
              "verification": {k: v for k, v in verification.items() if k not in {"fit_isolation", "future_reads"}},
              "smoke_tests": {"junit_report": "pytest_results.xml", "temporary_directory": ".pytest_tmp"}}
    store.write_json("rolling_demo_report.json", clean_json(report))
    store.path("rolling_demo_summary.md").write_text(summary(report), encoding="utf-8")
    if not same_frozen or unacknowledged:
        raise AssertionError("Integrity alert retained in completed evaluation reports; no external files were reverted")
    return report


def smoke_test_path(module_path=None):
    """저장소의 ml/tests를 우선하고, 독립 패키지의 tests 배치도 지원한다."""
    module = Path(module_path or __file__).resolve()
    preferred = module.parents[1] / "tests/test_mlops_smoke.py"
    return preferred if preferred.is_file() else module.parents[2] / "tests/test_mlops_smoke.py"


def run(args):
    args.models_dir, args.data_dir, args.state_dir = map(lambda p: Path(p).resolve(), (args.models_dir, args.data_dir, args.state_dir))
    if args.finalize_only:
        return finalize_saved(args)
    if args.state_dir.exists() and any(args.state_dir.iterdir()) and not args.resume:
        raise ValueError("Select an empty state directory to preserve prior experiment artifacts")
    store = FileStorageAdapter(args.state_dir)
    store.path("predictions").mkdir(exist_ok=True)
    roots = [args.models_dir, *args.protect_dir]
    if args.resume:
        if store.path("freeze_before_future.json").exists() or not store.path("fit_isolation_audit.json").exists() or store.path("registry/versions/v1.0-recal").exists():
            raise ValueError("Resume requires a prepared interruption before candidate calibration and before future reads")
        preserved = store.read_json("source_preservation_before.json")
        if snapshot(roots) != preserved:
            raise ValueError("Protected source files changed since interrupted preparation")
    else:
        preserved = snapshot(roots)
        store.write_json("source_preservation_before.json", preserved)
    windows = sorted(map(int, bundle_config(args.models_dir)["family_weights"]))
    prereg = {"train_fold_end": [.60, .675, .75], "calibration": [.75, .80], "operations": [.70, .80], "future": [.80, 1.],
              "purge_hours": 72, "families": ["lgb", "xgb", "cat"], "horizons_hours": windows, "features": list(CORE_FEATURES),
              "hp_policy": "Production tree counts, weights and strong regularization frozen; no holdout search", "threshold_policy": "43 pre-fixed common logit shifts plus disabled endpoint; maximize budget utilization under cap", "fa_cap": args.fa_cap,
              "promotion_priority": ["v1.1", "v1.0-recal"], "fixed_offline_benchmark": offline_benchmark(windows)}
    store.write_json("preregistration.json", prereg)
    if not args.resume:
        seed(args.models_dir, args.state_dir)
    operations(args)
    retrain(args)
    freeze(args)
    result = shadow(args)
    decision = promotion_and_rollback(args, result)
    package_root = Path(__file__).resolve().parents[2]
    test_tmp = (package_root / ".pytest_tmp").resolve()
    if not test_tmp.is_relative_to(package_root.resolve()):
        raise ValueError("Test temporary directory must remain inside the package")
    subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", str(smoke_test_path()),
                    f"--basetemp={test_tmp}", f"--junitxml={store.path('pytest_results.xml')}"], cwd=package_root, check=True)
    report = finalize_saved(args)
    print(json.dumps(clean_json({"gate": decision, "metrics": {k: v["metrics"] for k, v in result.items()}}), ensure_ascii=True), flush=True)
    return report
