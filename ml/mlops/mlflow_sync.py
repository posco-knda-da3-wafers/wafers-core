"""로컬 레지스트리를 읽기 전용으로 참조해 MLflow 비교 화면에 복사하는 선택 기능.

지표·설정·모델 번들을 별도 저장소에 미러링하며 원본의 활성 버전은 바꾸지 않는다.
MLflow 설치와 실행은 선택 사항이고 API 전용 Docker 이미지의 의존성에는 포함하지 않는다.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
from typing import Any

from .registry import ModelRegistry
from .storage import fingerprint
from .policy import benchmark_for_report, benchmark_label

DEFAULT_EXPERIMENT = "wafers-cooling-loss-mlops"
DEFAULT_REGISTERED_MODEL = "wafers-cooling-loss-18f"

METRIC_KEYS_20 = {
    "event_coverage_rate": "eval_20_recall",
    "f2": "eval_20_f2",
    "fa_per_tool_week": "eval_20_fa_per_week",
    "dispatch_hit_rate": "eval_20_precision",
    "f1": "eval_20_f1",
    "pr_auc": "eval_20_pr_auc",
    "roc_auc": "eval_20_roc_auc",
    "total_dispatches_per_day": "eval_20_dispatches_per_day",
    "missed": "eval_20_missed",
    "median_lead_hours": "eval_20_median_lead_hours",
    "onset_coverage_rate": "eval_20_onset_recall",
}

METRIC_KEYS_19 = {
    "event_coverage_rate": "eval_19_recall",
    "f2": "eval_19_f2",
    "fa_per_tool_week": "eval_19_fa_per_week",
    "dispatch_hit_rate": "eval_19_precision",
    "total_dispatches_per_day": "eval_19_dispatches_per_day",
    "missed": "eval_19_missed",
    "pr_auc": "eval_19_pr_auc",
}


def _import_mlflow():
    # 선택 기능을 실행할 때만 가져온다. 미설치 상태에서도 기본 MLOps 모듈은 사용할 수 있다.
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError as error:
        raise RuntimeError(
            "mlflow가 설치되어 있지 않습니다. `pip install -r ml/mlops/requirements-mlflow.txt` 후 다시 실행하세요."
        ) from error
    return mlflow, MlflowClient


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def tracking_uri_for(mlflow_dir: Path | str) -> str:
    root = Path(mlflow_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    db_path = root / "mlflow.db"
    return f"sqlite:///{db_path.as_posix()}"


def artifact_root_for(mlflow_dir: Path | str) -> str:
    artifacts = (Path(mlflow_dir).resolve() / "artifacts")
    artifacts.mkdir(parents=True, exist_ok=True)
    return artifacts.as_uri()


def _read_json_optional(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _version_note(version: str, status: str, gate_verdict: str, metrics_20: dict[str, Any], metrics_19: dict[str, Any],
                  benchmark=None, recalibration_noop=None) -> str:
    if version == "v1.0":
        role = "기준 모델 (동결 18피처 3-GBDT × 3폴드)"
    elif version == "v1.0-recal":
        detail = ("기존과 같은 임계값 · 개선 입증 아님" if recalibration_noop is True else
                  "임계값 재보정 적용" if recalibration_noop is False else "동일 임계값 여부 확인 필요")
        role = f"임계값 재보정 후보 ({detail})"
    elif version == "v1.1":
        role = "확장 재학습 후보 (4대 승격 게이트로 판단)"
    else:
        role = "등록 모델 버전"
    rec20 = _finite(metrics_20.get("event_coverage_rate"))
    f2_20 = _finite(metrics_20.get("f2"))
    fa20 = _finite(metrics_20.get("fa_per_tool_week"))
    rec19 = _finite(metrics_19.get("event_coverage_rate"))
    f2_19 = _finite(metrics_19.get("f2"))
    fa19 = _finite(metrics_19.get("fa_per_tool_week"))
    lines = [
        f"### {version} — {role}",
        f"- 레지스트리 상태: `{status}` · 승격 게이트 판정: `{gate_verdict}`",
    ]
    if rec20 is not None and f2_20 is not None and fa20 is not None:
        lines.append(f"- 80~100% 미래 평가 (20대): 재현율 `{rec20*100:.1f}%` · F2 `{f2_20:.3f}` · 주간 오경보 `{fa20:.3f}/주`")
    if rec19 is not None and f2_19 is not None and fa19 is not None:
        lines.append(f"- 80~100% 미래 평가 (19대, 03M02 제외): 재현율 `{rec19*100:.1f}%` · F2 `{f2_19:.3f}` · 주간 오경보 `{fa19:.3f}/주`")
    lines.append("- 참고: " + benchmark_label(benchmark or benchmark_for_report({})))
    return "\n".join(lines)


def _build_params(record: dict[str, Any], report: dict[str, Any], gate: dict[str, Any] | None) -> dict[str, str]:
    cfg = record.get("config", {})
    alarm = cfg.get("alarm", {})
    split = cfg.get("split_spec", {})
    thresholds = cfg.get("thresholds", [None, None])
    op_scope = report.get("operational_scope", {})
    params: dict[str, Any] = {
        "model_version": record["model_version"],
        "model_name": cfg.get("model_name", "cooling_early_warning"),
        "feature_count": len(cfg.get("features", [])),
        "thr_p1": thresholds[0] if len(thresholds) > 0 else None,
        "thr_p2": thresholds[1] if len(thresholds) > 1 else None,
        "debounce_steps": alarm.get("debounce_steps"),
        "cooldown_hours": alarm.get("cooldown_hours"),
        "p1_escalation": alarm.get("escalation"),
        "fold_weights": ",".join(str(x) for x in cfg.get("fold_weights", [])),
        "fold_train_end": ",".join(str(x) for x in split.get("fold_train_end", [])),
        "calibration_window": "..".join(str(x) for x in split.get("calibration", [])),
        "purge_hours": split.get("purge_hours", 72),
        "ops_window": "..".join(str(x) for x in op_scope.get("operations", [])),
        "eval_window": "..".join(str(x) for x in op_scope.get("future", [])),
        "fa_cap_per_week": (gate or {}).get("fa_cap", report.get("drift", {}).get("fa_cap_per_week", 1.5)),
        "config_fingerprint": record["config_fingerprint"],
    }
    return {k: str(v) for k, v in params.items() if v is not None and str(v) != ""}


def _build_metrics(
    version: str,
    is_active: bool,
    shadow_entry: dict[str, Any],
    drift: dict[str, Any],
    observed_version: str | None,
) -> dict[str, float]:
    metrics: dict[str, float] = {"is_active": 1.0 if is_active else 0.0}
    subset_metrics = shadow_entry.get("metrics", {})
    for src_key, dst_key in METRIC_KEYS_20.items():
        val = _finite(subset_metrics.get("20_tools", {}).get(src_key))
        if val is not None:
            metrics[dst_key] = val
    for src_key, dst_key in METRIC_KEYS_19.items():
        val = _finite(subset_metrics.get("19_tools", {}).get(src_key))
        if val is not None:
            metrics[dst_key] = val

    for key in ("alert_agreement_with_active", "probability_agreement_with_active"):
        val = _finite(shadow_entry.get(key))
        if val is not None:
            metrics[key] = val

    gate = shadow_entry.get("gate")
    if isinstance(gate, dict):
        metrics["gate_passed"] = 1.0 if gate.get("verdict") == "promote" else 0.0
        for check_name, passed in (gate.get("checks") or {}).items():
            metrics[f"gate_check_{check_name}"] = 1.0 if passed is True else 0.0

    # 70~80% 운영 지표는 그 구간에서 실제 관측한 버전에만 붙인다. 후보 성적으로 혼동하지 않는다.
    if version == observed_version and drift:
        for src_key, dst_key in (
            ("fa_per_week", "ops_fa_per_week"),
            ("dispatches_per_day", "ops_dispatches_per_day"),
            ("valid_record_ratio", "ops_valid_record_ratio"),
        ):
            val = _finite(drift.get(src_key))
            if val is not None:
                metrics[dst_key] = val
        psi_map = drift.get("sensor_psi") or {}
        psi_vals = [_finite(v) for v in psi_map.values()]
        psi_vals = [v for v in psi_vals if v is not None]
        if psi_vals:
            metrics["ops_max_psi"] = max(psi_vals)
        for sensor_name, raw_psi in psi_map.items():
            val = _finite(raw_psi)
            if val is not None:
                metrics[f"ops_psi_{sensor_name}"] = val

    return metrics


def _ensure_experiment(client, experiment_name: str, artifact_location: str | None) -> str:
    existing = client.get_experiment_by_name(experiment_name)
    if existing is not None:
        if getattr(existing, "lifecycle_stage", None) == "deleted":
            client.restore_experiment(existing.experiment_id)
        return existing.experiment_id
    return client.create_experiment(experiment_name, artifact_location=artifact_location)


def _find_existing_run(client, experiment_id: str, sync_key: str):
    # 버전+설정 지문으로 기존 실행을 찾아, 같은 결과를 다시 복사할 때 중복을 줄인다.
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.`wafers.sync_key` = '{sync_key}'",
        max_results=5,
    )
    return runs[0] if runs else None


def _ensure_registered_model(client, model_name: str):
    try:
        client.get_registered_model(model_name)
    except Exception:
        client.create_registered_model(
            name=model_name,
            description="이온밀 냉각계통 조기경보 18피처 앙상블 (로컬 파일 레지스트리 미러)",
        )


def _register_or_reuse_version(
    client,
    model_name: str,
    run_id: str,
    artifact_uri: str,
    version: str,
    config_fingerprint: str,
    status: str,
    gate_verdict: str,
    description: str,
) -> str:
    _ensure_registered_model(client, model_name)
    existing_versions = client.search_model_versions(f"name = '{model_name}'")
    matched = None
    for mv in existing_versions:
        tags = getattr(mv, "tags", None) or {}
        if tags.get("wafers.model_version") == version and tags.get("wafers.config_fingerprint") == config_fingerprint:
            matched = mv
            break
    if matched is None:
        matched = client.create_model_version(
            name=model_name,
            source=f"{artifact_uri.rstrip('/')}/model_bundle",
            run_id=run_id,
            description=description,
            tags={
                "wafers.model_version": version,
                "wafers.config_fingerprint": config_fingerprint,
                "wafers.registry_status": status,
                "wafers.gate_verdict": gate_verdict,
            },
        )
    else:
        client.set_model_version_tag(model_name, matched.version, "wafers.registry_status", status)
        client.set_model_version_tag(model_name, matched.version, "wafers.gate_verdict", gate_verdict)

    alias = None
    if status == "active":
        alias = "active"
    elif gate_verdict == "promote":
        alias = "approved-candidate"
    elif gate_verdict == "hold":
        alias = "rejected-candidate"
    if alias:
        client.set_registered_model_alias(model_name, alias, matched.version)
    return str(matched.version)


def sync_state_to_mlflow(
    state_dir: Path | str,
    mlflow_dir: Path | str | None = None,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT,
    registered_model_name: str = DEFAULT_REGISTERED_MODEL,
    register_models: bool = True,
    include_artifacts: bool = True,
    replace: bool = False,
) -> dict[str, Any]:
    """state_dir를 변경하지 않고 검증된 실행·성적·모델을 MLflow에 복사한다."""
    mlflow, MlflowClient = _import_mlflow()

    state_root = Path(state_dir).resolve()
    registry_root = state_root / "registry"
    if not (registry_root / "state.json").is_file():
        raise FileNotFoundError(f"MLOps 레지스트리를 찾을 수 없습니다: {registry_root / 'state.json'}")

    # 복사 전에 원본의 해시체인·설정 지문·모델 SHA를 검증한다. 원본 상태에는 쓰지 않는다.
    registry = ModelRegistry(registry_root)
    reg_state = registry._state()
    version_dirs = sorted(p.name for p in (registry_root / "versions").iterdir() if p.is_dir())
    records = [registry.get(ver) for ver in version_dirs]

    report = _read_json_optional(state_root / "rolling_demo_report.json")
    drift = _read_json_optional(state_root / "drift_report.json")
    observed_version = drift.get("model_version") or report.get("decision", {}).get("active_after_rollback_drill") or reg_state.get("active")

    artifact_location: str | None = None
    if tracking_uri is None:
        if mlflow_dir is None:
            raise ValueError("mlflow_dir 또는 tracking_uri 중 하나는 지정해야 합니다.")
        tracking_uri = tracking_uri_for(mlflow_dir)
        artifact_location = artifact_root_for(mlflow_dir)

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment_id = _ensure_experiment(client, experiment_name, artifact_location)

    synced: list[dict[str, Any]] = []
    for record in records:
        version = record["model_version"]
        cfg_fp = record["config_fingerprint"]
        sync_key = f"{version}:{cfg_fp}"
        is_active = version == reg_state.get("active")
        is_previous = bool(reg_state.get("previous") and version in reg_state["previous"])
        status = "active" if is_active else ("archived" if is_previous else "candidate")

        shadow_entry = report.get("shadow", {}).get(version, {})
        gate = shadow_entry.get("gate") if isinstance(shadow_entry.get("gate"), dict) else None
        gate_verdict = gate["verdict"] if gate and "verdict" in gate else ("baseline" if version == "v1.0" else "unverified")
        benchmark = benchmark_for_report(report, record.get("config", {}).get("horizons_hours"))
        eval_scope = "80~100% 운영 재생 평가 · " + benchmark_label(benchmark)
        note = _version_note(version, status, gate_verdict, shadow_entry.get("metrics", {}).get("20_tools", {}),
                             shadow_entry.get("metrics", {}).get("19_tools", {}), benchmark,
                             report.get("threshold_recalibration_noop"))

        existing = _find_existing_run(client, experiment_id, sync_key)
        if existing is not None and not replace:
            # 과거 미러의 설명도 현재 구간에 맞추되 실행·모델 버전은 중복 생성하지 않는다.
            client.set_tag(existing.info.run_id, "wafers.eval_scope", eval_scope)
            client.set_tag(existing.info.run_id, "mlflow.note.content", note)
            mv_num = None
            if register_models and tracking_uri.startswith(("sqlite:", "http:", "https:", "postgresql:")):
                mv_num = _register_or_reuse_version(
                    client,
                    registered_model_name,
                    existing.info.run_id,
                    existing.info.artifact_uri,
                    version,
                    cfg_fp,
                    status,
                    gate_verdict,
                    f"{version} ({status}, gate={gate_verdict})",
                )
            synced.append(
                {
                    "version": version,
                    "run_id": existing.info.run_id,
                    "action": "skipped_existing",
                    "gate_verdict": gate_verdict,
                    "registry_status": status,
                    "mlflow_model_version": mv_num,
                }
            )
            continue

        if existing is not None and replace:
            client.delete_run(existing.info.run_id)

        tags = {
            "wafers.model_version": version,
            "wafers.config_fingerprint": cfg_fp,
            "wafers.artifact_digest": fingerprint(record["artifact_sha256"]),
            "wafers.registry_status": status,
            "wafers.gate_verdict": gate_verdict,
            "wafers.monitor_status": str(drift.get("status", "unknown")),
            "wafers.sync_key": sync_key,
            "wafers.eval_scope": eval_scope,
            "mlflow.note.content": note,
        }
        params = _build_params(record, report, gate)
        metrics = _build_metrics(version, is_active, shadow_entry, drift, observed_version)

        with mlflow.start_run(experiment_id=experiment_id, run_name=version, tags=tags) as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)

            with tempfile.TemporaryDirectory(prefix="wafers_mlflow_meta_") as tmp_dir:
                tmp_path = Path(tmp_dir)
                clean_record = {k: v for k, v in record.items() if k != "artifact_path"}
                (tmp_path / "record.json").write_text(
                    json.dumps(clean_record, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                (tmp_path / "gate_and_metrics.json").write_text(
                    json.dumps(shadow_entry, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                mlflow.log_artifacts(str(tmp_path), artifact_path="metadata")

            for doc_name in ("rolling_demo_summary.md", "drift_report.json", "promotion_and_rollback.json"):
                doc_path = state_root / doc_name
                if doc_path.is_file():
                    mlflow.log_artifact(str(doc_path), artifact_path="reports")

            if include_artifacts:
                mlflow.log_artifacts(record["artifact_path"], artifact_path="model_bundle")

            run_id = run.info.run_id
            run_artifact_uri = run.info.artifact_uri

        mv_num = None
        if register_models and tracking_uri.startswith(("sqlite:", "http:", "https:", "postgresql:")):
            mv_num = _register_or_reuse_version(
                client,
                registered_model_name,
                run_id,
                run_artifact_uri,
                version,
                cfg_fp,
                status,
                gate_verdict,
                f"{version} ({status}, gate={gate_verdict})",
            )

        synced.append(
            {
                "version": version,
                "run_id": run_id,
                "action": "logged",
                "gate_verdict": gate_verdict,
                "registry_status": status,
                "metrics_logged": len(metrics),
                "params_logged": len(params),
                "mlflow_model_version": mv_num,
            }
        )

    return {
        "tracking_uri": tracking_uri,
        "experiment_name": experiment_name,
        "experiment_id": experiment_id,
        "registered_model_name": registered_model_name if register_models else None,
        "active_version": reg_state.get("active"),
        "runs": synced,
    }
