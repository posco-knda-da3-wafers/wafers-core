"""운영 지표 조회·모델 목록·버전 전환을 파일 레지스트리에 연결하는 HTTP 경계.

GET은 저장된 운영 재생 결과를 읽고, POST만 검증된 상태 사본을 변경한다.
실제 추론 워커 교체나 PostgreSQL 쓰기를 수행하는 경로는 아니다.
"""
from __future__ import annotations

import csv
import hmac
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import sys
from threading import RLock

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

# ./api만 복사하는 Docker 이미지에는 ml/이 없다. 선택 런타임이 없어도 기존 API는 시작한다.
_package_dir = os.environ.get("MLOPS_PACKAGE_DIR")
_parents = Path(__file__).resolve().parents
_candidate = Path(_package_dir).expanduser() if _package_dir else (_parents[3] / "ml" if len(_parents) > 3 else None)
if _candidate is not None and _candidate.is_dir():
    sys.path.insert(0, str(_candidate.resolve()))
try:
    from mlops.registry import ModelRegistry
    from mlops.gate import promotion_gate
except ImportError:
    # 가져오기 실패로 서버 전체를 중단하지 않고, MLOps 경로에서만 503으로 안내한다.
    _MLOPS_AVAILABLE = False
else:
    _MLOPS_AVAILABLE = True

router = APIRouter(prefix="/api/v1", tags=["mlops"])
CONTROL_LOCK = RLock()  # 같은 프로세스의 동시 전환 요청을 순서대로 처리한다.
VERSION = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
CHECKS = {"integrated_fa_cap", "twenty_tool_recall_f2", "nineteen_tool_recall_f2", "pipeline_integrity"}


class ActivationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str | None = Field(default=None, max_length=512)


def state_root(write=False):
    """상태 폴더를 확인하고, 동결 원본과 겹치는 쓰기는 409로 차단한다."""
    if not _MLOPS_AVAILABLE:
        raise HTTPException(503, "mlops_runtime_unavailable")
    value = os.environ.get("MLOPS_STATE_DIR")
    if not value:
        raise HTTPException(503, "mlops_state_not_configured")
    root = Path(value).resolve()
    if not (root / "registry/state.json").is_file():
        raise HTTPException(503, "mlops_state_unavailable")
    frozen = os.environ.get("MLOPS_FROZEN_STATE_DIR")
    if write and frozen:
        source = Path(frozen).resolve()
        if root.is_relative_to(source) or source.is_relative_to(root):
            raise HTTPException(409, "frozen_state_read_only")
    return root


def require_control(token):
    """명시적으로 켠 제어 API만 허용한다. 토큰 설정 시 상수 시간 비교로 추가 검증한다."""
    if not _MLOPS_AVAILABLE:
        raise HTTPException(503, "mlops_runtime_unavailable")
    if os.environ.get("MLOPS_CONTROL_ENABLED", "").lower() not in {"1", "true"}:
        raise HTTPException(403, "mlops_control_disabled")
    expected = os.environ.get("MLOPS_CONTROL_TOKEN", "")
    if expected and (not isinstance(token, str) or not hmac.compare_digest(token.encode(), expected.encode())):
        raise HTTPException(403, "invalid_control_token")


def read_json(root, name):
    try:
        return json.loads((root / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(503, "mlops_snapshot_unavailable")


def number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def registry_error(error):
    if str(error) == "registry_state_changed":
        return HTTPException(409, "registry_state_changed")
    return HTTPException(503, "registry_integrity_failed")


def gate_for(report, version):
    """저장된 '통과' 표시만 믿지 않고 성적·무결성으로 4대 게이트를 다시 계산한다."""
    gate = report.get("shadow", {}).get(version, {}).get("gate")
    valid = (isinstance(gate, dict) and gate.get("verdict") == "promote"
             and isinstance(gate.get("checks"), dict) and set(gate["checks"]) == CHECKS
             and all(v is True for v in gate["checks"].values()))
    if valid:
        try:
            cap = min(float(os.environ.get("MLOPS_FA_CAP", "2.0")), float(gate.get("fa_cap", 1.5)))
            candidate = report["shadow"][version]
            rebuilt = promotion_gate(report["shadow"]["v1.0"]["metrics"], candidate["metrics"], candidate["integrity"], cap)
            valid = math.isfinite(cap) and cap > 0 and rebuilt["verdict"] == "promote" and rebuilt["checks"] == gate["checks"]
        except (KeyError, TypeError, ValueError):
            valid = False
    return gate, bool(valid)


@lru_cache(maxsize=8)
def operation_observations(path, modified_ns, size):
    valid, total, end = 0, 0, None
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            total += 1
            try:
                age = float(row["window_age_minutes"])
                valid += math.isfinite(age) and 0 <= age <= 30
                t = int(float(row["checkpoint_time"]))
                end = t if end is None else max(end, t)
            except (KeyError, ValueError, TypeError):
                continue
    return valid / total if total else None, end


@router.get("/ops/kpi")
def ops_kpi():
    """GET /ops/kpi: 운영 재생 구간의 오경보·최근 식각 비율·PSI를 읽는다."""
    with CONTROL_LOCK:
        root = state_root()
        try:
            active = ModelRegistry(root / "registry").get_active()
        except (OSError, ValueError, KeyError) as error:
            raise registry_error(error)
        drift, report = read_json(root, "drift_report.json"), read_json(root, "rolling_demo_report.json")
        ratio, end = None, None
        observations = root / "predictions/operations_active.csv"
        if observations.is_file():
            st = observations.stat()
            ratio, end = operation_observations(str(observations), st.st_mtime_ns, st.st_size)
        observed_version = drift.get("model_version") or report.get("decision", {}).get("active_after_rollback_drill")
        version = active["model_version"] if active else None
        psi = [number(v) for v in drift.get("sensor_psi", {}).values()]
        psi = [v for v in psi if v is not None]
        status = drift.get("status")
        if status not in {"ok", "warning", "retrain_recommended"}:
            raise HTTPException(503, "invalid_monitor_status")
        feedback = drift.get("maintenance_feedback")
        mtta = number(feedback.get("mtta_minutes")) if isinstance(feedback, dict) else None
        return {"model_version": version,
                "fa_per_tool_week": number(drift.get("fa_per_week")) if version == observed_version else None,
                "fresh_ratio": ratio, "max_feature_psi": max(psi) if psi else None,
                "mtta_minutes": mtta if mtta is not None and mtta >= 0 else None,
                "trigger_status": status, "window_end": drift.get("window_end") or (f"70~80% 운영 재생 · 익명 시각 {end}초" if end is not None else None),
                "window_end_sec": end, "source": "live", "snapshot_kind": "stored_operational_replay",
                "metrics_model_version": observed_version,
                "note": "파일 기반 API 응답. 새 버전의 운영 측정이 없으면 해당 FA는 미제공."}


@router.get("/models")
def models():
    """GET /models: SHA가 검증된 버전 목록과 전환·롤백 가능 여부를 반환한다."""
    with CONTROL_LOCK:
        root = state_root()
        registry = ModelRegistry(root / "registry")
        report = read_json(root, "rolling_demo_report.json")
        try:
            state = registry.state()
            records = [registry.get(p.name) for p in sorted((root / "registry/versions").iterdir()) if p.is_dir()]
        except (OSError, ValueError, KeyError) as error:
            raise registry_error(error)
        registered_at = {e["version"]: e["at"] for e in registry.audit_entries() if e["action"] == "register"}
        items = []
        for record in records:
            version = record["model_version"]
            active = version == state["active"]
            gate, passed = gate_for(report, version)
            metrics = report.get("shadow", {}).get(version, {}).get("metrics", {}).get("20_tools", {})
            previous = bool(state["previous"] and state["previous"][-1] == version)
            if version == "v1.0":
                name, note = "최종 모델 (18피처)", "기준 버전"
            elif version == "v1.0-recal":
                name = "임계값 재보정 후보 (18피처)"
                noop = report.get("threshold_recalibration_noop")
                note = ("기존과 실질적으로 같은 임계값 · 개선 입증 아님" if noop is True else
                        "임계값 재보정 적용" if noop is False else "임계값 재보정 여부 확인 필요")
                checks = gate.get("checks", {}) if isinstance(gate, dict) else {}
                if passed:
                    note += " · 4대 승격 게이트 통과"
                elif any(checks.get(key) is False for key in ("twenty_tool_recall_f2", "nineteen_tool_recall_f2")):
                    note += " · 재현율 비퇴행 게이트 미충족으로 자동 보류"
                else:
                    note += " · 승격 게이트 미충족으로 자동 보류"
            elif version == "v1.1":
                name, note = "확장 재학습 후보 (18피처)", "재현율·F2 저하로 승격 거절"
            else:
                name, note = "등록 모델 (18피처)", "검증된 파일 레지스트리 버전"
            items.append({"version": version, "display_name": name,
                          "status": "active" if active else "archived" if previous else "candidate", "is_active": active,
                          "fa_per_tool_week": number(metrics.get("fa_per_tool_week")), "recall": number(metrics.get("event_coverage_rate")),
                          "f2": number(metrics.get("f2")), "fingerprint": record["config_fingerprint"],
                          "created_at": registered_at.get(version), "note": note + " · 80~100% 재생 평가 지표 · 파일 레지스트리 시연, 추론 워커 연결 별도",
                          "gate_verdict": gate.get("verdict") if isinstance(gate, dict) else None,
                          "can_activate": bool(not active and (previous or passed)), "can_rollback": previous})
        return {"active_version": state["active"], "models": items, "metrics_scope": "80~100% 운영 재생 평가", "source": "live"}


@router.post("/models/{version}/activate")
def activate(version: str, payload: ActivationRequest | None = None, x_mlops_token: str | None = Header(default=None)):
    """POST /models/{version}/activate: 직전 버전이면 롤백, 그 외는 게이트 통과 시 전환한다."""
    require_control(x_mlops_token)
    if not VERSION.fullmatch(version) or version in {".", ".."}:
        raise HTTPException(422, "invalid_model_version")
    with CONTROL_LOCK:
        root = state_root(write=True)
        # 레지스트리 파일 잠금과 예상 활성 버전 검사도 적용해 다른 프로세스와의 충돌을 막는다.
        registry = ModelRegistry(root / "registry")
        report = read_json(root, "rolling_demo_report.json")
        try:
            current = registry.get_active()
            state = registry.state()
            prior = current["model_version"] if current else None
            if prior == version:
                raise HTTPException(409, "already_active")
            if not registry.store.version_dir(version).is_dir():
                raise HTTPException(409, "model_version_not_registered")
            registry.get(version)
            gate, passing = gate_for(report, version)
            registry.record_activation_request(version, reason=payload.reason if payload else None, previous=prior)
            if state["previous"] and state["previous"][-1] == version:
                restored = registry.rollback(expected_version=version, expected_active=prior)
                action = "rollback"
            else:
                # 게이트가 없거나 잘못되면 거절 이력까지 남긴다. 화면 요청으로 우회할 수 없다.
                approved = registry.activate(version, gate=gate if passing else None, expected_active=prior)
                if not approved:
                    raise HTTPException(409, "promotion_gate_rejected")
                restored, action = registry.get_active(), "activate"
            return {"active_version": restored["model_version"], "model_version": restored["model_version"],
                    "previous_version": prior, "action": action, "source": "live", "activation_scope": "local_file_registry_only"}
        except HTTPException:
            raise
        except (OSError, ValueError, KeyError) as error:
            raise registry_error(error)
