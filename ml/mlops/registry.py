"""모델 버전·활성 상태·직전 버전을 관리하는 로컬 레지스트리.

등록 파일의 SHA-256과 이전 감사 기록을 잇는 해시체인을 함께 검증한다.
버전 전환은 파일 상태만 바꾸며, 롤백은 검증된 직전 버전으로 되돌린다.
"""
from __future__ import annotations

import shutil
from datetime import datetime, timezone
from .storage import FileStorageAdapter, fingerprint, tree_sha


class ModelRegistry:
    def __init__(self, root):
        self.store = FileStorageAdapter(root)

    def state(self):
        """외부 호출용 상태 조회. 파일 잠금 안에서 감사 이력과 상태를 함께 검증한다."""
        with self.store.lock():
            return self._state()

    def audit_entries(self):
        """검증된 감사 기록의 사본을 반환한다. 외부에서 내부 저장 형식을 직접 읽지 않는다."""
        with self.store.lock():
            self.verify_audit()
            return self.store.read_jsonl("audit_log.jsonl")

    def record_activation_request(self, version, reason=None, previous=None):
        """버전 전환 요청을 감사 이력에 남긴다. 이 호출 자체는 활성 상태를 바꾸지 않는다."""
        with self.store.lock():
            self._audit("api_activation_requested", version=version, reason=reason, previous=previous)

    def _state(self):
        # 감사 이력을 재생한 결과와 state.json이 같아야 상태 파일을 신뢰할 수 있다.
        self.verify_audit()
        state = self.store.read_json("state.json") if self.store.path("state.json").exists() else {"active": None, "shadow": [], "previous": []}
        expected = {"active": None, "shadow": [], "previous": []}
        for event in self.store.read_jsonl("audit_log.jsonl"):
            action, version = event["action"], event.get("version")
            if action == "shadow":
                expected["shadow"] = sorted(set(expected["shadow"] + [version]))
            elif action in {"bootstrap", "promote"}:
                if expected["active"] is not None:
                    expected["previous"].append(expected["active"])
                expected["active"] = version
                expected["shadow"] = [v for v in expected["shadow"] if v != version]
            elif action == "rollback":
                if not expected["previous"] or expected["previous"].pop() != version:
                    raise ValueError("Audit contains an invalid rollback transition")
                expected["active"] = version
        if state != expected:
            raise ValueError("Registry state no longer matches its audit history")
        return state

    def verify_audit(self):
        """각 기록이 바로 전 기록의 해시를 포함하는지 검사해 수정·누락을 찾아낸다."""
        prev = "0" * 64
        for row in self.store.read_jsonl("audit_log.jsonl"):
            claimed = row.pop("event_hash")
            if row.get("previous_hash") != prev or fingerprint(row) != claimed:
                raise ValueError("Registry audit chain verification failed")
            prev = claimed
        return prev

    def _audit(self, action, **details):
        row = {"at": datetime.now(timezone.utc).isoformat(), "action": action, "previous_hash": self.verify_audit(), **details}
        row["event_hash"] = fingerprint(row)
        self.store.append_jsonl("audit_log.jsonl", row)

    def register(self, version, artifact_dir, config, config_fingerprint):
        """모델 사본과 설정 지문을 새 버전에 고정한다. 이미 등록한 버전은 덮어쓰지 않는다."""
        if fingerprint(config) != config_fingerprint:
            raise ValueError("Config SHA-256 fingerprint mismatch")
        with self.store.lock():
            dest = self.store.version_dir(version)
            if dest.exists():
                raise ValueError("Registered versions are immutable")
            source = __import__("pathlib").Path(artifact_dir).resolve()
            if not source.is_dir() or not any(source.iterdir()):
                raise ValueError("Missing model artifacts")
            dest.mkdir(parents=True)
            shutil.copytree(source, dest / "artifacts")
            record = {"model_version": version, "config": config, "config_fingerprint": config_fingerprint,
                      "artifact_sha256": tree_sha(dest / "artifacts"), "artifact_uri": "artifacts"}
            self.store.write_json(f"versions/{version}/record.json", record)
            self._audit("register", version=version, config_fingerprint=config_fingerprint, artifact_digest=fingerprint(record["artifact_sha256"]))
        return record

    def get(self, version):
        self.verify_audit()
        root = self.store.version_dir(version)
        row = self.store.read_json(f"versions/{version}/record.json")
        if fingerprint(row["config"]) != row["config_fingerprint"] or tree_sha(root / "artifacts") != row["artifact_sha256"]:
            raise ValueError("Registered config or artifacts were changed")
        # 현재 파일뿐 아니라 최초 등록 감사 기록과도 대조해, 파일·메타데이터 동시 교체를 탐지한다.
        registration = [r for r in self.store.read_jsonl("audit_log.jsonl") if r["action"] == "register" and r["version"] == version]
        if len(registration) != 1 or registration[0]["artifact_digest"] != fingerprint(row["artifact_sha256"]) or registration[0]["config_fingerprint"] != row["config_fingerprint"]:
            raise ValueError("Registration record no longer matches audit")
        return {**row, "artifact_path": str(root / "artifacts")}

    def get_active(self):
        version = self._state()["active"]
        return self.get(version) if version else None

    def set_shadow(self, version):
        with self.store.lock():
            self.get(version)
            state = self._state()
            state["shadow"] = sorted(set(state["shadow"] + [version]))
            self._audit("shadow", version=version)
            self.store.write_json("state.json", state)

    def activate(self, version, gate=None, bootstrap=False, expected_active=None):
        """초기 등록 외에는 4대 게이트가 모두 통과해야 활성 포인터를 변경한다."""
        with self.store.lock():
            self.get(version)
            state = self._state()
            if expected_active is not None and state["active"] != expected_active:
                raise ValueError("registry_state_changed")
            if bootstrap:
                if state["active"] is not None:
                    raise ValueError("Bootstrap is only allowed for an empty registry")
            elif not gate or gate.get("verdict") != "promote" or not all(gate.get("checks", {}).values()) or len(gate.get("checks", {})) != 4:
                self._audit("promotion_rejected", version=version, gate=gate)
                return False
            prior = state["active"]
            if prior == version:
                raise ValueError("Version is already active")
            if prior:
                state["previous"].append(prior)
            state["active"] = version
            state["shadow"] = [v for v in state["shadow"] if v != version]
            self._audit("bootstrap" if bootstrap else "promote", version=version, previous=prior, gate=gate)
            self.store.write_json("state.json", state)
        return True

    def rollback(self, expected_version=None, expected_active=None):
        """직전 활성 버전의 SHA를 다시 확인한 뒤 복구한다. 모델을 다시 학습하지 않는다."""
        with self.store.lock():
            state = self._state()
            if expected_active is not None and state["active"] != expected_active:
                raise ValueError("registry_state_changed")
            if not state["previous"]:
                raise ValueError("No prior active version to restore")
            if expected_version is not None and state["previous"][-1] != expected_version:
                raise ValueError("registry_state_changed")
            previous = state["previous"].pop()
            self.get(previous)
            old = state["active"]
            state["active"] = previous
            self._audit("rollback", version=previous, previous=old)
            self.store.write_json("state.json", state)
        return self.get_active()
