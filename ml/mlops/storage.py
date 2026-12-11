"""모델 파일과 관리 정보를 나누어 저장하기 위한 어댑터 경계 (로컬 파일 기반 MLOps 사이클·데모용).

학습 모델 18개(약 3.5MB)와 설정 파일은 디스크에 두고 SHA-256으로 변경 여부를 확인한다.
이 모듈의 로컬 레지스트리는 버전·상태·감사 이력을 JSON/JSONL에 저장한다. DB에 모델 바이너리를 넣지 않는다.
실제 운영의 PostgreSQL 적재·버전 전환은 api/app/jobs/load_release.py 와 api/app/routers/mlops.py 가 맡는다.
아래 PostgresStorageAdapter 는 그 전에 만든 매핑 틀로 쓰지 않는다 (호출하면 명시적으로 중단).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def fingerprint(config):
    """설정 내용을 정렬한 뒤 해시로 바꾼다. 같은 설정이면 같은 지문이 나온다."""
    return hashlib.sha256(canonical_bytes(config)).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tree_sha(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): file_sha(p) for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


class StorageAdapter(ABC):
    """상위 로직이 파일/DB 저장 방식 대신 공통 읽기·쓰기 함수만 사용하게 한다."""
    @abstractmethod
    def read_json(self, key): ...

    @abstractmethod
    def write_json(self, key, value): ...

    @abstractmethod
    def append_jsonl(self, key, value): ...

    @abstractmethod
    def write_csv(self, key, rows): ...


class FileStorageAdapter(StorageAdapter):
    """현재 실제로 사용하는 로컬 저장소. 키는 지정 폴더 밖으로 벗어날 수 없다."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, key):
        p = (self.root / key).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError("Storage key escapes its root")
        return p

    def read_json(self, key):
        return json.loads(self.path(key).read_text(encoding="utf-8"))

    def write_json(self, key, value):
        # 임시 파일을 먼저 완성한 뒤 교체해, 중간에 끊긴 JSON을 읽는 위험을 줄인다.
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + f".{os.getpid()}.tmp")
        with tmp.open("wb") as f:
            f.write(canonical_bytes(value))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)

    def append_jsonl(self, key, value):
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("ab") as f:
            f.write(canonical_bytes(value) + b"\n")
            f.flush()
            os.fsync(f.fileno())

    def read_jsonl(self, key):
        p = self.path(key)
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line] if p.exists() else []

    def write_csv(self, key, rows):
        rows = list(rows)
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])
            w.writeheader()
            w.writerows(rows)

    def read_csv(self, key):
        with self.path(key).open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def version_dir(self, version):
        if not version or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in version) or version in {".", ".."}:
            raise ValueError("Invalid version identifier")
        return self.path(f"versions/{version}")

    @contextmanager
    def lock(self):
        """여러 프로세스가 동시에 버전 상태를 바꾸지 못하도록 OS 파일 잠금을 잡는다."""
        p = self.path(".registry.lock")
        with p.open("a+b") as f:
            if p.stat().st_size == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                f.seek(0)
                if os.name == "nt":
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(f, fcntl.LOCK_UN)


class PostgresStorageAdapter(StorageAdapter):
    """쓰지 않는 이전 DB 연동 틀. 연결·SQL 쓰기는 구현하지 않아 명시적으로 중단한다.

    아래 필드 매핑은 이전 단순 스키마 기준이다. 실제 운영 DB(models·model_deployments·model_events)
    적재는 api/app/jobs/load_release.py 가 트랜잭션으로 처리한다.
    익명화된 초 단위 시각을 실제 공정 날짜로 해석하지 않는다.
    """
    TABLES = ("model_registry", "predictions", "alarms", "alarm_state", "evaluation_metrics", "maintenance_feedback")
    REGISTRY_COLUMNS = ("model_version", "model_name", "config_fingerprint", "features_json", "thr_p1", "thr_p2", "artifact_uri", "is_active")

    def __init__(self, connection_factory=None):
        self.connection_factory = connection_factory

    @staticmethod
    def registry_row(record, is_active=False):
        """기존 명세용 메타데이터 딕셔너리를 만든다. SQL을 실행하는 함수는 아니다."""
        c = record["config"]
        if len(c["features"]) != 18:
            raise ValueError("The core registry schema requires exactly 18 features")
        windows = sorted(c["family_weights"], key=int)
        return {
            "model_version": record["model_version"], "model_name": c["model_name"],
            "config_fingerprint": record["config_fingerprint"], "features_json": c["features"],
            "imbalance_method": "none", "es_weighted": False,
            "thr_p1": c["thresholds"][0], "thr_p2": c["thresholds"][1],
            "operating_point_preset": "integrated_operational", "debounce_steps": c["alarm"]["debounce_steps"],
            "cooldown_hours": c["alarm"]["cooldown_hours"], "p1_escalation_enabled": c["alarm"]["escalation"],
            "fold_weights_json": c["fold_weights"], "fam_weights_p1_json": c["family_weights"][windows[0]],
            "fam_weights_p2_json": c["family_weights"][windows[1]], "locked_trees_json": c["locked_trees"],
            "split_spec_json": c["split_spec"], "stage2_status": "disabled",
            "pressure_high_rules_json": [], "artifact_uri": record["artifact_uri"], "is_active": bool(is_active),
        }

    def read_json(self, key):
        raise NotImplementedError("Connect and map typed API records before enabling PostgreSQL")

    def write_json(self, key, value):
        raise NotImplementedError("Use a transaction against typed core tables")

    def append_jsonl(self, key, value):
        raise NotImplementedError("Provide an append-only database audit table")

    def write_csv(self, key, rows):
        raise NotImplementedError("Use typed bulk upsert with model-version keys")
