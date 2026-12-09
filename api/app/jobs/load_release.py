"""모델 버전 릴리스 폴더를 검증하고 PostgreSQL 에 한 트랜잭션으로 적재한다.

실행 (API 컨테이너 안, 저장소 루트의 outputs/releases 가 /app/releases 로 마운트됨):
    python -m app.jobs.load_release /app/releases/<버전>            # 적재
    python -m app.jobs.load_release /app/releases/<버전> --dry-run  # 검증·적재를 끝까지 해 보고 되돌림
    python -m app.jobs.load_release --all /app/releases --if-empty  # DB 가 비었으면 모든 릴리스를 부모 먼저 순서로 적재

릴리스 폴더 형식 (docs/MLOPS_RELEASE.md, 만드는 쪽: ml/mlops/release.py):
    <버전>/
      release.json      버전·학습 컷 T·지표·판정·재학습 사유·설비별 활성 시작 시각
      SHA256SUMS        자기 자신을 뺀 모든 파일의 "sha256  상대경로"
      bundle/           모델 18개 + preprocessors/ + final_ensemble_manifest.json (+ feature_subsystem_mapping_18.csv)
      data/predictions.csv, alarms.csv, alarm_causes.csv, alarm_state.csv   (04_export_for_db.py 출력)

보장하는 것:
- 파일 무결성: SHA256SUMS 와 실제 파일이 하나라도 다르거나, 목록에 없는 파일이 있으면 적재하지 않는다.
- 불변성: 이미 등록된 버전의 모델 묶음 해시(artifact_sha256)가 다르면 거부한다(--force 로만 교체).
- 멱등성: 같은 릴리스를 다시 적재하면 그 버전의 행을 지우고 다시 넣어 결과가 같다.
- 원자성: 전부 한 트랜잭션. 중간에 실패하면 DB 는 적재 전 그대로다.
- 경보 번호: CSV 의 경보 번호는 버전 안에서만 유일하므로 전역 id 로 바꿔 넣는다(parent_id·alarm_causes·alarm_state 함께 변환).
- 정비 기록: 다시 적재할 때 그 버전 경보에 달린 정비 기록은 (설비, 발령 시각, 등급, 도메인)이 같은 새 경보로 다시 연결한다.
- 교대 기록: release.json 의 활성 시작 시각을 model_deployments 에 끼워 넣는다(그 시각 이후의 다른 교대는 유지).
- [임시] 단일 버전: API 버전 합성 조회(5단계) 전까지는 예측 버전이 둘 이상이 되는 적재를 거부한다(SINGLE_VERSION_GUARD).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path, PurePosixPath

import psycopg
from psycopg import sql

SCHEMA_VERSION = 1
CHECKSUM_FILE = "SHA256SUMS"
RELEASE_FILE = "release.json"
MANIFEST_FILE = "bundle/final_ensemble_manifest.json"
MAPPING_FILE = "bundle/feature_subsystem_mapping_18.csv"
VERSION_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
STATUSES = {"candidate", "active", "archived", "rejected", "approved"}
LOCK_KEY = 7_042_018  # pg_advisory_xact_lock 키: 적재기끼리 동시에 돌지 않게 직렬화
# [임시] API 가 model_deployments 로 버전을 골라 보여 주기(5단계) 전까지는 DB 에 예측 버전이 하나만 있어야 한다.
# 5단계가 끝나면 False 로 바꾼다.
SINGLE_VERSION_GUARD = True

# CSV 별 기대 컬럼 (04_export_for_db.py 출력 순서). model_version 은 있으면 검사만 하고 값은 릴리스 버전을 쓴다.
DATA_FILES = {
    "predictions": ("data/predictions.csv", [
        "tool_id", "checkpoint_sec", "is_fresh", "window_age_minutes",
        "p1_prob", "p2_prob", "p1_logit", "p2_logit", "r2_triggered", "r4_triggered"]),
    "alarms": ("data/alarms.csv", [
        "alarm_id", "tool_id", "model_version", "fired_sec", "active_until_sec", "alarm_domain", "tier",
        "is_escalation", "parent_alarm_id", "alarm_prob", "threshold_used", "shap_model_track", "base_logit",
        "history_abs_share_pct", "sensor_abs_share_pct", "eval_match_status", "is_normal_48h_fa",
        "dispatch_fire_lead_hours", "lead_hours_effective", "source_dispatch_id"]),
    "alarm_causes": ("data/alarm_causes.csv", [
        "alarm_id", "model_version", "feature", "rank_in_group", "feature_group", "subsystem", "feature_kr",
        "feature_value", "shap_logit", "direction", "abs_share_pct", "group_abs_share_pct",
        "recommended_action", "shap_method"]),
    "alarm_state": ("data/alarm_state.csv", [
        "tool_id", "model_version", "last_checkpoint_sec", "p1_consec_count", "p2_consec_count",
        "p1_active_until_sec", "p2_active_until_sec", "active_alarm_id", "r2_active_until_sec",
        "r4_active_until_sec"]),
}
OPTIONAL_COLUMNS = {"predictions": {"model_version"}}

# 임시 적재 테이블의 컬럼 타입 (CSV 의 빈 값은 NULL, True/False 는 boolean 으로 읽힌다)
COLUMN_TYPES = {
    "model_version": "text", "tool_id": "varchar(5)", "checkpoint_sec": "bigint", "is_fresh": "boolean",
    "window_age_minutes": "double precision", "p1_prob": "double precision", "p2_prob": "double precision",
    "p1_logit": "double precision", "p2_logit": "double precision", "r2_triggered": "boolean",
    "r4_triggered": "boolean", "alarm_id": "bigint", "fired_sec": "bigint", "active_until_sec": "bigint",
    "alarm_domain": "text", "tier": "text", "is_escalation": "boolean", "parent_alarm_id": "bigint",
    "alarm_prob": "double precision", "threshold_used": "double precision", "shap_model_track": "text",
    "base_logit": "double precision", "history_abs_share_pct": "double precision",
    "sensor_abs_share_pct": "double precision", "eval_match_status": "text", "is_normal_48h_fa": "boolean",
    "dispatch_fire_lead_hours": "double precision", "lead_hours_effective": "double precision",
    "source_dispatch_id": "bigint", "feature": "text", "rank_in_group": "smallint", "feature_group": "text",
    "subsystem": "text", "feature_kr": "text", "feature_value": "double precision",
    "shap_logit": "double precision", "direction": "text", "abs_share_pct": "double precision",
    "group_abs_share_pct": "double precision", "recommended_action": "text", "shap_method": "text",
    "last_checkpoint_sec": "bigint", "p1_consec_count": "smallint", "p2_consec_count": "smallint",
    "p1_active_until_sec": "bigint", "p2_active_until_sec": "bigint", "active_alarm_id": "bigint",
    "r2_active_until_sec": "bigint", "r4_active_until_sec": "bigint",
}


class ReleaseError(Exception):
    """릴리스 파일·내용이 규칙에 맞지 않을 때. 적재는 시작하지 않거나 전부 되돌린다."""


# ---------------------------------------------------------------------------
# 파일 검증 (DB 없이)
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def bundle_digest(bundle: Path) -> str:
    """모델 묶음 전체 해시. ml/mlops/storage.py 의 fingerprint(tree_sha(bundle)) 와 같은 값이다."""
    tree = {p.relative_to(bundle).as_posix(): sha256_file(p)
            for p in sorted(bundle.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
    canonical = json.dumps(tree, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _safe_relpath(rel: str) -> str:
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts or not p.parts or "\\" in rel:
        raise ReleaseError(f"허용되지 않는 경로: {rel!r}")
    return p.as_posix()


def verify_checksums(root: Path) -> dict[str, str]:
    """SHA256SUMS 의 모든 항목을 다시 계산해 비교하고, 목록 밖 파일이 없는지 확인한다."""
    sums_path = root / CHECKSUM_FILE
    if not sums_path.is_file():
        raise ReleaseError(f"{CHECKSUM_FILE} 가 없습니다")
    listed: dict[str, str] = {}
    for n, line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        if not m:
            raise ReleaseError(f"{CHECKSUM_FILE} {n}행 형식 오류")
        rel = _safe_relpath(m.group(2))
        if rel in listed:
            raise ReleaseError(f"{CHECKSUM_FILE} 중복 항목: {rel}")
        listed[rel] = m.group(1)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    actual.discard(CHECKSUM_FILE)
    if missing := sorted(set(listed) - actual):
        raise ReleaseError(f"목록에 있으나 파일이 없음: {missing[:5]}")
    if extra := sorted(actual - set(listed)):
        raise ReleaseError(f"목록에 없는 파일: {extra[:5]}")
    for rel, expected in listed.items():
        if sha256_file(root / rel) != expected:
            raise ReleaseError(f"SHA-256 불일치: {rel}")
    return listed


def csv_header(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f), [])


def check_headers(root: Path) -> dict[str, list[str]]:
    """CSV 머리글이 기대 컬럼과 같은지 확인하고, 실제 머리글 순서를 돌려준다 (COPY 컬럼 순서로 사용)."""
    headers = {}
    for name, (rel, expected) in DATA_FILES.items():
        path = root / rel
        if not path.is_file():
            raise ReleaseError(f"데이터 파일이 없습니다: {rel}")
        header = csv_header(path)
        optional = OPTIONAL_COLUMNS.get(name, set())
        if sorted(set(header) - optional) != sorted(expected) or len(header) != len(set(header)) \
                or not set(header) <= set(expected) | optional:
            raise ReleaseError(f"{rel} 컬럼 불일치: {header}")
        headers[name] = header
    return headers


def read_release(root: Path) -> dict:
    """release.json 을 읽고 필수 값·형식을 검사한다."""
    try:
        meta = json.loads((root / RELEASE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ReleaseError(f"{RELEASE_FILE} 를 읽을 수 없습니다: {error}") from error
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise ReleaseError(f"지원하지 않는 schema_version: {meta.get('schema_version')}")
    version = meta.get("model_version")
    if not isinstance(version, str) or not VERSION_RE.fullmatch(version):
        raise ReleaseError(f"model_version 형식 오류: {version!r}")
    if root.name != version:
        raise ReleaseError(f"폴더 이름({root.name})과 model_version({version})이 다릅니다")
    if meta.get("status") not in STATUSES:
        raise ReleaseError(f"status 는 {sorted(STATUSES)} 중 하나여야 합니다")
    frac = meta.get("available_from_frac")
    if not isinstance(frac, (int, float)) or not 0 <= frac <= 1:
        raise ReleaseError("available_from_frac 는 0~1 숫자여야 합니다")
    window = meta.get("eval_window")
    if window is not None and (not isinstance(window, list) or len(window) != 2 or not window[0] < window[1]):
        raise ReleaseError("eval_window 는 [시작, 끝] 이어야 합니다")
    parent = meta.get("parent_version")
    if parent is not None and (not isinstance(parent, str) or not VERSION_RE.fullmatch(parent) or parent == version):
        raise ReleaseError(f"parent_version 형식 오류: {parent!r}")
    for key in ("metrics", "gate", "trigger"):
        if meta.get(key) is not None and not isinstance(meta[key], dict):
            raise ReleaseError(f"{key} 는 객체(JSON object)여야 합니다")
    deployments = meta.get("deployments") or []
    if not isinstance(deployments, list):
        raise ReleaseError("deployments 는 목록이어야 합니다")
    seen = set()
    for d in deployments:
        if not isinstance(d, dict) or not isinstance(d.get("tool_id"), str) or not isinstance(d.get("from_sec"), int):
            raise ReleaseError(f"deployments 항목 형식 오류: {d!r}")
        if (d["tool_id"], d["from_sec"]) in seen:
            raise ReleaseError(f"deployments 중복: {d!r}")
        seen.add((d["tool_id"], d["from_sec"]))
    if not (root / MANIFEST_FILE).is_file():
        raise ReleaseError(f"{MANIFEST_FILE} 가 없습니다")
    return meta


def thresholds_from_manifest(manifest: dict) -> dict:
    """3h12h(thr_p1, horizons_hours)와 구형 6h24h(*_cal_* 키) manifest 를 모두 지원한다."""
    thr = manifest.get("thresholds") or {}
    horizons = manifest.get("horizons_hours") or [6, 24]
    values = {
        "p1_hours": int(horizons[0]), "p2_hours": int(horizons[1]),
        "thr_p1": thr.get("thr_p1", thr.get("thr_p1_cal_0p8_fa_wk")),
        "thr_p2": thr.get("thr_p2", thr.get("thr_p2_cal_1p5_fa_wk")),
        "debounce_steps": thr.get("debounce_steps"), "cooldown_hours": thr.get("cooldown_hours"),
        "config_fingerprint": manifest.get("config_fingerprint") or manifest.get("source_fingerprint"),
        "model_name": manifest.get("model_name"),
    }
    if missing := [k for k, v in values.items() if v is None]:
        raise ReleaseError(f"manifest 에 필요한 값이 없습니다: {missing}")
    return values


# ---------------------------------------------------------------------------
# DB 적재
# ---------------------------------------------------------------------------
def database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise ReleaseError("DATABASE_URL 환경변수가 없습니다")
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


def _stage(cur, name: str, header: list[str], path: Path) -> int:
    """CSV 를 임시 테이블로 COPY 한다 (스트리밍, 메모리에 전체를 올리지 않음). 읽은 행 수를 돌려준다."""
    cols = sql.SQL(", ").join(sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(COLUMN_TYPES[c])) for c in header)
    cur.execute(sql.SQL("CREATE TEMP TABLE {} ({}) ON COMMIT DROP").format(sql.Identifier(name), cols))
    copy_sql = sql.SQL("COPY {} ({}) FROM STDIN WITH (FORMAT csv, HEADER true)").format(
        sql.Identifier(name), sql.SQL(", ").join(map(sql.Identifier, header)))
    with cur.copy(copy_sql) as copy, path.open("rb") as f:
        if f.read(3) != b"\xef\xbb\xbf":  # UTF-8 BOM 은 건너뛴다
            f.seek(0)
        for block in iter(lambda: f.read(1024 * 1024), b""):
            copy.write(block)
    return cur.execute(sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(name))).fetchone()[0]


def _check_stage_version(cur, stage: str, header: list[str], version: str) -> None:
    if "model_version" not in header:
        return
    bad = cur.execute(sql.SQL("SELECT DISTINCT model_version FROM {} WHERE model_version IS DISTINCT FROM %s LIMIT 3")
                      .format(sql.Identifier(stage)), (version,)).fetchall()
    if bad:
        raise ReleaseError(f"{stage} 의 model_version 이 릴리스 버전({version})과 다릅니다: {[b[0] for b in bad]}")


def _remove_version_data(cur, version: str) -> dict:
    """다시 적재할 때 기존 행을 지운다. 정비 기록 연결은 임시로 풀었다가 적재 후 다시 잇는다."""
    cur.execute("""
        CREATE TEMP TABLE old_alarm_links ON COMMIT DROP AS
        SELECT m.id AS maintenance_id, a.tool_id, a.fired_sec, a.alarm_tier, a.alarm_domain
        FROM maintenance_records m JOIN alarms a ON a.id = m.alarm_id
        WHERE a.model_version = %s""", (version,))
    unlinked = cur.execute("""UPDATE maintenance_records SET alarm_id = NULL
                              WHERE id IN (SELECT maintenance_id FROM old_alarm_links)""").rowcount
    removed = {
        "alarm_state": cur.execute("DELETE FROM alarm_state WHERE model_version = %s", (version,)).rowcount,
        "alarm_causes": cur.execute("""DELETE FROM alarm_causes WHERE alarm_id IN
                                       (SELECT id FROM alarms WHERE model_version = %s)""", (version,)).rowcount,
        "alarms": cur.execute("DELETE FROM alarms WHERE model_version = %s", (version,)).rowcount,
        "predictions": cur.execute("DELETE FROM predictions WHERE model_version = %s", (version,)).rowcount,
        "feature_subsystem_mapping": cur.execute(
            "DELETE FROM feature_subsystem_mapping WHERE model_version = %s", (version,)).rowcount,
    }
    removed["maintenance_links_released"] = unlinked
    return removed


def _upsert_model(cur, root: Path, meta: dict, digest: str, existing, force: bool) -> bool:
    manifest = json.loads((root / MANIFEST_FILE).read_text(encoding="utf-8-sig"))
    fields = thresholds_from_manifest(manifest)
    version = meta["model_version"]
    if existing is not None and existing[0] is not None and existing[0] != digest and not force:
        raise ReleaseError(f"{version} 은 이미 다른 모델 묶음(artifact_sha256={existing[0][:12]}…)으로 등록돼 있습니다. "
                           "버전 이름을 새로 붙이거나 --force 로 교체하세요")
    parent = meta.get("parent_version")
    if parent and not cur.execute("SELECT 1 FROM models WHERE model_version = %s", (parent,)).fetchone():
        raise ReleaseError(f"parent_version {parent} 이 등록돼 있지 않습니다 (먼저 적재하세요)")
    if meta["status"] == "active":
        # 최신 운영 버전은 하나뿐이다(models_single_active). 기존 활성 버전은 교체됨으로 바꾼다.
        cur.execute("""UPDATE models SET status = 'archived', is_active = false
                       WHERE status = 'active' AND model_version <> %s""", (version,))
    window = meta.get("eval_window")
    cur.execute("""
        INSERT INTO models (model_version, model_name, p1_hours, p2_hours, thr_p1, thr_p2, debounce_steps,
                            cooldown_hours, config_fingerprint, artifact_sha256, manifest, status, cycle,
                            parent_version, available_from_frac, eval_window, metrics, gate, trigger,
                            release_tag, is_active)
        VALUES (%(model_version)s, %(model_name)s, %(p1_hours)s, %(p2_hours)s, %(thr_p1)s, %(thr_p2)s,
                %(debounce_steps)s, %(cooldown_hours)s, %(config_fingerprint)s, %(artifact_sha256)s,
                %(manifest)s::jsonb, %(status)s, %(cycle)s, %(parent_version)s, %(available_from_frac)s,
                %(eval_window)s::numrange, %(metrics)s::jsonb, %(gate)s::jsonb, %(trigger)s::jsonb,
                %(release_tag)s, %(is_active)s)
        ON CONFLICT (model_version) DO UPDATE SET
            model_name = EXCLUDED.model_name, p1_hours = EXCLUDED.p1_hours, p2_hours = EXCLUDED.p2_hours,
            thr_p1 = EXCLUDED.thr_p1, thr_p2 = EXCLUDED.thr_p2, debounce_steps = EXCLUDED.debounce_steps,
            cooldown_hours = EXCLUDED.cooldown_hours, config_fingerprint = EXCLUDED.config_fingerprint,
            artifact_sha256 = EXCLUDED.artifact_sha256, manifest = EXCLUDED.manifest, status = EXCLUDED.status,
            cycle = EXCLUDED.cycle, parent_version = EXCLUDED.parent_version,
            available_from_frac = EXCLUDED.available_from_frac, eval_window = EXCLUDED.eval_window,
            metrics = EXCLUDED.metrics, gate = EXCLUDED.gate, trigger = EXCLUDED.trigger,
            release_tag = EXCLUDED.release_tag, is_active = EXCLUDED.is_active""", {
        **fields, "model_version": version, "artifact_sha256": digest, "manifest": json.dumps(manifest),
        "status": meta["status"], "cycle": int(meta.get("cycle", 0)), "parent_version": parent,
        "available_from_frac": float(meta["available_from_frac"]),
        "eval_window": f"[{window[0]},{window[1]})" if window else None,
        "metrics": json.dumps(meta.get("metrics") or {}), "gate": json.dumps(meta["gate"]) if meta.get("gate") else None,
        "trigger": json.dumps(meta["trigger"]) if meta.get("trigger") else None,
        "release_tag": meta.get("release_tag"), "is_active": meta["status"] == "active",
    })
    return existing is None


def _load_data(cur, root: Path, version: str, headers: dict[str, list[str]]) -> dict:
    counts = {}
    # 예측 -------------------------------------------------------------------
    rows = _stage(cur, "stage_predictions", headers["predictions"], root / DATA_FILES["predictions"][0])
    _check_stage_version(cur, "stage_predictions", headers["predictions"], version)
    counts["predictions"] = cur.execute("""
        INSERT INTO predictions (model_version, tool_id, checkpoint_sec, is_fresh, window_age_minutes,
                                 p1_prob, p2_prob, p1_logit, p2_logit, r2_triggered, r4_triggered)
        SELECT %s, tool_id, checkpoint_sec, is_fresh, window_age_minutes,
               p1_prob, p2_prob, p1_logit, p2_logit, r2_triggered, r4_triggered
        FROM stage_predictions""", (version,)).rowcount
    if counts["predictions"] != rows:
        raise ReleaseError("예측 행 수가 CSV 와 다릅니다")

    # 경보: CSV 번호 → 전역 id 대응표를 먼저 만든다 ---------------------------------
    rows = _stage(cur, "stage_alarms", headers["alarms"], root / DATA_FILES["alarms"][0])
    _check_stage_version(cur, "stage_alarms", headers["alarms"], version)
    if cur.execute("SELECT count(*) - count(DISTINCT alarm_id) + count(*) FILTER (WHERE alarm_id IS NULL) "
                   "FROM stage_alarms").fetchone()[0]:
        raise ReleaseError("alarms.csv 의 alarm_id 가 비었거나 중복입니다")
    cur.execute("""CREATE TEMP TABLE alarm_map ON COMMIT DROP AS
                   SELECT alarm_id AS src, nextval(pg_get_serial_sequence('alarms', 'id')) AS new_id
                   FROM stage_alarms""")
    if orphan := cur.execute("""SELECT count(*) FROM stage_alarms s WHERE s.parent_alarm_id IS NOT NULL
                                AND NOT EXISTS (SELECT 1 FROM alarm_map m WHERE m.src = s.parent_alarm_id)""").fetchone()[0]:
        raise ReleaseError(f"부모 경보를 찾을 수 없는 승격 경보 {orphan}건")
    counts["alarms"] = cur.execute("""
        INSERT INTO alarms (id, model_version, tool_id, fired_sec, active_until_sec, alarm_domain, alarm_tier,
                            is_escalation, parent_id, alarm_prob, threshold_used, shap_model_track, base_logit,
                            history_abs_share_pct, sensor_abs_share_pct, eval_match_status, is_normal_48h_fa,
                            lead_hours_effective, source_dispatch_id)
        SELECT m.new_id, %s, s.tool_id, s.fired_sec, s.active_until_sec, s.alarm_domain, s.tier,
               COALESCE(s.is_escalation, false), p.new_id, s.alarm_prob, s.threshold_used, s.shap_model_track,
               s.base_logit, s.history_abs_share_pct, s.sensor_abs_share_pct, s.eval_match_status,
               s.is_normal_48h_fa, s.lead_hours_effective, s.source_dispatch_id
        FROM stage_alarms s
        JOIN alarm_map m ON m.src = s.alarm_id
        LEFT JOIN alarm_map p ON p.src = s.parent_alarm_id""", (version,)).rowcount
    if counts["alarms"] != rows:
        raise ReleaseError("경보 행 수가 CSV 와 다릅니다")

    # 경보 원인 ----------------------------------------------------------------
    rows = _stage(cur, "stage_causes", headers["alarm_causes"], root / DATA_FILES["alarm_causes"][0])
    _check_stage_version(cur, "stage_causes", headers["alarm_causes"], version)
    counts["alarm_causes"] = cur.execute("""
        INSERT INTO alarm_causes (alarm_id, feature_name, rank_in_group, feature_group, subsystem, feature_kr,
                                  feature_value, shap_logit, direction, abs_share_pct, group_abs_share_pct,
                                  recommended_action, shap_method)
        SELECT m.new_id, s.feature, s.rank_in_group, s.feature_group, s.subsystem, s.feature_kr, s.feature_value,
               s.shap_logit, s.direction, s.abs_share_pct, s.group_abs_share_pct, s.recommended_action, s.shap_method
        FROM stage_causes s JOIN alarm_map m ON m.src = s.alarm_id""").rowcount
    if counts["alarm_causes"] != rows:
        raise ReleaseError("경보 원인 중 alarms.csv 에 없는 경보 번호가 있습니다")

    # 경보 상태 ----------------------------------------------------------------
    rows = _stage(cur, "stage_state", headers["alarm_state"], root / DATA_FILES["alarm_state"][0])
    _check_stage_version(cur, "stage_state", headers["alarm_state"], version)
    counts["alarm_state"] = cur.execute("""
        INSERT INTO alarm_state (model_version, tool_id, last_checkpoint_sec, p1_consec_count, p2_consec_count,
                                 p1_active_until_sec, p2_active_until_sec, active_alarm_id, r2_active_until_sec,
                                 r4_active_until_sec)
        SELECT %s, s.tool_id, s.last_checkpoint_sec, s.p1_consec_count, s.p2_consec_count, s.p1_active_until_sec,
               s.p2_active_until_sec, m.new_id, s.r2_active_until_sec, s.r4_active_until_sec
        FROM stage_state s LEFT JOIN alarm_map m ON m.src = s.active_alarm_id
        WHERE s.active_alarm_id IS NULL OR m.new_id IS NOT NULL""", (version,)).rowcount
    if counts["alarm_state"] != rows:
        raise ReleaseError("경보 상태 중 alarms.csv 에 없는 활성 경보 번호가 있습니다")

    # 피처 → 설비 부위 매핑 (묶음에 있으면) -------------------------------------------
    counts["feature_subsystem_mapping"] = 0
    mapping = root / MAPPING_FILE
    if mapping.is_file():
        with mapping.open(encoding="utf-8-sig", newline="") as f:
            records = list(csv.DictReader(f))
        cur.executemany("""
            INSERT INTO feature_subsystem_mapping (model_version, feature_name, feature_order, feature_group,
                                                   subsystem, kr_name, physical_meaning, recommended_action)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
            [(version, r["feature"], i, r["group"], r["subsystem"], r["kr_name"], r["physical_meaning"], r["action"])
             for i, r in enumerate(records)])
        counts["feature_subsystem_mapping"] = len(records)
    return counts


def _relink_maintenance(cur, version: str) -> dict:
    """다시 적재 전 풀어 둔 정비 기록을 같은 (설비, 발령 시각, 등급, 도메인)의 새 경보에 다시 연결한다."""
    relinked = cur.execute("""
        UPDATE maintenance_records m SET alarm_id = x.new_id
        FROM (SELECT DISTINCT ON (k.maintenance_id) k.maintenance_id, a.id AS new_id
              FROM old_alarm_links k
              JOIN alarms a ON a.model_version = %s AND a.tool_id = k.tool_id
               AND a.fired_sec IS NOT DISTINCT FROM k.fired_sec AND a.alarm_tier = k.alarm_tier
               AND a.alarm_domain = k.alarm_domain
              ORDER BY k.maintenance_id, a.id) x
        WHERE m.id = x.maintenance_id""", (version,)).rowcount
    total = cur.execute("SELECT count(*) FROM old_alarm_links").fetchone()[0]
    return {"relinked": relinked, "left_unlinked": total - relinked}


def _remove_pipeline_deployments(cur, version: str) -> int:
    """이 버전의 자동(pipeline) 교대 행을 빼고, 앞 구간을 늘려 빈틈을 메운다. 수동 전환 행은 그대로 둔다."""
    rows = cur.execute("""SELECT id, tool_id, from_sec, to_sec FROM model_deployments
                          WHERE model_version = %s AND source = 'pipeline'
                          ORDER BY tool_id, from_sec FOR UPDATE""", (version,)).fetchall()
    for row_id, tool, from_sec, to_sec in rows:
        cur.execute("DELETE FROM model_deployments WHERE id = %s", (row_id,))
        cur.execute("UPDATE model_deployments SET to_sec = %s WHERE tool_id = %s AND to_sec = %s",
                    (to_sec, tool, from_sec))
    return len(rows)


def _insert_activation(cur, tool: str, version: str, at: int, reason: str | None) -> None:
    """설비 tool 에서 시각 at 부터 version 을 활성으로 끼워 넣는다. at 이후의 다른 교대는 그대로 둔다."""
    first = cur.execute("SELECT min(checkpoint_sec) FROM predictions WHERE model_version = %s AND tool_id = %s",
                        (version, tool)).fetchone()[0]
    if first is None or at < first:
        raise ReleaseError(f"{tool}: {version} 예측이 없는 시각({at})부터 활성화할 수 없습니다 (첫 예측 {first})")
    rows = cur.execute("""SELECT id, model_version, from_sec, to_sec FROM model_deployments
                          WHERE tool_id = %s ORDER BY from_sec FOR UPDATE""", (tool,)).fetchall()
    if any(r[2] == at for r in rows):
        raise ReleaseError(f"{tool}: 시각 {at} 에 이미 다른 교대가 시작됩니다")
    cover = next((r for r in rows if r[2] < at and (r[3] is None or r[3] > at)), None)
    if cover is not None:
        end = cover[3]
        cur.execute("UPDATE model_deployments SET to_sec = %s WHERE id = %s", (at, cover[0]))
    else:
        end = next((r[2] for r in rows if r[2] > at), None)
    cur.execute("""INSERT INTO model_deployments (tool_id, model_version, from_sec, to_sec, source, reason)
                   VALUES (%s, %s, %s, %s, 'pipeline', %s)""", (tool, version, at, end, reason))


def connect(conninfo: str | None = None, wait_seconds: float = 0) -> psycopg.Connection:
    """DB 에 접속한다. wait_seconds 동안은 접속 실패를 재시도한다(컨테이너 기동 직후 init SQL 실행 중에는 TCP 가 닫혀 있음)."""
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            return psycopg.connect(conninfo or database_url())
        except psycopg.OperationalError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(2)


def _check_single_version(cur, version: str) -> None:
    """[임시] API 가 아직 버전 합성 조회(5단계)를 하지 않아, 예측이 두 버전 이상이면 화면에 행이 중복된다."""
    others = [r[0] for r in cur.execute(
        "SELECT DISTINCT model_version FROM predictions WHERE model_version <> %s LIMIT 5", (version,)).fetchall()]
    if others:
        raise ReleaseError(f"DB 에 다른 버전({others})의 예측이 이미 있습니다. API 버전 합성 조회 전까지는 한 버전만 둘 수 있습니다 "
                           "(--allow-multiple 로 무시, 화면 행 중복 주의)")


def load_release(root: Path | str, *, dry_run: bool = False, force: bool = False, actor: str = "pipeline",
                 conninfo: str | None = None, allow_multiple: bool = not SINGLE_VERSION_GUARD,
                 wait_seconds: float = 0) -> dict:
    """릴리스 폴더 하나를 검증하고 적재한다. 결과 요약(dict)을 돌려준다. 실패하면 ReleaseError 또는 DB 오류."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ReleaseError(f"릴리스 폴더가 없습니다: {root}")
    meta = read_release(root)
    sums = verify_checksums(root)
    headers = check_headers(root)
    digest = bundle_digest(root / "bundle")
    if meta.get("artifact_sha256") not in (None, digest):
        raise ReleaseError("release.json 의 artifact_sha256 이 bundle/ 실제 해시와 다릅니다")
    version = meta["model_version"]

    with connect(conninfo, wait_seconds) as conn, conn.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_KEY,))
        if not allow_multiple:
            _check_single_version(cur, version)
        existing = cur.execute("SELECT artifact_sha256 FROM models WHERE model_version = %s FOR UPDATE",
                               (version,)).fetchone()
        removed = _remove_version_data(cur, version) if existing is not None else {}
        registered = _upsert_model(cur, root, meta, digest, existing, force)
        counts = _load_data(cur, root, version, headers)
        maintenance = _relink_maintenance(cur, version) if existing is not None else {}
        dropped = _remove_pipeline_deployments(cur, version)
        for d in sorted(meta.get("deployments") or [], key=lambda d: (d["tool_id"], d["from_sec"])):
            _insert_activation(cur, d["tool_id"], version, d["from_sec"], d.get("reason"))

        detail = {"counts": counts, "removed_before_reload": removed, "maintenance": maintenance,
                  "deployments": {"removed": dropped, "inserted": len(meta.get("deployments") or [])},
                  "artifact_sha256": digest, "files": len(sums), "release_tag": meta.get("release_tag")}
        if registered:
            cur.execute("INSERT INTO model_events (action, model_version, reason, actor, detail) VALUES "
                        "('register', %s, %s, %s, %s::jsonb)",
                        (version, meta.get("note"), actor, json.dumps({"artifact_sha256": digest})))
        gate = meta.get("gate")
        if gate and not existing:
            action = "gate_promote" if gate.get("verdict") == "promote" else "gate_hold"
            cur.execute("INSERT INTO model_events (action, model_version, from_version, reason, actor, detail) "
                        "VALUES (%s, %s, %s, %s, %s, %s::jsonb)",
                        (action, version, meta.get("parent_version"), gate.get("reason"), actor, json.dumps(gate)))
        cur.execute("INSERT INTO model_events (action, model_version, reason, actor, detail) VALUES "
                    "('load', %s, %s, %s, %s::jsonb)",
                    (version, "dry-run" if dry_run else None, actor, json.dumps(detail)))

        summary = {"model_version": version, "status": meta["status"], "registered": registered,
                   "dry_run": dry_run, **detail}
        if dry_run:
            conn.rollback()
        else:
            conn.commit()
    return summary


def release_order(root: Path | str) -> list[Path]:
    """root 아래 릴리스 폴더를 부모(parent_version)가 먼저 오도록 정렬한다. 점(.)으로 시작하는 폴더(전송 중 임시 폴더)는 건너뛴다.

    같은 단계끼리는 (cycle, created_at, 버전 이름) 순. 부모가 목록에 없으면 오류(빈 DB 에 처음부터 다시 적재하는 용도).
    """
    root = Path(root)
    if not root.is_dir():
        raise ReleaseError(f"릴리스 상위 폴더가 없습니다: {root}")
    metas = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        meta = read_release(d)
        metas[meta["model_version"]] = (d, meta)
    ordered: list[Path] = []
    done: set[str] = set()
    pending = sorted(metas.values(), key=lambda x: (x[1].get("cycle") or 0, x[1].get("created_at") or "", x[1]["model_version"]))
    while pending:
        ready = [x for x in pending if x[1].get("parent_version") in (None, *done)]
        if not ready:
            missing = sorted({x[1]["parent_version"] for x in pending})
            raise ReleaseError(f"부모 버전 릴리스를 찾을 수 없거나 순환합니다: {missing}")
        for x in ready:
            ordered.append(x[0])
            done.add(x[1]["model_version"])
        pending = [x for x in pending if x[1]["model_version"] not in done]
    return ordered


def load_all(root: Path | str, *, dry_run: bool = False, force: bool = False, actor: str = "pipeline",
             if_empty: bool = False, allow_multiple: bool = not SINGLE_VERSION_GUARD, wait_seconds: float = 0,
             conninfo: str | None = None) -> dict:
    """root 아래 모든 릴리스를 부모 먼저 순서로 적재한다 (DB 재초기화 후 복원용). 릴리스마다 한 트랜잭션.

    if_empty: models 가 비어 있을 때만 적재한다 (배포할 때마다 실행해도 기존 DB 는 건드리지 않음).
    dry_run: 부모가 적재되지 않으면 자식을 시험할 수 없으므로 파일 검증과 순서 계산만 한다.
    """
    if if_empty and not dry_run:
        # 배포할 때마다 실행되므로, DB 에 이미 데이터가 있으면 폴더 상태(릴리스 여러 개·망가진 폴더)와 무관하게 먼저 끝낸다
        with connect(conninfo, wait_seconds) as conn:
            count = conn.execute("SELECT count(*) FROM models").fetchone()[0]
        if count:
            return {"mode": "all", "skipped": f"models 에 이미 {count}개 버전이 있어 건너뜀", "loaded": []}
    order = release_order(root)
    versions = [p.name for p in order]
    if dry_run:
        for d in order:
            verify_checksums(d)
            check_headers(d)
        return {"mode": "all", "dry_run": True, "order": versions, "loaded": []}
    if len(order) > 1 and not allow_multiple:
        raise ReleaseError(f"릴리스가 {len(order)}개입니다({versions}). API 버전 합성 조회 전까지는 한 버전만 적재할 수 있습니다 "
                           "(--allow-multiple 로 무시)")
    loaded = []
    for d in order:
        s = load_release(d, force=force, actor=actor, conninfo=conninfo, allow_multiple=allow_multiple)
        loaded.append({"model_version": s["model_version"], "counts": s["counts"], "deployments": s["deployments"]})
    return {"mode": "all", "order": versions, "loaded": loaded}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="모델 버전 릴리스 폴더를 검증하고 DB 에 적재한다.")
    parser.add_argument("release_dir", type=Path,
                        help="릴리스 폴더 (예: /app/releases/cooling_3h12h_v1.0). --all 이면 릴리스 상위 폴더 (예: /app/releases)")
    parser.add_argument("--all", action="store_true", help="상위 폴더의 모든 릴리스를 부모 먼저 순서로 적재 (DB 재초기화 후 복원)")
    parser.add_argument("--if-empty", action="store_true", help="--all 과 함께: models 가 비어 있을 때만 적재")
    parser.add_argument("--dry-run", action="store_true", help="검증·적재를 끝까지 해 보고 되돌린다 (DB 변화 없음)")
    parser.add_argument("--force", action="store_true", help="같은 버전 이름의 다른 모델 묶음으로 교체를 허용")
    parser.add_argument("--allow-multiple", action="store_true",
                        help="[임시] 예측 버전이 둘 이상이 되는 적재 허용 (API 합성 조회 전에는 화면 행 중복)")
    parser.add_argument("--wait-db", type=float, default=0, metavar="초", help="DB 접속 실패를 이 시간 동안 재시도")
    parser.add_argument("--actor", default=os.environ.get("MLOPS_ACTOR", "pipeline"), help="감사 이력에 남길 실행 주체")
    args = parser.parse_args(argv)
    allow_multiple = args.allow_multiple or not SINGLE_VERSION_GUARD
    try:
        if args.all:
            summary = load_all(args.release_dir, dry_run=args.dry_run, force=args.force, actor=args.actor,
                               if_empty=args.if_empty, allow_multiple=allow_multiple, wait_seconds=args.wait_db)
        else:
            summary = load_release(args.release_dir, dry_run=args.dry_run, force=args.force, actor=args.actor,
                                   allow_multiple=allow_multiple, wait_seconds=args.wait_db)
    except ReleaseError as error:
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps({"ok": True, **summary}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
