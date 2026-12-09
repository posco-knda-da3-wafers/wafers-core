"""릴리스 적재기의 DB 없는 검증 단계 테스트: 체크섬·목록·release.json 형식·--all 적재 순서·압축 묶음.

DB 적재(경보 id 재매핑·교대 기록 삽입·멱등성)는 CI 의 '릴리스 적재 + 멱등성 확인' 단계가 실제 PostgreSQL 로 검사한다.
"""
import json
import shutil
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(ROOT / "db/ci"))

from app.jobs import load_release as lr  # noqa: E402
from mlops.release import archive_release, package_release, verify_release  # noqa: E402
import make_seed  # noqa: E402


@pytest.fixture()
def inputs(tmp_path):
    work = tmp_path / "inputs"
    work.mkdir()
    return make_seed.build_inputs(work)


def make(out: Path, inputs, version: str, **kw) -> Path:
    bundle, export = inputs
    kw.setdefault("available_from_frac", 0.7)
    return package_release(version, bundle, export, out, **kw)


def test_valid_release_passes_file_checks(tmp_path, inputs):
    root = make(tmp_path / "rel", inputs, "v1.0", status="active", deploy_from_first_prediction=True)
    meta = lr.read_release(root)
    assert meta["model_version"] == "v1.0" and len(meta["deployments"]) == 20
    assert len(lr.verify_checksums(root)) == 7  # bundle 2 + data 4 + release.json
    assert set(lr.check_headers(root)) == set(lr.DATA_FILES)
    assert lr.bundle_digest(root / "bundle") == meta["artifact_sha256"]  # ml/mlops/storage.py 규칙과 같은 해시
    assert verify_release(root)["model_version"] == "v1.0"


def test_tampered_file_is_rejected(tmp_path, inputs):
    root = make(tmp_path / "rel", inputs, "v1.0")
    with (root / "data/alarms.csv").open("a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(lr.ReleaseError, match="SHA-256 불일치: data/alarms.csv"):
        lr.verify_checksums(root)
    with pytest.raises(ValueError):
        verify_release(root)


def test_extra_and_missing_files_are_rejected(tmp_path, inputs):
    root = make(tmp_path / "rel", inputs, "v1.0")
    (root / "data/extra.txt").write_text("x")
    with pytest.raises(lr.ReleaseError, match="목록에 없는 파일"):
        lr.verify_checksums(root)
    (root / "data/extra.txt").unlink()
    (root / "data/alarm_state.csv").unlink()
    with pytest.raises(lr.ReleaseError, match="파일이 없음"):
        lr.verify_checksums(root)


def test_path_traversal_in_checksums_is_rejected(tmp_path, inputs):
    root = make(tmp_path / "rel", inputs, "v1.0")
    sums = root / lr.CHECKSUM_FILE
    sums.write_text(sums.read_text(encoding="utf-8") + "0" * 64 + "  ../outside.txt\n", encoding="utf-8")
    with pytest.raises(lr.ReleaseError, match="허용되지 않는 경로"):
        lr.verify_checksums(root)


@pytest.mark.parametrize("patch, message", [
    ({"schema_version": 2}, "schema_version"),
    ({"status": "live"}, "status"),
    ({"available_from_frac": 1.5}, "available_from_frac"),
    ({"eval_window": [0.9, 0.8]}, "eval_window"),
    ({"parent_version": "v1.0"}, "parent_version"),          # 자기 자신
    ({"deployments": [{"tool_id": "01M01", "from_sec": "1"}]}, "deployments"),
    ({"gate": "promote"}, "gate"),
])
def test_release_json_validation(tmp_path, inputs, patch, message):
    root = make(tmp_path / "rel", inputs, "v1.0")
    meta = json.loads((root / lr.RELEASE_FILE).read_text(encoding="utf-8"))
    meta.update(patch)
    (root / lr.RELEASE_FILE).write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(lr.ReleaseError, match=message):
        lr.read_release(root)


def test_folder_name_must_match_version(tmp_path, inputs):
    root = make(tmp_path / "rel", inputs, "v1.0")
    renamed = root.rename(root.with_name("v1.0-copy"))
    with pytest.raises(lr.ReleaseError, match="폴더 이름"):
        lr.read_release(renamed)


def test_header_mismatch_is_rejected(tmp_path, inputs):
    root = make(tmp_path / "rel", inputs, "v1.0")
    path = root / "data/predictions.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace("p2_prob", "p2_probability")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(lr.ReleaseError, match="컬럼 불일치"):
        lr.check_headers(root)


def test_all_orders_parents_first_and_skips_dot_dirs(tmp_path, inputs):
    out = tmp_path / "rel"
    # 이름순·생성순과 다르게 부모 관계를 만든다: a_v2 ← z_v1 (부모) , m_v3 ← a_v2
    make(out, inputs, "z_v1", status="active")
    make(out, inputs, "m_v3", cycle=2, parent_version="a_v2")
    make(out, inputs, "a_v2", cycle=1, parent_version="z_v1")
    shutil.copytree(out / "z_v1", out / ".incoming-123")  # 전송 중 임시 폴더 → 건너뜀
    assert [p.name for p in lr.release_order(out)] == ["z_v1", "a_v2", "m_v3"]
    result = lr.load_all(out, dry_run=True)
    assert result["order"] == ["z_v1", "a_v2", "m_v3"] and result["loaded"] == []


def test_all_rejects_missing_parent(tmp_path, inputs):
    out = tmp_path / "rel"
    make(out, inputs, "v1.1", parent_version="v1.0")
    with pytest.raises(lr.ReleaseError, match="부모 버전"):
        lr.release_order(out)


def test_all_refuses_multiple_versions_until_api_composition(tmp_path, inputs):
    out = tmp_path / "rel"
    make(out, inputs, "v1.0", status="active")
    make(out, inputs, "v1.1", parent_version="v1.0")
    assert lr.SINGLE_VERSION_GUARD  # 5단계(API 합성 조회) 후 False 로 바꾸면 이 테스트도 정리
    with pytest.raises(lr.ReleaseError, match="한 버전만"):
        lr.load_all(out, conninfo="postgresql://invalid")  # DB 접속 전에 거부


def test_archive_is_deterministic_and_rooted_at_version(tmp_path, inputs):
    root = make(tmp_path / "rel", inputs, "v1.0")
    first = archive_release(root, tmp_path / "dist1")
    second = archive_release(root, tmp_path / "dist2")
    assert first.name == "v1.0.tar.gz" and first.read_bytes() == second.read_bytes()
    with tarfile.open(first, "r:gz") as tar:
        names = tar.getnames()
        assert all(n == "v1.0" or n.startswith("v1.0/") for n in names)
        assert all(m.isfile() or m.isdir() for m in tar.getmembers())
        tar.extractall(tmp_path / "x", filter="data")
    lr.verify_checksums(tmp_path / "x/v1.0")
