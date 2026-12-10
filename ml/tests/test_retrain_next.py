"""주기 자동 재학습 스크립트: 상태 저장·복원, 할 일 없음 판단, 업로드 경로 보호 (gh 호출 없음)."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/retrain_next.py"


@pytest.fixture
def rn(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("retrain_next", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "WORK", tmp_path / "work")
    monkeypatch.setattr(mod, "RELEASES", tmp_path / "releases")
    monkeypatch.setattr(mod, "DATA_DIR", tmp_path / "data")
    return mod


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_state_round_trip_keeps_work_and_cycle_releases(rn, tmp_path):
    write(rn.WORK / "cycle1/done.json", {"cycle": 1})
    write(rn.RELEASES / "m_v1.1/release.json", {"model_version": "m_v1.1"})
    write(rn.RELEASES / "m_v1.0/release.json", {"model_version": "m_v1.0"})   # 기준 릴리스는 상태에 안 넣음
    archive = rn.save_state(["m_v1.1"], tmp_path / "state.tar.gz")

    for p in (rn.WORK, rn.RELEASES):
        import shutil
        shutil.rmtree(p)
    rn.restore_state(archive)
    assert json.loads((rn.WORK / "cycle1/done.json").read_text())["cycle"] == 1
    assert (rn.RELEASES / "m_v1.1/release.json").exists()
    assert not (rn.RELEASES / "m_v1.0").exists()


def test_all_done_only_when_every_planned_cycle_finished(rn):
    assert rn.all_done() is False                                          # 상태 없음 → 첫 사이클부터
    write(rn.WORK / "plan.json", {"cycles": [{"cycle": 1}, {"cycle": 2}]})
    write(rn.WORK / "summary.json", {"remaining": ["m_v1.2"], "cycles": [{"model_version": "m_v1.1"}]})
    assert rn.all_done() is False
    write(rn.WORK / "summary.json", {"remaining": [], "cycles": [{"model_version": "m_v1.1"}, {"model_version": "m_v1.2"}]})
    assert rn.all_done() is True


def test_upload_refused_when_paths_are_overridden(rn, tmp_path):
    args = SimpleNamespace(data_dir=tmp_path / "x", releases_root=rn.RELEASES, work_dir=rn.WORK, dry_run=False,
                           fetch=False, base_version="m_v1.0", boundaries="0.7,0.8,0.9,1.0")
    with pytest.raises(ValueError, match="dry-run"):
        rn.run(args)


def test_set_output_appends_to_github_output(rn, tmp_path, monkeypatch):
    out = tmp_path / "gh_out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    rn.set_output(version="m_v1.1", remaining="1")
    assert out.read_text(encoding="utf-8").splitlines() == ["version=m_v1.1", "remaining=1"]
