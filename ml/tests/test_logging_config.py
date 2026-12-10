"""공용 로그 설정(mlops/logging_config.py)과 CLI --log-level 연동: 수준 우선순위, stderr 전용 출력, 처리기 중복 방지.

외부 모델·데이터 파일 없이 돈다. 각 테스트는 "wafers.ml" 로거와 환경변수를 원래대로 되돌린다.
"""
import argparse
import importlib.util
import io
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from mlops.logging_config import (DATE_FORMAT, LOG_FORMAT, ROOT_LOGGER_NAME, add_log_level_argument, configure_logging,
                                  get_logger, resolve_level)

ML_DIR = Path(__file__).resolve().parents[1]
SCRIPTS = ML_DIR / "scripts"
LINE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| (?P<level>[A-Z]+) *\| (?P<name>[\w.]+) \| (?P<msg>.*)$")


@pytest.fixture(autouse=True)
def clean_logging(monkeypatch):
    monkeypatch.delenv("WAFERS_LOG_LEVEL", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    root = logging.getLogger(ROOT_LOGGER_NAME)
    saved = (list(root.handlers), root.level, root.propagate)
    for h in list(root.handlers):
        root.removeHandler(h)
    root.setLevel(logging.NOTSET)
    yield root
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in saved[0]:
        root.addHandler(h)
    root.setLevel(saved[1])
    root.propagate = saved[2]


def owned(root):
    return [h for h in root.handlers if getattr(h, "_wafers_ml_handler", False)]


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"_test_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 수준 결정
def test_default_level_is_info(clean_logging):
    assert resolve_level() == logging.INFO
    assert configure_logging() is clean_logging
    assert clean_logging.level == logging.INFO


def test_wafers_env_wins_over_generic_env(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "ERROR")
    assert resolve_level() == logging.ERROR
    monkeypatch.setenv("WAFERS_LOG_LEVEL", "DEBUG")
    assert resolve_level() == logging.DEBUG


def test_explicit_level_overrides_both_env_vars(monkeypatch, clean_logging):
    monkeypatch.setenv("WAFERS_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("LOG_LEVEL", "ERROR")
    configure_logging("warning")
    assert clean_logging.level == logging.WARNING


def test_blank_env_is_treated_as_unset(monkeypatch):
    monkeypatch.setenv("WAFERS_LOG_LEVEL", "  ")
    monkeypatch.setenv("LOG_LEVEL", "critical")
    assert resolve_level() == logging.CRITICAL
    assert resolve_level("") == logging.CRITICAL


@pytest.mark.parametrize("value, expected", [
    ("debug", logging.DEBUG), ("Info", logging.INFO), (" WARNING ", logging.WARNING), ("error", logging.ERROR),
    ("CRITICAL", logging.CRITICAL), (10, logging.DEBUG), (logging.ERROR, logging.ERROR),
])
def test_level_names_are_case_insensitive_and_ints_accepted(value, expected):
    assert resolve_level(value) == expected


@pytest.mark.parametrize("bad", ["TRACE", "verbose", "WARN", "20", 15, 0, True, 3.0])
def test_invalid_level_raises_value_error(bad):
    with pytest.raises(ValueError, match="로그 수준이 올바르지 않습니다"):
        configure_logging(bad)


def test_invalid_env_level_names_the_variable(monkeypatch):
    monkeypatch.setenv("WAFERS_LOG_LEVEL", "loud")
    with pytest.raises(ValueError, match="WAFERS_LOG_LEVEL"):
        configure_logging()


# ---------------------------------------------------------------- 필터·출력 위치 (caplog / capsys)
# caplog 는 conftest 의 wafers_caplog 로 받는다: "wafers.ml" 은 root 로 전파하지 않으므로 처리기를 직접 붙인다.
def test_debug_filtered_at_info_and_emitted_at_debug(wafers_caplog):
    log = get_logger("tests.levels")
    configure_logging("INFO")
    log.debug("debug-hidden")
    log.info("info-shown")
    configure_logging("DEBUG")
    log.debug("debug-shown")
    messages = [r.getMessage() for r in wafers_caplog.records if r.name == log.name]
    assert messages == ["info-shown", "debug-shown"]


def test_warning_level_drops_info_and_keeps_warning_error(wafers_caplog):
    log = get_logger("tests.levels")
    configure_logging("WARNING")
    log.info("info-hidden")
    log.warning("warn-shown")
    log.error("error-shown")
    records = [(r.levelname, r.getMessage()) for r in wafers_caplog.records if r.name == log.name]
    assert records == [("WARNING", "warn-shown"), ("ERROR", "error-shown")]


def test_caplog_set_level_on_wafers_logger_reaches_children(wafers_caplog):
    configure_logging("ERROR")
    wafers_caplog.set_level(logging.DEBUG, logger=ROOT_LOGGER_NAME)
    get_logger("mlops.gate").debug("child-debug")
    assert [r.getMessage() for r in wafers_caplog.records] == ["child-debug"]   # 한 번만 (중복 없음)


def test_logs_go_to_stderr_and_stdout_stays_clean(capsys):
    configure_logging("WARNING")            # 스트림을 주지 않으면 쓰는 순간의 sys.stderr (capsys 로 바뀐 것)
    log = get_logger("tests.stream")
    log.info("info-hidden")
    log.warning("warn-shown")
    log.error("error-shown")
    out, err = capsys.readouterr()
    assert out == ""
    lines = [LINE.match(line) for line in err.splitlines()]
    assert all(lines) and len(lines) == 2
    assert [(m["level"], m["name"], m["msg"]) for m in lines] == [
        ("WARNING", "wafers.ml.tests.stream", "warn-shown"), ("ERROR", "wafers.ml.tests.stream", "error-shown")]


def test_format_pads_level_to_seven_characters():
    buf = io.StringIO()
    configure_logging("INFO", stream=buf)
    get_logger("tests.fmt").info("hello")
    line = buf.getvalue().rstrip("\n")
    assert " | INFO    | wafers.ml.tests.fmt | hello" in line
    assert LOG_FORMAT == "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    assert DATE_FORMAT == "%Y-%m-%d %H:%M:%S"


def test_explicit_stream_receives_logs_instead_of_stderr(capsys):
    buf = io.StringIO()
    configure_logging("INFO", stream=buf)
    get_logger("tests.buf").info("to-buffer")
    out, err = capsys.readouterr()
    assert (out, err) == ("", "")
    assert buf.getvalue().endswith("| wafers.ml.tests.buf | to-buffer\n")


# ---------------------------------------------------------------- 멱등성
def test_repeated_configure_does_not_duplicate_handlers(clean_logging):
    buf = io.StringIO()
    for level in ("INFO", "DEBUG", None, "info"):
        configure_logging(level, stream=buf)
    assert len(owned(clean_logging)) == 1 and len(clean_logging.handlers) == 1
    get_logger("tests.idem").info("emitted-once")
    assert buf.getvalue().count("emitted-once") == 1 and len(buf.getvalue().splitlines()) == 1


def test_default_stream_handler_is_reused(clean_logging):
    configure_logging()
    first = owned(clean_logging)
    configure_logging("DEBUG")
    assert owned(clean_logging) == first


def test_switching_stream_replaces_own_handler_only(clean_logging):
    foreign = logging.NullHandler()
    clean_logging.addHandler(foreign)
    a, b = io.StringIO(), io.StringIO()
    configure_logging(stream=a)
    configure_logging(stream=b)
    assert len(owned(clean_logging)) == 1 and foreign in clean_logging.handlers
    get_logger("tests.switch").info("only-b")
    assert a.getvalue() == "" and "only-b" in b.getvalue()


def test_force_removes_every_handler_on_wafers_logger(clean_logging):
    clean_logging.addHandler(logging.NullHandler())
    configure_logging(force=True)
    assert clean_logging.handlers == owned(clean_logging) and len(clean_logging.handlers) == 1
    assert clean_logging.propagate is False


# ---------------------------------------------------------------- root 처리기와 함께 쓸 때 (중복·stdout 누출 회귀)
@pytest.fixture
def root_stream_handler():
    """logging.basicConfig(stream=...) 처럼 root 에 StreamHandler 를 다는 호출자·프레임워크를 흉내 낸다."""
    root = logging.getLogger()
    added, level = [], root.level

    def attach(stream):
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("ROOT %(message)s"))
        root.addHandler(handler)
        root.setLevel(logging.DEBUG)
        added.append(handler)
        return handler

    yield attach
    for handler in added:
        root.removeHandler(handler)
    root.setLevel(level)


def test_default_configure_stops_at_namespace_and_children_still_reach_it(clean_logging):
    configure_logging()
    assert clean_logging.propagate is False
    child = get_logger("mlops.cycles")
    assert child.propagate is True and child.parent is clean_logging


def test_propagate_can_be_opted_in_explicitly(clean_logging):
    configure_logging(propagate=True)
    assert clean_logging.propagate is True
    configure_logging()                                     # 다시 부르면 기본(False)으로 돌아감
    assert clean_logging.propagate is False


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("root_first", [True, False])
def test_root_stderr_handler_does_not_duplicate_lines(capsys, root_stream_handler, force, root_first):
    if root_first:
        root_stream_handler(sys.stderr)                     # basicConfig(stream=sys.stderr) 후 configure
    configure_logging("INFO", force=force)
    if not root_first:
        root_stream_handler(sys.stderr)                     # configure 후 프레임워크가 root 설정
    get_logger("tests.dup").info("one-record")
    out, err = capsys.readouterr()
    assert out == ""
    assert len(err.splitlines()) == 1 and err.count("one-record") == 1 and "ROOT" not in err
    assert LINE.match(err.strip())["msg"] == "one-record"


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("root_first", [True, False])
def test_root_stdout_handler_cannot_leak_logs_into_stdout_json(capsys, root_stream_handler, force, root_first):
    if root_first:
        root_stream_handler(sys.stdout)                     # basicConfig(stream=sys.stdout)
    configure_logging("DEBUG", force=force)
    if not root_first:
        root_stream_handler(sys.stdout)
    log = get_logger("tests.leak")
    log.debug("d-diag")
    log.info("i-diag")
    log.warning("w-diag")
    log.error("e-diag")
    print(json.dumps({"ok": True}))
    out, err = capsys.readouterr()
    assert out == '{"ok": true}\n' and json.loads(out) == {"ok": True}   # stdout 은 100% JSON
    assert [LINE.match(line)["msg"] for line in err.splitlines()] == ["d-diag", "i-diag", "w-diag", "e-diag"]


@pytest.mark.parametrize("target", ["stdout", "stderr"])
def test_real_process_with_basic_config_keeps_json_and_single_log_line(target):
    code = ("import json, logging, sys; "
            f"logging.basicConfig(stream=sys.{target}, level=logging.DEBUG, format='ROOT %(message)s'); "
            "from mlops.logging_config import configure_logging, get_logger; "
            "configure_logging(); get_logger('tests.proc').info('diagnostic'); print(json.dumps({'ok': True}))")
    env = {k: v for k, v in os.environ.items() if k not in ("WAFERS_LOG_LEVEL", "LOG_LEVEL")}
    done = subprocess.run([sys.executable, "-B", "-c", code], cwd=ML_DIR, capture_output=True, text=True,
                          encoding="utf-8", env=env, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout == '{"ok": true}\n'
    assert len(done.stderr.splitlines()) == 1 and LINE.match(done.stderr.strip())["msg"] == "diagnostic"


def test_get_logger_names_live_under_wafers_ml():
    assert get_logger("mlops.cycles").name == "wafers.ml.mlops.cycles"
    assert get_logger("wafers.ml.scripts.x").name == "wafers.ml.scripts.x"
    assert get_logger().name == get_logger(ROOT_LOGGER_NAME).name == "wafers.ml"
    assert get_logger("mlops.gate").parent.name.startswith("wafers.ml")


def test_library_modules_use_wafers_loggers():
    from mlops import cycles, gate, monitor, pipeline, publish, recalibrate, release, validate_input
    for mod in (cycles, gate, monitor, pipeline, publish, recalibrate, release, validate_input):
        assert mod.LOGGER.name == f"wafers.ml.{mod.__name__}"


# ---------------------------------------------------------------- CLI --log-level
def test_add_log_level_argument_parses_case_insensitively():
    p = add_log_level_argument(argparse.ArgumentParser())
    assert p.parse_args([]).log_level is None
    assert p.parse_args(["--log-level", "debug"]).log_level == "DEBUG"
    with pytest.raises(SystemExit):
        p.parse_args(["--log-level", "trace"])


def test_mlops_cli_parser_accepts_log_level():
    from mlops.demo import parser
    args = parser("t").parse_args(["--models-dir", "m", "--data-dir", "d", "--log-level", "warning"])
    assert args.log_level == "WARNING"


def run_cycles_main(monkeypatch, capsys, tmp_path, *extra):
    rc = load_script("run_cycles")
    summary = {"executed": ["m_v1.1"], "remaining": [], "timeline": [], "cycles": []}
    monkeypatch.setattr(rc, "run_cycles", lambda *a, **k: summary)
    monkeypatch.setattr(rc, "bundle_fa_cap", lambda bundle: 2.0)
    monkeypatch.setattr(sys, "argv", ["run_cycles.py", "--base-release", str(tmp_path / "m_v1.0"),
                                      "--work-dir", str(tmp_path / "work"), "--no-package", *extra])
    assert rc.main() == 0
    out, err = capsys.readouterr()
    return summary, out, err


def test_run_cycles_stdout_is_pure_json_and_logs_go_to_stderr(monkeypatch, capsys, tmp_path):
    summary, out, err = run_cycles_main(monkeypatch, capsys, tmp_path)
    assert json.loads(out) == summary                     # 사람이 읽는 줄이 섞이지 않는다
    assert "작업 폴더" in err and "작업 폴더" not in out


def test_run_cycles_log_level_warning_silences_info(monkeypatch, capsys, tmp_path):
    summary, out, err = run_cycles_main(monkeypatch, capsys, tmp_path, "--log-level", "WARNING")
    assert json.loads(out) == summary and err == ""


def retrain_next_main(monkeypatch, capsys, tmp_path, pre=(), post=()):
    rn = load_script("retrain_next")
    for attr, sub in (("WORK", "work"), ("RELEASES", "releases"), ("DATA_DIR", "data")):
        monkeypatch.setattr(rn, attr, tmp_path / sub)
    (tmp_path / "releases/m_v1.1").mkdir(parents=True)
    summary = {"executed": ["m_v1.1"], "remaining": ["m_v1.2"], "timeline": [{"from_frac": .7, "version": "m_v1.0"}],
               "cycles": [{"cycle": 1, "model_version": "m_v1.1", "verdict": "hold", "status": "rejected",
                           "reason": "오경보 예산 초과"}]}
    monkeypatch.setattr(rn, "run_cycles", lambda *a, **k: summary)
    paths = ["--data-dir", str(tmp_path / "data"), "--releases-root", str(tmp_path / "releases"),
             "--work-dir", str(tmp_path / "work")]
    monkeypatch.setattr(sys, "argv", ["retrain_next.py", *pre, "run", "--dry-run", *paths, *post])
    assert rn.main() == 0
    return capsys.readouterr()


@pytest.mark.parametrize("pre, post", [
    (["--log-level", "debug"], []),     # 하위 명령 앞
    ([], ["--log-level", "debug"]),     # 하위 명령 뒤
])
def test_retrain_next_dry_run_keeps_stdout_json_lines(monkeypatch, capsys, tmp_path, pre, post):
    out, err = retrain_next_main(monkeypatch, capsys, tmp_path, pre, post)
    lines = out.splitlines()
    assert lines and all(isinstance(json.loads(line), dict) for line in lines)
    assert json.loads(lines[-1])["executed"] == ["m_v1.1"]
    assert "[dry-run] 업로드 생략" in err and "output version=m_v1.1" in err
    assert re.search(r"\| WARNING \| wafers\.ml\.scripts\.retrain_next \| 사이클 1 m_v1\.1: hold", err)


def test_retrain_next_log_level_before_subcommand(monkeypatch, capsys, tmp_path):
    rn = load_script("retrain_next")
    monkeypatch.setattr(sys, "argv", ["retrain_next.py", "--log-level", "error", "run", "--dry-run"])
    seen = {}
    monkeypatch.setattr(rn, "configure_logging", lambda level: seen.setdefault("level", level))
    monkeypatch.setattr(rn, "run", lambda a: 0)
    assert rn.main() == 0 and seen["level"] == "ERROR"
    monkeypatch.setattr(sys, "argv", ["retrain_next.py", "run", "--dry-run"])
    seen.clear()
    assert rn.main() == 0 and seen["level"] is None      # 없으면 환경변수 → INFO


def test_retrain_next_failure_is_logged_as_error_on_stderr(monkeypatch, capsys, tmp_path):
    rn = load_script("retrain_next")
    monkeypatch.setattr(sys, "argv", ["retrain_next.py", "run", "--data-dir", str(tmp_path / "x")])
    assert rn.main() == 1                                  # 경로를 바꾸고 --dry-run 이 없으면 거부
    out, err = capsys.readouterr()
    assert out == "" and re.search(r"\| ERROR   \| wafers\.ml\.scripts\.retrain_next \| 실패: .*dry-run", err)


def test_real_process_separates_stdout_json_from_stderr_logs():
    code = ("from mlops.logging_config import configure_logging, get_logger; import json; "
            "configure_logging(); get_logger('tests.proc').info('progress'); print(json.dumps({'ok': True}))")
    env_free = {k: v for k, v in os.environ.items() if k not in ("WAFERS_LOG_LEVEL", "LOG_LEVEL")}
    done = subprocess.run([sys.executable, "-c", code], cwd=ML_DIR, capture_output=True, text=True, encoding="utf-8",
                          env=env_free, timeout=60)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"ok": True}
    assert LINE.match(done.stderr.strip())["msg"] == "progress"


# ---------------------------------------------------------------- 모든 진입점이 --log-level 을 받고 적용하는지
@pytest.mark.parametrize("name, required", [
    ("01_train", []), ("02_evaluate", []), ("03_predict", ["--out-dir", "o"]), ("04_export_for_db", ["--out-dir", "o"]),
])
def test_pipeline_scripts_parse_log_level(monkeypatch, name, required):
    monkeypatch.syspath_prepend(str(SCRIPTS))               # 01~04 는 같은 폴더 모듈(config·alarm …)을 바로 import
    mod = load_script(name)
    assert mod.LOGGER.name == f"wafers.ml.scripts.{name}"
    monkeypatch.setattr(sys, "argv", [name, *required, "--log-level", "debug"])
    assert mod._parse_args().log_level == "DEBUG"
    monkeypatch.setattr(sys, "argv", [name, *required])
    assert mod._parse_args().log_level is None


@pytest.mark.parametrize("name", ["01_train", "02_evaluate", "03_predict", "04_export_for_db", "rollback", "run_cycles",
                                  "retrain_next", "package_release", "publish_release", "verify_run"])
def test_cli_entrypoints_register_and_apply_log_level(name):
    src = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
    assert src.count("add_log_level_argument(") >= 1
    assert re.search(r"configure_logging\(\w+\.log_level\)", src)
    assert "file=sys.stderr" not in src                    # 오류 문구도 로거(stderr)로


@pytest.mark.parametrize("name", ["05_monitor_drift", "06_retrain_and_gate", "07_shadow_eval", "run_rolling_demo"])
def test_wrapper_scripts_inherit_log_level_from_mlops_cli(name):
    assert "from mlops.cli import main" in (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
    assert re.search(r"configure_logging\(args\.log_level\)", (ML_DIR / "mlops/cli.py").read_text(encoding="utf-8"))
