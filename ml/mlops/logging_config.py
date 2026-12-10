"""ML 진단 로그 설정 (표준 라이브러리 logging 만 사용).

모든 로거는 "wafers.ml" 아래에 둔다. 진입점(CLI 스크립트)만 configure_logging() 을 부르고,
라이브러리 모듈은 get_logger(__name__) 로 로거를 받아 쓰기만 한다.

  - 로그는 기본으로 sys.stderr 에만 쓴다. CLI 의 stdout 은 기계가 읽는 JSON 결과 전용으로 남긴다.
  - 수준 우선순위: 인자 level > 환경변수 WAFERS_LOG_LEVEL > 환경변수 LOG_LEVEL > "INFO"
  - 여러 번 불러도 처리기(handler)가 늘어나지 않는다.
  - 설정한 "wafers.ml" 로거는 상위(root)로 전파하지 않는다(propagate=False). 호출자·프레임워크가 root 에
    처리기를 달아도(logging.basicConfig 등) 같은 줄이 두 번 찍히거나 stdout 으로 새지 않는다.
    하위 로거(wafers.ml.*)는 그대로 "wafers.ml" 로 전파된다. pytest caplog 는 caplog.handler 를 "wafers.ml" 에
    직접 붙여 확인한다(ml/tests/conftest.py 의 wafers_caplog).
  - configure_logging() 을 부르지 않은 라이브러리 사용(예: api 가 mlops.release 를 import)에서는 로깅 기본 동작대로
    root 로 전파되어 호스트 애플리케이션의 설정을 따른다.

[실행 예]
  python ml/scripts/run_cycles.py --base-release ... --log-level DEBUG   # 사이클·학습 진행 세부까지
  WAFERS_LOG_LEVEL=WARNING python ml/scripts/retrain_next.py run --dry-run  # hold·감시 경고와 오류만
"""
from __future__ import annotations

import logging
import os
import sys
from typing import IO

ROOT_LOGGER_NAME = "wafers.ml"
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
DEFAULT_LEVEL = "INFO"
ENV_VARS = ("WAFERS_LOG_LEVEL", "LOG_LEVEL")
LEVEL_NAMES = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_LEVELS = {name: getattr(logging, name) for name in LEVEL_NAMES}
_HANDLER_MARK = "_wafers_ml_handler"


class _CurrentStderrHandler(logging.StreamHandler):
    """쓰는 순간의 sys.stderr 로 보낸다 (pytest capsys·리다이렉트가 나중에 바뀌어도 따라감).

    표준 라이브러리 logging.lastResort 처리기와 같은 방식이다.
    """

    def __init__(self) -> None:
        super().__init__(sys.stderr)

    @property
    def stream(self):  # type: ignore[override]
        return sys.stderr

    @stream.setter
    def stream(self, _value) -> None:
        pass


def resolve_level(level: str | int | None = None) -> int:
    """로그 수준을 숫자로 바꾼다. 이름(대소문자 무관) 또는 logging 상수(10·20·30·40·50)를 받는다."""
    source = "level 인자"
    if level is None or (isinstance(level, str) and not level.strip()):
        level, source = DEFAULT_LEVEL, "기본값"
        for env in ENV_VARS:
            value = os.environ.get(env, "").strip()
            if value:
                level, source = value, f"환경변수 {env}"
                break
    if isinstance(level, bool):
        raise ValueError(f"로그 수준이 올바르지 않습니다 ({source}): {level!r}")
    if isinstance(level, int):
        if level in _LEVELS.values():
            return level
        raise ValueError(f"로그 수준이 올바르지 않습니다 ({source}): {level!r} "
                         f"(허용: {', '.join(f'{n}={v}' for n, v in _LEVELS.items())})")
    if isinstance(level, str):
        name = level.strip().upper()
        if name in _LEVELS:
            return _LEVELS[name]
    raise ValueError(f"로그 수준이 올바르지 않습니다 ({source}): {level!r} (허용: {', '.join(LEVEL_NAMES)}, 대소문자 무관)")


def _owned_handlers(logger: logging.Logger) -> list[logging.Handler]:
    return [h for h in logger.handlers if getattr(h, _HANDLER_MARK, False)]


def _target(handler: logging.Handler):
    return None if isinstance(handler, _CurrentStderrHandler) else getattr(handler, "stream", None)


def configure_logging(level: str | int | None = None, *, stream: IO[str] | None = None,
                      force: bool = False, propagate: bool = False) -> logging.Logger:
    """"wafers.ml" 로거에 수준과 처리기 하나를 건다. 설정한 로거를 돌려준다.

    level  : 이름(대소문자 무관)·logging 상수·None(환경변수 → INFO). 잘못된 값이면 ValueError.
    stream : 출력 대상. None 이면 쓰는 순간의 sys.stderr.
    force  : True 면 "wafers.ml" 로거에 붙은 처리기를 (다른 코드가 단 것까지) 모두 떼고 새로 건다.
    propagate : 기본 False — root 처리기로 다시 보내지 않는다(중복 출력·stdout 누출 방지).
                root 쪽 처리기로도 받아야 하는 호출자만 True 로 명시한다.
    """
    numeric = resolve_level(level)
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    stale = list(logger.handlers) if force else [h for h in _owned_handlers(logger) if _target(h) is not stream]
    for handler in stale:   # 스트림은 닫지 않는다 (sys.stderr·호출자 소유)
        logger.removeHandler(handler)
    if not _owned_handlers(logger):
        handler = _CurrentStderrHandler() if stream is None else logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
        setattr(handler, _HANDLER_MARK, True)
        logger.addHandler(handler)
    logger.setLevel(numeric)
    logger.propagate = bool(propagate)
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """"wafers.ml" 아래 로거. get_logger(__name__) → "wafers.ml.mlops.cycles" 처럼 붙인다."""
    if not name or name == ROOT_LOGGER_NAME:
        return logging.getLogger(ROOT_LOGGER_NAME)
    if name.startswith(ROOT_LOGGER_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")


def add_log_level_argument(parser, *, default=None):
    """CLI 파서에 --log-level 을 같은 모양으로 단다. 하위 명령 파서에는 default=argparse.SUPPRESS 를 준다."""
    parser.add_argument(
        "--log-level", default=default, type=str.upper, choices=LEVEL_NAMES, metavar="LEVEL",
        help=f"진단 로그 수준 ({'·'.join(LEVEL_NAMES)}, 대소문자 무관). "
             "기본: WAFERS_LOG_LEVEL → LOG_LEVEL → INFO. 로그는 stderr 로만 나가고 stdout 은 결과 JSON 전용")
    return parser
