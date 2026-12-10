import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def wafers_caplog(caplog, monkeypatch):
    """"wafers.ml" 로그를 caplog 로 받는다.

    configure_logging() 은 "wafers.ml" 을 root 로 전파하지 않으므로(중복·stdout 누출 방지) caplog 처리기를
    "wafers.ml" 에 직접 붙인다. 테스트 동안 전파를 끊어 root 쪽 caplog 처리기로 같은 기록이 두 번 들어오지 않게 한다.
    """
    logger = logging.getLogger("wafers.ml")
    monkeypatch.setattr(logger, "propagate", False)
    logger.addHandler(caplog.handler)
    yield caplog
    logger.removeHandler(caplog.handler)
