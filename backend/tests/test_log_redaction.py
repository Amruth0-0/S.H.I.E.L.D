"""
test_log_redaction.py
─────────────────────
The /ws/audio JWT arrives as ``?token=<JWT>`` and must never reach the server
log: uvicorn prints WebSocket handshakes on ``uvicorn.error`` and HTTP
request lines on ``uvicorn.access`` (utils/logger.py, TokenRedactionFilter).
"""

from __future__ import annotations

import copy
import io
import logging
import logging.config

import pytest
from uvicorn.config import LOGGING_CONFIG
from uvicorn.logging import AccessFormatter

import app.main  # noqa: F401 — installs the filter at import time
from utils.logger import TokenRedactionFilter, install_token_redaction, redact_tokens

JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJhZG1pbiJ9.c2lnbmF0dXJl"


def _filtered(name: str) -> list:
    return [f for f in logging.getLogger(name).filters if isinstance(f, TokenRedactionFilter)]


@pytest.mark.parametrize("name", ["uvicorn.access", "uvicorn.error"])
def test_filter_installed_once_on_uvicorn_loggers(name):
    install_token_redaction()  # idempotent
    assert len(_filtered(name)) == 1


def test_redact_tokens_keeps_other_query_params():
    assert redact_tokens(f"/ws/audio?token={JWT}&session=abc") == "/ws/audio?token=***&session=abc"
    assert redact_tokens(f"/x?access_token={JWT}") == "/x?access_token=***"
    assert redact_tokens("/health") == "/health"


def test_websocket_handshake_line_is_redacted():
    """uvicorn's own handshake message, logged through uvicorn.error."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    target = logging.getLogger("uvicorn.error")
    target.addHandler(handler)
    old_level = target.level
    target.setLevel(logging.INFO)
    try:
        target.info('%s - "WebSocket %s" [accepted]', "127.0.0.1:5555", f"/ws/audio?token={JWT}")
    finally:
        target.removeHandler(handler)
        target.setLevel(old_level)
    line = stream.getvalue()
    assert JWT not in line
    assert '"WebSocket /ws/audio?token=***" [accepted]' in line


def test_access_line_keeps_uvicorn_format():
    """The access formatter unpacks a 5-tuple; redaction must keep that shape."""
    record = logging.LogRecord(
        "uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:5555", "GET", f"/ws/audio?token={JWT}", "1.1", 101), None,
    )
    assert TokenRedactionFilter().filter(record)
    line = AccessFormatter("%(client_addr)s - \"%(request_line)s\" %(status_code)s").format(record)
    assert JWT not in line
    assert "GET /ws/audio?token=*** HTTP/1.1" in line


def test_filter_survives_uvicorn_logging_config():
    """uvicorn applies LOGGING_CONFIG via dictConfig; existing logger filters stay."""
    names = ("uvicorn", "uvicorn.error", "uvicorn.access")
    saved = {
        n: (lg.handlers[:], lg.level, lg.propagate, lg.disabled)
        for n, lg in ((n, logging.getLogger(n)) for n in names)
    }
    try:
        logging.config.dictConfig(copy.deepcopy(LOGGING_CONFIG))
        assert len(_filtered("uvicorn.access")) == 1
        assert len(_filtered("uvicorn.error")) == 1
    finally:
        for n, (handlers, level, propagate, disabled) in saved.items():
            lg = logging.getLogger(n)
            lg.handlers[:] = handlers
            lg.setLevel(level)
            lg.propagate = propagate
            lg.disabled = disabled
