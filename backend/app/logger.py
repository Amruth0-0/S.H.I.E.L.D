import hashlib
import logging
import re
import sys

def setup_logger(name: str = "shield_backend") -> logging.Logger:
    """Configures and returns a logger instance for the S.H.I.E.L.D. backend."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)

        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)

        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger

logger = setup_logger()


def describe_transcript(text: str) -> str:
    """Log-safe stand-in for transcript text: its length and a short SHA-256.

    Transcripts are personal data, so INFO logs carry only this summary; the
    hash still lets a log line be matched to a stored decision.
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"{len(text)} chars, sha256={digest}"


def enable_transcript_debug_logging() -> None:
    """Lower the backend logger to DEBUG so LOG_TRANSCRIPTS=true output is visible."""
    logger.setLevel(logging.DEBUG)
    for handler in logger.handlers:
        handler.setLevel(logging.DEBUG)


# ``token=<JWT>`` (also ``access_token=`` etc.) in a logged URL query string.
_TOKEN_QUERY = re.compile(r"(token=)[^&\s\"']+", re.IGNORECASE)


def redact_tokens(text: str) -> str:
    """Replace every ``token=<value>`` query parameter in ``text`` with ``token=***``."""
    return _TOKEN_QUERY.sub(r"\1***", text)


class TokenRedactionFilter(logging.Filter):
    """Masks ``?token=`` values in uvicorn's request lines.

    The browser WebSocket API cannot send headers, so /ws/audio takes its JWT
    as a query parameter, and uvicorn would otherwise print it on every
    connect: ``uvicorn.error`` logs ``"WebSocket /ws/audio?token=..."`` and
    ``uvicorn.access`` the HTTP request lines.  Only string arguments are
    rewritten, so uvicorn's access formatter still gets its argument tuple.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_tokens(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(redact_tokens(a) if isinstance(a, str) else a for a in record.args)
        return True


_REDACTED_LOGGERS = ("uvicorn.access", "uvicorn.error")


def install_token_redaction() -> None:
    """Attach TokenRedactionFilter to uvicorn's loggers (idempotent).

    Logger filters survive uvicorn's ``dictConfig``, so installing at app
    import time covers both ``uvicorn app.main:app`` and ``uvicorn.run(app)``.
    """
    for name in _REDACTED_LOGGERS:
        target = logging.getLogger(name)
        if not any(isinstance(f, TokenRedactionFilter) for f in target.filters):
            target.addFilter(TokenRedactionFilter())
