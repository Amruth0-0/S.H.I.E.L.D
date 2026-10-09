import hashlib
import logging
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
