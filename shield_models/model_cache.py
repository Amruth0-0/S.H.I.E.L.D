"""
model_cache.py
==============
Local cache for the models S.H.I.E.L.D. would otherwise download on first use:

- the Hugging Face tokenizer of the toxicity model (``distilbert-base-uncased``)
- the Whisper ASR weights (``tiny`` by default)
- the faster-whisper CTranslate2 models (``base.en`` by default, D26; ``ASR_ENGINE=faster``)

Fill the cache once while online (``scripts/fetch_models.sh`` or
``python -m shield_models.model_cache``); afterwards the backend loads both
from disk and runs without network access. When the cache is absent the
resolvers return the plain model names, so loading falls back to the usual
Hugging Face Hub / Whisper downloads.

Layout (default ``<repo>/models_cache``, override with ``SHIELD_MODELS_CACHE_DIR``)::

    models_cache/
        tokenizers/distilbert-base-uncased/   # AutoTokenizer.save_pretrained()
        whisper/tiny.pt                       # whisper checkpoint
        faster-whisper/base.en/model.bin      # Systran/faster-whisper-base.en snapshot
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR_ENV = "SHIELD_MODELS_CACHE_DIR"
DEFAULT_CACHE_DIR = REPO_ROOT / "models_cache"
DEFAULT_TOKENIZER = "distilbert-base-uncased"
DEFAULT_WHISPER_MODEL = "tiny"
DEFAULT_FASTER_WHISPER_MODEL = "base.en"
FASTER_WHISPER_REPO = "Systran/faster-whisper-{name}"
#: Pinned Hub revisions, so every machine caches the same weights.
FASTER_WHISPER_REVISIONS = {
    "tiny.en": "0d3d19a32d3338f10357c0889762bd8d64bbdeba",
    "base.en": "3d3d5dee26484f91867d81cb899cfcf72b96be6c",
}
FASTER_WHISPER_FILES = ["config.json", "model.bin", "tokenizer.json", "vocabulary.*"]

PathLike = Union[str, Path]


def cache_dir(override: Optional[PathLike] = None) -> Path:
    """The cache directory: ``override``, else ``$SHIELD_MODELS_CACHE_DIR``, else the default.

    Relative paths are resolved against the repository root.
    """
    raw = override or os.environ.get(CACHE_DIR_ENV) or DEFAULT_CACHE_DIR
    path = Path(raw).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def tokenizer_dir(name: str = DEFAULT_TOKENIZER, root: Optional[PathLike] = None) -> Path:
    return cache_dir(root) / "tokenizers" / name


def whisper_checkpoint(size: str = DEFAULT_WHISPER_MODEL, root: Optional[PathLike] = None) -> Path:
    return cache_dir(root) / "whisper" / f"{size}.pt"


def faster_whisper_dir(name: str = DEFAULT_FASTER_WHISPER_MODEL, root: Optional[PathLike] = None) -> Path:
    return cache_dir(root) / "faster-whisper" / name


def resolve_tokenizer(name: str = DEFAULT_TOKENIZER, root: Optional[PathLike] = None) -> str:
    """Local tokenizer directory when cached, else ``name`` (Hub id or existing path)."""
    local = tokenizer_dir(name, root)
    if (local / "tokenizer_config.json").is_file():
        return str(local)
    return name


def resolve_whisper(size: str = DEFAULT_WHISPER_MODEL, root: Optional[PathLike] = None) -> str:
    """Local Whisper checkpoint path when cached, else ``size``.

    ``whisper.load_model`` accepts either a model name or a checkpoint path.
    """
    local = whisper_checkpoint(size, root)
    if local.is_file():
        return str(local)
    return size


def resolve_faster_whisper(name: str = DEFAULT_FASTER_WHISPER_MODEL, root: Optional[PathLike] = None) -> str:
    """Local CTranslate2 model directory when cached, else ``name``.

    ``faster_whisper.WhisperModel`` accepts either a model name or a directory.
    """
    local = faster_whisper_dir(name, root)
    if (local / "model.bin").is_file():
        return str(local)
    return name


def fetch_tokenizer(name: str = DEFAULT_TOKENIZER, root: Optional[PathLike] = None) -> Path:
    """Download ``name`` from the Hugging Face Hub and save it into the cache."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    target = tokenizer_dir(name, root)
    AutoTokenizer.from_pretrained(name).save_pretrained(target)
    return target


def fetch_whisper(size: str = DEFAULT_WHISPER_MODEL, root: Optional[PathLike] = None) -> Path:
    """Download the Whisper ``size`` checkpoint (SHA-256 verified by whisper) into the cache."""
    import whisper  # noqa: PLC0415

    target_dir = whisper_checkpoint(size, root).parent
    target_dir.mkdir(parents=True, exist_ok=True)
    # load_model downloads <size>.pt into download_root and checks its hash.
    whisper.load_model(size, device="cpu", download_root=str(target_dir))
    return whisper_checkpoint(size, root)


def fetch_faster_whisper(name: str = DEFAULT_FASTER_WHISPER_MODEL, root: Optional[PathLike] = None) -> Path:
    """Download ``Systran/faster-whisper-<name>`` (pinned revision when known) into the cache."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    target = faster_whisper_dir(name, root)
    snapshot_download(
        FASTER_WHISPER_REPO.format(name=name),
        revision=FASTER_WHISPER_REVISIONS.get(name),
        local_dir=str(target),
        allow_patterns=FASTER_WHISPER_FILES,
    )
    return target


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Cache the tokenizer and Whisper weights for offline use.")
    parser.add_argument("--cache-dir", default=None, help=f"Cache directory (default: ${CACHE_DIR_ENV} or {DEFAULT_CACHE_DIR}).")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help="Hugging Face tokenizer id.")
    parser.add_argument("--whisper", default=DEFAULT_WHISPER_MODEL, help="Whisper model size.")
    parser.add_argument(
        "--faster-whisper",
        nargs="*",
        default=[DEFAULT_FASTER_WHISPER_MODEL],
        metavar="NAME",
        help=f"faster-whisper models to cache (default: {DEFAULT_FASTER_WHISPER_MODEL}; none to skip).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("Model cache: %s", cache_dir(args.cache_dir))
    logger.info("Tokenizer  → %s", fetch_tokenizer(args.tokenizer, args.cache_dir))
    logger.info("Whisper    → %s", fetch_whisper(args.whisper, args.cache_dir))
    for name in args.faster_whisper:
        logger.info("faster-whisper → %s", fetch_faster_whisper(name, args.cache_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
