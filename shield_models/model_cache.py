"""
model_cache.py
==============
Local cache for the models S.H.I.E.L.D. would otherwise download on first use:

- the Hugging Face tokenizer of the toxicity model (``distilbert-base-uncased``)
- the Whisper ASR weights (``tiny`` by default)

Fill the cache once while online (``scripts/fetch_models.sh`` or
``python -m shield_models.model_cache``); afterwards the backend loads both
from disk and runs without network access. When the cache is absent the
resolvers return the plain model names, so loading falls back to the usual
Hugging Face Hub / Whisper downloads.

Layout (default ``<repo>/models_cache``, override with ``SHIELD_MODELS_CACHE_DIR``)::

    models_cache/
        tokenizers/distilbert-base-uncased/   # AutoTokenizer.save_pretrained()
        whisper/tiny.pt                       # whisper checkpoint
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


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Cache the tokenizer and Whisper weights for offline use.")
    parser.add_argument("--cache-dir", default=None, help=f"Cache directory (default: ${CACHE_DIR_ENV} or {DEFAULT_CACHE_DIR}).")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help="Hugging Face tokenizer id.")
    parser.add_argument("--whisper", default=DEFAULT_WHISPER_MODEL, help="Whisper model size.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger.info("Model cache: %s", cache_dir(args.cache_dir))
    logger.info("Tokenizer  → %s", fetch_tokenizer(args.tokenizer, args.cache_dir))
    logger.info("Whisper    → %s", fetch_whisper(args.whisper, args.cache_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
