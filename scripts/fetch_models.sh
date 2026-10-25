#!/usr/bin/env bash
# One-time model setup for offline demos.
#
#   1. git lfs pull   — ONNX weights in shield_models/exported/ (SER + toxicity)
#   2. Cache the DistilBERT tokenizer, the Whisper weights and the
#      faster-whisper (CTranslate2) model into models_cache/
#      (or $SHIELD_MODELS_CACHE_DIR), which the backend then loads from disk.
#
# Usage (from anywhere; needs internet once):
#   scripts/fetch_models.sh [--skip-lfs] [python-interpreter] [-- model_cache args]
# The interpreter defaults to backend/venv/bin/python, then python3.
# Extra models, e.g. also the faster tiny.en (FASTER_WHISPER_MODEL=tiny.en, D13):
#   scripts/fetch_models.sh --skip-lfs -- --faster-whisper tiny.en base.en
# After this, the backend runs with HF_HUB_OFFLINE=1 and no network access.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SKIP_LFS=0
if [[ "${1:-}" == "--skip-lfs" ]]; then
  SKIP_LFS=1
  shift
fi

PYTHON=""
if [[ -n "${1:-}" && "${1}" != "--" ]]; then
  PYTHON="$1"
  shift
fi
if [[ "${1:-}" == "--" ]]; then shift; fi
if [[ -z "$PYTHON" ]]; then
  if [[ -x backend/venv/bin/python ]]; then PYTHON=backend/venv/bin/python; else PYTHON=python3; fi
fi

if [[ "$SKIP_LFS" -eq 0 ]]; then
  if ! git lfs version >/dev/null 2>&1; then
    echo "git-lfs is not installed (https://git-lfs.com). Install it, run 'git lfs install', then re-run." >&2
    exit 1
  fi
  echo "==> git lfs pull (ONNX model weights)"
  git lfs pull
fi

echo "==> Caching tokenizer + Whisper + faster-whisper weights with $PYTHON"
"$PYTHON" -m shield_models.model_cache "$@"

echo "==> Done. Models load from ${SHIELD_MODELS_CACHE_DIR:-$REPO_ROOT/models_cache} without network."
