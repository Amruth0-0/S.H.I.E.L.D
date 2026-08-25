"""
toxicity_inference.py
=====================
S.H.I.E.L.D. Toxicity Classification — Inference API

Provides ``ToxicityInference``, a production-ready wrapper that:
  1. Loads the fine-tuned toxicity model from ONNX (preferred) or
     HuggingFace PyTorch checkpoint (fallback).
  2. Tokenizes input text.
  3. Returns binary toxicity predictions with confidence scores.

This class is the second stage of the S.H.I.E.L.D. moderation pipeline.
It receives transcriptions forwarded by the SER emotion gate.

Domain Mismatch Note
--------------------
The toxicity model is trained on Jigsaw Wikipedia comments.
At inference time it receives ASR transcriptions (Whisper output).
The domain mismatch is documented in docs/model_performance.md.
Avoid aggressive text cleaning that removes context (e.g. speech disfluencies).

Usage
-----
    from shield_models.inference.toxicity_inference import ToxicityInference

    tox = ToxicityInference(onnx_path="shield_models/exported/toxicity_model.onnx")
    result = tox.predict("I hate everyone here and I'll destroy you.")
    # → {"label": "toxic", "confidence": 0.97, "is_toxic": True, "scores": {...}}
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

TOXICITY_LABELS: List[str] = ["non_toxic", "toxic"]
_DEFAULT_MODEL = "distilbert-base-uncased"
_DEFAULT_MAX_LENGTH = 128


# ─── ToxicityInference ────────────────────────────────────────────────────────


class ToxicityInference:
    """Production inference wrapper for the Toxicity classification model.

    Loads from ONNX (low-latency CPU inference) when available, falls back to
    HuggingFace PyTorch when ONNX is not found.

    Args:
        onnx_path: Path to ``toxicity_model.onnx`` or ``toxicity_model_int8.onnx``.
        checkpoint_dir: Path to HuggingFace checkpoint directory (PyTorch fallback).
        model_name: Base model name for tokenizer initialization.
        max_length: Max tokenized sequence length.
        device: PyTorch device for fallback inference.
    """

    def __init__(
        self,
        onnx_path: Optional[str | Path] = None,
        checkpoint_dir: Optional[str | Path] = None,
        model_name: str = _DEFAULT_MODEL,
        max_length: int = _DEFAULT_MAX_LENGTH,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.device = device
        self._session = None       # ONNX session
        self._model = None         # PyTorch HuggingFace fallback
        self._tokenizer = None

        self._load_tokenizer()

        if onnx_path and Path(onnx_path).exists():
            self._load_onnx(Path(onnx_path))
        elif checkpoint_dir and Path(checkpoint_dir).exists():
            self._load_pytorch(Path(checkpoint_dir))
        else:
            logger.warning(
                "No Toxicity model found at provided paths. "
                "Call predict() only after loading a model."
            )

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_tokenizer(self) -> None:
        try:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            logger.info("Tokenizer loaded: %s", self.model_name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load tokenizer: %s", exc)

    def _load_onnx(self, path: Path) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime required: pip install onnxruntime"
            ) from exc
        self._session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        logger.info("Toxicity ONNX model loaded: %s", path)

    def _load_pytorch(self, checkpoint_dir: Path) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification

        self._model = AutoModelForSequenceClassification.from_pretrained(
            str(checkpoint_dir)
        )
        self._model.to(self.device)
        self._model.eval()
        logger.info("Toxicity PyTorch model loaded (fallback): %s", checkpoint_dir)

    # ── Tokenization ──────────────────────────────────────────────────────────

    def _tokenize(self, text: str) -> Dict[str, np.ndarray]:
        """Tokenize a string and return numpy arrays for ONNX or PyTorch."""
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer not loaded.")

        enc = self._tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="np",
        )
        return {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }

    # ── Inference ─────────────────────────────────────────────────────────────

    def _run_onnx(self, tokenized: Dict) -> np.ndarray:
        """Run ONNX inference. Returns logits ``(2,)``."""
        outputs = self._session.run(
            None,
            {
                "input_ids": tokenized["input_ids"],
                "attention_mask": tokenized["attention_mask"],
            },
        )
        return outputs[0][0]  # (2,)

    def _run_pytorch(self, tokenized: Dict) -> np.ndarray:
        """Run HuggingFace PyTorch inference. Returns logits ``(2,)``."""
        import torch
        with torch.no_grad():
            out = self._model(
                input_ids=torch.from_numpy(tokenized["input_ids"]).to(self.device),
                attention_mask=torch.from_numpy(tokenized["attention_mask"]).to(self.device),
            )
        return out.logits.cpu().numpy()[0]  # (2,)

    def predict(
        self,
        text: str,
        return_all_scores: bool = True,
    ) -> Dict:
        """Predict toxicity for a text string.

        Args:
            text: Input text (typically an ASR transcription).
            return_all_scores: Include per-class probability scores.

        Returns:
            Dictionary with keys:

            - ``label`` (str): ``'toxic'`` or ``'non_toxic'``.
            - ``confidence`` (float): Probability of the predicted class.
            - ``is_toxic`` (bool): True if label is ``'toxic'``.
            - ``scores`` (dict): Per-class probabilities (if requested).

        Raises:
            RuntimeError: If no model or tokenizer is loaded.
        """
        if self._session is None and self._model is None:
            raise RuntimeError(
                "No Toxicity model loaded. Provide onnx_path or checkpoint_dir."
            )

        tokenized = self._tokenize(text)

        if self._session is not None:
            logits = self._run_onnx(tokenized)
        else:
            logits = self._run_pytorch(tokenized)

        # Softmax
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()

        pred_idx = int(probs.argmax())
        label = TOXICITY_LABELS[pred_idx]
        confidence = float(probs[pred_idx])

        result: Dict = {
            "label": label,
            "confidence": round(confidence, 4),
            "is_toxic": label == "toxic",
        }
        if return_all_scores:
            result["scores"] = {
                lbl: round(float(probs[i]), 4)
                for i, lbl in enumerate(TOXICITY_LABELS)
            }
        return result

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Run predict() over a list of texts.

        Args:
            texts: List of input strings.

        Returns:
            List of result dictionaries in the same order.
        """
        return [self.predict(t) for t in texts]

    # ── Smoke-test ────────────────────────────────────────────────────────────

    @classmethod
    def smoke_test(
        cls,
        onnx_path: Optional[str] = None,
        checkpoint_dir: Optional[str] = None,
    ) -> None:
        """Verify tokenization and inference plumbing with example texts."""
        tox = cls(
            onnx_path=onnx_path,
            checkpoint_dir=checkpoint_dir,
        )

        # Tokenizer smoke-test (works even without a model)
        if tox._tokenizer:
            tok = tox._tokenize("This is a test sentence for validation.")
            assert tok["input_ids"].shape == (1, _DEFAULT_MAX_LENGTH), (
                f"Token shape mismatch: {tok['input_ids'].shape}"
            )
            print("[Toxicity Smoke Test] Tokenization PASSED.")

        # Structural checks on TOXICITY_LABELS
        assert len(TOXICITY_LABELS) == 2
        assert "toxic" in TOXICITY_LABELS
        assert "non_toxic" in TOXICITY_LABELS
        print("[Toxicity Smoke Test] Label schema PASSED.")

        # If a model is loaded, run inference
        if tox._session is not None or tox._model is not None:
            result = tox.predict("I hate everything about you!")
            assert result["label"] in TOXICITY_LABELS
            assert 0.0 <= result["confidence"] <= 1.0
            print(f"[Toxicity Smoke Test] Inference PASSED — result: {result}")
        else:
            print("[Toxicity Smoke Test] No model loaded — skipping inference check.")


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="S.H.I.E.L.D. Toxicity Inference")
    parser.add_argument("--text", help="Text to classify.")
    parser.add_argument("--onnx", default="shield_models/exported/toxicity_model.onnx")
    parser.add_argument("--checkpoint",
                        default="shield_models/exported/best_toxicity_model")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    if args.smoke_test:
        ToxicityInference.smoke_test(
            onnx_path=args.onnx if Path(args.onnx).exists() else None,
            checkpoint_dir=args.checkpoint if Path(args.checkpoint).exists() else None,
        )
    elif args.text:
        tox = ToxicityInference(
            onnx_path=args.onnx,
            checkpoint_dir=args.checkpoint,
        )
        result = tox.predict(args.text)
        print(json.dumps(result, indent=2))
    else:
        parser.print_help()
