"""
ser_inference.py
================
S.H.I.E.L.D. Speech Emotion Recognition — Inference API

Provides ``SERInference``, a production-ready wrapper that:
  1. Loads a trained SER model from ONNX (preferred) or PyTorch fallback.
  2. Extracts MFCC features from a raw audio path.
  3. Returns emotion predictions with confidence scores.
  4. Implements the configurable emotion gate that decides whether to
     forward an audio segment to the downstream toxicity classifier.

Emotion Gate Rule (configured per project spec)
------------------------------------------------
Forward to toxicity if:
  - confidence  > 0.7  (user-specified threshold)
  - OR emotion  ∈ { angry, fearful, disgust }

Usage
-----
    from shield_models.inference.ser_inference import SERInference

    ser = SERInference(onnx_path="shield_models/exported/ser_model.onnx")
    result = ser.predict("path/to/audio.wav")
    # → {"emotion": "angry", "confidence": 0.91, "scores": {...}, "forward_to_toxicity": True}

    if result["forward_to_toxicity"]:
        # Pass audio to Whisper → ToxicityInference
        ...
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np

logger = logging.getLogger(__name__)

# ─── Emotion taxonomy (must stay in sync with text_preprocessing.py) ─────────

EMOTION_LABELS: List[str] = [
    "neutral", "happy", "sad", "angry", "fearful", "disgust", "surprised"
]

# Emotions that always forward to the toxicity classifier regardless of confidence
SUSPICIOUS_EMOTIONS: Set[str] = {"angry", "fearful", "disgust"}

# Default confidence threshold for forwarding
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.7

# Default MFCC feature settings (match feature_extractor.py)
_N_MFCC = 39
_SR = 16_000
_N_FRAMES = 94
_HOP_LENGTH = 512


# ─── SERInference ─────────────────────────────────────────────────────────────


class SERInference:
    """Production inference wrapper for the SER model.

    Loads from ONNX when available for low-latency CPU inference; falls back
    to PyTorch if ONNX is not found.

    Args:
        onnx_path: Path to the ``ser_model.onnx`` or ``ser_model_int8.onnx`` file.
        pytorch_checkpoint: Path to ``best_ser_model.pt`` (PyTorch fallback).
        confidence_threshold: Minimum confidence to forward to toxicity.
            Defaults to 0.7.
        suspicious_emotions: Set of emotion labels that always trigger forwarding.
        device: PyTorch device for fallback mode. Defaults to ``'cpu'``.
    """

    def __init__(
        self,
        onnx_path: Optional[str | Path] = None,
        pytorch_checkpoint: Optional[str | Path] = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        suspicious_emotions: Set[str] = SUSPICIOUS_EMOTIONS,
        device: str = "cpu",
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.suspicious_emotions = suspicious_emotions
        self.device = device
        self._session = None       # ONNX session
        self._model = None         # PyTorch fallback
        self._n_features = _N_MFCC

        if onnx_path and Path(onnx_path).exists():
            self._load_onnx(Path(onnx_path))
        elif pytorch_checkpoint and Path(pytorch_checkpoint).exists():
            self._load_pytorch(Path(pytorch_checkpoint))
        else:
            logger.warning(
                "No SER model found at provided paths. "
                "Call predict() only after loading a model."
            )

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_onnx(self, path: Path) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime required for ONNX inference: pip install onnxruntime"
            ) from exc
        self._session = ort.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        logger.info("SER ONNX model loaded: %s", path)

    def _load_pytorch(self, path: Path) -> None:
        import torch
        from shield_models.training.ser_model import build_ser_model

        ckpt = torch.load(str(path), map_location=self.device)
        arch = ckpt.get("arch", "cnn_lstm")
        n_features = ckpt.get("n_features", _N_MFCC)
        hidden_dim = ckpt.get("hidden_dim", 256)
        dropout = ckpt.get("dropout", 0.3)

        self._n_features = n_features
        self._model = build_ser_model(
            arch=arch, n_features=n_features,
            hidden_dim=hidden_dim, dropout=dropout,
        )
        self._model.load_state_dict(ckpt["model_state_dict"])
        self._model.eval()
        logger.info("SER PyTorch model loaded (fallback): %s", path)

    # ── Feature extraction ────────────────────────────────────────────────────

    @staticmethod
    def _extract_features(
        audio_path: str | Path,
        n_mfcc: int = _N_MFCC,
        sr: int = _SR,
        n_frames: int = _N_FRAMES,
    ) -> np.ndarray:
        """Load a WAV file and extract MFCC features.

        Returns:
            NumPy array of shape ``(n_mfcc, n_frames)`` as float32.
        """
        try:
            import librosa
        except ImportError as exc:
            raise ImportError(
                "librosa required for feature extraction: pip install librosa"
            ) from exc

        y, _ = librosa.load(str(audio_path), sr=sr, mono=True)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=_HOP_LENGTH)

        # Pad or truncate to fixed n_frames
        if mfcc.shape[1] < n_frames:
            pad = n_frames - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0, 0), (0, pad)), mode="constant")
        else:
            mfcc = mfcc[:, :n_frames]

        return mfcc.astype(np.float32)

    # ── Inference ─────────────────────────────────────────────────────────────

    def _run_onnx(self, features: np.ndarray) -> np.ndarray:
        """Run ONNX inference. Returns logits as numpy array."""
        inp = features[np.newaxis, :, :]  # (1, C, T)
        outputs = self._session.run(None, {"features": inp})
        return outputs[0][0]  # (NUM_CLASSES,)

    def _run_pytorch(self, features: np.ndarray) -> np.ndarray:
        """Run PyTorch inference. Returns logits as numpy array."""
        import torch
        x = torch.from_numpy(features).unsqueeze(0)  # (1, C, T)
        with torch.no_grad():
            logits = self._model(x)
        return logits.numpy()[0]  # (NUM_CLASSES,)

    def predict(
        self,
        audio_path: str | Path,
        return_all_scores: bool = True,
    ) -> Dict:
        """Predict emotion from an audio file.

        Args:
            audio_path: Path to a ``.wav`` / ``.flac`` / ``.mp3`` audio file.
            return_all_scores: Whether to include per-emotion probabilities.

        Returns:
            Dictionary with keys:

            - ``emotion`` (str): Predicted emotion label.
            - ``confidence`` (float): Probability of the predicted emotion.
            - ``scores`` (dict): Per-emotion probabilities (if requested).
            - ``forward_to_toxicity`` (bool): Whether to send to toxicity model.

        Raises:
            RuntimeError: If no model has been loaded.
        """
        if self._session is None and self._model is None:
            raise RuntimeError(
                "No SER model loaded. Provide onnx_path or pytorch_checkpoint."
            )

        features = self._extract_features(audio_path, n_mfcc=self._n_features)

        if self._session is not None:
            logits = self._run_onnx(features)
        else:
            logits = self._run_pytorch(features)

        # Softmax
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()

        pred_idx = int(probs.argmax())
        emotion = EMOTION_LABELS[pred_idx]
        confidence = float(probs[pred_idx])

        result: Dict = {
            "emotion": emotion,
            "confidence": round(confidence, 4),
            "forward_to_toxicity": self.should_forward_to_toxicity(emotion, confidence),
        }
        if return_all_scores:
            result["scores"] = {
                label: round(float(probs[i]), 4)
                for i, label in enumerate(EMOTION_LABELS)
            }
        return result

    def should_forward_to_toxicity(self, emotion: str, confidence: float) -> bool:
        """Apply the emotion gate rule.

        Forward to toxicity if:
          - ``confidence > self.confidence_threshold`` (default 0.7), OR
          - ``emotion`` is in the suspicious emotions set
            (``{angry, fearful, disgust}``).

        Args:
            emotion: Predicted emotion label.
            confidence: Prediction confidence in [0, 1].

        Returns:
            True if the audio segment should be forwarded.
        """
        return confidence > self.confidence_threshold or emotion in self.suspicious_emotions

    # ── Batch inference ───────────────────────────────────────────────────────

    def predict_batch(self, audio_paths: List[str | Path]) -> List[Dict]:
        """Run predict() over a list of audio files.

        Args:
            audio_paths: List of audio file paths.

        Returns:
            List of result dictionaries in the same order as input.
        """
        return [self.predict(p) for p in audio_paths]

    # ── CLI smoke-test ────────────────────────────────────────────────────────

    @classmethod
    def smoke_test(cls, onnx_path: Optional[str] = None) -> None:
        """Validate the inference API with a synthetic sine-wave audio file."""
        import tempfile
        import soundfile as sf

        sr = _SR
        duration = 3.0
        freq = 220.0
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        wave = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, wave, sr)
            tmp_path = tmp.name

        ser = cls(onnx_path=onnx_path)

        # Even without a real model, test feature extraction
        features = cls._extract_features(tmp_path)
        assert features.shape == (_N_MFCC, _N_FRAMES), (
            f"Feature shape mismatch: {features.shape}"
        )

        # Test gate logic independently
        assert ser.should_forward_to_toxicity("angry", 0.5) is True
        assert ser.should_forward_to_toxicity("neutral", 0.5) is False
        assert ser.should_forward_to_toxicity("neutral", 0.8) is True
        assert ser.should_forward_to_toxicity("fearful", 0.3) is True

        print("[SER Smoke Test] PASSED — feature extraction and gate logic verified.")


# ─── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="S.H.I.E.L.D. SER Inference")
    parser.add_argument("--audio", help="Path to audio file for prediction.")
    parser.add_argument("--onnx", default="shield_models/exported/ser_model.onnx")
    parser.add_argument("--checkpoint",
                        default="shield_models/exported/best_ser_model.pt")
    parser.add_argument("--threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    if args.smoke_test:
        SERInference.smoke_test(onnx_path=args.onnx if Path(args.onnx).exists() else None)
    elif args.audio:
        ser = SERInference(
            onnx_path=args.onnx,
            pytorch_checkpoint=args.checkpoint,
            confidence_threshold=args.threshold,
        )
        result = ser.predict(args.audio)
        import json
        print(json.dumps(result, indent=2))
    else:
        parser.print_help()
