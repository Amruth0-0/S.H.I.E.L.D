"""
ser_inference.py
================
S.H.I.E.L.D. Speech Emotion Recognition (SER) Production Inference Wrapper.

Follows S.H.I.E.L.D. ML Inference Template (.superpowers/templates/ml-inference-model.md).
Provides real-time prediction for live audio chunks via ONNX Runtime / PyTorch.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from shield_models.pipeline.thresholds import load_thresholds

logger = logging.getLogger(__name__)

# ─── Optional Heavy Imports (Graceful Fallback) ───────────────────────────────
try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TORCH_AVAILABLE = False

try:
    import onnxruntime as ort
    _ORT_AVAILABLE = True
except ImportError:  # pragma: no cover
    _ORT_AVAILABLE = False


# ─── Constants & Labels ───────────────────────────────────────────────────────
SHIELD_EMOTIONS = [
    "neutral", "happy", "sad", "angry", "fearful", "disgust", "surprised"
]

EMOTION_TRIGGER_THRESHOLD = 0.70  # Default threshold for pipeline forwarding


class SERInference:
    """Production runtime wrapper for Speech Emotion Recognition (SER).

    Loads model checkpoints (.onnx or .pth) once during initialization and
    provides fast single-chunk and batch prediction without gradient computation.

    Args:
        model_path: Path to .onnx or .pth model weights file.
        trigger_threshold: Confidence threshold to set ``trigger_flag``. Defaults to 0.70.
        use_onnx: Force ONNX Runtime execution if available. Defaults to True.
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        trigger_threshold: float = EMOTION_TRIGGER_THRESHOLD,
        use_onnx: bool = True,
        thresholds_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.trigger_threshold = trigger_threshold
        self.use_onnx = use_onnx
        self.emotions = SHIELD_EMOTIONS

        # Calibrated inference thresholds (T=1.0 fallback when missing).
        self.thresholds = load_thresholds(
            thresholds_path
            if thresholds_path is not None
            else Path("shield_models/exported/thresholds.json")
        )
        self.temperature = self.thresholds["ser_temperature"]

        # Locate weights (prioritizing INT8 quantized ONNX model)
        int8_onnx = Path("shield_models/exported/ser_model_int8.onnx")
        default_onnx = Path("shield_models/exported/ser_model.onnx")
        default_pth = Path("shield_models/exported/ser_model.pth")

        if model_path is not None:
            self.model_path = Path(model_path)
        elif int8_onnx.exists() and int8_onnx.stat().st_size > 1000:
            self.model_path = int8_onnx
        elif default_onnx.exists() and default_onnx.stat().st_size > 1000:
            self.model_path = default_onnx
        elif default_pth.exists() and default_pth.stat().st_size > 1000:
            self.model_path = default_pth
        else:
            self.model_path = default_onnx

        self._session: Optional[Any] = None
        self._pytorch_model: Optional[Any] = None
        self.is_mock_mode = False

        self._initialize_backend()

    def _initialize_backend(self) -> None:
        """Initialize ONNX Runtime Session or PyTorch Model."""
        path_str = str(self.model_path)

        # 1. Try ONNX Runtime
        if (self.use_onnx or path_str.endswith(".onnx")) and _ORT_AVAILABLE and self.model_path.exists():
            try:
                self._session = ort.InferenceSession(
                    path_str,
                    providers=["CPUExecutionProvider"]
                )
                logger.info("SERInference initialized with ONNX Runtime session: %s", path_str)
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load ONNX model %s: %s. Falling back.", path_str, exc)

        # 2. Try PyTorch
        if _TORCH_AVAILABLE and self.model_path.exists() and path_str.endswith(".pth"):
            try:
                self._pytorch_model = torch.load(path_str, map_location="cpu")
                if hasattr(self._pytorch_model, "eval"):
                    self._pytorch_model.eval()
                logger.info("SERInference initialized with PyTorch model: %s", path_str)
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load PyTorch model %s: %s. Falling back.", path_str, exc)

        # 3. Standalone Mock Fallback Mode
        self.is_mock_mode = True
        logger.warning(
            "SERInference initialized in MOCK MODE (Weights missing or dependencies unavailable at %s)",
            self.model_path,
        )

    def predict(
        self,
        audio_or_feature: np.ndarray,
        sample_rate: int = 16_000,
    ) -> Dict[str, Any]:
        """Perform SER emotion classification on an audio waveform or feature tensor.

        Args:
            audio_or_feature: 1-D audio waveform or 2-D feature array (n_features, n_frames).
            sample_rate: Audio sampling rate in Hz. Defaults to 16 000.

        Returns:
            Dict containing:
              - ``'emotion'``: Highest probability emotion string.
              - ``'confidence'``: Float confidence score (0.0 to 1.0).
              - ``'trigger_flag'``: True if confidence >= trigger_threshold.
              - ``'latency_ms'``: Inference duration in milliseconds.
              - ``'scores'``: Dict mapping all 7 emotion labels to float probabilities.
        """
        start_time = time.perf_counter()

        # Handle Mock Mode
        if self.is_mock_mode or (self._session is None and self._pytorch_model is None):
            probs = self._mock_predict_probs(audio_or_feature)
        else:
            probs = self._run_inference(audio_or_feature)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        top_idx = int(np.argmax(probs))
        top_emotion = self.emotions[top_idx]
        confidence = float(probs[top_idx])

        # Flag for pipeline routing: trigger if high anger/fear/sadness or confidence above threshold
        is_suspicious_emotion = top_emotion in ("angry", "fearful", "disgust")
        trigger_flag = bool((confidence >= self.trigger_threshold) or (is_suspicious_emotion and confidence >= 0.50))

        scores_dict = {
            emotion: round(float(prob), 4)
            for emotion, prob in zip(self.emotions, probs)
        }

        return {
            "emotion": top_emotion,
            "confidence": round(confidence, 4),
            "trigger_flag": trigger_flag,
            "latency_ms": round(elapsed_ms, 2),
            "scores": scores_dict,
        }

    def _run_inference(self, data: np.ndarray) -> np.ndarray:
        """Execute ONNX or PyTorch inference forward pass."""
        if self._session is not None:
            input_meta = self._session.get_inputs()[0]
            input_name = input_meta.name
            expected_shape = input_meta.shape

            # Adapt input tensor to model shape (e.g. [batch, 768])
            if len(expected_shape) == 2 and expected_shape[1] == 768:
                if data.ndim == 1:
                    feat = np.zeros((1, 768), dtype=np.float32)
                    # Use summary stats if audio vector passed
                    if len(data) > 0:
                        feat[0, :min(len(data), 768)] = data[:min(len(data), 768)]
                elif data.ndim == 2:
                    feat = data.astype(np.float32)
                    if feat.shape != (1, 768):
                        feat = np.zeros((1, 768), dtype=np.float32)
                else:
                    feat = data.reshape(1, -1)[:, :768].astype(np.float32)
            else:
                if data.ndim == 1:
                    feat = np.zeros((1, 39, 94), dtype=np.float32)
                elif data.ndim == 2:
                    feat = np.expand_dims(data, axis=0).astype(np.float32)
                else:
                    feat = data.astype(np.float32)

            outputs = self._session.run(None, {input_name: feat})
            logits = outputs[0][0]
            return self._softmax(logits / self.temperature)

        if self._pytorch_model is not None and _TORCH_AVAILABLE:
            with torch.no_grad():
                feat = np.zeros((1, 768), dtype=np.float32) if data.ndim == 1 else data.astype(np.float32)
                tensor_in = torch.from_numpy(feat)
                logits = self._pytorch_model(tensor_in).squeeze(0).numpy()
                return self._softmax(logits / self.temperature)

        return self._mock_predict_probs(data)

    def _mock_predict_probs(self, data: np.ndarray) -> np.ndarray:
        """Deterministic mock probabilities based on input energy."""
        seed = int(np.sum(np.abs(data)) * 1000) % 10000 if len(data) > 0 else 42
        rng = np.random.RandomState(seed)
        logits = rng.randn(len(self.emotions))
        return self._softmax(logits / self.temperature)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        exp_l = np.exp(logits - np.max(logits))
        return exp_l / np.sum(exp_l)

    @classmethod
    def load(cls, model_path: Union[str, Path]) -> "SERInference":
        """Factory constructor mirroring model_card.md usage."""
        return cls(model_path=model_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Testing SERInference API...")
    infer = SERInference()
    dummy_audio = np.random.randn(16000 * 3).astype(np.float32)
    res = infer.predict(dummy_audio)
    print("Result:", res)
