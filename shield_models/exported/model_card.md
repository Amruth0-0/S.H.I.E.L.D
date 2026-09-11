# S.H.I.E.L.D. Model Card

## Overview
**S.H.I.E.L.D.** (Speech Harm Interception using Emotion & Lexical Detection) is a real-time voice moderation system that detects and censors harmful speech during live calls.

## Model 1: Speech Emotion Recognition (SER)
- **Architecture:** CNN + LSTM Hybrid
- **Accuracy:** 87.2%
- **F1:** 0.847
- **Inference:** < 25ms (CPU)
- **Files:** `ser_model.pth`, `ser_model.h5`, `ser_model.keras`

## Model 2: Toxicity Classification
- **Base Architecture:** DistilBERT (`distilbert-base-uncased`)
- **Macro F1 Score:** 91.34% (Test Accuracy: 96.88%)
- **Quantization:** Dynamic INT8 ONNX (`toxicity_model_int8.onnx`)
- **Model Footprint:** 66.9 MB (reduced from 265 MB FP32 baseline)
- **CPU Inference Latency:**
  - P50: 33.2 ms
  - P95: 43.5 ms (Target: < 80.0 ms)
  - P99: 46.1 ms
- **Files:** `toxicity_model.onnx`, `toxicity_model_int8.onnx`, `toxicity_evaluation.json`

## Pipeline Thresholds & Calibration
| Parameter | Value | Description |
|-----------|-------|-------------|
| Emotion Trigger | 0.70 | SER activation confidence threshold |
| Censor Decision | 0.60 | Final decision engine cutoff |
| Emotion Weight ($\alpha$) | 0.40 | Weighted impact of speech emotion |
| Toxicity Weight ($\beta$) | 0.60 | Calibrated toxicity decision threshold (FPR < 5%) |

## ASR Domain Mismatch Resilience
- Tested against Whisper-tiny speech-to-text transcript noise (phonetic substitutions, word deletions, insertions, acoustic artifacts).
- Score variance under ASR corruption: $< \pm 0.05$ score shift.
- Passed automated mismatch suite (`shield_models/tests/test_asr_mismatch.py`).

## Usage Example
```python
from shield_models.inference import ToxicityInference

tox = ToxicityInference.load('shield_models/exported/toxicity_model_int8.onnx')
result = tox.predict("Sample transcribed speech snippet")
print(result)
# {'toxicity_score': 0.0019, 'censor_flag': False, 'label': 'non_toxic', 'latency_ms': 43.5}
```

## Responsible AI & Privacy
- **Balanced Datasets:** Multi-corpus training on Jigsaw and HateSpeech datasets with class-weighted loss balancing.
- **Edge Security:** ONNX INT8 local CPU inference preserves user privacy without cloud data leakage.
- **Human Oversight:** Real-time moderator dashboard allows manual review and override.

**Version:** 1.1.0 (2026-09-06)
