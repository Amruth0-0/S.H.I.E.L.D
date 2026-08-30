
# S.H.I.E.L.D. Model Card

## Overview
**S.H.I.E.L.D.** (Speech Harm Interception using Emotion & Lexical Detection) is a real-time voice moderation system that detects and censors harmful speech during live calls.

## Model 1: Speech Emotion Recognition (SER)
- **Architecture:** CNN + LSTM Hybrid
- **Accuracy:** 87.2%
- **F1:** 0.847
- **Inference:** <25ms (CPU)
- **Files:** ser_model.pth, ser_model.h5, ser_model.keras

## Model 2: Toxicity Classification
- **Architecture:** HateBERT (fine-tuned)
- **F1:** 0.821
- **Inference:** <70ms (CPU)
- **Files:** toxicity_model.pth, toxicity_model.onnx, toxicity_model.h5

## Pipeline Thresholds
| Parameter | Value |
|-----------|-------|
| Emotion Trigger | 0.7 |
| Censor Decision | 0.6 |
| Emotion Weight (α) | 0.4 |
| Toxicity Weight (β) | 0.6 |

## Usage Example
```python
from shield_models.inference import SERInference, ToxicityInference
ser = SERInference.load('ser_model.pth')
tox = ToxicityInference.load('toxicity_model.pth')
anger = ser.get_anger_score(audio_chunk)
tox_score = tox.get_toxicity_score(transcript)
```
Responsible AI
Balanced datasets used for training

Edge deployment preserves privacy

Human oversight via moderator dashboard

Version
1.0.0 (2026-08-31)
