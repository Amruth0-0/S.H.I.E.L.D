# Glossary

This document defines common terminology used throughout the S.H.I.E.L.D. project.

The purpose is to establish a shared vocabulary for developers, reviewers, researchers, and AI coding assistants.

---

# AI

Artificial Intelligence.

A broad field focused on building systems capable of performing tasks that typically require human intelligence.

---

# Machine Learning (ML)

A subset of AI where models learn patterns from data instead of being explicitly programmed.

---

# Deep Learning

A subset of Machine Learning based on neural networks with multiple layers.

---

# Inference

The process of using a trained model to make predictions on new data.

Example

Audio → Emotion Prediction

---

# Training

The process of learning model parameters from a dataset.

Training happens offline.

Inference happens during application runtime.

---

# Speech Emotion Recognition (SER)

The task of identifying a speaker's emotional state directly from speech.

Examples

- Happy
- Angry
- Sad
- Fearful
- Neutral

---

# Speech-to-Text (STT)

The process of converting spoken language into written text.

S.H.I.E.L.D. uses Whisper for STT.

---

# Whisper

OpenAI's speech recognition model used for transcription.

S.H.I.E.L.D. runs Whisper base.en on CPU through faster-whisper (CTranslate2,
int8; D13, D26) with bounded decoding: English only, greedy (temperature 0,
beam size 1), and no conditioning on the previous text.
Multilingual support is out of scope.

---

# Toxicity Classification

The task of determining whether text contains harmful or abusive language.

The current model is a binary DistilBERT classifier. Its P(toxic) is mapped to
three labels:

- **toxic:** P(toxic) ≥ 0.70
- **offensive:** P(toxic) ≥ 0.50
- **safe:** otherwise

Multi-class labels (hate speech, threat, harassment) are future work.

---

# Decision Engine

The component responsible for combining outputs from multiple models into a single moderation decision.

It does not perform inference itself.

---

# Fusion Score

`0.4 × emotion confidence + 0.6 × P(toxic)`. The decision engine compares it with
the mask (0.55) and mute (0.70) thresholds.

---

# Moderation Actions

- **allow:** play the audio unchanged.
- **warn:** play the audio and alert the dashboard.
- **mask:** replace the flagged audio with a 1 kHz beep.
- **mute:** replace the flagged audio with silence.
- **flag_for_review:** ASR failed, so a human should check the audio.

---

# SER Gate

Only utterances in which at least one 0.5 s chunk has
P(angry) + P(disgust) + P(fearful) ≥ 0.40 are transcribed. This saves compute,
but calm speech is never checked for toxicity.

---

# Utterance Window

The audio sent to Whisper in one call. It runs from the start of an utterance to
0.5 s of silence, or is cut at 4 s with 0.5 s of overlap.

---

# Hallucination Guard

A filter that discards Whisper output that is repetitive, low-confidence or
probably non-speech, so the toxicity model never sees it.

---

# Delay Buffer

The native shell holds captured audio for 2.0 s before playback. A decision can
change only the audio still inside the buffer.

---

# Sequence Number (seq)

A 32-bit counter the shell attaches to every 250 ms frame. Decisions name an
inclusive seq range so the shell can find the audio they apply to.

---

# Moderation Event

A structured object describing a moderation decision.

Typically contains

- Session ID
- Emotion
- Toxicity
- Confidence
- Severity
- Recommended action

---

# WebSocket

A protocol providing full-duplex communication between the frontend and backend.

Used for

- Audio streaming
- Live dashboard updates
- Moderation alerts

---

# REST API

An HTTP-based interface used for request-response communication.

Used for

- Authentication
- Configuration
- Session management

---

# Feature Extraction

The process of transforming raw audio into representations that ML models can understand.

Examples

- MFCC
- Mel Spectrogram
- Chroma Features

---

# MFCC

Mel Frequency Cepstral Coefficients.

One of the most common audio features used in speech processing.

---

# Mel Spectrogram

A visual representation of sound using the Mel frequency scale.

Often used as input to deep learning models.

---

# Transformer

A neural network architecture widely used in Natural Language Processing.

Examples

- BERT
- RoBERTa
- DistilBERT

---

# Hugging Face

An ecosystem providing pretrained transformer models, datasets, and inference tools.

Used for toxicity classification.

---

# PyTorch

The primary deep learning framework used throughout the project.

Used for

- Training
- Evaluation
- Inference

---

# Confidence Score

A numerical estimate representing how certain a model is about its prediction.

Higher confidence generally indicates more reliable predictions.

---

# Latency

The time required to process a request from input to output.

The project prioritizes low-latency inference for real-time moderation.

---

# GPU Inference

Running machine learning models on Graphics Processing Units to improve prediction speed.

---

# Session

A continuous voice conversation being monitored by the system.

Each session has a unique identifier and associated moderation events.

---

# Real-Time Processing

Processing data immediately as it is received rather than waiting for the complete input.

---

# Loose Coupling

A software design principle where components communicate through well-defined interfaces while minimizing direct dependencies.

---

# Scalability

The ability of the system to handle increased workload by efficiently utilizing additional resources.

---

# Observability

The ability to understand the internal state of the system using logs, metrics, and monitoring.

---

# Related Documents

- project.md
- architecture.md
- inference-pipeline.md
- tech-stack.md
- datasets.md