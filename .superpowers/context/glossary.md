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

Responsibilities

- Audio transcription
- Language detection
- Future multilingual support

---

# Toxicity Classification

The task of determining whether text contains harmful or abusive language.

Possible labels

- Safe
- Toxic
- Offensive
- Hate Speech
- Threat
- Harassment

---

# Decision Engine

The component responsible for combining outputs from multiple models into a single moderation decision.

It does not perform inference itself.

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