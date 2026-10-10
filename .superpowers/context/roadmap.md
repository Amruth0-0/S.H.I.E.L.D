# Project Roadmap

This roadmap outlines the planned evolution of the S.H.I.E.L.D. project.

It is intended to communicate the project's long-term direction rather than track individual tasks. Day-to-day work should be managed using GitHub Issues and Pull Requests.

---

# Vision

Build a production-ready, real-time voice moderation platform capable of analyzing live conversations through speech processing, emotion recognition, speech-to-text, and toxicity detection.

The project should be modular, scalable, and easy to extend with new machine learning models and moderation policies.

---

# Development Principles

Every milestone should improve at least one of the following:

- Detection accuracy
- Inference speed
- Scalability
- Reliability
- User experience
- Developer experience
- Documentation

---

# Phase 1 — Foundation

Status: ✅ Completed / In Progress

Goals

- Repository setup
- Project architecture
- Documentation
- Frontend foundation
- FastAPI backend
- WebSocket communication
- Initial ML integration

Deliverables

- Project structure
- Authentication
- WebSocket server
- React dashboard
- Whisper integration
- SER integration
- Basic toxicity classification

---

# Phase 2 — Core Intelligence + Live Intercept

Status: implemented; evaluation in progress (see `decisions.md`, `results-and-limitations.md`)

Goals

Improve moderation quality and achieve genuine real-time prevention (not just detection).

Features

- Rule-based Decision Engine (fusion score)
- Confidence scoring
- Emotion-aware moderation
- Better toxicity detection
- Session management
- Real-time alerts
- **Flagship: Client-side delay buffer for live audio intercept (Issue #7)**

Deliverables

- Rule-based decision engine with fusion scoring
- Unified moderation score (SER + toxicity weighted combination)
- Improved inference pipeline with per-stage latency instrumentation
- Client-side playback delay buffer (Native Shell, Rust/cpal)
- Audio intercept and substitution (silence / beep before playback)
- Late-decision fallback handling and audit logging
- Evaluation scripts: p50/p95/p99 latency, miss rate, false-mute rate, buffer trade-off table
- Research paper evaluation data for live-intervention claim: measured on a frozen
  public test set (CREMA-D + MuTox, 584 clips) with `backend/evaluation/live_eval.py`
  and `decision_latency.py`

See `context/delay-buffer-intercept.md` for full design details.

---

# Phase 3 — Model Improvements

Goals

Improve model quality, and make every reported number reproducible.

Current state (2026-10-09; details in `shield_models/exported/model_card.md`)

- SER v2 (wav2vec2-base layer 3 + MLP, trained externally): 72.7 % on unseen RAVDESS speakers;
  latency measured on a Colab VM only.
- Toxicity (DistilBERT, binary, trained externally): Jigsaw test macro-F1 0.913.
- Spoken toxicity (2026-10-10, default): the Jigsaw model fine-tuned on MuTox natural speech by
  `shield_models/training/train_toxicity.py`; MuTox devtest F1 0.413 → 0.481, ROC-AUC 0.739 → 0.797
  (int8, precision-first: recall 0.71 → 0.39; Jigsaw test F1 0.842 → 0.818).
- SER v2 has a committed recipe (same architecture, not the same weights); the original Jigsaw model
  cannot be reproduced. No hyperparameter search has been run.

Next steps

- Spoken toxicity recall: more spoken training data, or a lower `PIPELINE_OFFENSIVE_THRESHOLD` chosen on
  validation (MuTox dev: P 0.30 / R 0.70 at 0.2)
- Live-style SER test set; SER accuracy on 0.5 s chunks vs whole utterances (or a 1–2 s window)
- Accuracy of the int8 SER model
- Toxicity accuracy on Whisper transcripts; toxicity latency benchmark with recorded hardware
- SER latency on the demo machine
- Identity-term bias audit of the toxicity model
- Multi-class toxicity (hate speech / threat / harassment) so all decision-engine rules are reachable
- Fine-tune the top wav2vec2 layers; hyperparameter search once training is reproducible

Deliverables

- Every metric in the model card traceable to a committed evaluation artifact
- Better accuracy
- Faster inference
- Improved robustness

---

# Phase 4 — Dashboard Improvements

Goals

Provide moderators with richer insights.

Features

- Live conversation timeline
- Emotion visualization
- Toxicity trends
- Historical sessions
- Search and filtering
- Analytics

Deliverables

- Interactive dashboard
- Better user experience

---

# Phase 5 — Scalability

Goals

Prepare the system for production workloads.

Possible work

- Docker
- Redis
- PostgreSQL
- GPU inference
- Background workers
- Caching
- API rate limiting

Deliverables

- Production deployment
- Horizontal scaling
- Improved reliability

---

# Phase 6 — Advanced AI

Possible future features

- Speaker diarization
- Context-aware moderation
- Multi-speaker conversations
- Streaming Whisper
- Multi-language support
- Voice biometrics
- Model ensembles

---

# Phase 7 — Cloud Deployment

Potential targets

- AWS
- Azure
- Google Cloud

Possible services

- Docker
- Kubernetes
- ECS
- Cloud Run
- S3
- Cloud Storage

---

# Research Opportunities

Future research directions include

- Multimodal moderation
- Audio + Video moderation
- Context-aware transformers
- Continual learning
- Federated learning
- Explainable AI
- Reinforcement learning for moderation

---

# Success Metrics

Technical

- Low latency
- High accuracy
- Stable inference
- Reliable WebSocket communication

Engineering

- High test coverage
- Clean architecture
- Modular code
- Comprehensive documentation

User Experience

- Responsive dashboard
- Actionable moderation alerts
- Clear visualizations

---

# Out of Scope

The following are not currently planned:

- Video moderation
- Face recognition
- Speaker identification
- Automatic user banning
- Full social media moderation platform

---

# Related Documents

- project.md
- architecture.md
- deployment.md
- development-workflow.md