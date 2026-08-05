# Technology Stack

This document describes the technologies used throughout the S.H.I.E.L.D. project and the responsibility of each technology.

The goal is to maintain consistency across the repository and provide contributors with a clear understanding of why each technology has been chosen.

---

# High-Level Stack

| Layer                | Technology                                           |
| -------------------- | ---------------------------------------------------- |
| Frontend             | React                                                |
| Native Shell         | Tauri (Rust)                                         |
| System Audio Capture | cpal (Rust) + OS loopback APIs (WASAPI / Core Audio) |
| Language             | TypeScript, Rust                                     |
| Styling              | Tailwind CSS                                         |
| Backend              | FastAPI                                              |
| API                  | REST + WebSockets                                    |
| Machine Learning     | PyTorch                                              |
| Speech-to-Text       | OpenAI Whisper                                       |
| NLP                  | Hugging Face Transformers                            |
| Version Control      | Git + GitHub                                         |
| Containerization     | Docker (Future)                                      |

---

# Frontend

## React

Purpose

- Build the moderation dashboard
- Manage UI state
- Render live updates
- Handle routing

Responsibilities

- Authentication
- Dashboard
- Session Monitoring
- Live Charts
- Alert System

The frontend should never perform inference.

The React application is packaged inside a native shell (see Tauri below) rather than shipped as a plain browser page. Browser-only APIs (`getUserMedia`, `MediaRecorder`) are no longer sufficient on their own — audio capture is delegated to the native layer.

---

## Tauri (Native Shell)

Purpose

- Package the existing React dashboard as a standalone desktop application.
- Provide an always-on-top overlay window during voice calls (Discord, Meet, etc.).
- Grant access to OS-level system audio, which browsers cannot reach.

Responsibilities

- Application window + overlay lifecycle
- IPC bridge between the Rust backend-of-the-shell and the React frontend
- Native permissions handling (mic + system audio, per OS)
- Auto-update and distribution (installer per platform)

Guidelines

- Keep the React codebase as unchanged as possible — Tauri wraps it, it does not replace it.
- All OS-specific audio code lives in the Rust layer (`src-tauri/`), never in React components.
- Expose native audio capture to the frontend through a typed IPC command, mirroring the shape of the existing WebSocket event types where possible.

---

## System Audio Capture (cpal + OS Loopback)

Purpose

- Capture audio _output_ from other applications (e.g. a Discord call), not just the user's microphone — this is the capability a browser tab cannot provide.

Responsibilities

- Windows: WASAPI loopback capture
- macOS: Core Audio (may require a virtual audio driver, e.g. BlackHole, due to OS sandboxing)
- Linux: PulseAudio / PipeWire monitor source
- Normalize captured audio into the same 250ms chunk format the backend already expects, so the FastAPI/WebSocket contract does not change

This module should stay isolated behind a stable interface so the ML/backend pipeline requires zero changes regardless of which OS captured the audio.

---

## TypeScript

Purpose

Improve reliability through static typing.

Use TypeScript for:

- Components
- Hooks
- API responses
- Shared models
- Utility functions

Avoid using `any`.

---

## Tailwind CSS

Purpose

Rapid UI development.

Guidelines

- Prefer utility classes
- Keep components reusable
- Avoid inline styles
- Use responsive layouts

---

# Backend

## FastAPI

Purpose

Provide REST APIs and WebSocket endpoints.

Responsibilities

- Authentication
- Session Management
- Streaming
- Decision Engine
- API Layer

Business logic should live in services rather than route handlers.

---

## WebSockets

Purpose

Enable real-time communication.

Used for

- Audio Streaming
- Live Dashboard Updates
- Moderation Events

Prefer WebSockets over polling for continuous communication.

---

# Machine Learning

## PyTorch

Purpose

Deep learning framework.

Used for

- Model Training
- Model Evaluation
- Inference

---

## Whisper

Purpose

Speech-to-Text.

Responsibilities

- Audio Transcription
- Multi-language Support (Future)

Treat Whisper as an independent inference component.

---

## Hugging Face Transformers

Purpose

Natural Language Processing.

Responsibilities

- Toxicity Detection
- Text Classification
- Future NLP Tasks

Avoid modifying pretrained models directly.

---

# Development Tools

## Git

Used for

- Version Control
- Branch Management
- Code Reviews

---

## GitHub

Used for

- Repository Hosting
- Pull Requests
- Issues
- Project Management

---

## Docker (Future)

Purpose

Provide reproducible development and deployment environments.

Future responsibilities

- Backend Container
- ML Container
- Frontend Container

---

# Future Technologies

Potential future additions

- Redis
- PostgreSQL
- Celery
- Kubernetes
- Prometheus
- Grafana
- NGINX
- AWS

These technologies should only be introduced when justified by project requirements.

---

# Technology Selection Principles

When introducing a new dependency:

- Solve a real problem.
- Prefer mature libraries.
- Minimize external dependencies.
- Keep the stack consistent.
- Document new technologies.

---

# Related Documents

- project.md
- architecture.md
- repository.md
- deployment.md
