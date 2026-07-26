# Technology Stack

This document describes the technologies used throughout the S.H.I.E.L.D. project and the responsibility of each technology.

The goal is to maintain consistency across the repository and provide contributors with a clear understanding of why each technology has been chosen.

---

# High-Level Stack

| Layer | Technology |
|---------|------------|
| Frontend | React |
| Language | TypeScript |
| Styling | Tailwind CSS |
| Backend | FastAPI |
| API | REST + WebSockets |
| Machine Learning | PyTorch |
| Speech-to-Text | OpenAI Whisper |
| NLP | Hugging Face Transformers |
| Version Control | Git + GitHub |
| Containerization | Docker (Future) |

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