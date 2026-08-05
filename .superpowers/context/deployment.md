# Deployment

This document describes how S.H.I.E.L.D. is expected to be deployed.

The goal is to provide a scalable architecture that supports real-time inference while keeping each component independent.

---

# Deployment Philosophy

The deployment architecture should:

- Be modular.
- Be reproducible.
- Support horizontal scaling.
- Minimize latency.
- Separate application logic from infrastructure.

---

# High-Level Deployment

```text
Native Shell (Tauri, installed on user's machine)

↓

React Dashboard (embedded) + System Audio Capture

↓

FastAPI Backend

↓

ML Inference Layer

↓

GPU / CPU

↓

Models

↓

Moderation Results
```

---

# Components

## Frontend

Responsibilities

- Dashboard
- Authentication
- Visualization
- WebSocket Client

Deployment

- Packaged inside the Native Shell (Tauri) as a desktop installer
- No CDN or static web hosting — the app ships to the user's machine, not a browser
- Auto-update handled by the Native Shell, not a web deploy pipeline

---

## Native Shell

Responsibilities

- Application window and overlay
- System audio loopback capture
- Native permissions
- Packaging and auto-update

Deployment

- Per-OS installer (e.g. `.msi`/`.exe` on Windows, `.dmg` on macOS, `.AppImage`/`.deb` on Linux)
- Distributed via GitHub Releases or a dedicated update server
- macOS builds should document the virtual audio driver dependency (e.g. BlackHole) as an install-time prerequisite

---

## Backend

Responsibilities

- REST APIs
- WebSockets
- Session Management
- Decision Engine

Deployment

- Docker Container
- Linux Server
- Cloud VM

---

## Machine Learning

Responsibilities

- SER
- Whisper
- Toxicity Classification

Deployment

- Dedicated inference service
- GPU-enabled server (preferred)
- CPU fallback

---

# Networking

Recommended communication

```text
Frontend

↓

HTTPS

↓

FastAPI

↓

Internal API

↓

ML Services
```

Avoid exposing ML services directly to the internet.

---

# Environment Variables

Examples

```text
API_PORT

MODEL_PATH

WHISPER_MODEL

JWT_SECRET

LOG_LEVEL

DATABASE_URL
```

Do not commit secrets.

Provide an `.env.example` file.

---

# Logging

Every deployment should log

- Requests
- Errors
- Inference latency
- WebSocket events
- Model failures

Use structured logging.

---

# Monitoring

Future monitoring stack

- Prometheus
- Grafana

Useful metrics

- Active sessions
- Average latency
- GPU utilization
- Error rate
- Memory usage

---

# Scaling

As the project grows

```text
Frontend

↓

Load Balancer

↓

Multiple FastAPI Instances

↓

Separate ML Services

↓

GPU Cluster
```

Backend and ML services should scale independently.

---

# Docker

Future deployment should use Docker for

- Backend
- Frontend
- ML Services

Benefits

- Reproducibility
- Easier onboarding
- Consistent environments

---

# CI/CD

Future pipeline

```text
Push

↓

GitHub Actions

↓

Tests

↓

Build

↓

Docker

↓

Deploy
```

---

# Production Checklist

Before deployment

- Environment variables configured
- Models available
- Logging enabled
- Tests passing
- Documentation updated
- Docker image built
- Health checks configured

---

# Future Improvements

Potential additions

- Kubernetes
- Redis
- PostgreSQL
- Celery
- AWS ECS
- Azure AKS
- GCP Cloud Run

Only adopt new infrastructure when justified by project requirements.

---

# Related Documents

- architecture.md
- inference-pipeline.md
- tech-stack.md
- development-workflow.md
