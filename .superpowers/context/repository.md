# Repository Structure

This document explains the purpose of each directory in the repository.

The repository is organized into independent modules to improve maintainability, scalability, and developer productivity.

---

# High-Level Structure

```text
root/

├── frontend/
├── backend/
├── ml/
├── docs/
├── datasets/
├── .superpowers/
└── README.md
```

Each directory has a single responsibility.

---

# frontend/

Contains the React application.

Responsibilities

- Dashboard
- User Interface
- Charts
- Authentication Pages
- WebSocket Client

Example structure

```text
frontend/

src/
components/
pages/
hooks/
services/
contexts/
types/
utils/
assets/
```

---

# backend/

Contains the FastAPI application.

Responsibilities

- REST APIs
- WebSockets
- Authentication
- Session Management
- Decision Engine
- Service Layer

Example structure

```text
backend/

app/
api/
services/
models/
schemas/
core/
utils/
websocket/
tests/
```

---

# ml/

Contains all machine learning code.

Responsibilities

- Training
- Evaluation
- Inference
- Feature Extraction
- Experiments

Example structure

```text
ml/

models/
datasets/
training/
evaluation/
inference/
utils/
```

The ML directory should remain independent of backend implementation.

---

# datasets/

Stores dataset metadata and preprocessing scripts.

Examples

```text
datasets/

ravdess/
crema-d/
meld/
processed/
```

Large datasets should not be committed to Git.

Instead, provide download instructions.

---

# docs/

Contains user-facing documentation.

Examples

- Installation
- API Documentation
- Deployment Guide
- User Guide

The `.superpowers` directory is intended for contributors and AI assistants.

---

# .superpowers/

Contains project knowledge for developers and AI coding assistants.

Structure

```text
.superpowers/

context/
agents/
skills/
prompts/
templates/
examples/
```

This directory should remain implementation-independent.

---

# Configuration Files

Examples

```text
.env.example
.gitignore
docker-compose.yml
requirements.txt
package.json
```

Configuration files should be documented whenever new options are added.

---

# Where New Code Should Go

Frontend UI

→ frontend/

Backend APIs

→ backend/

ML Models

→ ml/

Documentation

→ docs/

AI Knowledge

→ .superpowers/

Do not mix responsibilities across modules.

---

# Repository Rules

- Keep modules independent.
- Avoid circular dependencies.
- Use meaningful directory names.
- Keep configuration separate from application code.
- Document new directories.

---

# Adding a New Feature

A typical feature may involve changes across multiple modules.

Example

```text
Feature

↓

frontend/

↓

backend/

↓

ml/ (optional)

↓

tests/

↓

documentation/
```

Update documentation whenever the architecture or workflow changes.

---

# Related Documents

- architecture.md
- project.md
- coding-standards.md
- development-workflow.md