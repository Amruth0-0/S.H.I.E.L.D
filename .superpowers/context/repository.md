# Repository Structure

This document explains the purpose of each directory in the repository.

The repository is organized into independent modules to improve maintainability, scalability, and developer productivity.

---

# High-Level Structure

```text
root/

├── frontend/           React dashboard + src-tauri/ (Rust native shell)
├── backend/            FastAPI app, pipeline services, evaluation scripts
├── shield_models/      ML package: training, preprocessing, exported ONNX models
├── shield_analytics/   Offline aggregation and reporting of moderation data
├── scripts/            shield.sh (one-command launcher), setup_virtual_sink.sh, fetch_models.sh
├── docs/               User manual, demo script
├── datasets/           Dataset notes; raw data lives in datasets/raw (git-ignored)
├── .superpowers/       Knowledge base for contributors and AI assistants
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

app/            FastAPI entrypoint
config/         settings and pipeline thresholds
models/         database tables and data access
views/          request/response schemas, WebSocket payloads
controllers/    REST and WebSocket endpoints
services/       audio streaming and session services
pipeline/       moderation pipeline and decision engine
auth/           auth helpers
utils/          logger, audio level
evaluation/     offline evaluation scripts
tests/
```

---

# shield_models/

Contains all machine learning code.

Responsibilities

- Training (`training/`)
- Preprocessing and feature extraction (`preprocessing/`)
- Inference wrappers (`inference/`) and model notes (`ser/docs/`)
- Exported models and the model card (`exported/`, weights via Git LFS)
- Fetchers for the live test set corpora (`live_eval/`)

End-to-end evaluation of the running pipeline lives in `backend/evaluation/`
(`live_eval.py`, `decision_latency.py`, `public_test_set.py`), because it drives
the backend's own services.

The ML package should remain independent of backend implementation.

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

- `user-manual.md`: install, audio routing, using the app
- `demo-script.md`: live demo plan and viva preparation

Installation for developers is in the root `README.md`; API documentation is
served by FastAPI at `/docs`.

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

→ shield_models/

Pipeline evaluation

→ backend/evaluation/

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

shield_models/ (optional)

↓

tests/

↓

.superpowers/context/ and docs/
```

Update documentation whenever the architecture or workflow changes.

---

# Related Documents

- architecture.md
- project.md
- coding-standards.md
- development-workflow.md