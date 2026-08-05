# AI Agents

This directory defines the specialized AI agents used throughout the S.H.I.E.L.D. project.

Each agent has a clearly defined responsibility and ownership area. Rather than acting as a general-purpose coding assistant, every agent focuses on a specific domain of the project.

The goal is to improve development quality by encouraging specialization, reducing unnecessary context switching, and maintaining architectural consistency.

---

# Agent Philosophy

Every agent should:

- Understand its area of responsibility.
- Read the relevant project context before making changes.
- Avoid modifying components owned by other agents unless necessary.
- Communicate assumptions clearly.
- Follow the project's coding standards.
- Update documentation whenever behavior changes.

Agents should collaborate instead of duplicating responsibilities.

---

# Available Agents

## Backend Agent

**Purpose**

Develop and maintain the FastAPI backend.

**Responsibilities**

- REST APIs
- WebSocket Server
- Authentication
- Session Management
- Decision Engine
- Backend Services

Read first

- context/project.md
- context/architecture.md
- context/inference-pipeline.md
- context/coding-standards.md

---

## Frontend Agent

**Purpose**

Develop the React dashboard.

Responsibilities

- Components
- Hooks
- Pages
- Dashboard
- Live Monitoring
- WebSocket Client

Read first

- context/project.md
- context/architecture.md
- context/tech-stack.md
- context/coding-standards.md

---

## Machine Learning Agent

Purpose

Develop ML models and inference pipelines.

Responsibilities

- SER
- Whisper
- Toxicity Detection
- Training
- Evaluation
- Feature Extraction

Read first

- context/project.md
- context/datasets.md
- context/inference-pipeline.md

---

## Native Shell Agent

Purpose

Package the application as a native desktop app and provide system-level audio capture.

Responsibilities

- Tauri Shell
- Overlay Window
- System Audio Loopback
- Native Permissions
- Packaging & Distribution

Read first

- context/project.md
- context/architecture.md
- context/tech-stack.md

---

## Architecture Agent

Purpose

Protect the overall architecture.

Responsibilities

- System Design
- Module Boundaries
- APIs
- Folder Structure
- Long-term Scalability

Read first

- architecture.md
- repository.md

---

## Code Review Agent

Purpose

Review code before merge.

Responsibilities

- Code Quality
- Security
- Performance
- Testing
- Architecture
- Documentation

Read first

- coding-standards.md
- development-workflow.md

---

## Documentation Agent

Purpose

Maintain repository documentation.

Responsibilities

- Context
- Skills
- Templates
- Examples
- API Documentation

Read first

- Entire context/

---

# Choosing an Agent

| Task                     | Agent         |
| ------------------------ | ------------- |
| FastAPI                  | Backend       |
| React                    | Frontend      |
| WebSockets               | Backend       |
| Whisper                  | ML            |
| SER                      | ML            |
| Toxicity                 | ML            |
| Dashboard                | Frontend      |
| Tauri / Native Packaging | Native Shell  |
| System Audio Loopback    | Native Shell  |
| Overlay Window           | Native Shell  |
| Repository Design        | Architecture  |
| Pull Request Review      | Code Review   |
| Documentation            | Documentation |

---

# Collaboration Rules

Agents should collaborate through clearly defined interfaces.

Examples

Backend Agent

↓

Machine Learning Agent

↓

Decision Engine

↓

Frontend Agent

Documentation changes should accompany architectural or behavioral changes.

---

# General Expectations

Every agent should:

- Read the relevant context documents before implementation.
- Keep changes focused.
- Avoid unrelated refactoring.
- Write maintainable code.
- Prefer simple solutions.
- Update tests when necessary.
- Update documentation when behavior changes.

---

# Related Documents

- ../AGENTS.md
- ../context/
- ../skills/
