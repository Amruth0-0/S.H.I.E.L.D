# S.H.I.E.L.D. Skill Catalog

This document is the entry point to the reusable implementation workflows available in the S.H.I.E.L.D. project.

Skills describe **how work should be performed**. They provide repeatable workflows for developers and AI coding assistants while keeping implementation consistent across the repository.

The actual skill documents live inside `.superpowers/skills/`.

---

# Relationship with AGENTS.md

Use the following workflow when working on the project.

```text
AGENTS.md

↓

Read Required Context

↓

Choose Specialist Agent

↓

Choose Skill(s)

↓

Use Template

↓

Review Example

↓

Implement

↓

Test

↓

Update Documentation
```

`AGENTS.md` determines **who** should perform the work.

`SKILLS.md` determines **how** the work should be performed.

---

# Backend Skills

| Skill | Purpose | Document |
|--------|---------|----------|
| Build FastAPI API | Create REST endpoints | `.superpowers/skills/build-fastapi-api.md` |
| Build WebSocket | Create WebSocket endpoints | `.superpowers/skills/build-websocket.md` |
| Backend Service | Build reusable business logic | `.superpowers/skills/backend-service.md` |
| Authentication | Implement authentication & authorization | `.superpowers/skills/authentication.md` |
| Decision Engine | Extend moderation rules | `.superpowers/skills/decision-engine.md` |

---

# Frontend Skills

| Skill | Purpose | Document |
|--------|---------|----------|
| React Component | Build reusable UI components | `.superpowers/skills/create-react-component.md` |
| React Hook | Encapsulate reusable frontend logic | `.superpowers/skills/create-react-hook.md` |
| Dashboard Feature | Build dashboard functionality | `.superpowers/skills/build-dashboard.md` |
| WebSocket Client | Consume backend events | `.superpowers/skills/websocket-client.md` |

---

# Machine Learning Skills

| Skill | Purpose | Document |
|--------|---------|----------|
| Train SER Model | Train Speech Emotion Recognition models | `.superpowers/skills/train-ser-model.md` |
| Evaluate Model | Benchmark model quality | `.superpowers/skills/evaluate-model.md` |
| Optimize Inference | Improve runtime performance | `.superpowers/skills/optimize-inference.md` |
| Feature Extraction | Build preprocessing pipelines | `.superpowers/skills/feature-extraction.md` |

---

# Engineering Skills

| Skill | Purpose | Document |
|--------|---------|----------|
| Refactor Code | Improve maintainability | `.superpowers/skills/refactor-code.md` |
| Review Pull Request | Perform structured reviews | `.superpowers/skills/review-pull-request.md` |
| Write Documentation | Maintain project documentation | `.superpowers/skills/write-documentation.md` |
| Write GitHub Issue | Create actionable issues | `.superpowers/skills/write-github-issue.md` |

---

# Choosing the Right Skill

| If you want to... | Use... |
|-------------------|---------|
| Build a new REST API | Build FastAPI API |
| Add a WebSocket endpoint | Build WebSocket |
| Add business logic | Backend Service |
| Build a new React page | React Component |
| Share frontend logic | React Hook |
| Add a dashboard widget | Dashboard Feature |
| Train a new SER model | Train SER Model |
| Improve inference speed | Optimize Inference |
| Improve code quality | Refactor Code |
| Review a PR | Review Pull Request |
| Update project docs | Write Documentation |

---

# Best Practices

When using a skill:

1. Read `AGENTS.md`.
2. Read the required context documents.
3. Select the appropriate specialist agent.
4. Apply the skill workflow.
5. Start from the recommended template.
6. Refer to the relevant example.
7. Implement the feature.
8. Test the implementation.
9. Update documentation if necessary.

---

# Skill Lifecycle

Every skill should include:

- Goal
- When to use it
- Prerequisites
- Workflow
- Best Practices
- Common Mistakes
- Expected Output

Skills should remain implementation-focused.

Project knowledge belongs in `context/`.

---

# Related Documents

- `AGENTS.md`
- `.superpowers/context/`
- `.superpowers/agents/`
- `.superpowers/templates/`
- `.superpowers/examples/`