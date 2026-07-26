# Development Workflow

This document defines the standard development workflow for the S.H.I.E.L.D. project.

Every feature, bug fix, refactor, or documentation update should follow this workflow to maintain code quality and consistency.

---

# Development Philosophy

Every change should:

- Solve a clearly defined problem.
- Be easy to review.
- Include appropriate documentation.
- Follow the project architecture.
- Leave the repository in a better state than before.

Avoid making unrelated changes in the same pull request.

---

# Development Lifecycle

Every task follows the same lifecycle.

```text
Issue

↓

Understand Requirements

↓

Design Solution

↓

Create Branch

↓

Implement

↓

Test

↓

Update Documentation

↓

Open Pull Request

↓

Code Review

↓

Merge
```

---

# Step 1 — Understand the Problem

Before writing any code:

- Read the issue description.
- Identify affected modules.
- Read the relevant documentation in `.superpowers/context`.
- Clarify assumptions before implementation.

Do **not** begin coding without understanding the feature.

---

# Step 2 — Review Existing Documentation

Depending on the task, review the appropriate documents.

| Task | Read |
|------|------|
| Backend | architecture.md, coding-standards.md |
| Frontend | architecture.md, tech-stack.md |
| ML | inference-pipeline.md, datasets.md |
| Refactoring | repository.md, coding-standards.md |
| Deployment | deployment.md |

Never duplicate existing functionality.

---

# Step 3 — Create a Branch

Create a dedicated branch for every task.

Examples

```text
feature/websocket-streaming

feature/toxicity-classifier

feature/dashboard-alerts

bugfix/audio-buffer

bugfix/whisper-timeout

refactor/inference-service

docs/project-overview
```

Never develop directly on `main`.

---

# Step 4 — Design Before Coding

Before implementation, identify:

- Modules affected
- New APIs
- Data flow
- Dependencies
- Possible edge cases

Small design decisions made early reduce future rework.

---

# Step 5 — Implementation

Implement one logical change at a time.

Good workflow:

```text
API

↓

Service

↓

Tests

↓

Documentation
```

Avoid implementing multiple unrelated features together.

---

# Step 6 — Testing

Every feature should be verified before opening a pull request.

Testing may include:

- Unit Tests
- Integration Tests
- Manual Testing
- WebSocket Testing
- Model Evaluation

Do not assume code works because it compiles.

---

# Step 7 — Update Documentation

Documentation is part of the feature.

Update documentation whenever you:

- Add a new module
- Introduce a dependency
- Change architecture
- Modify workflows
- Add APIs
- Change configuration

Relevant locations:

```text
.superpowers/context/

.superpowers/skills/

.superpowers/templates/

README.md
```

---

# Step 8 — Self Review

Before committing, review your own code.

Checklist

- Is the implementation correct?
- Is the code readable?
- Can logic be simplified?
- Are variable names meaningful?
- Are imports clean?
- Are comments necessary?
- Does documentation need updating?

---

# Step 9 — Commit Changes

Use small, focused commits.

Examples

```text
feat: implement websocket streaming

feat: add emotion prediction endpoint

fix: handle whisper inference timeout

refactor: simplify decision engine

docs: update architecture guide

test: add websocket integration tests
```

Avoid generic commit messages.

Bad

```text
update

changes

fix

misc
```

---

# Step 10 — Open a Pull Request

A pull request should answer:

- What problem does this solve?
- How was it implemented?
- What files changed?
- How was it tested?
- Are there breaking changes?

Link related issues whenever possible.

---

# Step 11 — Code Review

Every pull request should be reviewed for:

- Correctness
- Readability
- Architecture
- Performance
- Security
- Test Coverage
- Documentation

Review the implementation, not the developer.

---

# Step 12 — Merge

Merge only after:

- All reviews are resolved.
- Tests pass.
- Documentation is updated.
- Branch is up to date.
- CI passes (when available).

Delete merged branches to keep the repository clean.

---

# Feature Development Workflow

```text
GitHub Issue

↓

Read Documentation

↓

Design

↓

Create Branch

↓

Implement

↓

Test

↓

Update Docs

↓

Commit

↓

Pull Request

↓

Review

↓

Merge
```

---

# Bug Fix Workflow

```text
Reproduce Bug

↓

Identify Root Cause

↓

Implement Fix

↓

Write Regression Test

↓

Verify Fix

↓

Update Documentation (if needed)

↓

Open Pull Request
```

Never fix bugs without understanding the root cause.

---

# Refactoring Workflow

Before refactoring:

- Ensure existing behavior is understood.
- Preserve functionality.
- Improve readability or maintainability.
- Avoid unnecessary architectural changes.

Refactoring should not introduce new features.

---

# Machine Learning Workflow

When modifying ML components:

1. Validate dataset.
2. Train or update model.
3. Evaluate performance.
4. Compare against baseline.
5. Export model.
6. Test inference.
7. Update documentation.

Do not replace production models without evaluation.

---

# Documentation Workflow

Whenever adding new functionality:

- Update relevant `.superpowers/context` files.
- Add or update skills if development practices change.
- Add templates if a new reusable pattern emerges.
- Update examples when workflows evolve.

Documentation should evolve alongside the codebase.

---

# AI Assistant Workflow

When using AI coding assistants:

1. Read `AGENTS.md`.
2. Read relevant context documents.
3. Follow coding standards.
4. Implement only the requested change.
5. Avoid unrelated refactoring.
6. Explain assumptions.
7. Suggest documentation updates when appropriate.

AI-generated code must always be reviewed by a human before merging.

---

# Definition of Done

A task is complete only if:

- Feature works as expected.
- Code follows project standards.
- Tests pass.
- Documentation is updated.
- Pull request is reviewed.
- No known regressions remain.

---

# Related Documents

- project.md
- architecture.md
- coding-standards.md
- repository.md
- roadmap.md