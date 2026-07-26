# Coding Standards

This document defines the engineering standards followed throughout the S.H.I.E.L.D. project.

The goal is to ensure that all contributors—human or AI—produce code that is consistent, maintainable, and easy to review.

---

# Core Principles

Every contribution should improve at least one of the following:

- Readability
- Maintainability
- Reliability
- Performance
- Testability
- Simplicity

Avoid introducing unnecessary complexity.

---

# General Guidelines

## Write Self-Documenting Code

Prefer clear names over comments.

✅ Good

```python
calculate_toxicity_score()
```

❌ Avoid

```python
calc()
```

---

## Single Responsibility

Each module should have one responsibility.

Examples

- API Route → Receive requests
- Service → Business logic
- Repository → Data access
- Model → Inference
- Component → UI

---

## Keep Functions Small

Guidelines

- Prefer under 50 lines
- Split large functions
- Avoid deeply nested logic

---

## Avoid Duplicate Logic

If the same logic appears more than once:

- Extract a helper
- Create a utility
- Move into a service

Never duplicate business logic.

---

# Project Structure

Each module should remain independent.

```text
Frontend

↓

Backend

↓

ML
```

Avoid importing code across modules unless it is explicitly shared.

---

# Naming Conventions

## Files

Use lowercase with underscores or kebab-case.

Examples

```text
audio_stream.py
decision_engine.py
tox_model.py
```

React

```text
ModerationCard.tsx
LiveDashboard.tsx
AudioPlayer.tsx
```

---

## Variables

Use descriptive names.

Good

```python
emotion_score

toxicity_score

audio_chunk
```

Avoid

```python
x

temp

a1
```

---

## Functions

Use verbs.

Examples

```python
load_model()

predict_emotion()

process_audio()

classify_text()

create_session()
```

---

## Classes

Use PascalCase.

```python
EmotionClassifier

AudioProcessor

DecisionEngine
```

---

## Constants

Uppercase.

```python
MAX_AUDIO_LENGTH

DEFAULT_SAMPLE_RATE

MODEL_PATH
```

---

# Python Standards

Follow PEP 8.

Use

- type hints
- docstrings
- descriptive variable names

Example

```python
def predict_emotion(audio: np.ndarray) -> EmotionPrediction:
    """Predict emotion from audio."""
```

Avoid wildcard imports.

❌

```python
from utils import *
```

---

# FastAPI Standards

Routes should only

- Validate input
- Call services
- Return responses

Do NOT place business logic inside routes.

Good

```python
@router.post("/predict")
async def predict(request: AudioRequest):
    return await inference_service.predict(request)
```

Bad

```python
@router.post("/predict")
async def predict():
    ...
    # 150 lines of processing
```

---

# Service Layer

Business logic belongs inside services.

Responsibilities

- Validation
- Decision making
- Model orchestration
- Session management

Services should not know about UI.

---

# Machine Learning Standards

Models should remain independent.

Do not

- Load models repeatedly
- Hardcode dataset paths
- Mix preprocessing with training

Preferred structure

```text
Model

↓

Inference

↓

Evaluation

↓

Training
```

---

# React Standards

Components should be small.

Split

- UI
- Hooks
- API calls

Avoid

```tsx
500-line components
```

Use

```text
Component

↓

Hook

↓

Service

↓

API
```

---

# TypeScript Standards

Avoid

```ts
any
```

Prefer

```ts
interface

type

generics
```

Always type

- Props
- API responses
- State
- Context

---

# Tailwind Standards

Prefer utility classes.

Avoid inline CSS.

Create reusable components instead of copying class lists repeatedly.

---

# API Design

Follow REST conventions.

Examples

```
GET

POST

PUT

PATCH

DELETE
```

Use nouns for endpoints.

Good

```
/sessions

/users

/predictions
```

Avoid

```
/getPrediction

/createUser
```

---

# API Responses

Use a consistent structure.

Success

```json
{
    "success": true,
    "data": {}
}
```

Failure

```json
{
    "success": false,
    "error": {
        "message": "Invalid session"
    }
}
```

---

# Error Handling

Never expose internal exceptions.

Bad

```python
Traceback...
```

Good

```json
{
    "message": "Unable to process request."
}
```

Always log detailed errors internally.

---

# Logging

Use structured logs.

Include

- Timestamp
- Session ID
- Request ID
- Severity

Avoid

```python
print()
```

Use Python's logging module.

---

# Testing

Every feature should include tests whenever practical.

Testing priorities

- Services
- Decision Engine
- API Routes
- ML utilities

Do not rely solely on manual testing.

---

# Documentation

Whenever adding

- API
- Model
- Service
- Workflow

Update the relevant documentation inside `.superpowers`.

Documentation is part of the feature, not an afterthought.

---

# Git Standards

Branch names

```text
feature/audio-streaming

feature/toxicity-model

bugfix/websocket-timeout

refactor/inference-service

docs/coding-standards
```

Commit messages

```text
feat: add websocket audio streaming

fix: handle whisper timeout

refactor: simplify decision engine

docs: update architecture

test: add inference unit tests
```

Follow Conventional Commits whenever possible.

---

# Pull Request Checklist

Before opening a PR, ensure:

- Code builds successfully
- Tests pass
- Documentation updated
- No duplicate logic
- No unused imports
- No debug code
- Meaningful commit history

---

# AI-Generated Code Checklist

If code is generated by an AI assistant, verify:

- Follows project architecture
- Uses correct folder structure
- Includes error handling
- Includes type hints
- Avoids duplicate code
- Passes linting
- Passes tests
- Updates documentation if needed

Never merge AI-generated code without human review.

---

# Code Review Principles

Review for:

- Correctness
- Readability
- Performance
- Security
- Maintainability
- Test coverage

Prefer constructive feedback over stylistic preferences.

---

# Related Documents

- project.md
- architecture.md
- development-workflow.md
- repository.md
- tech-stack.md