---
name: Backend Service
description: Implement reusable business logic following the service-oriented architecture.
---

# Backend Service

## Goal

Implement reusable business logic that can be shared across APIs, WebSockets, and background tasks.

---

## When to Use

Use this skill when:

- Creating business logic
- Orchestrating ML inference
- Coordinating repositories
- Processing moderation workflows

---

## Before You Start

Read:

- `AGENTS.md`
- `.superpowers/context/architecture.md`

Adopt:

- Backend Engineer

---

## Workflow

### 1. Define Responsibilities

A service should own one business capability.

Example:

- Session Management
- Moderation Pipeline
- Decision Engine

---

### 2. Keep Services Independent

Services should not know about:

- HTTP requests
- React
- UI rendering

---

### 3. Coordinate Components

A service may:

- Call repositories
- Trigger ML inference
- Publish WebSocket events
- Validate business rules

---

### 4. Return Structured Data

Return domain objects instead of HTTP responses.

---

### 5. Test

Verify:

- Happy path
- Failure cases
- Invalid input
- Boundary conditions

---

## Best Practices

- One responsibility per service.
- Reuse existing services.
- Keep methods focused.
- Make services testable.

---

## Common Mistakes

- Mixing transport logic with business logic.
- Large service classes.
- Circular dependencies.
- Duplicate business rules.

---

## Templates

- `templates/backend-service.md`

---

## Examples

- `examples/feature-end-to-end.md`

---

## Expected Output

- Service implementation
- Unit tests
- Documentation updates (if required)