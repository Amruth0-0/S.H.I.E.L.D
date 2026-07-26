---
name: Build FastAPI API
description: Build REST API endpoints following the S.H.I.E.L.D. backend architecture.
---

# Build FastAPI API

## Goal

Implement REST API endpoints that are clean, modular, and follow the project's backend architecture.

---

## When to Use

Use this skill when:

- Adding a new API endpoint
- Creating CRUD operations
- Exposing backend functionality
- Building endpoints consumed by the frontend

---

## Before You Start

Read:

- `AGENTS.md`
- `SKILLS.md`
- `.superpowers/context/architecture.md`
- `.superpowers/context/coding-standards.md`

Adopt:

- Backend Engineer

---

## Workflow

### 1. Define the Request

Create request validation models.

Validate:

- Required fields
- Types
- Constraints

---

### 2. Keep Routes Thin

Routes should only:

- Validate requests
- Call services
- Return responses

Avoid business logic inside routes.

---

### 3. Implement Business Logic

Move all logic into a service.

Responsibilities include:

- Validation
- Database operations
- ML orchestration
- Response construction

---

### 4. Handle Errors

Return meaningful HTTP responses.

Avoid exposing internal exceptions.

---

### 5. Test

Verify:

- Success cases
- Invalid input
- Authorization
- Edge cases

---

### 6. Update Documentation

Update API documentation if the endpoint changes public behavior.

---

## Best Practices

- Keep routes lightweight.
- Use dependency injection.
- Follow REST conventions.
- Return consistent response formats.
- Prefer async endpoints.

---

## Common Mistakes

- Business logic inside routes.
- Duplicate validation.
- Database access inside endpoints.
- Missing error handling.

---

## Templates

- `templates/fastapi-endpoint.md`

---

## Examples

- `examples/add-fastapi-endpoint.md`

---

## Expected Output

- New REST endpoint
- Service implementation
- Tests
- Documentation updates (if required)