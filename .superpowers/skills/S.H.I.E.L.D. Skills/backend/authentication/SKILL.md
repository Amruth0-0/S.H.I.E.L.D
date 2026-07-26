---
name: Authentication
description: Implement authentication and authorization for backend services following the S.H.I.E.L.D. architecture.
---

# Authentication

## Goal

Implement secure authentication and authorization while keeping authentication logic modular and reusable.

---

## When to Use

Use this skill when:

- Adding login or registration
- Protecting API endpoints
- Implementing role-based access
- Creating JWT authentication
- Managing user sessions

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

### 1. Define Authentication Flow

Determine:

- Login method
- Token strategy
- Session lifecycle

---

### 2. Validate Credentials

Always validate:

- Input
- User existence
- Password

Never expose authentication details.

---

### 3. Generate Tokens

Generate secure access tokens.

Include only the required claims.

---

### 4. Protect Resources

Use middleware or dependencies to:

- Verify tokens
- Check permissions
- Reject unauthorized requests

---

### 5. Handle Errors

Return consistent authentication errors.

Avoid leaking sensitive information.

---

### 6. Test

Verify:

- Login
- Invalid credentials
- Expired tokens
- Unauthorized access
- Role restrictions

---

## Best Practices

- Hash passwords.
- Keep authentication stateless when possible.
- Use dependency injection.
- Separate authentication from business logic.

---

## Common Mistakes

- Plain text passwords
- Business logic inside authentication middleware
- Large JWT payloads
- Missing authorization checks

---

## Templates

- `templates/backend-service.md`

---

## Expected Output

- Authentication service
- Protected endpoints
- Middleware
- Tests