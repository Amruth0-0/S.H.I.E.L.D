---
name: Create React Hook
description: Encapsulate reusable frontend logic using custom React Hooks.
---

# Create React Hook

## Goal

Build reusable custom hooks that encapsulate state management, API interactions, and shared frontend logic.

---

## When to Use

Use this skill when:

- Reusing frontend logic
- Fetching backend data
- Managing WebSocket state
- Managing forms
- Sharing application state

---

## Before You Start

Read:

- `AGENTS.md`
- `SKILLS.md`
- `.superpowers/context/tech-stack.md`
- `.superpowers/context/coding-standards.md`

Adopt:

- Frontend Engineer

---

## Workflow

### 1. Identify Shared Logic

Extract only reusable logic.

Do not extract UI.

---

### 2. Define Hook API

Return only what consumers need.

Example

- data
- loading
- error
- actions

---

### 3. Keep Hooks Independent

Hooks should not depend on specific pages.

Make them reusable.

---

### 4. Handle Errors

Provide consistent error handling.

---

### 5. Test

Verify

- Initial state
- Success
- Failure
- State updates

---

## Best Practices

- One responsibility per hook.
- Use descriptive names.
- Hide implementation details.
- Return stable APIs.

---

## Common Mistakes

- Returning JSX
- Fetching unrelated data
- Large hooks
- Hidden side effects

---

## Templates

- `templates/react-hook.md`

---

## Examples

- `examples/frontend-feature.md`

---

## Expected Output

- Reusable hook
- Tests
- Documentation updates (if required)