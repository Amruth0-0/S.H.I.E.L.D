---
name: Build Dashboard
description: Build or extend dashboard features for the S.H.I.E.L.D. moderation interface.
---

# Build Dashboard

## Goal

Develop dashboard features that visualize moderation activity, predictions, and system status.

---

## When to Use

Use this skill when:

- Creating dashboard pages
- Adding analytics
- Displaying moderation events
- Building monitoring views

---

## Before You Start

Read:

- `AGENTS.md`
- `.superpowers/context/project.md`
- `.superpowers/context/architecture.md`

Adopt:

- Frontend Engineer

---

## Workflow

### 1. Understand the Data

Identify

- REST endpoints
- WebSocket events
- Required state

---

### 2. Build Components

Separate:

- Layout
- Widgets
- Charts
- Timeline
- Tables

---

### 3. Connect Services

Consume backend APIs using reusable hooks.

Avoid duplicate requests.

---

### 4. Handle States

Support

- Loading
- Empty
- Error
- Live updates

---

### 5. Test

Verify

- Rendering
- Live updates
- Responsiveness
- Accessibility

---

## Best Practices

- Build reusable widgets.
- Keep layouts modular.
- Optimize rendering.
- Maintain responsive design.

---

## Common Mistakes

- Large dashboard pages
- Business logic inside components
- Duplicate API calls
- Tight coupling

---

## Templates

- `templates/react-component.md`

---

## Examples

- `examples/frontend-feature.md`

---

## Expected Output

- Dashboard feature
- Tests
- Documentation updates