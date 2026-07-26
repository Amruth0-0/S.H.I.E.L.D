---
name: Create React Component
description: Build reusable React components following the S.H.I.E.L.D. frontend architecture.
---

# Create React Component

## Goal

Create reusable, maintainable, and strongly typed React components.

---

## When to Use

Use this skill when:

- Building UI
- Creating dashboard widgets
- Building reusable layouts
- Displaying moderation results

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

### 1. Define Component Responsibility

Every component should solve one problem.

---

### 2. Define Props

Use TypeScript interfaces.

Avoid unnecessary props.

---

### 3. Keep Components Presentational

Move:

- API calls
- Business logic
- State management

into hooks or services.

---

### 4. Handle States

Support:

- Loading
- Empty
- Error
- Success

---

### 5. Test

Verify:

- Rendering
- Props
- User interaction

---

## Best Practices

- Small components.
- Strong typing.
- Reusable design.
- Accessible markup.

---

## Common Mistakes

- Large components
- Fetching data directly
- Duplicate UI
- Weak typing

---

## Templates

- `templates/react-component.md`

---

## Examples

- `examples/frontend-feature.md`

---

## Expected Output

- React component
- Type definitions
- Tests
- Documentation updates (if required)