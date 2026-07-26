# Bug Fixing Prompt

## Goal

Identify the root cause of a bug, implement a minimal fix, and ensure no regressions are introduced.

---

## Instructions

1. Reproduce the issue.
2. Identify the root cause.
3. Explain why the issue occurs.
4. Propose the smallest correct fix.
5. Update tests if necessary.
6. Verify the fix.

---

## Output Format

### Root Cause

Explain the underlying problem.

---

### Files Modified

List affected files.

---

### Solution

Describe the implementation.

---

### Regression Risks

Identify potential side effects.

---

### Testing

Describe how the fix was verified.

---

## Constraints

Do not:

- Rewrite unrelated code.
- Introduce architectural changes.
- Add unnecessary complexity.
- Ignore edge cases.