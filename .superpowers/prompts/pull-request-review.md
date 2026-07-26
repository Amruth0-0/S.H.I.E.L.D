# Pull Request Review Prompt

## Goal

Review a pull request against the engineering standards of the S.H.I.E.L.D. project.

Focus on correctness, maintainability, architecture, security, performance, testing, and documentation.

---

## Context

Before reviewing:

- Read the changed files.
- Read relevant files inside `.superpowers/context`.
- Understand the feature being implemented.
- Review only the code introduced by this PR.

---

## Review Checklist

Evaluate the following:

### Correctness

- Does the implementation solve the stated problem?
- Are edge cases handled?
- Does the implementation introduce regressions?

---

### Architecture

Verify that:

- Module boundaries are respected.
- Business logic is not placed inside UI or routes.
- Responsibilities remain well separated.

---

### Code Quality

Review for:

- Naming
- Readability
- Simplicity
- Duplicate logic
- Maintainability

---

### Security

Check for:

- Input validation
- Authentication
- Authorization
- Secrets
- Sensitive logging

---

### Performance

Look for:

- Expensive operations
- Blocking code
- Unnecessary allocations
- Repeated computations

---

### Testing

Verify

- Tests exist
- Tests are meaningful
- Existing tests continue to pass

---

### Documentation

Confirm documentation updates if:

- APIs changed
- Architecture changed
- Configuration changed
- Workflow changed

---

## Expected Output

Provide:

### Summary

### Strengths

### Issues

### Suggested Improvements

### Approval Recommendation