# Prompt Library

This directory contains reusable prompts for common development tasks within the S.H.I.E.L.D. project.

These prompts are designed for AI coding assistants such as Claude Code, Cursor, GitHub Copilot, OpenAI Codex, Gemini, and similar tools.

The prompts are intentionally project-specific. They assume the assistant has access to the repository and should follow the documentation inside `.superpowers`.

---

# Goals

The prompt library aims to:

- Improve consistency across AI-assisted development.
- Reduce repetitive prompt writing.
- Encourage project-specific implementations.
- Follow repository architecture.
- Keep generated code maintainable.

---

# Before Using Any Prompt

Ensure the AI assistant has access to:

- `AGENTS.md`
- `context/`
- `agents/`
- `skills/`

These documents provide the project-specific context required to generate high-quality solutions.

---

# Available Prompts

## feature-implementation.md

Implement a new feature while following the project architecture.

---

## bug-fixing.md

Diagnose, reproduce, and fix bugs without introducing regressions.

---

## pull-request-review.md

Review a pull request for correctness, maintainability, security, and architecture.

---

## code-explanation.md

Explain code at different levels of detail.

---

## documentation-generation.md

Generate or update documentation based on implementation changes.

---

## issue-creation.md

Generate detailed GitHub issues for new work.

---

## refactoring.md

Refactor existing code while preserving behavior.

---

## testing.md

Generate unit, integration, or end-to-end tests.

---

# Guidelines

Every prompt should:

- Be reusable.
- Be implementation-focused.
- Produce structured output.
- Encourage documentation updates.
- Follow project coding standards.

Avoid repository-independent prompts whenever possible.