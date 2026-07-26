# S.H.I.E.L.D. AI Development Guide

Welcome to the S.H.I.E.L.D. repository.

This project is designed to be understandable by both human contributors and AI coding assistants.

Before making changes, follow the workflow described in this document. It serves as the primary entry point into the project's knowledge base.

---

# Mission

Build a modular, scalable, and maintainable AI-powered voice moderation platform.

Every contribution should improve one or more of the following:

- Correctness
- Maintainability
- Readability
- Reliability
- Performance
- Documentation

---

# Repository Philosophy

The knowledge base is intentionally split into independent sections.

| Directory | Purpose |
|-----------|---------|
| `.superpowers/context/` | Single source of truth for architecture, standards, workflows, and project knowledge. |
| `.superpowers/agents/` | Defines ownership, responsibilities, and collaboration between specialist agents. |
| `.superpowers/skills/` | Reusable implementation workflows. |
| `.superpowers/templates/` | Copy-ready scaffolds for common development tasks. |
| `.superpowers/examples/` | Real implementation examples following project conventions. |
| `.superpowers/prompts/` | Reusable prompts for AI-assisted development. |

Do **not** duplicate information across these directories.

Always update the appropriate source instead.

---

# Development Workflow

Every task should follow this sequence.

```text
Understand Task

↓

Read Context

↓

Choose Agent

↓

Apply Skill

↓

Use Template

↓

Implement

↓

Test

↓

Update Documentation

↓

Open Pull Request
```

---

# Task Routing

Use the following table to determine which resources should be consulted.

| I want to... | Read Context | Use Agent | Consult Skill Catalog | Start From Template | Reference Example |
|--------------|--------------|-----------|-----------------------|---------------------|-------------------|
| Build a REST API | architecture.md, coding-standards.md | Backend Engineer | SKILLS.md → Build FastAPI API | fastapi-endpoint.md | add-fastapi-endpoint.md |
| Build Backend Business Logic | architecture.md | Backend Engineer | SKILLS.md → Backend Service | backend-service.md | add-fastapi-endpoint.md |
| Add WebSocket Streaming | inference-pipeline.md | Backend Engineer | SKILLS.md → Build WebSocket | websocket-handler.md | websocket-feature.md |
| Build a React Component | tech-stack.md | Frontend Engineer | SKILLS.md → React Component | react-component.md | frontend-feature.md |
| Build a React Hook | tech-stack.md | Frontend Engineer | SKILLS.md → React Hook | react-hook.md | frontend-feature.md |
| Train a New SER Model | datasets.md, inference-pipeline.md | Machine Learning Engineer | SKILLS.md → Train SER Model | ml-training-script.md | new-ml-model.md |
| Improve Inference Performance | inference-pipeline.md | Machine Learning Engineer | SKILLS.md → Optimize Inference | ml-inference-model.md | new-ml-model.md |
| Refactor Existing Code | coding-standards.md | Staff Software Engineer | SKILLS.md → Refactor Code | — | bugfix-example.md |
| Review a Pull Request | development-workflow.md | Staff Software Engineer | SKILLS.md → Review Pull Request | pull-request.md | feature-end-to-end.md |
| Update Documentation | development-workflow.md | Documentation Engineer | SKILLS.md → Write Documentation | — | feature-end-to-end.md |
| Create a GitHub Issue | development-workflow.md | Documentation Engineer | SKILLS.md → Write GitHub Issue | github-issue.md | feature-end-to-end.md |

If a task spans multiple modules, load all relevant context documents and collaborate across the appropriate specialist agents.


# Documentation Rules

Treat documentation as part of the implementation.

Whenever a change affects:

- Architecture
- APIs
- Folder structure
- Development workflow
- Deployment
- Datasets
- Examples

Update the corresponding documentation before completing the task.

The `context/` directory is the authoritative source for project knowledge.

---

# AI Workflow

When acting as an AI coding assistant, follow this workflow for every task.

```text
Read AGENTS.md

↓

Identify the task

↓

Read the required Context documents

↓

Adopt the appropriate Specialist Agent

↓

Consult SKILLS.md

↓

Follow the selected Skill

↓

Start from a Template when applicable

↓

Review a similar Example

↓

Implement

↓

Test

↓

Update Documentation
```

Never skip the Context step.

The Context directory is the authoritative source of project knowledge.

# Definition of Done

A task is complete only if:

- The implementation works.
- Coding standards are followed.
- Tests pass.
- Documentation is updated.
- No unnecessary complexity is introduced.
- The implementation aligns with the project architecture.

---

# Final Principle

Every directory inside `.superpowers` has a single responsibility.

- `context/` explains **what** the project is.
- `agents/` defines **who** owns the work.
- `skills/` explains **how** to perform the work.
- `templates/` provides **where to start**.
- `examples/` demonstrates **what good looks like**.
- `prompts/` provides reusable AI workflows.

Keep these responsibilities separate to ensure the knowledge base remains easy to maintain as the project grows.