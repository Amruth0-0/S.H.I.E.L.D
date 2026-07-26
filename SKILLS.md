# S.H.I.E.L.D. Skill Catalog

This document is the central catalog of reusable development skills available in the S.H.I.E.L.D. repository.

Skills define **how work should be performed**. They provide standardized workflows for developers and AI coding assistants, ensuring consistent implementation across the project.

The actual implementation guides are located under `.superpowers/skills/`.

---

# Relationship with AGENTS.md

Use the following workflow for every development task.

```text
Read AGENTS.md

↓

Read Required Context

↓

Choose Specialist Agent

↓

Consult SKILLS.md

↓

Open the Appropriate Skill

↓

Use the Recommended Template

↓

Reference a Similar Example

↓

Implement

↓

Test

↓

Update Documentation
```

`AGENTS.md` determines **who** performs the work.

`SKILLS.md` determines **how** the work should be performed.

---

# Skill Categories

The repository contains two categories of skills.

## 1. General Engineering Skills

These are reusable engineering workflows adapted from the Obra Superpowers framework.

| Skill | Purpose |
|--------|---------|
| Brainstorming | Explore and evaluate solutions before implementation |
| Writing Plans | Break large tasks into manageable implementation plans |
| Executing Plans | Execute approved implementation plans systematically |
| Systematic Debugging | Diagnose and resolve issues methodically |
| Test-Driven Development | Implement features using a TDD workflow |
| Verification Before Completion | Validate work before marking it complete |
| Requesting Code Review | Prepare changes for peer review |
| Receiving Code Review | Apply review feedback effectively |
| Finishing a Development Branch | Final verification before merging |
| Dispatching Parallel Agents | Coordinate multiple AI agents for large tasks |
| Using Git Worktrees | Work on multiple branches simultaneously |
| Using Superpowers | Learn and use the repository knowledge base |

---

## 2. S.H.I.E.L.D. Skills

These workflows are specific to this repository.

### Backend

Location

```text
.superpowers/skills/backend/
```

| Skill | Purpose |
|--------|---------|
| Build FastAPI API | Create REST endpoints following project architecture |
| Backend Service | Implement reusable business logic |
| Build WebSocket | Implement real-time communication |
| Authentication | Build authentication and authorization |
| Decision Engine | Extend moderation decision logic |

---

### Frontend

Location

```text
.superpowers/skills/frontend/
```

| Skill | Purpose |
|--------|---------|
| Create React Component | Build reusable UI components |
| Create React Hook | Encapsulate reusable frontend logic |
| Build Dashboard | Develop dashboard features |
| WebSocket Client | Consume backend WebSocket events |

---

### Machine Learning

Location

```text
.superpowers/skills/ml/
```

| Skill | Purpose |
|--------|---------|
| Train SER Model | Train Speech Emotion Recognition models |
| Evaluate Model | Evaluate and benchmark ML models |
| Optimize Inference | Improve inference performance |
| Feature Extraction | Build reusable audio preprocessing pipelines |

---

### Engineering

Location

```text
.superpowers/skills/engineering/
```

| Skill | Purpose |
|--------|---------|
| Refactor Code | Improve maintainability without changing behavior |
| Review Pull Request | Perform structured code reviews |
| Write Documentation | Keep documentation synchronized with implementation |
| Write GitHub Issue | Create clear and actionable GitHub issues |

---

# Choosing the Right Skill

| If you want to... | Use... |
|-------------------|---------|
| Build a new REST API | Build FastAPI API |
| Add a WebSocket endpoint | Build WebSocket |
| Implement backend business logic | Backend Service |
| Add authentication | Authentication |
| Extend moderation logic | Decision Engine |
| Build a React component | Create React Component |
| Build a reusable hook | Create React Hook |
| Extend the moderation dashboard | Build Dashboard |
| Consume WebSocket events | WebSocket Client |
| Train a new SER model | Train SER Model |
| Evaluate a model | Evaluate Model |
| Improve inference speed | Optimize Inference |
| Build an audio preprocessing pipeline | Feature Extraction |
| Improve existing code | Refactor Code |
| Review a pull request | Review Pull Request |
| Update documentation | Write Documentation |
| Create a GitHub issue | Write GitHub Issue |

---

# Best Practices

When using a skill:

1. Read `AGENTS.md`.
2. Read the required context documents.
3. Adopt the appropriate specialist agent.
4. Open the relevant skill under `.superpowers/skills/`.
5. Start from the recommended template.
6. Review a similar example.
7. Implement the solution.
8. Test the implementation.
9. Update documentation when required.

---

# Skill Structure

Every project-specific skill should include:

- Goal
- When to Use
- Before You Start
- Workflow
- Best Practices
- Common Mistakes
- Templates
- Examples
- Expected Output

Skills should remain implementation-focused.

Architecture, coding standards, and project knowledge belong in `.superpowers/context/`.

---

# Related Documents

- `AGENTS.md`
- `.superpowers/context/`
- `.superpowers/agents/`
- `.superpowers/templates/`
- `.superpowers/examples/`