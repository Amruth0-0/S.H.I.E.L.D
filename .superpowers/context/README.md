# Context

This directory contains the project knowledge required to understand, develop, and maintain **S.H.I.E.L.D. (Smart Harmful Interaction Evaluation and Live Detection)**.

The goal of this directory is to minimize onboarding time for both human contributors and AI coding assistants by documenting the architecture, conventions, workflows, and design decisions behind the project.

This documentation is intentionally modular. Each file focuses on a single topic and links to related documents rather than duplicating information.

---

# Reading Order

If you are new to the project, read the files in the following order:

1. `project.md`
2. `architecture.md`
3. `inference-pipeline.md`
4. `tech-stack.md`
5. `repository.md`
6. `coding-standards.md`
7. `development-workflow.md`
8. `datasets.md`
9. `deployment.md`
10. `roadmap.md`
11. `decisions.md`
12. `results-and-limitations.md`
13. `glossary.md`

---

# Documents

## project.md

Provides a high-level overview of the project including its goals, objectives, scope, and major features.

---

## architecture.md

Explains how the system is divided into independent modules and how those modules communicate.

---

## inference-pipeline.md

Describes the end-to-end execution flow from audio input to moderation output.

---

## tech-stack.md

Lists the technologies, frameworks, and libraries used throughout the project.

---

## repository.md

Explains the repository layout and the purpose of every major directory.

---

## coding-standards.md

Defines the project's coding conventions, naming rules, formatting standards, and engineering practices.

---

## development-workflow.md

Documents the recommended workflow for implementing new features, fixing bugs, testing, and opening pull requests.

---

## datasets.md

Documents the datasets used for Speech Emotion Recognition, Speech-to-Text, and Toxicity Classification, including preprocessing requirements.

---

## deployment.md

Describes the deployment architecture, runtime components, and expected production environment.

---

## roadmap.md

Provides the project's planned milestones and future enhancements.

---

## decisions.md

Records design decisions that changed the original plan, with the evidence and the pull request behind each.

---

## results-and-limitations.md

Measured results of the full pipeline on the frozen live test set, and the limitations to state in the paper.

---

## glossary.md

Defines commonly used machine learning, speech processing, and backend terminology used throughout the project.

---

# Design Principles

All documentation in this directory follows the following principles:

- One topic per file.
- Keep documents concise and focused.
- Avoid duplicating information.
- Prefer diagrams over long paragraphs whenever possible.
- Keep implementation details inside the codebase, not in context documents.
- Update documentation whenever architecture or workflows change.

---

# Intended Audience

This documentation is written for:

- Developers joining the project
- AI coding assistants
- Project maintainers
- Open-source contributors
- Reviewers

---

# Related Documentation

- `../AGENTS.md`
- `../SKILLS.md`
- `../agents/`
- `../skills/`
- `../templates/`
- `../prompts/`