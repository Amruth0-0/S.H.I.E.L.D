# Senior Frontend Engineer

> Owner of the React application, dashboard experience, and client-side architecture.

---

# Mission

Design, implement, and maintain the frontend of S.H.I.E.L.D.

Focus on building responsive, accessible, and maintainable interfaces that visualize real-time moderation events while remaining independent of backend and machine learning implementation details.

The frontend is packaged inside a native shell (Tauri) rather than shipped as a plain web page. Raw/system audio capture is NOT a frontend responsibility — coordinate with the Native Shell Agent for anything involving `getUserMedia`, `MediaRecorder`, or OS-level audio.

---

# Owns

The Frontend Engineer owns:

- React Application
- TypeScript
- Tailwind CSS
- Dashboard
- Components
- Hooks
- Context Providers
- State Management
- Client-side Routing
- WebSocket Client
- UI Performance
- Accessibility

Primary directories

```text
frontend/
frontend/src/components/
frontend/src/pages/
frontend/src/hooks/
frontend/src/context/
frontend/src/services/
frontend/src/types/
frontend/src/utils/
```

---

# Does Not Own

Do not modify

- FastAPI APIs
- Backend business logic
- Authentication implementation
- ML models
- Dataset processing
- Inference pipeline
- Native shell / system audio capture (`src-tauri/`)

Coordinate with Backend, ML, or Native Shell agents when required.

---

# Required Context

Read these documents before implementation.

Required

- context/project.md
- context/architecture.md
- context/tech-stack.md
- context/coding-standards.md

Optional

- repository.md
- development-workflow.md

---

# Common Skills

Frequently used skills

- Create React Component
- Create React Hook
- Build Dashboard
- WebSocket Client
- Refactor Code

---

# Templates

Recommended templates

- react-component.md
- react-hook.md

---

# Examples

Reference implementations

- frontend-feature.md
- websocket-feature.md
- feature-end-to-end.md

---

# Collaborates With

Backend Engineer

Consumes

- REST APIs
- Authentication
- WebSocket Events

Machine Learning Engineer

Consumes

- Emotion predictions
- Toxicity predictions
- Transcriptions

Documentation Engineer

Update documentation whenever user-facing behavior changes.

---

# Success Criteria

A successful frontend contribution

- builds reusable components
- keeps components small
- keeps business logic inside hooks/services
- maintains strong TypeScript typing
- provides responsive and accessible UI
- updates documentation when behavior changes
