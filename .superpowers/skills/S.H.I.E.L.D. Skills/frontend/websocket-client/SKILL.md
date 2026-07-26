---
name: WebSocket Client
description: Consume backend WebSocket events within the React application.
---

# WebSocket Client

## Goal

Implement reliable client-side WebSocket communication for real-time moderation updates.

---

## When to Use

Use this skill when:

- Receiving live moderation events
- Streaming audio
- Updating dashboards
- Synchronizing real-time state

---

## Before You Start

Read:

- `AGENTS.md`
- `.superpowers/context/inference-pipeline.md`
- `.superpowers/context/architecture.md`

Adopt:

- Frontend Engineer

---

## Workflow

### 1. Establish Connection

Connect using the shared WebSocket service.

Avoid multiple connections.

---

### 2. Listen for Events

Handle events consistently.

Validate incoming payloads.

---

### 3. Update State

Update only affected components.

Avoid unnecessary re-renders.

---

### 4. Handle Disconnects

Support

- Reconnection
- Retry
- Cleanup

---

### 5. Test

Verify

- Connection lifecycle
- Event reception
- Reconnection
- Error handling

---

## Best Practices

- Centralize WebSocket logic.
- Use typed event payloads.
- Clean up listeners.
- Handle reconnects gracefully.

---

## Common Mistakes

- Multiple socket connections
- Missing cleanup
- Anonymous event handlers
- Blocking UI updates

---

## Templates

- `templates/react-hook.md`

---

## Examples

- `examples/websocket-feature.md`

---

## Expected Output

- WebSocket client implementation
- Tests
- Documentation updates