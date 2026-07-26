---
name: Build WebSocket
description: Implement real-time WebSocket communication following the S.H.I.E.L.D. architecture.
---

# Build WebSocket

## Goal

Implement reliable, low-latency WebSocket communication for real-time moderation.

---

## When to Use

Use this skill when:

- Adding live streaming
- Broadcasting moderation events
- Receiving audio chunks
- Sending real-time updates

---

## Before You Start

Read:

- `AGENTS.md`
- `.superpowers/context/inference-pipeline.md`
- `.superpowers/context/architecture.md`

Adopt:

- Backend Engineer

---

## Workflow

### 1. Accept Connection

Validate:

- Session
- Authentication
- Permissions

---

### 2. Receive Messages

Handle one message at a time.

Validate every payload.

---

### 3. Delegate Work

Forward processing to backend services.

Avoid business logic inside WebSocket handlers.

---

### 4. Send Responses

Return structured events.

Use consistent event names.

---

### 5. Handle Disconnects

Clean up:

- Sessions
- Resources
- Active connections

---

### 6. Test

Verify:

- Connection lifecycle
- Multiple clients
- Reconnection
- Error handling

---

## Best Practices

- Keep handlers lightweight.
- Reuse backend services.
- Use structured events.
- Log important connection events.

---

## Common Mistakes

- Business logic inside handlers.
- Blocking operations.
- Missing disconnect cleanup.
- Inconsistent event payloads.

---

## Templates

- `templates/websocket-handler.md`

---

## Examples

- `examples/websocket-feature.md`

---

## Expected Output

- WebSocket endpoint
- Event handlers
- Tests
- Documentation updates (if required)