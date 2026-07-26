# Example: Adding a WebSocket Feature

This example demonstrates how to introduce a new WebSocket event while preserving the project architecture.

---

# Scenario

Broadcast high-severity moderation alerts to all connected moderators.

---

# Backend

Implement

- Event registration
- Authentication
- Session validation
- Event broadcasting

Avoid placing business logic inside the WebSocket handler.

---

# Event

Example

```json
{
  "event": "moderation_alert",
  "severity": "critical",
  "session_id": "abc123"
}
```

---

# Frontend

Listen for

```text
moderation_alert
```

Display

- Notification
- Dashboard alert
- Timeline update

---

# Testing

Verify

- Event emission
- Event reception
- Multiple clients
- Disconnect handling

---

# Documentation

Update

- WebSocket documentation
- Examples
- API references

---

# Summary

The WebSocket layer transports events.

It does not contain moderation logic.