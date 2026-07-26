# Example: Adding a Frontend Feature

This example demonstrates how to implement a new React feature while following the project's architecture.

---

# Scenario

Add a "Live Moderation Timeline" to the dashboard.

---

# Step 1 — Review Context

Read:

- project.md
- architecture.md
- coding-standards.md

Understand how moderation events are generated and delivered.

---

# Step 2 — Design the UI

Identify:

- Components
- Hooks
- Services
- State

Example

```text
Dashboard

↓

ModerationTimeline

↓

TimelineItem
```

Keep components focused and reusable.

---

# Step 3 — Connect to Backend

Consume moderation events using the existing WebSocket service.

Do not duplicate connection logic.

Reuse shared services where possible.

---

# Step 4 — Render Events

Display:

- Timestamp
- Severity
- Emotion
- Toxicity
- Action Taken

Keep presentation separate from business logic.

---

# Step 5 — Handle Edge Cases

Verify:

- No events
- Reconnecting
- Slow network
- Duplicate messages

The UI should remain responsive under all conditions.

---

# Step 6 — Testing

Test:

- Component rendering
- Hook behavior
- WebSocket updates
- Timeline ordering

---

# Step 7 — Documentation

If the dashboard changes significantly:

- Update screenshots
- Update user documentation
- Update architecture if needed

---

# Success Criteria

A successful feature:

- Uses reusable components
- Follows project styling
- Integrates with existing services
- Requires minimal backend changes