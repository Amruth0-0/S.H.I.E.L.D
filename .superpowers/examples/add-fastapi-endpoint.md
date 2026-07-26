# Example: Adding a FastAPI Endpoint

This example demonstrates how new REST endpoints should be implemented.

---

# Scenario

Add an endpoint that returns the moderation history of a session.

---

# Step 1

Read

- architecture.md
- coding-standards.md
- build-fastapi-api skill

---

# Step 2

Create the route

```python
GET /sessions/{session_id}/history
```

The route should

- Validate parameters
- Call a service
- Return a response

No business logic should exist in the route.

---

# Step 3

Create the service

Responsibilities

- Query moderation events
- Validate session
- Build response

---

# Step 4

Return consistent responses

Success

```json
{
  "success": true,
  "data": []
}
```

Failure

```json
{
  "success": false,
  "error": {
    "message": "Session not found"
  }
}
```

---

# Step 5

Write tests

Test

- Valid session
- Invalid session
- Empty history

---

# Step 6

Update documentation

Update

- API documentation
- Architecture if required

---

# Summary

The endpoint remains thin.

Business logic lives inside services.

Documentation is updated.