# Backend Service Template

```python
from app.schemas.request import RequestSchema
from app.schemas.response import ResponseSchema

class ExampleService:

    async def create(
        self,
        request: RequestSchema
    ) -> ResponseSchema:
        """
        Business logic for creating a resource.
        """

        # Validate business rules

        # Call repositories

        # Trigger ML inference if needed

        # Build response

        return ResponseSchema(...)
```

---

# Responsibilities

A service may:

- Implement business logic.
- Coordinate repositories.
- Call ML inference.
- Perform validation.
- Build response objects.

A service should **NOT**:

- Return HTTP responses.
- Access request objects.
- Render UI.
- Contain presentation logic.

---

# Checklist

- [ ] Business logic isolated
- [ ] Error handling added
- [ ] Logging included
- [ ] Tests written
- [ ] Documentation updated