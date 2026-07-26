# FastAPI Endpoint Template

```python
from fastapi import APIRouter, Depends, HTTPException

from app.schemas.request import RequestSchema
from app.schemas.response import SuccessResponse
from app.services.example_service import ExampleService
from app.dependencies import get_example_service

router = APIRouter(
    prefix="/example",
    tags=["Example"]
)

@router.post("/")
async def create_example(
    request: RequestSchema,
    service: ExampleService = Depends(get_example_service)
):
    """
    Create a new example resource.
    """

    try:
        result = await service.create(request)

        return SuccessResponse(
            success=True,
            data=result
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )
```

---

# Guidelines

Routes should:

- Validate requests.
- Call services.
- Return responses.

Routes should **NOT**:

- Access the database directly.
- Perform ML inference.
- Contain business logic.
- Manage application state.

---

# Checklist

- [ ] Request schema created
- [ ] Response schema created
- [ ] Service implemented
- [ ] Tests added
- [ ] Documentation updated