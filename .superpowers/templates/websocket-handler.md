# WebSocket Handler Template

```python
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.services.websocket_service import WebSocketService

router = APIRouter()

service = WebSocketService()


@router.websocket("/ws/{session_id}")
async def websocket_endpoint(
    websocket: WebSocket,
    session_id: str,
):
    """
    Handle real-time communication with a client.
    """

    await websocket.accept()

    try:

        await service.connect(
            session_id=session_id,
            websocket=websocket
        )

        while True:

            message = await websocket.receive_json()

            response = await service.handle_message(
                session_id=session_id,
                message=message
            )

            await websocket.send_json(response)

    except WebSocketDisconnect:

        await service.disconnect(session_id)

    except Exception:

        await service.disconnect(session_id)

        raise
```

---

# Responsibilities

A WebSocket handler should

- Accept connections
- Authenticate users
- Receive messages
- Forward work to services
- Send responses
- Handle disconnects

---

# Should NOT

- Run ML inference
- Perform business logic
- Access databases directly
- Contain decision engine logic

---

# Checklist

- [ ] Authentication
- [ ] Connection cleanup
- [ ] Error handling
- [ ] Logging
- [ ] Tests