"""
tests/test_history.py
─────────────────────
Integration tests for the history query API endpoints.
"""

from __future__ import annotations

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

from app.main import app
from auth.jwt_handler import create_access_token


@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"


@pytest_asyncio.fixture(scope="function")
async def auth_client():
    """Client with a pre-registered user and auth header set."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        # Register user (idempotent — 409 on duplicate is OK)
        await c.post("/auth/register", json={
            "username": "history_user",
            "password": "historypass1"
        })
        login = await c.post("/auth/login", json={
            "username": "history_user",
            "password": "historypass1"
        })
        access_token = login.json()["tokens"]["access_token"]
        c.headers.update({"Authorization": f"Bearer {access_token}"})
        yield c


@pytest.mark.asyncio
class TestHistoryEndpoints:
    async def test_list_sessions_returns_200(self, auth_client: AsyncClient):
        resp = await auth_client.get("/history/sessions")
        assert resp.status_code == 200
        body = resp.json()
        assert "sessions" in body
        assert "total" in body

    async def test_list_sessions_pagination_params(self, auth_client: AsyncClient):
        resp = await auth_client.get("/history/sessions?limit=5&offset=0")
        assert resp.status_code == 200
        body = resp.json()
        assert body["limit"] == 5
        assert body["offset"] == 0

    async def test_list_sessions_unauthenticated(self):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as c:
            resp = await c.get("/history/sessions")
            assert resp.status_code == 401

    async def test_get_session_not_found(self, auth_client: AsyncClient):
        resp = await auth_client.get("/history/sessions/nonexistent_session_xyz")
        assert resp.status_code == 404

    async def test_get_decisions_for_nonexistent_session(self, auth_client: AsyncClient):
        resp = await auth_client.get("/history/sessions/nonexistent_session_xyz/decisions")
        assert resp.status_code == 404

    async def test_delete_nonexistent_session(self, auth_client: AsyncClient):
        resp = await auth_client.delete("/history/sessions/nonexistent_session_xyz")
        assert resp.status_code == 404

    async def test_moderation_then_history_retrieval(self, auth_client: AsyncClient):
        """End-to-end: run moderation, then retrieve via history API."""
        import base64
        # Create a session by running moderation
        pcm = b"\x00\x01" * 8000  # 16000 bytes = 500ms at 16kHz 16-bit
        audio_b64 = base64.b64encode(pcm).decode()

        # Run moderation to create a persisted session + decision
        mod_resp = await auth_client.post("/moderation/audio", json={
            "session_id": "history_e2e_session",
            "audio_base64": audio_b64,
            "sample_rate": 16000,
        })
        assert mod_resp.status_code == 200

        # Retrieve session history
        session_resp = await auth_client.get("/history/sessions/history_e2e_session")
        assert session_resp.status_code == 200
        assert session_resp.json()["session"]["session_id"] == "history_e2e_session"

        # Retrieve decisions for the session
        decisions_resp = await auth_client.get("/history/sessions/history_e2e_session/decisions")
        assert decisions_resp.status_code == 200
        body = decisions_resp.json()
        assert body["total"] >= 1
        assert body["decisions"][0]["session_id"] == "history_e2e_session"

    async def test_delete_session_removes_it(self, auth_client: AsyncClient):
        """Create a session via moderation, then delete it and verify it's gone."""
        import base64
        pcm = b"\x00\x01" * 8000
        audio_b64 = base64.b64encode(pcm).decode()

        await auth_client.post("/moderation/audio", json={
            "session_id": "delete_me_session",
            "audio_base64": audio_b64,
        })

        delete_resp = await auth_client.delete("/history/sessions/delete_me_session")
        assert delete_resp.status_code == 200
        assert delete_resp.json()["success"] is True

        # Confirm it's gone
        get_resp = await auth_client.get("/history/sessions/delete_me_session")
        assert get_resp.status_code == 404
