"""
tests/test_auth.py
──────────────────
Tests for the authentication system: registration, login, JWT tokens, refresh.
"""

from __future__ import annotations

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

from app.main import app
from auth.password import hash_password, verify_password
from auth.jwt_handler import (
    create_access_token,
    create_refresh_token,
    decode_token,
    verify_websocket_token,
)


# ── Password hashing tests ────────────────────────────────────────────────────

class TestPasswordHashing:
    def test_hash_produces_different_result_each_call(self):
        h1 = hash_password("securepass")
        h2 = hash_password("securepass")
        assert h1 != h2  # bcrypt is salted

    def test_verify_correct_password(self):
        hashed = hash_password("mysecret")
        assert verify_password("mysecret", hashed) is True

    def test_verify_wrong_password(self):
        hashed = hash_password("mysecret")
        assert verify_password("wrongpassword", hashed) is False

    def test_verify_empty_password_against_hash(self):
        hashed = hash_password("notempty")
        assert verify_password("", hashed) is False


# ── JWT token tests ───────────────────────────────────────────────────────────

class TestJWTHandler:
    def test_access_token_decodes_correctly(self):
        token = create_access_token(user_id=1, username="alice", role="moderator")
        payload = decode_token(token)
        assert payload["sub"] == "1"
        assert payload["username"] == "alice"
        assert payload["type"] == "access"

    def test_refresh_token_has_correct_type(self):
        token = create_refresh_token(user_id=42, username="bob", role="moderator")
        payload = decode_token(token)
        assert payload["type"] == "refresh"
        assert payload["sub"] == "42"

    def test_expired_token_raises(self):
        import jwt
        from datetime import timedelta
        token = create_access_token(1, "alice", "moderator", expires_delta=timedelta(seconds=-1))
        with pytest.raises(jwt.ExpiredSignatureError):
            decode_token(token)

    def test_invalid_token_raises(self):
        import jwt
        with pytest.raises(jwt.InvalidTokenError):
            decode_token("not.a.valid.token")

    def test_verify_websocket_token_valid(self):
        token = create_access_token(1, "alice", "moderator")
        claims = verify_websocket_token(token)
        assert claims is not None
        assert claims["username"] == "alice"

    def test_verify_websocket_token_none(self):
        assert verify_websocket_token(None) is None

    def test_verify_websocket_token_invalid(self):
        assert verify_websocket_token("garbage") is None

    def test_verify_websocket_token_rejects_refresh_type(self):
        token = create_refresh_token(1, "alice", "moderator")
        assert verify_websocket_token(token) is None


# ── Auth API integration tests ────────────────────────────────────────────────

@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"


@pytest_asyncio.fixture(scope="module")
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        # Shared account used by the login/refresh/duplicate tests (409 = already exists).
        resp = await c.post("/auth/register", json={
            "username": "testuser_auth",
            "password": "securepassword1"
        })
        assert resp.status_code in (201, 409)
        yield c


@pytest.mark.asyncio
class TestAuthEndpoints:
    async def test_register_success(self, client: AsyncClient):
        import uuid
        unique_user = f"testuser_{uuid.uuid4().hex[:8]}"
        resp = await client.post("/auth/register", json={
            "username": unique_user,
            "password": "securepassword1"
        })
        assert resp.status_code == 201
        body = resp.json()
        assert body["success"] is True
        assert body["user"]["username"] == unique_user

    async def test_register_duplicate_username(self, client: AsyncClient):
        # Ensure the user exists, then registering it again must conflict.
        await client.post("/auth/register", json={
            "username": "testuser_auth",
            "password": "securepassword1"
        })
        resp = await client.post("/auth/register", json={
            "username": "testuser_auth",
            "password": "anotherpassword"
        })
        assert resp.status_code == 409

    async def test_login_success(self, client: AsyncClient):
        await client.post("/auth/register", json={
            "username": "testuser_auth",
            "password": "securepassword1"
        })
        resp = await client.post("/auth/login", json={
            "username": "testuser_auth",
            "password": "securepassword1"
        })
        assert resp.status_code == 200
        body = resp.json()
        assert "access_token" in body["tokens"]
        assert "refresh_token" in body["tokens"]

    async def test_login_invalid_password(self, client: AsyncClient):
        resp = await client.post("/auth/login", json={
            "username": "testuser_auth",
            "password": "wrongpassword"
        })
        assert resp.status_code == 401

    async def test_login_nonexistent_user(self, client: AsyncClient):
        resp = await client.post("/auth/login", json={
            "username": "ghost_user",
            "password": "doesnotmatter"
        })
        assert resp.status_code == 401

    async def test_refresh_with_valid_token(self, client: AsyncClient):
        login_resp = await client.post("/auth/login", json={
            "username": "testuser_auth",
            "password": "securepassword1"
        })
        refresh_token = login_resp.json()["tokens"]["refresh_token"]
        resp = await client.post("/auth/refresh", json={"refresh_token": refresh_token})
        assert resp.status_code == 200
        assert "access_token" in resp.json()

    async def test_refresh_with_access_token_rejected(self, client: AsyncClient):
        login_resp = await client.post("/auth/login", json={
            "username": "testuser_auth",
            "password": "securepassword1"
        })
        access_token = login_resp.json()["tokens"]["access_token"]
        # Using an access token for refresh should fail
        resp = await client.post("/auth/refresh", json={"refresh_token": access_token})
        assert resp.status_code == 401
