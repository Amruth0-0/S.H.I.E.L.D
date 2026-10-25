"""
tests/test_security.py
──────────────────────
Authentication, authorization and input-limit hardening:

- WebSocket accepts JWT access tokens; the static secret is off by default.
- Session ids cannot be hijacked (live duplicates / other users' rows).
- Cross-user reads and deletes on /history, /sessions, /moderation, /analytics.
- Role gates (require_role) for corpus-wide analytics and moderator deletes.
- Unauthenticated /moderation and /sessions return 401.
- Size limits: WS frame size, odd-length PCM, base64 audio, Content-Length.
- Startup refuses insecure defaults outside DEBUG; CORS "*" rejected.
- Login lockout after repeated failures.
- Analytics sync DB URL keeps relative sqlite paths relative.
"""

from __future__ import annotations

import base64
import uuid

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from config.settings import DEFAULT_AUTH_SECRET_TOKEN, DEFAULT_JWT_SECRET_KEY, settings
from app.main import app, lifespan
from auth.jwt_handler import create_access_token

client = TestClient(app)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _new_user(role: str | None = None) -> dict:
    """Register a fresh user; return {'id', 'username', 'token', 'headers'}.

    When `role` is given the token carries that role (roles are read from the JWT).
    """
    username = f"sec_{uuid.uuid4().hex[:10]}"
    password = "securitypass1"
    reg = client.post("/auth/register", json={"username": username, "password": password})
    assert reg.status_code == 201
    user = reg.json()["user"]
    assert user["role"] == "user"
    if role is None:
        token = client.post("/auth/login", json={"username": username, "password": password}).json()["tokens"]["access_token"]
    else:
        token = create_access_token(user["id"], username, role)
    return {"id": user["id"], "username": username, "token": token, "headers": {"Authorization": f"Bearer {token}"}}


def _pcm(n_bytes: int = 16000) -> bytes:
    return b"\x00\x01" * (n_bytes // 2)


def _moderate(user: dict, session_id: str):
    return client.post(
        "/moderation/audio",
        json={"session_id": session_id, "audio_base64": base64.b64encode(_pcm()).decode()},
        headers=user["headers"],
    )


def _owned_session_with_decision(user: dict) -> str:
    session_id = f"sec_sess_{uuid.uuid4().hex[:10]}"
    assert _moderate(user, session_id).status_code == 200
    return session_id


def _issue_session(user: dict) -> str:
    resp = client.post("/sessions", headers=user["headers"])
    assert resp.status_code == 201
    return resp.json()["session_id"]


# ── WebSocket authentication ───────────────────────────────────────────────────

class TestWebSocketAuth:
    def test_jwt_access_token_accepted_and_session_linked_to_user(self):
        alice = _new_user()
        session_id = _issue_session(alice)
        with client.websocket_connect(f"/ws/audio/{session_id}?token={alice['token']}") as ws:
            assert ws.receive_json()["type"] == "connection_established"
        detail = client.get(f"/history/sessions/{session_id}", headers=alice["headers"])
        assert detail.status_code == 200
        assert detail.json()["session"]["user_id"] == alice["id"]

    def test_client_chosen_unused_session_id_becomes_owned(self):
        alice = _new_user()
        session_id = f"client_{uuid.uuid4().hex[:8]}"
        with client.websocket_connect(f"/ws/audio/{session_id}?token={alice['token']}") as ws:
            assert ws.receive_json()["session_id"] == session_id
        detail = client.get(f"/history/sessions/{session_id}", headers=alice["headers"])
        assert detail.json()["session"]["user_id"] == alice["id"]

    def test_static_secret_rejected_by_default(self):
        assert settings.ALLOW_STATIC_WS_TOKEN is False
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"/ws/audio/static_{uuid.uuid4().hex[:8]}?token={settings.AUTH_SECRET_TOKEN}"):
                pass

    def test_static_secret_accepted_only_with_dev_flag(self, monkeypatch):
        monkeypatch.setattr(settings, "ALLOW_STATIC_WS_TOKEN", True)
        monkeypatch.setattr(settings, "DEBUG", True)
        with client.websocket_connect(f"/ws/audio/static_{uuid.uuid4().hex[:8]}?token={settings.AUTH_SECRET_TOKEN}") as ws:
            assert ws.receive_json()["type"] == "connection_established"
        # Flag without DEBUG is not enough.
        monkeypatch.setattr(settings, "DEBUG", False)
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(f"/ws/audio/static_{uuid.uuid4().hex[:8]}?token={settings.AUTH_SECRET_TOKEN}"):
                pass

    def test_refresh_token_and_garbage_rejected(self):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/audio/whatever?token=not-a-jwt"):
                pass
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/audio/whatever"):
                pass

    def test_other_users_session_rejected(self):
        alice, mallory = _new_user(), _new_user()
        session_id = _issue_session(alice)
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect(f"/ws/audio/{session_id}?token={mallory['token']}"):
                pass
        assert exc.value.code == 1008

    def test_live_session_cannot_be_joined_twice(self):
        alice = _new_user()
        session_id = _issue_session(alice)
        with client.websocket_connect(f"/ws/audio/{session_id}?token={alice['token']}") as ws:
            ws.receive_json()
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect(f"/ws/audio/{session_id}?token={alice['token']}"):
                    pass
            # Original connection keeps working.
            ws.send_text("ping")
            assert ws.receive_json()["type"] == "pong"

    def test_generic_ws_requires_token(self):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws"):
                pass
        alice = _new_user()
        with client.websocket_connect(f"/ws?token={alice['token']}") as ws:
            assert ws.receive_json()["type"] == "connection_established"

    def test_oversized_frame_closes_with_1009(self):
        alice = _new_user()
        session_id = _issue_session(alice)
        with client.websocket_connect(f"/ws/audio/{session_id}?token={alice['token']}") as ws:
            ws.receive_json()
            ws.send_bytes(b"\x00" * (settings.MAX_WS_FRAME_BYTES + 2))
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
        assert exc.value.code == 1009

    def test_odd_length_frame_closes_with_1003(self):
        alice = _new_user()
        session_id = _issue_session(alice)
        with client.websocket_connect(f"/ws/audio/{session_id}?token={alice['token']}") as ws:
            ws.receive_json()
            ws.send_bytes(b"\x00" * 1001)
            with pytest.raises(WebSocketDisconnect) as exc:
                ws.receive_json()
        assert exc.value.code == 1003


# ── Unauthenticated access ─────────────────────────────────────────────────────

class TestUnauthenticated:
    @pytest.mark.parametrize("method,path", [
        ("post", "/moderation/audio"),
        ("get", "/moderation/some_session"),
        ("get", "/sessions"),
        ("post", "/sessions"),
        ("get", "/sessions/some_session"),
        ("delete", "/sessions/some_session"),
        ("get", "/history/sessions"),
        ("get", "/analytics/trends/daily"),
    ])
    def test_returns_401(self, method, path):
        kwargs = {"json": {"session_id": "x", "audio_base64": "AAA="}} if method == "post" else {}
        assert getattr(client, method)(path, **kwargs).status_code == 401


# ── Session ownership (/sessions, /history, /moderation) ───────────────────────

class TestOwnership:
    def test_post_sessions_issues_owned_id(self):
        alice = _new_user()
        session_id = _issue_session(alice)
        assert client.get(f"/sessions/{session_id}", headers=alice["headers"]).status_code == 200
        mallory = _new_user()
        assert client.get(f"/sessions/{session_id}", headers=mallory["headers"]).status_code == 404
        assert client.delete(f"/sessions/{session_id}", headers=mallory["headers"]).status_code == 404

    def test_cross_user_history_read_returns_404(self):
        alice, mallory = _new_user(), _new_user()
        session_id = _owned_session_with_decision(alice)
        assert client.get(f"/history/sessions/{session_id}", headers=mallory["headers"]).status_code == 404
        assert client.get(f"/history/sessions/{session_id}/decisions", headers=mallory["headers"]).status_code == 404
        assert client.get(f"/moderation/{session_id}", headers=mallory["headers"]).status_code == 404
        # Owner still has access.
        assert client.get(f"/history/sessions/{session_id}/decisions", headers=alice["headers"]).status_code == 200
        assert client.get(f"/moderation/{session_id}", headers=alice["headers"]).status_code == 200

    def test_cross_user_delete_returns_404_and_keeps_data(self):
        alice, mallory = _new_user(), _new_user()
        session_id = _owned_session_with_decision(alice)
        assert client.delete(f"/history/sessions/{session_id}", headers=mallory["headers"]).status_code == 404
        assert client.get(f"/history/sessions/{session_id}", headers=alice["headers"]).status_code == 200

    def test_cannot_post_decisions_into_another_users_session(self):
        alice, mallory = _new_user(), _new_user()
        session_id = _owned_session_with_decision(alice)
        assert _moderate(mallory, session_id).status_code == 404

    def test_list_is_scoped_to_caller(self):
        alice, bob = _new_user(), _new_user()
        _owned_session_with_decision(alice)
        _owned_session_with_decision(bob)
        body = client.get("/history/sessions?limit=100", headers=alice["headers"]).json()
        assert body["total"] >= 1
        assert {s["user_id"] for s in body["sessions"]} == {alice["id"]}
        forbidden = client.get(f"/history/sessions?user_id={bob['id']}", headers=alice["headers"])
        assert forbidden.status_code == 403

    def test_admin_sees_all(self):
        alice, admin = _new_user(), _new_user(role="admin")
        session_id = _owned_session_with_decision(alice)
        assert client.get(f"/history/sessions/{session_id}", headers=admin["headers"]).status_code == 200
        body = client.get(f"/history/sessions?user_id={alice['id']}", headers=admin["headers"]).json()
        assert [s["session_id"] for s in body["sessions"]] == [session_id]

    def test_moderator_can_delete_but_not_read_others(self):
        alice, moderator = _new_user(), _new_user(role="moderator")
        session_id = _owned_session_with_decision(alice)
        assert client.get(f"/history/sessions/{session_id}", headers=moderator["headers"]).status_code == 404
        assert client.delete(f"/history/sessions/{session_id}", headers=moderator["headers"]).status_code == 200
        assert client.get(f"/history/sessions/{session_id}", headers=alice["headers"]).status_code == 404


# ── Analytics authorization ────────────────────────────────────────────────────

class TestAnalyticsAuthorization:
    def _decision_id(self, user: dict, session_id: str) -> int:
        return client.get(f"/history/sessions/{session_id}/decisions", headers=user["headers"]).json()["decisions"][0]["id"]

    def test_review_restricted_to_owner_or_moderator(self):
        alice, mallory, moderator = _new_user(), _new_user(), _new_user(role="moderator")
        session_id = _owned_session_with_decision(alice)
        decision_id = self._decision_id(alice, session_id)
        review = {"decision_id": decision_id, "reviewer": "spoofed", "is_correct": True}

        assert client.post("/analytics/fp-fn/reviews", json=review, headers=mallory["headers"]).status_code == 404

        own = client.post("/analytics/fp-fn/reviews", json=review, headers=alice["headers"])
        assert own.status_code == 201
        assert own.json()["reviewer"] == alice["username"]  # client-supplied reviewer is ignored

        assert client.post("/analytics/fp-fn/reviews", json=review, headers=moderator["headers"]).status_code == 201

    def test_session_reviews_readable_by_owner_and_admin_only(self):
        alice, mallory = _new_user(), _new_user()
        moderator, admin = _new_user(role="moderator"), _new_user(role="admin")
        session_id = _owned_session_with_decision(alice)
        decision_id = self._decision_id(alice, session_id)
        url = f"/analytics/fp-fn/reviews?session_id={session_id}"

        empty = client.get(url, headers=alice["headers"])
        assert empty.status_code == 200
        assert empty.json()["reviews"] == []

        first = {"decision_id": decision_id, "is_correct": True}
        second = {"decision_id": decision_id, "is_correct": False, "correct_action": "mask", "notes": "slur"}
        assert client.post("/analytics/fp-fn/reviews", json=first, headers=alice["headers"]).status_code == 201
        assert client.post("/analytics/fp-fn/reviews", json=second, headers=moderator["headers"]).status_code == 201

        # Only the latest review of each decision is returned.
        reviews = client.get(url, headers=alice["headers"]).json()["reviews"]
        assert len(reviews) == 1
        assert reviews[0]["decision_id"] == decision_id
        assert reviews[0]["is_correct"] is False
        assert reviews[0]["correct_action"] == "mask"
        assert reviews[0]["reviewer"] == moderator["username"]
        assert reviews[0]["reviewed_at"].endswith("+00:00")

        assert client.get(url, headers=admin["headers"]).status_code == 200
        # Same read rule as the session's decisions: other users and moderators get 404.
        assert client.get(url, headers=mallory["headers"]).status_code == 404
        assert client.get(url, headers=moderator["headers"]).status_code == 404
        assert client.get("/analytics/fp-fn/reviews?session_id=nope", headers=admin["headers"]).status_code == 404
        assert client.get(url).status_code == 401

    def test_review_unknown_decision_404(self):
        alice = _new_user()
        resp = client.post("/analytics/fp-fn/reviews", json={"decision_id": 987654321, "is_correct": True}, headers=alice["headers"])
        assert resp.status_code == 404

    def test_corpus_wide_endpoints_require_role(self):
        user, moderator, admin = _new_user(), _new_user(role="moderator"), _new_user(role="admin")
        assert client.get("/analytics/fp-fn/rates", headers=user["headers"]).status_code == 403
        assert client.get("/analytics/fp-fn/rates", headers=moderator["headers"]).status_code == 200
        assert client.get("/analytics/bias/report", headers=user["headers"]).status_code == 403
        assert client.get("/analytics/bias/annotated", headers=moderator["headers"]).status_code == 403
        assert client.get("/analytics/bias/annotated", headers=admin["headers"]).status_code == 200

    def test_summary_and_trends_scoped_to_caller(self):
        alice, bob = _new_user(), _new_user()
        alice_session = _owned_session_with_decision(alice)
        _owned_session_with_decision(bob)

        summary = client.get("/analytics/sessions/summary", headers=alice["headers"]).json()
        assert [r["session_id"] for r in summary["rows"]] == [alice_session]
        assert client.get(f"/analytics/sessions/summary?user_id={bob['id']}", headers=alice["headers"]).status_code == 403

        totals = client.get("/analytics/trends/totals", headers=alice["headers"]).json()["totals"]
        assert sum(r["count"] for r in totals) == 1
        assert client.get(f"/analytics/trends/daily?user_id={bob['id']}", headers=alice["headers"]).status_code == 403


# ── Request size limits ────────────────────────────────────────────────────────

class TestRequestLimits:
    def test_oversized_audio_base64_rejected(self):
        alice = _new_user()
        too_big = base64.b64encode(b"\x00" * (settings.max_audio_bytes + 2)).decode()
        resp = client.post("/moderation/audio", json={"session_id": "big", "audio_base64": too_big}, headers=alice["headers"])
        assert resp.status_code in (413, 422)

    def test_odd_length_pcm_rejected(self):
        alice = _new_user()
        odd = base64.b64encode(b"\x00" * 1001).decode()
        resp = client.post("/moderation/audio", json={"session_id": "odd", "audio_base64": odd}, headers=alice["headers"])
        assert resp.status_code == 422

    def test_content_length_over_limit_rejected(self, monkeypatch):
        monkeypatch.setattr(settings, "MAX_REQUEST_BODY_BYTES", 1024)
        alice = _new_user()
        payload = base64.b64encode(_pcm(4000)).decode()
        resp = client.post("/moderation/audio", json={"session_id": "cl", "audio_base64": payload}, headers=alice["headers"])
        assert resp.status_code == 413


# ── Configuration & startup ────────────────────────────────────────────────────

class TestStartupConfig:
    def test_defaults_flagged_outside_debug(self, monkeypatch):
        monkeypatch.setattr(settings, "DEBUG", False)
        monkeypatch.setattr(settings, "JWT_SECRET_KEY", DEFAULT_JWT_SECRET_KEY)
        monkeypatch.setattr(settings, "AUTH_SECRET_TOKEN", DEFAULT_AUTH_SECRET_TOKEN)
        problems = settings.security_problems()
        assert any("JWT_SECRET_KEY" in p for p in problems)
        assert any("AUTH_SECRET_TOKEN" in p for p in problems)

    def test_debug_allows_defaults(self, monkeypatch):
        monkeypatch.setattr(settings, "DEBUG", True)
        monkeypatch.setattr(settings, "JWT_SECRET_KEY", DEFAULT_JWT_SECRET_KEY)
        assert settings.security_problems() == []

    def test_real_secrets_pass(self, monkeypatch):
        monkeypatch.setattr(settings, "DEBUG", False)
        monkeypatch.setattr(settings, "JWT_SECRET_KEY", "x" * 48)
        monkeypatch.setattr(settings, "AUTH_SECRET_TOKEN", "y" * 32)
        assert settings.security_problems() == []

    def test_wildcard_cors_rejected_even_in_debug(self, monkeypatch):
        monkeypatch.setattr(settings, "DEBUG", True)
        monkeypatch.setattr(settings, "CORS_ORIGINS", ["*"])
        assert any("CORS" in p for p in settings.security_problems())

    async def test_lifespan_refuses_to_start(self, monkeypatch):
        monkeypatch.setattr(settings, "DEBUG", False)
        monkeypatch.setattr(settings, "JWT_SECRET_KEY", DEFAULT_JWT_SECRET_KEY)
        with pytest.raises(RuntimeError, match="insecure configuration"):
            async with lifespan(app):
                pass


# ── Login lockout ──────────────────────────────────────────────────────────────

class TestLoginLockout:
    def test_lockout_after_repeated_failures(self):
        alice = _new_user()
        for _ in range(settings.LOGIN_MAX_FAILED_ATTEMPTS):
            bad = client.post("/auth/login", json={"username": alice["username"], "password": "wrongpass99"})
            assert bad.status_code == 401
        locked = client.post("/auth/login", json={"username": alice["username"], "password": "securitypass1"})
        assert locked.status_code == 429
        assert int(locked.headers["Retry-After"]) > 0

    def test_success_resets_counter(self):
        alice = _new_user()
        for _ in range(settings.LOGIN_MAX_FAILED_ATTEMPTS - 1):
            client.post("/auth/login", json={"username": alice["username"], "password": "wrongpass99"})
        assert client.post("/auth/login", json={"username": alice["username"], "password": "securitypass1"}).status_code == 200
        client.post("/auth/login", json={"username": alice["username"], "password": "wrongpass99"})
        assert client.post("/auth/login", json={"username": alice["username"], "password": "securitypass1"}).status_code == 200


# ── Analytics DB URL ───────────────────────────────────────────────────────────

class TestSyncDbUrl:
    @pytest.mark.parametrize("configured,expected", [
        ("sqlite+aiosqlite:///./shield.db", "sqlite:///./shield.db"),
        ("sqlite:///./shield.db", "sqlite:///./shield.db"),
        ("sqlite+aiosqlite:////abs/path/shield.db", "sqlite:////abs/path/shield.db"),
        ("postgresql://u:p@host:5432/db", "postgresql://u:p@host:5432/db"),
    ])
    def test_sync_url(self, monkeypatch, configured, expected):
        from controllers.analytics import _sync_db_url

        monkeypatch.setattr(settings, "DATABASE_URL", configured)
        assert _sync_db_url() == expected
