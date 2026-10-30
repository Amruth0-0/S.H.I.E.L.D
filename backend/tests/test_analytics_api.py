"""
tests/test_analytics_api.py
────────────────────────────
HTTP-level tests for /analytics/* (the aggregation logic itself is covered by
test_analytics.py).

- The endpoints work when the backend is started from backend/ without
  PYTHONPATH (shield_analytics lives at the repo root).
- A failed shield_analytics import is a JSON 500 with a clear detail.
- /analytics/sessions/summary returns typed rows for sessions without decisions.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from controllers import analytics as analytics_routes
from services import analytics_bridge
from app.main import app
from auth.jwt_handler import create_access_token

_BACKEND_DIR = Path(__file__).resolve().parents[1]

client = TestClient(app)


def _new_user() -> dict:
    username = f"ana_{uuid.uuid4().hex[:10]}"
    reg = client.post("/auth/register", json={"username": username, "password": "analyticspass1"})
    assert reg.status_code == 201
    user = reg.json()["user"]
    token = create_access_token(user["id"], username, "user")
    return {"id": user["id"], "headers": {"Authorization": f"Bearer {token}"}}


def test_session_without_decisions_has_typed_summary_row():
    user = _new_user()
    resp = client.post("/sessions", headers=user["headers"])
    assert resp.status_code == 201
    session_id = resp.json()["session_id"]

    resp = client.get("/analytics/sessions/summary", headers=user["headers"])
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_sessions"] == 1
    row = body["rows"][0]
    assert row["session_id"] == session_id
    assert row["user_id"] == user["id"]
    assert row["is_active"] is True
    assert row["ended_at"] is None
    assert isinstance(row["created_at"], str)
    assert row["total_decisions"] == 0 and type(row["total_decisions"]) is int
    for action in ("allow", "warn", "mute", "mask", "flag"):
        assert row[f"action_{action}"] == 0 and type(row[f"action_{action}"]) is int
    for avg in ("avg_emotion_conf", "avg_toxicity_conf", "avg_fusion_score"):
        assert row[avg] is None
    assert row["dominant_action"] is None


def test_summary_row_converts_pandas_placeholders():
    import pandas as pd

    row = analytics_routes._summary_row(
        {
            "session_id": "s1",
            "user_id": 7.0,
            "created_at": pd.Timestamp("2026-10-10T10:00:00Z"),
            "ended_at": pd.NaT,
            "is_active": 0,
            "total_decisions": 3.0,
            "avg_emotion_conf": 0.5,
            "avg_toxicity_conf": float("nan"),
            "avg_fusion_score": 0.25,
            "action_allow": 2.0,
            "action_warn": float("nan"),
            "action_mute": 1,
            "action_mask": 0,
            "action_flag": 0,
            "dominant_action": "allow",
        }
    ).model_dump()
    assert row["user_id"] == 7 and row["is_active"] is False
    assert row["created_at"].startswith("2026-10-10T10:00:00")
    assert row["ended_at"] is None and row["avg_toxicity_conf"] is None
    assert row["total_decisions"] == 3 and row["action_allow"] == 2 and row["action_warn"] == 0


def test_import_failure_is_json_500(monkeypatch):
    user = _new_user()

    def _boom(name, *args, **kwargs):
        raise ModuleNotFoundError("No module named 'shield_analytics'")

    monkeypatch.setattr(analytics_bridge.importlib, "import_module", _boom)
    resp = client.get("/analytics/trends/daily", headers=user["headers"])
    assert resp.status_code == 500
    assert resp.headers["content-type"].startswith("application/json")
    assert "shield_analytics" in resp.json()["detail"]


_STARTED_FROM_BACKEND = textwrap.dedent(
    """
    import os, sys
    repo_root = os.path.realpath(os.path.join(os.getcwd(), ".."))
    assert not any(os.path.realpath(p or ".") == repo_root for p in sys.path), sys.path

    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine

    from controllers.analytics import _sync_db_url
    from app.main import app
    from auth.jwt_handler import get_current_user
    from models.tables import Base

    Base.metadata.create_all(create_engine(_sync_db_url()))
    app.dependency_overrides[get_current_user] = lambda: {"sub": "1", "username": "u", "role": "admin"}
    client = TestClient(app)
    for path in ("/analytics/trends/daily", "/analytics/trends/totals", "/analytics/sessions/summary"):
        resp = client.get(path)
        assert resp.status_code == 200, (path, resp.status_code, resp.text)
    print("ok")
    """
)


def test_analytics_works_when_started_from_backend_without_pythonpath(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["DATABASE_URL"] = f"sqlite+aiosqlite:///{tmp_path / 'started_from_backend.db'}"
    env["PIPELINE_MODE"] = "mock"
    env["DEBUG"] = "true"
    result = subprocess.run(
        [sys.executable, "-c", _STARTED_FROM_BACKEND],
        cwd=_BACKEND_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().endswith("ok")
