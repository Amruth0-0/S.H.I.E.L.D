"""
auth/jwt_handler.py
───────────────────
JWT token creation, decoding, and FastAPI dependency for S.H.I.E.L.D.

Token strategy
──────────────
- Access token:  short-lived (default 60 min), used to authenticate API calls.
- Refresh token: long-lived (default 7 days), used to obtain a new access token.
- Both are signed with HS256 using JWT_SECRET_KEY from app settings.

Claims
──────
  sub      → user_id (int, as string)
  username → username string (for convenience, not re-validated on every call)
  role     → user role string
  type     → "access" | "refresh"
  exp      → standard JWT expiry

The WebSocket audio endpoint accepts the access token as a query-parameter
(?token=...) to extend the Phase 1 token-at-connection pattern.

FastAPI dependency
──────────────────
    from auth.jwt_handler import get_current_user

    @router.get("/protected")
    async def protected(user: dict = Depends(get_current_user)):
        ...

The dependency raises HTTP 401 for missing, expired, or invalid tokens.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from config.settings import settings

_bearer = HTTPBearer(auto_error=False)


# ── Token creation ────────────────────────────────────────────────────────────

def create_access_token(
    user_id: int,
    username: str,
    role: str,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """Return a signed JWT access token."""
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    payload = {
        "sub": str(user_id),
        "username": username,
        "role": role,
        "type": "access",
        "exp": expire,
    }
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def create_refresh_token(
    user_id: int,
    username: str,
    role: str,
    expires_delta: Optional[timedelta] = None,
) -> str:
    """Return a signed JWT refresh token."""
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS)
    )
    payload = {
        "sub": str(user_id),
        "username": username,
        "role": role,
        "type": "refresh",
        "exp": expire,
    }
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


# ── Token decoding ────────────────────────────────────────────────────────────

def decode_token(token: str) -> dict:
    """
    Decode and validate a JWT token.

    Raises:
        jwt.ExpiredSignatureError: Token has expired.
        jwt.InvalidTokenError:     Token is malformed or has invalid signature.
    """
    return jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])


# ── FastAPI dependency ─────────────────────────────────────────────────────────

_CREDENTIALS_EXCEPTION = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Could not validate credentials.",
    headers={"WWW-Authenticate": "Bearer"},
)


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> dict:
    """
    FastAPI dependency: validates the Bearer token and returns the claims dict.

    The returned dict contains at minimum: sub, username, role, type, exp.

    Raises HTTP 401 if the token is absent, expired, or invalid.
    """
    if credentials is None:
        raise _CREDENTIALS_EXCEPTION

    try:
        payload = decode_token(credentials.credentials)
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except jwt.InvalidTokenError:
        raise _CREDENTIALS_EXCEPTION

    if payload.get("type") != "access":
        raise _CREDENTIALS_EXCEPTION

    return payload


async def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> Optional[dict]:
    """
    Like get_current_user, but returns None instead of raising 401.
    Used for endpoints that behave differently for authenticated vs anonymous callers.
    """
    if credentials is None:
        return None
    try:
        payload = decode_token(credentials.credentials)
        if payload.get("type") != "access":
            return None
        return payload
    except jwt.InvalidTokenError:
        return None


def verify_websocket_token(token: Optional[str]) -> Optional[dict]:
    """
    Validate a JWT access token supplied as a WebSocket query-parameter.

    Returns the claims dict on success, or None if the token is absent/invalid.
    Extends the Phase 1 static-secret token pattern with full JWT validation.
    """
    if not token:
        return None
    try:
        payload = decode_token(token)
        if payload.get("type") != "access":
            return None
        return payload
    except jwt.InvalidTokenError:
        return None
