"""
auth/routes.py
──────────────
Authentication REST API routes for S.H.I.E.L.D.

Endpoints
─────────
  POST /auth/register   Create a new user account.
  POST /auth/login      Authenticate and receive access + refresh tokens.
  POST /auth/refresh    Exchange a valid refresh token for a new access token.

Design
──────
- Thin-controller pattern: routes validate input, call auth logic, return
  structured responses. No business logic lives inside routes.
- Passwords are hashed with bcrypt before storage; plain text never persists.
- Tokens use PyJWT HS256 with expiry claims enforced on every request.
- Auth scope: multi-user (any number of accounts can be registered).
  Self-registered accounts get the least-privileged "user" role; moderator /
  admin roles are granted by an operator (see docs/retention_and_auth_policy.md).
- /auth/login locks a username / client IP after repeated failures (HTTP 429).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from db.session import get_db
from db import crud
from auth.password import hash_password, verify_password
from auth.jwt_handler import create_access_token, create_refresh_token, decode_token
from auth.permissions import ROLE_USER
from auth.rate_limit import login_rate_limiter
import jwt

router = APIRouter(prefix="/auth", tags=["Authentication"])


# ── Request & Response schemas ─────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64, description="Unique username.")
    password: str = Field(..., min_length=8, max_length=128, description="Plain-text password (hashed before storage).")


class LoginRequest(BaseModel):
    username: str = Field(..., max_length=64, description="Registered username.")
    password: str = Field(..., max_length=128, description="Plain-text password.")


class RefreshRequest(BaseModel):
    refresh_token: str = Field(..., description="A valid, non-expired refresh token.")


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in_minutes: int


class UserResponse(BaseModel):
    id: int
    username: str
    role: str
    is_active: bool


class RegisterResponse(BaseModel):
    success: bool = True
    user: UserResponse
    message: str = "Registration successful."


class LoginResponse(BaseModel):
    success: bool = True
    tokens: TokenResponse
    user: UserResponse


class RefreshResponse(BaseModel):
    success: bool = True
    access_token: str
    token_type: str = "bearer"


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post(
    "/register",
    response_model=RegisterResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
    description=(
        "Create a new account with the 'user' role. Usernames must be unique. "
        "Passwords are hashed with bcrypt before storage — plain text is never persisted."
    ),
    responses={
        201: {"description": "User registered successfully."},
        409: {"description": "Username already taken."},
    },
)
async def register(
    request: RegisterRequest,
    db: AsyncSession = Depends(get_db),
) -> RegisterResponse:
    """Register a new user account."""
    existing = await crud.get_user_by_username(db, request.username)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Username '{request.username}' is already taken.",
        )

    hashed = hash_password(request.password)
    user = await crud.create_user(db, username=request.username, hashed_password=hashed, role=ROLE_USER)

    # Emit audit log entry for user registration
    await crud.create_audit_entry(
        db,
        event_type="user_registered",
        payload={"username": user.username, "role": user.role, "user_id": user.id},
    )

    return RegisterResponse(
        user=UserResponse(id=user.id, username=user.username, role=user.role, is_active=user.is_active),
    )


@router.post(
    "/login",
    response_model=LoginResponse,
    summary="Login and receive JWT tokens",
    description=(
        "Authenticate with username and password. "
        "Returns a short-lived access token and a long-lived refresh token."
    ),
    responses={
        200: {"description": "Authentication successful."},
        401: {"description": "Invalid credentials."},
        429: {"description": "Too many failed attempts; retry after the Retry-After delay."},
    },
)
async def login(
    request: LoginRequest,
    http_request: Request,
    db: AsyncSession = Depends(get_db),
) -> LoginResponse:
    """Authenticate user and issue JWT tokens."""
    from app.config import settings

    client_ip = http_request.client.host if http_request.client else None
    limiter_keys = login_rate_limiter.keys(request.username, client_ip)
    retry_after = login_rate_limiter.retry_after(limiter_keys)
    if retry_after:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts. Try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    user = await crud.get_user_by_username(db, request.username)
    if user is None or not verify_password(request.password, user.hashed_password):
        login_rate_limiter.record_failure(limiter_keys)
        await crud.create_audit_entry(
            db,
            event_type="auth_login_failed",
            payload={"username": request.username},
        )
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is disabled.",
        )

    login_rate_limiter.record_success(request.username)
    access_token = create_access_token(user.id, user.username, user.role)
    refresh_token = create_refresh_token(user.id, user.username, user.role)

    # Emit audit log entry for login
    await crud.create_audit_entry(
        db,
        event_type="auth_login",
        payload={"username": user.username, "user_id": user.id},
    )

    return LoginResponse(
        tokens=TokenResponse(
            access_token=access_token,
            refresh_token=refresh_token,
            expires_in_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        ),
        user=UserResponse(id=user.id, username=user.username, role=user.role, is_active=user.is_active),
    )


@router.post(
    "/refresh",
    response_model=RefreshResponse,
    summary="Refresh access token",
    description=(
        "Exchange a valid refresh token for a new access token. "
        "The refresh token must not be expired."
    ),
    responses={
        200: {"description": "New access token issued."},
        401: {"description": "Invalid or expired refresh token."},
    },
)
async def refresh(
    request: RefreshRequest,
    db: AsyncSession = Depends(get_db),
) -> RefreshResponse:
    """Issue a new access token from a valid refresh token."""
    try:
        payload = decode_token(request.refresh_token)
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token has expired. Please log in again.",
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid refresh token.",
        )

    if payload.get("type") != "refresh":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Provided token is not a refresh token.",
        )

    user_id = int(payload["sub"])
    user = await crud.get_user_by_id(db, user_id)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User no longer exists or has been disabled.",
        )

    new_access_token = create_access_token(user.id, user.username, user.role)
    return RefreshResponse(access_token=new_access_token)
