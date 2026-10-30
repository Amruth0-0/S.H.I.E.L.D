"""Request and response shapes for /auth."""

from __future__ import annotations

from pydantic import BaseModel, Field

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
