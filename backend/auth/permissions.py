"""Role checks and session-ownership rules shared by protected routes.

user: own sessions. moderator: also FP/FN reviews and deleting any session.
admin: everything. Sessions with no owner are readable by admins only.
"""

from __future__ import annotations

from typing import Callable, Optional

from fastapi import Depends, HTTPException, status

from auth.jwt_handler import get_current_user

ROLE_USER = "user"
ROLE_MODERATOR = "moderator"
ROLE_ADMIN = "admin"


def user_id_of(claims: dict) -> Optional[int]:
    """Return the integer user id from JWT claims, or None if absent/malformed."""
    try:
        return int(claims["sub"])
    except (KeyError, TypeError, ValueError):
        return None


def is_admin(claims: dict) -> bool:
    return claims.get("role") == ROLE_ADMIN


def is_moderator_or_admin(claims: dict) -> bool:
    return claims.get("role") in (ROLE_MODERATOR, ROLE_ADMIN)


def can_read_session(claims: dict, owner_id: Optional[int]) -> bool:
    if is_admin(claims):
        return True
    return owner_id is not None and owner_id == user_id_of(claims)


def can_modify_session(claims: dict, owner_id: Optional[int]) -> bool:
    if is_moderator_or_admin(claims):
        return True
    return owner_id is not None and owner_id == user_id_of(claims)


def scoped_user_id(claims: dict, requested: Optional[int]) -> Optional[int]:
    """
    Resolve the user_id filter for list/aggregate queries.

    Admins may filter by any user (or None for everyone). Everyone else is
    pinned to their own id; asking for another user's data is a 403.
    """
    if is_admin(claims):
        return requested
    own = user_id_of(claims)
    if requested is not None and requested != own:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You may only query your own sessions.",
        )
    return own


def require_role(*roles: str) -> Callable:
    """FastAPI dependency factory: 401 without a valid token, 403 if role not in `roles`."""
    allowed = frozenset(roles)

    async def _dependency(current_user: dict = Depends(get_current_user)) -> dict:
        if current_user.get("role") not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient role for this operation.",
            )
        return current_user

    return _dependency
