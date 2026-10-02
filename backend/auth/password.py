"""
auth/password.py
────────────────
Password hashing and verification for S.H.I.E.L.D. user accounts.

Uses bcrypt directly (bypassing passlib's bcrypt wrapper which has
compatibility issues with bcrypt>=4.x). Plain-text passwords are never
stored or logged.
"""

import bcrypt


def hash_password(plain: str) -> str:
    """Return a bcrypt hash of the plain-text password."""
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    """Return True if plain matches the stored bcrypt hash."""
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except Exception:
        return False
