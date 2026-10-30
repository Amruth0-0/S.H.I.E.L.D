"""
auth/rate_limit.py
──────────────────
In-memory failed-login tracking with temporary lockout.

Failures are counted separately per username and per client IP inside a
sliding window (LOGIN_ATTEMPT_WINDOW_SECONDS). Reaching
LOGIN_MAX_FAILED_ATTEMPTS on a username (IP_ATTEMPT_MULTIPLIER times that on
an IP, so users behind a shared NAT are not locked out by one typo-prone
colleague) locks that key for
LOGIN_LOCKOUT_SECONDS; locked keys get HTTP 429 with Retry-After, even for
correct passwords. A successful login clears the username's counter.

State is per process: with several workers each one tracks its own
counters. Use a shared store (e.g. Redis) before scaling horizontally.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, Dict, Iterable, Optional

from config.settings import settings


IP_ATTEMPT_MULTIPLIER = 4


class LoginRateLimiter:
    def __init__(self) -> None:
        self._failures: Dict[str, Deque[float]] = {}
        self._locked_until: Dict[str, float] = {}

    @staticmethod
    def keys(username: str, client_ip: Optional[str]) -> list[str]:
        keys = [f"user:{username.strip().lower()}"]
        if client_ip:
            keys.append(f"ip:{client_ip}")
        return keys

    def retry_after(self, keys: Iterable[str], now: Optional[float] = None) -> int:
        """Seconds until every key is unlocked (0 when none are locked)."""
        now = time.monotonic() if now is None else now
        remaining = 0.0
        for key in keys:
            until = self._locked_until.get(key)
            if until is None:
                continue
            if until <= now:
                del self._locked_until[key]
                continue
            remaining = max(remaining, until - now)
        return int(remaining) + 1 if remaining else 0

    def record_failure(self, keys: Iterable[str], now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        window_start = now - settings.LOGIN_ATTEMPT_WINDOW_SECONDS
        for key in keys:
            attempts = self._failures.setdefault(key, deque())
            while attempts and attempts[0] < window_start:
                attempts.popleft()
            attempts.append(now)
            limit = settings.LOGIN_MAX_FAILED_ATTEMPTS
            if key.startswith("ip:"):
                limit *= IP_ATTEMPT_MULTIPLIER
            if len(attempts) >= limit:
                self._locked_until[key] = now + settings.LOGIN_LOCKOUT_SECONDS
                attempts.clear()

    def record_success(self, username: str) -> None:
        key = self.keys(username, None)[0]
        self._failures.pop(key, None)
        self._locked_until.pop(key, None)

    def reset(self) -> None:
        self._failures.clear()
        self._locked_until.clear()


login_rate_limiter = LoginRateLimiter()
