"""The API key check and the rate limit, as one FastAPI dependency.

The rate limit is counted before the key is judged, and a request only counts against
its API key once the key has proved correct. A wrong key counts against the client's IP
address instead, so guessing keys is rate limited too: each guess can't get a fresh bucket.
"""

from __future__ import annotations

import hashlib
import hmac
import math

from fastapi import Request

from rag_system.api.v1.errors import APIError
from rag_system.api.v1.state import api_state
from rag_system.settings import secret_value

API_KEY_HEADER = "X-API-Key"


def api_key_matches(provided: str | None, expected: str) -> bool:
    """Compare in constant time, so response timing doesn't reveal how much of a key matched.

    Plain ``==`` stops at the first different character, and an attacker who can measure
    that can recover a key one character at a time.
    """
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _key_fingerprint(key: str) -> str:
    # The limiter's keys are kept in memory; a hash keeps the API key itself out of them.
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def client_ip(request: Request) -> str:
    """The peer address. Behind a proxy this is the proxy unless uvicorn trusts its headers."""
    return request.client.host if request.client else "unknown"


async def require_client(request: Request) -> None:
    """Apply the rate limit, then require the API key if one is configured.

    Raises ``APIError`` 429 (``rate_limited``) or 401 (``unauthorized``).
    """
    state = api_state(request.app)
    expected = secret_value(state.api_key)
    provided = request.headers.get(API_KEY_HEADER)
    key_ok = not expected or api_key_matches(provided, expected)

    if expected and key_ok and provided:
        limit_key = f"key:{_key_fingerprint(provided)}"
    else:
        limit_key = f"ip:{client_ip(request)}"

    wait = state.rate_limiter.hit(limit_key)
    if wait is not None:
        raise APIError(
            429,
            "rate_limited",
            f"Too many requests. The limit is {state.rate_limiter.per_minute} per minute.",
            headers={"Retry-After": str(max(1, math.ceil(wait)))},
        )
    if not key_ok:
        raise APIError(401, "unauthorized", f"Missing or invalid {API_KEY_HEADER} header.")
