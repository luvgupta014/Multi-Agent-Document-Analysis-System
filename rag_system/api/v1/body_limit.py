"""Request body size limits that answer in the standard error shape.

FastAPI 0.164+ has ``max_body_size``, but when a request declares a ``Content-Length``
over the limit, Starlette replaces whatever the app answers with a plain-text
"Content Too Large", which breaks the one-error-shape rule. This middleware does the
same two checks itself:

- a declared ``Content-Length`` over the limit gets a 413 before the body is read;
- a body without one (chunked) is counted as it arrives, and reading past the limit
  raises ``BodyTooLarge``, which the error handlers turn into the same 413.

Limits are per path: uploads get their own, everything else a small default.
"""

from __future__ import annotations

from collections.abc import Mapping

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from rag_system.api.v1.errors import error_response


def _too_large_message(limit: int) -> str:
    return f"The request body is larger than the {limit:,}-byte limit."


class BodyTooLarge(HTTPException):
    """Reading the body went past the limit."""

    def __init__(self, limit: int) -> None:
        super().__init__(status_code=413, detail=_too_large_message(limit))


class BodyLimitMiddleware:
    """Pure ASGI middleware; place it inside ``RequestIDMiddleware``."""

    def __init__(self, app: ASGIApp, default_limit: int, path_limits: Mapping[str, int]) -> None:
        self.app = app
        self.default_limit = default_limit
        self.path_limits = dict(path_limits)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = self.path_limits.get(scope["path"], self.default_limit)
        declared = Headers(scope=scope).get("content-length", "")
        if declared.isdigit() and int(declared) > limit:
            response = error_response(
                Request(scope), 413, "payload_too_large", _too_large_message(limit)
            )
            await response(scope, receive, send)
            return

        received = 0

        async def receive_with_limit() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise BodyTooLarge(limit)
            return message

        await self.app(scope, receive_with_limit, send)
