"""A request ID on every response and every log line written while handling the request.

The ID comes from the client's ``X-Request-ID`` header when it is short and plain
(letters, digits, ``.``, ``_``, ``-``), so a caller can follow one request across systems.
Otherwise the server makes a new one. The client value is checked because it ends up in
log files, where a newline could forge a log line.
"""

from __future__ import annotations

import re
import time
import uuid

from loguru import logger
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

REQUEST_ID_HEADER = "X-Request-ID"
_STATE_KEY = "request_id"
_VALID_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def new_request_id() -> str:
    """A fresh random request ID: 32 lowercase hex characters."""
    return uuid.uuid4().hex


def request_id_of(request: Request) -> str:
    """The ID that RequestIDMiddleware gave this request (a new one if it never ran)."""
    request_id = request.scope.get("state", {}).get(_STATE_KEY)
    return request_id if isinstance(request_id, str) else new_request_id()


class RequestIDMiddleware:
    """Pure ASGI middleware, so streaming responses and context variables work unchanged.

    - Stores the ID in ``request.state.request_id``.
    - Binds it to loguru (``{extra[request_id]}``) for everything logged during the request.
    - Adds the ``X-Request-ID`` header to the response.
    - Logs one line per request, and the traceback of any unhandled error.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = Headers(scope=scope).get(REQUEST_ID_HEADER, "")
        request_id = incoming if _VALID_ID.fullmatch(incoming) else new_request_id()
        scope.setdefault("state", {})[_STATE_KEY] = request_id
        status = 500
        started = time.perf_counter()

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                if REQUEST_ID_HEADER not in headers:
                    headers.append(REQUEST_ID_HEADER, request_id)
            await send(message)

        with logger.contextualize(request_id=request_id):
            try:
                await self.app(scope, receive, send_with_id)
            except Exception:
                logger.exception("Unhandled error in {} {!r}", scope["method"], scope["path"])
                raise
            finally:
                # The path only: query strings can hold a user's question.
                logger.info(
                    "{} {!r} -> {} in {:.0f} ms",
                    scope["method"],
                    scope["path"],
                    status,
                    (time.perf_counter() - started) * 1000,
                )
