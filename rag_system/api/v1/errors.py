"""One JSON shape for every error the API returns.

Every error response has this body, whatever went wrong::

    {"error": {"code": "rate_limited", "message": "Too many requests ...", "request_id": "..."}}

``code`` is a stable machine-readable string that clients can branch on. ``message`` is
for people and never contains exception details, secrets or the request's input.
``request_id`` matches the ``X-Request-ID`` response header and the server's log lines.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_system.api.v1.request_id import REQUEST_ID_HEADER, request_id_of

# Codes for errors raised by FastAPI and Starlette themselves.
_STATUS_CODES: dict[int, str] = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    503: "not_ready",
}

_MAX_VALIDATION_PROBLEMS = 5


class ErrorDetail(BaseModel):
    code: str
    """Stable machine-readable error code, such as ``not_found`` or ``file_too_large``."""

    message: str
    """What went wrong, for people."""

    request_id: str
    """The ``X-Request-ID`` of the request; quote it when reporting a problem."""


class ErrorResponse(BaseModel):
    """The body of every error response."""

    error: ErrorDetail


class APIError(Exception):
    """An error with a status, a code and a message that is safe to show to the client."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = dict(headers or {})


def code_for_status(status_code: int) -> str:
    """The error code for a bare HTTP status, such as ``not_found`` for 404."""
    if status_code in _STATUS_CODES:
        return _STATUS_CODES[status_code]
    try:
        phrase = HTTPStatus(status_code).phrase
    except ValueError:
        return "error"
    return re.sub(r"[^a-z0-9]+", "_", phrase.lower()).strip("_")


def error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """A response in the standard error shape, with the request ID in body and header."""
    request_id = request_id_of(request)
    body = ErrorResponse(error=ErrorDetail(code=code, message=message, request_id=request_id))
    return JSONResponse(
        body.model_dump(),
        status_code=status_code,
        headers={**(headers or {}), REQUEST_ID_HEADER: request_id},
    )


def _validation_message(exc: RequestValidationError) -> str:
    problems = []
    for error in exc.errors()[:_MAX_VALIDATION_PROBLEMS]:
        # The first part says where the value came from (body, query ...).
        where = ".".join(str(part) for part in error.get("loc", ())[1:]) or "request"
        problems.append(f"{where}: {error.get('msg', 'invalid value')}")
    return "; ".join(problems) or "The request is invalid."


async def _api_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, APIError)
    return error_response(request, exc.status_code, exc.code, exc.message, exc.headers)


async def _http_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    if exc.status_code >= 500:
        message = HTTPStatus(exc.status_code).phrase + "."
    elif isinstance(exc.detail, str) and exc.detail:
        message = exc.detail
    else:
        message = HTTPStatus(exc.status_code).phrase + "."
    return error_response(
        request, exc.status_code, code_for_status(exc.status_code), message, exc.headers
    )


async def _validation_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    return error_response(request, 422, "validation_error", _validation_message(exc))


async def _unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    # The traceback is logged by RequestIDMiddleware; the client only gets the request ID.
    logger.debug("Returning 500 for {}", type(exc).__name__)
    return error_response(
        request, 500, "internal_error", "Internal server error. Quote the request ID."
    )


def install_error_handlers(app: FastAPI) -> None:
    """Make every error, including FastAPI's own, use the standard shape."""
    app.add_exception_handler(APIError, _api_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(Exception, _unexpected_error)
