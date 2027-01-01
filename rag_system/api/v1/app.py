"""``create_app(settings)``: the FastAPI app with every Task 4 protection in place.

Request path, outermost first:

1. ``RequestIDMiddleware``: request ID, one log line per request, tracebacks.
2. ``CORSMiddleware``: only the origins in ``api.cors_origins``.
3. ``BodyLimitMiddleware``: 1 MiB, or ``api.max_upload_mb`` plus framing for uploads.
4. ``require_client`` on query, chat and upload: rate limit, then API key.
5. The route. Every error on the way becomes the standard JSON error shape.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from rag_system.agents.manager import ManagerAgent
from rag_system.api.v1.auth import API_KEY_HEADER
from rag_system.api.v1.body_limit import BodyLimitMiddleware
from rag_system.api.v1.errors import install_error_handlers
from rag_system.api.v1.rate_limit import RateLimiter
from rag_system.api.v1.request_id import REQUEST_ID_HEADER, RequestIDMiddleware
from rag_system.api.v1.routes import API_VERSION, UPLOAD_PATH, build_router
from rag_system.api.v1.schemas import SESSION_ID_HEADER
from rag_system.api.v1.state import APIState, api_state
from rag_system.llm.base import LLMError
from rag_system.llm.factory import create_llm
from rag_system.settings import Settings, get_settings, secret_value
from rag_system.utils.logging_config import setup_logging

__all__ = ["APIState", "api_state", "create_app"]

_JSON_BODY_LIMIT = 1024 * 1024
"""Every body except uploads. A 4,000-character question is at most about 24 KB of JSON."""

_MULTIPART_MARGIN = 64 * 1024
"""Multipart framing (boundary lines, part headers) on top of the file itself."""

_PLACEHOLDER_KEY = "your_gemini_api_key_here"


def _build_manager(settings: Settings) -> ManagerAgent | None:
    """The manager for this app, or None if the LLM isn't configured (health still works)."""
    try:
        gemini_key = secret_value(settings.llm.gemini_api_key) or ""
        if settings.llm.provider == "gemini" and gemini_key.strip() == _PLACEHOLDER_KEY:
            raise LLMError("GEMINI_API_KEY still has its placeholder value.")
        llm = create_llm(settings)
        mcp_url = settings.legacy.bus_client_url()
        manager = ManagerAgent(agent_id="manager_api", mcp_url=mcp_url, llm=llm, settings=settings)
    except LLMError as exc:
        logger.error("LLM not configured ({}); the manager will not initialize", exc)
        return None
    logger.info("Manager API ready; bus at {} (llm={})", mcp_url, llm)
    return manager


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    state = api_state(app)
    setup_logging(service_name="manager_api", settings=state.settings)
    if state.manager is None:
        state.manager = _build_manager(state.settings)
    yield
    logger.info("Manager API shutting down")


def create_app(settings: Settings | None = None, *, manager: ManagerAgent | None = None) -> FastAPI:
    """Build the API. Pass ``manager`` to skip building one at startup (tests do this)."""
    settings = settings or get_settings()
    app = FastAPI(
        title="Multi-Agent RAG API",
        description=(
            "REST interface for the multi-agent document analysis system. Routes live under "
            "`/v1`; the unversioned paths are deprecated aliases until Task 16. Every error "
            'has the body `{"error": {"code", "message", "request_id"}}`.'
        ),
        version=API_VERSION,
        lifespan=_lifespan,
    )
    app.state.api = APIState(
        settings=settings,
        rate_limiter=RateLimiter(
            per_minute=settings.api.rate_limit_per_minute,
            max_clients=settings.api.rate_limit_max_clients,
        ),
        api_key=settings.security.api_key,
        manager=manager,
    )
    install_error_handlers(app)

    # Middleware added last runs first. The request ID must exist before anything answers,
    # and CORS headers must reach a 413 too, or a browser reports a CORS error instead.
    upload_limit = settings.api.max_upload_bytes + _MULTIPART_MARGIN
    app.add_middleware(
        BodyLimitMiddleware,
        default_limit=_JSON_BODY_LIMIT,
        path_limits={f"/v1{UPLOAD_PATH}": upload_limit, UPLOAD_PATH: upload_limit},
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=[API_KEY_HEADER, "Content-Type", REQUEST_ID_HEADER],
        expose_headers=[REQUEST_ID_HEADER, SESSION_ID_HEADER, "Retry-After"],
    )
    app.add_middleware(RequestIDMiddleware)

    router = build_router(settings)
    app.include_router(router, prefix="/v1")
    app.include_router(router, deprecated=True)  # the old paths, until Task 16
    return app
