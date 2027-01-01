"""The v1 endpoints: query, chat (SSE), upload and health.

``build_router(settings)`` returns one router. ``create_app`` mounts it twice: under
``/v1``, and at the old paths as deprecated aliases until Task 16.

Blocking work (parsing files, embedding chunks) runs in worker threads through
``anyio.to_thread``, so one slow upload doesn't stall every other request.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Annotated, Any

import anyio.lowlevel
import anyio.to_thread
import httpx
from fastapi import APIRouter, Depends, File, Query, Request, UploadFile
from fastapi.responses import StreamingResponse
from loguru import logger

from rag_system.agents.manager import ManagerAgent
from rag_system.api.v1.auth import require_client
from rag_system.api.v1.errors import APIError, ErrorResponse
from rag_system.api.v1.schemas import (
    SESSION_ID_HEADER,
    SESSION_ID_PATTERN,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    UploadResponse,
    new_session_id,
)
from rag_system.api.v1.state import APIState, api_state
from rag_system.api.v1.uploads import ValidatedUpload, read_upload, validate_upload
from rag_system.knowledge_base.loader import Document, DocumentLoader
from rag_system.settings import Settings

API_VERSION = "1.0.0"
UPLOAD_PATH = "/upload"
"""Relative to the router; create_app gives this path the upload body limit."""

_ERRORS: dict[int | str, dict[str, Any]] = {
    status: {"model": ErrorResponse, "description": description}
    for status, description in {
        401: "Missing or wrong X-API-Key.",
        422: "The request failed validation.",
        429: "Rate limit exceeded; see Retry-After.",
        503: "The LLM isn't configured, so the manager isn't ready.",
    }.items()
}
_UPLOAD_ERRORS: dict[int | str, dict[str, Any]] = {
    413: {"model": ErrorResponse, "description": "The file is larger than the limit."}
}


def check_question(question: str, max_chars: int) -> str:
    """Raise a 422 ``APIError`` for blank or too-long questions; return the question."""
    if not question.strip():
        raise APIError(422, "empty_question", "The question is empty.")
    if len(question) > max_chars:
        raise APIError(
            422,
            "question_too_long",
            f"The question has {len(question):,} characters; the limit is {max_chars:,}.",
        )
    return question


def _ready_manager(state: APIState) -> ManagerAgent:
    if state.manager is None:
        raise APIError(
            503,
            "not_ready",
            "The manager agent isn't ready. Check the LLM settings (GEMINI_API_KEY) on the server.",
        )
    return state.manager


async def sse_events(question: str, manager: ManagerAgent, session_id: str) -> AsyncIterator[str]:
    """Answer, then send it word by word as SSE events, then a final ``done`` event.

    The streaming is simulated: the whole answer exists before the first word is sent
    (problem 2). Task 16 streams real tokens.
    """
    result = await manager.answer_question(question, session_id=session_id)
    answer: str = result.get("answer", "")
    for word in answer.split(" "):
        yield f"data: {json.dumps({'token': word + ' '})}\n\n"
        await anyio.lowlevel.checkpoint()  # let other requests run between words
    done = {
        "done": True,
        "specialist_used": result.get("specialist_used", "N/A"),
        "sources": result.get("sources", []),
        "session_id": session_id,
    }
    yield f"data: {json.dumps(done)}\n\n"


def _parse_upload(upload: ValidatedUpload, chunk_size: int, strategy: str) -> list[Document]:
    """Write the bytes to a temporary file and run the matching loader (blocking)."""
    loaders: dict[str, Callable[..., list[Document]]] = {
        ".txt": DocumentLoader.load_text_file,
        ".pdf": DocumentLoader.load_pdf_file,
        ".docx": DocumentLoader.load_docx_file,
    }
    # A random name, never the client's: the chunk IDs come from it (Task 6 replaces them
    # with content hashes), and the client's name never touches the file system.
    handle, name = tempfile.mkstemp(suffix=upload.extension)
    path = Path(name)
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(upload.data)
        docs = loaders[upload.extension](str(path), chunk_size=chunk_size, strategy=strategy)
    finally:
        path.unlink(missing_ok=True)
    for doc in docs:
        doc.metadata["filename"] = upload.filename
        doc.metadata["source"] = upload.filename
    return docs


async def _ingest_via_bus(manager: ManagerAgent, docs: list[Document]) -> bool:
    """Send chunks to every document specialist on the legacy bus. False if none took them."""
    payload = {"documents": [{"content": d.content, "metadata": d.metadata} for d in docs]}
    ingested = False
    try:
        specialists = await manager.discover_specialists()
        targets = [
            spec
            for spec in specialists
            if any(tool.get("name") == "document_retriever" for tool in spec.get("tools", []))
        ]
        async with httpx.AsyncClient(timeout=30.0) as client:
            for spec in targets:
                response = await client.post(f"{spec['endpoint'].rstrip('/')}/ingest", json=payload)
                response.raise_for_status()
                ingested = True
    except (httpx.HTTPError, AttributeError, KeyError, TypeError, ValueError) as exc:
        logger.warning("Specialist ingest unavailable ({}), writing locally", type(exc).__name__)
    return ingested


async def _index(manager: ManagerAgent, docs: list[Document]) -> None:
    specialist = getattr(manager, "specialist", None)  # set in tests and single-process setups
    if specialist is not None:
        await anyio.to_thread.run_sync(specialist.vector_store.add_documents, docs)
        return
    if await _ingest_via_bus(manager, docs):
        return

    # Imported here so tests can patch it, and so the API starts without loading the model.
    from rag_system.knowledge_base.base_store import create_vector_store

    def write_locally() -> None:
        create_vector_store().add_documents(docs)

    await anyio.to_thread.run_sync(write_locally)


def build_router(settings: Settings) -> APIRouter:
    """All v1 endpoints. Limits that shape the routes come from ``settings``."""
    router = APIRouter()
    protected = [Depends(require_client)]

    @router.post(
        "/query",
        response_model=QueryResponse,
        dependencies=protected,
        responses=_ERRORS,
        summary="Submit a question",
        description=(
            "Routes the question through the multi-agent pipeline and returns a synthesized "
            "answer. Send `session_id` to continue a conversation."
        ),
    )
    async def query(request: Request, body: QueryRequest) -> QueryResponse:
        state = api_state(request.app)
        check_question(body.question, state.settings.api.max_question_chars)
        manager = _ready_manager(state)
        session_id = body.session_id or new_session_id()

        result = await manager.answer_question(
            body.question, top_k=body.top_k, session_id=session_id
        )
        return QueryResponse(
            question=result["question"],
            answer=result["answer"],
            specialist_used=result.get("specialist_used", "N/A"),
            total_time_ms=result.get("total_time_ms", 0.0),
            success=result.get("success", False),
            sources=result.get("sources", []),
            session_id=session_id,
        )

    @router.get(
        "/chat",
        dependencies=protected,
        responses=_ERRORS,
        summary="Streaming chat (SSE)",
        description=(
            "Streams the answer word by word as Server-Sent Events. The `X-Session-ID` "
            "response header and the final event carry the session ID to send next time."
        ),
    )
    async def chat(
        request: Request,
        q: Annotated[str, Query(description="The question.")],
        session_id: Annotated[
            str | None,
            Query(pattern=SESSION_ID_PATTERN, description="Conversation to continue."),
        ] = None,
    ) -> StreamingResponse:
        state = api_state(request.app)
        check_question(q, state.settings.api.max_question_chars)
        manager = _ready_manager(state)
        session = session_id or new_session_id()

        return StreamingResponse(
            sse_events(q, manager, session),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                SESSION_ID_HEADER: session,
            },
        )

    @router.post(
        UPLOAD_PATH,
        response_model=UploadResponse,
        dependencies=protected,
        responses={**_ERRORS, **_UPLOAD_ERRORS},
        summary="Upload a document",
        description=(
            "Upload a .txt, .pdf or .docx file of up to `api.max_upload_mb` MiB. It is "
            "checked, chunked and indexed so it can be retrieved immediately."
        ),
    )
    async def upload(
        request: Request, file: Annotated[UploadFile, File(description="The document.")]
    ) -> UploadResponse:
        state = api_state(request.app)
        limit = state.settings.api.max_upload_bytes
        checked = validate_upload(file.filename, await read_upload(file, limit), max_bytes=limit)
        manager = _ready_manager(state)

        chunking = state.settings.chunking
        docs = await anyio.to_thread.run_sync(
            _parse_upload, checked, chunking.chunk_size, chunking.strategy
        )
        if not docs:
            raise APIError(
                422, "no_text_extracted", f"No text could be extracted from {checked.filename}."
            )
        await _index(manager, docs)

        logger.info("Uploaded {!r}: {} chunks indexed", checked.filename, len(docs))
        return UploadResponse(
            filename=checked.filename,
            chunks_indexed=len(docs),
            file_type=checked.file_type,
            success=True,
        )

    @router.get("/health", response_model=HealthResponse, summary="Health check")
    async def health(request: Request) -> HealthResponse:
        return HealthResponse(
            status="healthy",
            service="Manager REST API",
            version=API_VERSION,
            manager_ready=api_state(request.app).manager is not None,
        )

    return router
