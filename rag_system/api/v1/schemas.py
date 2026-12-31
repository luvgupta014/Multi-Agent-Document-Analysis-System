"""Request and response bodies of the v1 API, and session IDs."""

from __future__ import annotations

import secrets
from typing import Any

from pydantic import BaseModel, Field

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"
"""8 to 64 letters, digits, ``_`` or ``-``. Server-made IDs are 22 characters."""

SESSION_ID_HEADER = "X-Session-ID"


def new_session_id() -> str:
    """A random, unguessable session ID (128 bits, URL-safe)."""
    return secrets.token_urlsafe(16)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The question to answer.")
    top_k: int = Field(5, ge=1, le=20, description="Number of document chunks to retrieve.")
    session_id: str | None = Field(
        None,
        pattern=SESSION_ID_PATTERN,
        description=(
            "Conversation to continue. Leave it out to start a new one; the response "
            "returns the ID to send next time."
        ),
    )


class QueryResponse(BaseModel):
    question: str
    answer: str
    specialist_used: str
    total_time_ms: float
    success: bool
    sources: list[dict[str, Any]] = []
    session_id: str = Field(description="Send this with the next question of the conversation.")


class UploadResponse(BaseModel):
    filename: str = Field(description="The cleaned filename the document is stored under.")
    chunks_indexed: int
    file_type: str
    success: bool


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    manager_ready: bool
