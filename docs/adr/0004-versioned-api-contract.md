# 0004. A versioned API contract: /v1 routes, one error shape, session IDs

- **Status:** Accepted
- **Date:** 2027-01-01
- **Task:** 4

## Context

The REST API had four unversioned routes (`/query`, `/chat`, `/upload`, `/health`) and one global `ManagerAgent`, so every user shared one conversation memory (problem 1 in the plan). Errors came back in FastAPI's default shapes, which differ by cause: `{"detail": "..."}` for most errors, and `{"detail": [ ... ]}` for validation errors, with the rejected input echoed back. Nothing tied a failed response to a server log line.

Clients are about to depend on this API: the Streamlit UI deploys on its own (Task 16), and Task 16 replaces the session store and the streaming without changing what clients send. Changing routes or error bodies after that breaks every client at once, so the contract is fixed now.

## Decision

1. **Routes live under `/v1`.** The old paths stay as deprecated aliases of the same handlers (marked `deprecated` in the OpenAPI schema) until Task 16 removes them. A breaking change later means `/v2`, not editing `/v1`.
2. **Every error has one body:** `{"error": {"code": "...", "message": "...", "request_id": "..."}}`.
   - `code` is a stable snake_case string that clients branch on: `unauthorized`, `rate_limited`, `validation_error`, `question_too_long`, `file_too_large`, `file_signature_mismatch`, `not_ready`, `internal_error` and the rest listed in `rag_system/api/v1/errors.py` and `uploads.py`.
   - `message` is for people. It never contains exception text, secrets or the request's input.
   - This applies to FastAPI's own errors too (404, 405, 413, 422) and to unhandled exceptions (500).
3. **Every response has an `X-Request-ID` header**, and every log line written while handling the request carries the same ID. A client may send its own ID (1 to 64 characters from `A-Z a-z 0-9 . _ -`); anything else is replaced.
4. **Conversations are identified by a `session_id`** (8 to 64 characters from `A-Z a-z 0-9 _ -`).
   - `/v1/query` takes it in the JSON body and returns it in the response body.
   - `/v1/chat` takes it as a query parameter and returns it in the `X-Session-ID` header and the final SSE event.
   - If the client sends none, the server makes one (`secrets.token_urlsafe(16)`, 128 random bits) and returns it. An unknown ID starts a new, empty conversation under that ID.

## Alternatives considered

- **Keep unversioned routes and change them in place.** Simplest today, but Task 16's switch-over would break the deployed UI the moment the API deploys first.
- **Version with a header (`Accept: application/vnd.rag.v1+json`).** Invisible in logs and browser address bars, and harder to try with `curl`. A path prefix is what most public APIs use.
- **RFC 9457 problem details (`application/problem+json`).** A real standard, but its fields (`type`, `title`, `detail`) need a URI per error type, and the plan asks for this exact shape. Moving to it later would be a `/v2` change.
- **Session in a cookie.** Works for browsers, but the UI calls the API from the Streamlit server, and API clients such as `curl` or another service would need cookie handling. An explicit ID works for all of them.
- **Reject unknown session IDs with 404.** Safer against typos, but after a restart (memory is not persistent until Task 16) every open tab would get errors instead of a fresh conversation.

## Consequences

- Clients must read errors from `error.code`, not from status codes alone; the UI does.
- A session ID works like a bearer token for its conversation history: anyone who has it can continue that conversation. Until Task 21 adds per-user keys, server-made IDs are unguessable, and clients should not invent short ones.
- Task 16 keeps these routes, fields and headers when it swaps the in-memory store for LangGraph checkpoints, and deletes the unversioned aliases.
- New endpoints in later tasks raise `APIError(status, code, message)` and get the shape for free.
