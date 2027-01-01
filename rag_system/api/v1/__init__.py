"""Version 1 of the REST API (Task 4).

Every route lives under ``/v1``. Until Task 16 the old paths (``/query``, ``/chat``,
``/upload``, ``/health``) are deprecated aliases of the same handlers.

- ``app.create_app(settings)`` builds the FastAPI app; ``rag_system.api.app:app`` is one.
- ``errors``: the one JSON error shape, ``{"error": {"code", "message", "request_id"}}``.
- ``request_id``: an ``X-Request-ID`` on every response and log line.
- ``auth`` and ``rate_limit``: the API key check and the per-client request limit.
- ``uploads``: reusable upload validation (size, extension, file signature, safe filename).

This package is imported by later tasks (``uploads`` by Tasks 6 and 7), so it keeps its
``__init__`` free of imports.
"""
