"""
REST API interface for the Manager Agent: the app that ``rag serve api`` and
``run_api.py`` run (``rag_system.api.app:app``).

The app itself is built by ``rag_system.api.v1.app.create_app``. Routes live under
``/v1`` (``/v1/query``, ``/v1/chat``, ``/v1/upload``, ``/v1/health``); the old paths
without ``/v1`` are deprecated aliases until Task 16.

Authentication
--------------
Protected endpoints require an ``X-API-Key`` header whose value matches the
``security.api_key`` setting (``API_KEY`` or ``RAG__SECURITY__API_KEY``), compared in
constant time. Leave it unset to disable auth (useful during local development).

Rate limiting
-------------
``api.rate_limit_per_minute`` requests per minute (default 60) for each API key, or for
each client IP when the request has no valid key. Returns HTTP 429 with ``Retry-After``.

Sessions
--------
Each conversation has a ``session_id``. Send it with a question to continue that
conversation; leave it out and the server creates one and returns it.
"""

from rag_system.api.v1.app import create_app

app = create_app()
