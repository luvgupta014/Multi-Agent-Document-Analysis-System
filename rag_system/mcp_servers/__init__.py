"""Thin MCP servers over ``rag_system/tools/``. Tasks 10, 11 and 12 add modules here.

The convention (PARALLEL.md, "MCP servers"). Each module ``<name>.py``:

- uses the official MCP Python SDK v2: ``from mcp.server import MCPServer``. Never the
  v1 ``FastMCP`` API;
- exposes ``build_server(settings=None)``, which returns the server object, so tests and
  the agent can use it in memory with ``mcp.Client``;
- exposes ``run(transport="stdio", host="127.0.0.1", port=8000)``, which
  ``rag serve mcp <name> --transport stdio|http --host ... --port ...`` calls;
- returns tool failures as MCP tool errors with short messages the LLM can act on;
- logs to stderr only: with the stdio transport, stdout carries the protocol.

Modules whose names start with ``_`` are not servers. ``tests/test_cli_serve.py`` checks
that every other module has ``build_server`` and ``run``.
"""
