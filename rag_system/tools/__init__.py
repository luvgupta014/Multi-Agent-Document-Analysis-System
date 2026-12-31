"""Tool logic that the MCP servers expose. Tasks 10, 11 and 12 add modules here.

The convention (PARALLEL.md, "MCP servers"):

- ``rag_system/tools/<name>.py`` holds the logic as plain Python functions and classes.
  It never imports ``mcp``, so it can be unit-tested and reused without the protocol.
  ``tests/test_cli_serve.py`` checks this.
- ``rag_system/mcp_servers/<name>.py`` is a thin MCP server that wraps that logic.
- Failures raise exceptions with short messages that the LLM can act on, for example
  "table 'modelz' does not exist; tables: models, experiments". The server turns them
  into MCP tool errors.
"""
