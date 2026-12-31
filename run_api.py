"""
REST API entry point.

Usage:
    python run_api.py

The Manager REST API will be available at http://localhost:8002
Interactive docs at http://localhost:8002/docs

`uv run rag serve api` does the same and also takes --host and --port.
"""

import uvicorn

from rag_system.settings import get_settings

if __name__ == "__main__":
    uvicorn.run(
        "rag_system.api.app:app",
        host="0.0.0.0",
        port=get_settings().api.port,
        reload=False,
        log_level="info",
    )
