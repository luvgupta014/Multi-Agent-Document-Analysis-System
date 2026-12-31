import uvicorn

from rag_system.settings import get_settings
from rag_system.utils.logging_config import setup_logging

if __name__ == "__main__":
    setup_logging("mcp_server")

    legacy = get_settings().legacy
    port = legacy.port or legacy.bus_port

    uvicorn.run(
        "rag_system.mcp_server.server:app", host=legacy.bus_host, port=port, log_level="info"
    )
