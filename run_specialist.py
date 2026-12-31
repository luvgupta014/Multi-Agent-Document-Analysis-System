import asyncio
import os
import sys
from contextlib import asynccontextmanager

import uvicorn
from loguru import logger

from rag_system.agents.specialist import SpecialistAgent
from rag_system.mcp_server.client import register_with_mcp
from rag_system.settings import get_settings
from rag_system.utils.logging_config import setup_logging

_settings = get_settings()
_legacy = _settings.legacy

SPECIALIST_CONFIG = {
    "agent_id": _legacy.specialist_id,
    "name": _legacy.specialist_name,
    "description": _legacy.specialist_description,
    "collection_name": _settings.storage.collection_name,
    "port": _legacy.port or _legacy.specialist_port,
    "persist_dir": str(_settings.storage.chroma_dir),
}

MCP_URL = _legacy.bus_client_url()

# hostname the MCP server should use to call back to this specialist
SPECIALIST_HOST = _legacy.specialist_host


def main():
    setup_logging(f"specialist_{SPECIALIST_CONFIG['agent_id']}")
    os.makedirs(SPECIALIST_CONFIG["persist_dir"], exist_ok=True)

    try:
        agent = SpecialistAgent(**SPECIALIST_CONFIG)
    except Exception as e:
        logger.error(f"Failed to create specialist: {e}")
        sys.exit(1)

    @asynccontextmanager
    async def lifespan(application):
        await asyncio.sleep(2)
        await register_with_mcp(agent, mcp_url=MCP_URL, endpoint_host=SPECIALIST_HOST)
        yield

    agent.app.router.lifespan_context = lifespan

    uvicorn.run(
        agent.app,
        host="0.0.0.0",
        port=agent.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
