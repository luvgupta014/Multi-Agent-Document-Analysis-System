"""
Entry point for the Web Search Specialist Agent.

Usage:
    python run_web_search.py
"""

import asyncio
import sys
from contextlib import asynccontextmanager

import uvicorn
from loguru import logger

from rag_system.agents.web_search import WebSearchSpecialistAgent
from rag_system.mcp_server.client import register_with_mcp
from rag_system.settings import get_settings
from rag_system.utils.logging_config import setup_logging


def main():
    setup_logging("web_search_specialist")
    legacy = get_settings().legacy

    if not legacy.web_search_enabled:
        logger.info("Web search specialist disabled (setting legacy.web_search_enabled=false)")
        sys.exit(0)

    port = legacy.port or legacy.web_search_port
    mcp_url = legacy.bus_client_url()
    endpoint_host = legacy.web_search_host

    agent = WebSearchSpecialistAgent(port=port)

    @asynccontextmanager
    async def lifespan(application):
        await asyncio.sleep(2)
        await register_with_mcp(agent, mcp_url=mcp_url, endpoint_host=endpoint_host)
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
