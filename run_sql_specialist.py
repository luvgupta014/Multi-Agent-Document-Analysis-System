"""
Entry point for the SQL Specialist Agent.

Usage:
    python run_sql_specialist.py
"""

import asyncio
from contextlib import asynccontextmanager

import uvicorn

from rag_system.agents.sql_specialist import SQLSpecialistAgent
from rag_system.mcp_server.client import register_with_mcp
from rag_system.settings import get_settings
from rag_system.utils.logging_config import setup_logging


def main():
    setup_logging("sql_specialist")
    legacy = get_settings().legacy

    db_path = str(legacy.sql_db_path)
    port = legacy.port or legacy.sql_port
    mcp_url = legacy.bus_client_url()
    endpoint_host = legacy.sql_host

    agent = SQLSpecialistAgent(db_path=db_path, port=port)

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
