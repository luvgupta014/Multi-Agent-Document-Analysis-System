"""Settings that only the legacy services read. Task 17 deletes this module.

The legacy services are the custom message bus (``run_mcp_server.py``), the three
specialists (``run_specialist.py``, ``run_sql_specialist.py``, ``run_web_search.py``), the
``ManagerAgent`` memory and ``setup_knowledge_base.py``. Nobody adds fields here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field

from rag_system.settings.base import EnvAlias, SettingsSection

Port = Annotated[int, Field(ge=1, le=65535)]


class LegacySettings(SettingsSection):
    """The old multi-service setup."""

    port: Annotated[Port | None, EnvAlias("PORT")] = None
    """Set by hosting platforms such as Render: the legacy service in this process listens
    here instead of on its own port."""

    bus_host: Annotated[str, EnvAlias("MCP_SERVER_HOST")] = "0.0.0.0"
    """Interface the message bus listens on. Clients use localhost when this is 0.0.0.0."""

    bus_port: Annotated[Port, EnvAlias("MCP_SERVER_PORT")] = 8000
    """Message bus port."""

    bus_url: Annotated[str | None, EnvAlias("MCP_SERVER_URL")] = None
    """Full message bus URL for clients. Unset: built from bus_host and bus_port."""

    specialist_id: Annotated[str, EnvAlias("SPECIALIST_ID")] = "specialist_climate"
    """Agent ID the document specialist registers with."""

    specialist_name: str = "Climate Document Specialist"
    """Display name of the document specialist."""

    specialist_description: str = (
        "Expert in climate change, environmental science, renewable energy, data pipelines, "
        "and ML model performance"
    )
    """Description the manager matches questions against."""

    specialist_port: Annotated[Port, EnvAlias("SPECIALIST_PORT")] = 8001
    """Document specialist port."""

    specialist_host: Annotated[str, EnvAlias("SPECIALIST_HOST")] = "localhost"
    """Host name the bus uses to call the document specialist."""

    sql_db_path: Annotated[Path, EnvAlias("SQL_DB_PATH")] = Path("data/sample.db")
    """SQLite file of the SQL specialist. It creates a demo database if the file is missing."""

    sql_port: Annotated[Port, EnvAlias("SQL_SPECIALIST_PORT")] = 8003
    """SQL specialist port."""

    sql_host: Annotated[str, EnvAlias("SQL_SPECIALIST_HOST")] = "localhost"
    """Host name the bus uses to call the SQL specialist."""

    web_search_enabled: bool = True
    """Start the web search specialist at all."""

    web_search_port: Annotated[Port, EnvAlias("WEB_SEARCH_PORT")] = 8004
    """Web search specialist port."""

    web_search_host: Annotated[str, EnvAlias("WEB_SEARCH_HOST")] = "localhost"
    """Host name the bus uses to call the web search specialist."""

    memory_turns: int = Field(default=5, ge=0)
    """Conversation turns the ManagerAgent keeps in its prompts."""

    kb_doc_dir: Annotated[Path, EnvAlias("KB_DOC_DIR")] = Path("docs/sample_documents")
    """Folder that setup_knowledge_base.py indexes."""

    force_reload: Annotated[bool, EnvAlias("FORCE_RELOAD")] = False
    """setup_knowledge_base.py clears a non-empty index without asking."""

    def bus_client_url(self) -> str:
        """The URL clients use to reach the message bus."""
        if self.bus_url:
            return self.bus_url
        host = "localhost" if self.bus_host in {"", "0.0.0.0"} else self.bus_host
        return f"http://{host}:{self.bus_port}"
