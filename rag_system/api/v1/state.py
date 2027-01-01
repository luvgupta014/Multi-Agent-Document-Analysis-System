"""What one API app holds while it runs, stored on ``app.state.api``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

from pydantic import SecretStr
from starlette.applications import Starlette

from rag_system.agents.manager import ManagerAgent
from rag_system.api.v1.rate_limit import RateLimiter
from rag_system.settings import Settings


@dataclass
class APIState:
    settings: Settings
    rate_limiter: RateLimiter
    api_key: SecretStr | None = field(default=None, repr=False)
    """Unset: no authentication."""

    manager: ManagerAgent | None = None
    """None until the lifespan builds it, or when the LLM isn't configured."""


def api_state(app: Starlette) -> APIState:
    """The state of an app made by ``create_app``."""
    return cast(APIState, app.state.api)
