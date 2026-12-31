import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class Tool(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class AgentRegistration(BaseModel):
    agent_id: str
    name: str
    description: str
    tools: list[Tool] = Field(default_factory=list)
    endpoint: str


class Message(BaseModel):
    sender: str
    recipient: str
    tool: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class MessageResponse(BaseModel):
    message_id: str
    success: bool
    result: Any | None = None
    error: str | None = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
