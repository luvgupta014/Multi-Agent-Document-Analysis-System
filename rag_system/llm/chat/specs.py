"""Which models a role uses: ``provider:model`` specs and the fallback order."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from rag_system.settings.llm import ChatProvider, LLMSettings, parse_model_spec, split_model_specs

ChatRole = Literal["agent", "rewriter", "judge"]
"""What a model is used for. Each role can name its own model in the ``llm`` settings."""

CHAT_ROLES: tuple[ChatRole, ...] = ("agent", "rewriter", "judge")


@dataclass(frozen=True)
class ModelSpec:
    """One model at one provider, such as ``gemini:gemini-3.5-flash-lite``."""

    provider: ChatProvider
    model: str

    @classmethod
    def parse(cls, text: str) -> ModelSpec:
        """Read ``"provider:model"``. Everything after the first colon is the model."""
        provider, model = parse_model_spec(text)
        return cls(provider, model)

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}"


def primary_spec(llm: LLMSettings, role: ChatRole) -> ModelSpec:
    """The role's own model. The rewriter and the judge default to the agent's model."""
    own = {"agent": llm.agent_model, "rewriter": llm.rewriter_model, "judge": llm.judge_model}
    return ModelSpec.parse(own[role] or llm.agent_model)


def chain_specs(llm: LLMSettings, role: ChatRole) -> list[ModelSpec]:
    """The role's model, then each fallback in order, without repeats."""
    specs = [primary_spec(llm, role)]
    for provider, model in split_model_specs(llm.fallback_models):
        spec = ModelSpec(provider, model)
        if spec not in specs:
            specs.append(spec)
    return specs
