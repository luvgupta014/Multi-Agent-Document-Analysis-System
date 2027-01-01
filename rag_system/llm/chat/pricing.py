"""Cost estimates from the list prices in ``rag_system/llm/pricing.yaml``."""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

PRICING_FILE = "pricing.yaml"


class Price(BaseModel):
    """US dollars per 1 million tokens."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input: float = Field(ge=0)
    output: float = Field(ge=0)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        """Dollars for this many tokens."""
        return (input_tokens * self.input + output_tokens * self.output) / 1_000_000


class ProviderPrices(BaseModel):
    """One provider's prices: per model, and a default for models not listed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str
    models: dict[str, Price] = Field(default_factory=dict)
    default: Price | None = None


class PriceList(BaseModel):
    """The whole price file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    checked: date
    providers: dict[str, ProviderPrices]

    def price(self, provider: str, model: str) -> Price | None:
        """The model's price, the provider's default, or None if neither is known."""
        prices = self.providers.get(provider)
        if prices is None:
            return None
        return prices.models.get(model, prices.default)


@lru_cache(maxsize=4)
def load_pricing(path: Path | None = None) -> PriceList:
    """Read and check the price file (by default the one next to this package)."""
    if path is None:
        text = files("rag_system.llm").joinpath(PRICING_FILE).read_text(encoding="utf-8")
    else:
        text = path.read_text(encoding="utf-8")
    return PriceList.model_validate(yaml.safe_load(text))


def estimate_cost(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    prices: PriceList | None = None,
) -> float | None:
    """Dollars at list price, or None for a model without a known price."""
    price = (prices or load_pricing()).price(provider, model)
    return None if price is None else price.cost(input_tokens, output_tokens)
