"""What a model call costs, from its token counts.

Prices are USD per million tokens from https://platform.claude.com/docs/en/about-claude/pricing,
read on 2026-12-06. Cache writes are priced at the 5-minute rate, the only TTL this project uses.
Haiku 5.5 charges more once a prompt passes 100K tokens (cache reads and writes count toward it).
"""

from __future__ import annotations

from dataclasses import dataclass

from faultfinder.agent.model import Usage


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    cache_write: float


@dataclass(frozen=True)
class PriceTable:
    base: Price
    long_prompt: Price | None = None
    long_prompt_threshold: int = 100_000

    def for_prompt(self, prompt_tokens: int) -> Price:
        if self.long_prompt is not None and prompt_tokens > self.long_prompt_threshold:
            return self.long_prompt
        return self.base


PRICES: dict[str, PriceTable] = {
    "claude-opus-5-5": PriceTable(Price(input=4.0, output=20.0, cache_read=0.20, cache_write=5.0)),
    "claude-sonnet-5-5": PriceTable(Price(input=2.0, output=10.0, cache_read=0.10, cache_write=2.50)),
    "claude-haiku-5-5": PriceTable(
        Price(input=0.10, output=0.50, cache_read=0.01, cache_write=0.125),
        long_prompt=Price(input=0.50, output=2.50, cache_read=0.05, cache_write=0.625),
    ),
}


class UnknownModelPrice(KeyError):
    """No price is known for this model, so spend cannot be limited."""


def require_price(model: str) -> None:
    """Fail before a model is called, not after the first answer is paid for, if its spend cannot be counted."""
    if model not in PRICES:
        raise UnknownModelPrice(f"no price is known for {model!r} (known: {', '.join(PRICES)})")


def cost_usd(model: str, usage: Usage) -> float:
    require_price(model)
    price = PRICES[model].for_prompt(usage.total_input)
    return (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens * price.cache_read
        + usage.cache_write_tokens * price.cache_write
    ) / 1_000_000
