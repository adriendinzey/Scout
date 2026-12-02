"""What a run costs, in dollars.

Scout reports tokens *and* dollars per query because the evaluation compares
agent variants whose value has to be weighed against what they cost to run: a
relaxation loop that buys two points of precision for triple the spend is a
finding, not an improvement.

Rates are USD per million tokens, from Anthropic's published pricing. They are
data, not a live lookup — verify them when reporting figures, and record the
date alongside any published number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

RATES_VERIFIED_ON = "2026-12-01"


@dataclass(frozen=True)
class LongPromptRate:
    """A second rate card for a call whose prompt is longer than ``above_tokens``.

    USD per million tokens. The cache multipliers of the rate it belongs to
    apply to it unchanged.
    """

    above_tokens: int
    input_per_mtok: float
    output_per_mtok: float


@dataclass(frozen=True)
class ModelRate:
    """USD per million tokens."""

    input_per_mtok: float
    output_per_mtok: float
    # Cache reads bill at roughly a tenth of the input rate; cache writes at
    # about 1.25x. Scout caches the Parse grounding block, which is byte-identical
    # across every query, so this is the difference between a cheap eval and an
    # expensive one.
    cache_read_multiplier: float = 0.1
    cache_write_multiplier: float = 1.25
    # Some models bill the whole call, output included, at higher rates once
    # its prompt passes a length. Pricing such a call at the short-prompt rate
    # would understate it fivefold, and the per-query cost ceiling reads this
    # figure.
    long_prompt: LongPromptRate | None = None


RATES: dict[str, ModelRate] = {
    "claude-haiku-4-5": ModelRate(input_per_mtok=1.00, output_per_mtok=5.00),
    "claude-haiku-5-5": ModelRate(
        input_per_mtok=0.10,
        output_per_mtok=0.50,
        long_prompt=LongPromptRate(above_tokens=100_000, input_per_mtok=0.50, output_per_mtok=2.50),
    ),
    "claude-sonnet-5": ModelRate(input_per_mtok=2.00, output_per_mtok=10.00),
    "claude-opus-5": ModelRate(input_per_mtok=5.00, output_per_mtok=25.00),
}

# The Batch API runs asynchronously at half price. The eval harness is the
# textbook case for it: a hundred queries with nobody waiting on the answer.
BATCH_DISCOUNT = 0.5


@dataclass(frozen=True)
class Usage:
    """Token counts for a single call."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


class UnknownModelError(KeyError):
    """Raised for a model with no published rate in this table."""


# A pinned snapshot is its alias plus a release date: `claude-haiku-4-5` is
# served as `claude-haiku-4-5-20251001`. Rates are published per model, not per
# snapshot.
_SNAPSHOT_DATE = re.compile(r"-\d{8}$")


def model_alias(model: str) -> str:
    """``model`` without its snapshot date, if it ends in exactly one.

    Only an exact ``-YYYYMMDD`` suffix is stripped, so a different model never
    borrows a neighbour's entry in a table keyed on aliases.
    """
    return _SNAPSHOT_DATE.sub("", model)


def rate_for(model: str) -> ModelRate:
    """The published rate for ``model``, alias or dated snapshot.

    A response names the model that served it, and for an alias that is the
    dated snapshot rather than the alias the request sent. Keyed on the alias
    alone, the table would fail to price every real response -- after the call
    had already been billed. Only an exact snapshot suffix is stripped, so a
    different model never borrows a neighbour's rate.

    Raises:
        UnknownModelError: if neither the ID nor its alias has a rate.
    """
    for candidate in (model, model_alias(model)):
        rate = RATES.get(candidate)
        if rate is not None:
            return rate
    raise UnknownModelError(
        f"no published rate for model {model!r}; add it to RATES "
        f"(rates last verified {RATES_VERIFIED_ON})"
    )


def prompt_tokens(usage: Usage) -> int:
    """How long the call's prompt was, as a long-prompt rate card measures it.

    Cache reads and writes are part of the prompt. A prompt served mostly from
    the cache is still a long prompt, and is billed as one.
    """
    return usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens


def cost_usd(model: str, usage: Usage, *, batch: bool = False) -> float:
    """Cost of one call in USD.

    ``usage`` is one call's. A long-prompt rate card is chosen per request, so
    pricing the sum of several calls here would overstate a run whose calls
    were each short.

    Raises UnknownModelError rather than guessing: a silently-zero cost would
    make the evaluation's spend column a lie.
    """
    rate = rate_for(model)
    input_rate, output_rate = rate.input_per_mtok, rate.output_per_mtok
    long_prompt = rate.long_prompt
    if long_prompt is not None and prompt_tokens(usage) > long_prompt.above_tokens:
        input_rate, output_rate = long_prompt.input_per_mtok, long_prompt.output_per_mtok

    per_token = 1_000_000.0
    total = (
        usage.input_tokens * input_rate
        + usage.output_tokens * output_rate
        + usage.cache_read_tokens * input_rate * rate.cache_read_multiplier
        + usage.cache_write_tokens * input_rate * rate.cache_write_multiplier
    ) / per_token

    return total * BATCH_DISCOUNT if batch else total
