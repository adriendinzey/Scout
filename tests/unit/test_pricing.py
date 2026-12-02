"""Cost accounting is arithmetic Scout publishes, so it gets tested."""

from __future__ import annotations

import re

import pytest

from scout.llm.pricing import RATES, RATES_VERIFIED_ON, UnknownModelError, Usage, cost_usd


def test_cost_of_a_plain_call() -> None:
    # 1M input at $1 + 1M output at $5 on Haiku 4.5.
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost_usd("claude-haiku-4-5", usage) == pytest.approx(6.00)


def test_cache_reads_are_cheaper_than_fresh_input() -> None:
    cached = Usage(cache_read_tokens=1_000_000)
    fresh = Usage(input_tokens=1_000_000)
    assert cost_usd("claude-haiku-4-5", cached) < cost_usd("claude-haiku-4-5", fresh)


def test_batch_is_half_price() -> None:
    usage = Usage(input_tokens=500_000, output_tokens=100_000)
    full = cost_usd("claude-sonnet-5", usage)
    assert cost_usd("claude-sonnet-5", usage, batch=True) == pytest.approx(full / 2)


def test_unknown_model_raises_rather_than_reporting_zero() -> None:
    with pytest.raises(UnknownModelError, match="no published rate"):
        cost_usd("claude-not-a-model", Usage(input_tokens=10))


def test_a_dated_snapshot_is_priced_as_its_alias() -> None:
    # The API answers a request for the alias with the snapshot that served
    # it. Pricing has to accept that, or every real call fails after billing.
    usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost_usd("claude-haiku-4-5-20251001", usage) == cost_usd("claude-haiku-4-5", usage)


@pytest.mark.parametrize(
    "model",
    [
        "claude-not-a-model-20251001",  # a date does not make an unknown model known
        "claude-haiku-4-5-2025",  # not a snapshot date
        "claude-haiku-4-5-20251001-extra",  # the date must end the ID
        "claude-haiku-4",  # a prefix of a known alias is a different model
    ],
)
def test_only_an_exact_snapshot_suffix_falls_back_to_the_alias(model: str) -> None:
    with pytest.raises(UnknownModelError, match="no published rate"):
        cost_usd(model, Usage(input_tokens=10))


# --- Haiku 5.5 and its long-prompt rate card ---------------------------------
#
# Expected figures are written out from the published card rather than read
# back from RATES, so a wrong rate in the table fails here instead of agreeing
# with itself. Up to 100,000 prompt tokens: $0.10 in, $0.50 out. Over it, the
# whole call: $0.50 in, $2.50 out. Cache reads 0.1x and writes 1.25x of
# whichever input rate applies.

HAIKU_5_5 = "claude-haiku-5-5"


def test_haiku_5_5_prices_a_short_prompt_at_ten_cents_and_fifty() -> None:
    usage = Usage(input_tokens=100_000, output_tokens=1_000_000)
    assert cost_usd(HAIKU_5_5, usage) == pytest.approx(100_000 * 0.10e-6 + 1_000_000 * 0.50e-6)


def test_haiku_5_5_cache_reads_and_writes_use_the_standard_multipliers() -> None:
    assert cost_usd(HAIKU_5_5, Usage(cache_read_tokens=50_000)) == pytest.approx(50_000 * 0.01e-6)
    assert cost_usd(HAIKU_5_5, Usage(cache_write_tokens=40_000)) == pytest.approx(40_000 * 0.125e-6)


def short_card(usage: Usage) -> float:
    return (
        usage.input_tokens * 0.10
        + usage.output_tokens * 0.50
        + usage.cache_read_tokens * 0.01
        + usage.cache_write_tokens * 0.125
    ) / 1_000_000


def long_card(usage: Usage) -> float:
    return (
        usage.input_tokens * 0.50
        + usage.output_tokens * 2.50
        + usage.cache_read_tokens * 0.05
        + usage.cache_write_tokens * 0.625
    ) / 1_000_000


def prompt_of(total: int, *, kind: str) -> Usage:
    """A call whose prompt is ``total`` tokens, most of them of one ``kind``."""
    output = 2_000  # Never part of the prompt, but billed at the card's rate.
    if kind == "input":
        return Usage(input_tokens=total, output_tokens=output)
    if kind == "cache_read":
        return Usage(input_tokens=20, cache_read_tokens=total - 20, output_tokens=output)
    return Usage(input_tokens=20, cache_write_tokens=total - 20, output_tokens=output)


PROMPT_KINDS = ["input", "cache_read", "cache_write"]


@pytest.mark.parametrize("kind", PROMPT_KINDS)
@pytest.mark.parametrize("total", [99_999, 100_000])
def test_a_prompt_of_up_to_100k_tokens_is_on_the_short_card(total: int, kind: str) -> None:
    usage = prompt_of(total, kind=kind)
    assert cost_usd(HAIKU_5_5, usage) == pytest.approx(short_card(usage))


@pytest.mark.parametrize("kind", PROMPT_KINDS)
def test_a_prompt_over_100k_tokens_is_never_priced_on_the_short_card(kind: str) -> None:
    """The per-query cost ceiling reads this figure; a fifth of it would let a
    long-context loop run five times past it. Cache reads and writes count
    toward the length: a prompt served from the cache is still a long one."""
    usage = prompt_of(100_001, kind=kind)

    assert cost_usd(HAIKU_5_5, usage) == pytest.approx(long_card(usage))
    assert cost_usd(HAIKU_5_5, usage) > short_card(usage) * 4.9


def test_the_long_card_covers_the_output_too() -> None:
    usage = Usage(input_tokens=100_001, output_tokens=10_000)
    output_only = cost_usd(HAIKU_5_5, usage) - 100_001 * 0.50e-6

    assert output_only == pytest.approx(10_000 * 2.50e-6)


def test_the_batch_discount_applies_on_the_long_card_too() -> None:
    usage = Usage(input_tokens=150_000, output_tokens=5_000)
    assert cost_usd(HAIKU_5_5, usage, batch=True) == pytest.approx(long_card(usage) / 2)


def test_a_model_with_one_card_is_priced_flat_at_any_length() -> None:
    usage = Usage(input_tokens=500_000)
    assert cost_usd("claude-sonnet-5", usage) == pytest.approx(500_000 * 2.00e-6)


def test_usage_adds() -> None:
    total = Usage(input_tokens=1, output_tokens=2) + Usage(input_tokens=3, cache_read_tokens=4)
    assert total == Usage(input_tokens=4, output_tokens=2, cache_read_tokens=4)


def test_every_configured_default_model_has_a_rate() -> None:
    """A default Scout cannot price is a default that breaks the spend guard."""
    from scout.config import Settings

    settings = Settings(_env_file=None)
    for model in (settings.model_parse, settings.model_agent, settings.model_answer):
        assert model in RATES, f"{model} has no rate"


def test_the_rates_say_when_they_were_last_checked() -> None:
    """Published prices move; a figure in a report has to carry its date."""
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", RATES_VERIFIED_ON)
