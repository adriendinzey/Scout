"""The limits the agent runs inside, as the pure functions that decide them.

"What stops it looping forever?" has to be answered by a function with a test,
not by a sentence in a prompt. So each limit is asserted here at its exact
boundary: what is allowed one step short of it, and what is refused on it.
`test_agent_loop.py` asserts that the loop asks these functions, and that a run
they stop still ends properly.
"""

from __future__ import annotations

from dataclasses import replace
from typing import get_args

import pytest

from scout.config import Settings
from scout.graph.limits import (
    LimitReached,
    Limits,
    Spent,
    call_key,
    max_turns,
    stop_before_call,
    stop_before_turn,
)
from scout.graph.state import RunStopReason

LIMITS = Limits(tool_calls=10, searches=4, cost_usd=0.10, elapsed_s=60.0)
NOTHING = Spent(tool_calls=0, searches=0, cost_usd=0.0, elapsed_s=0.0)


def spent(**fields: float) -> Spent:
    return replace(NOTHING, **fields)


def test_the_limits_are_the_configured_ones() -> None:
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        max_tool_calls=7,
        max_searches=3,
        max_query_cost_usd=0.02,
        query_timeout_s=12.5,
    )

    assert Limits.from_settings(settings) == Limits(
        tool_calls=7, searches=3, cost_usd=0.02, elapsed_s=12.5
    )


def test_every_limit_is_a_way_a_run_can_end() -> None:
    assert set(get_args(LimitReached)) == set(get_args(RunStopReason)) - {"finished", "error"}


# --- Before asking the model for another turn ---------------------------------------


def test_a_run_that_has_spent_nothing_may_take_a_turn() -> None:
    assert stop_before_turn(NOTHING, LIMITS) is None


@pytest.mark.parametrize(
    ("so_far", "reason"),
    [
        (spent(cost_usd=0.0999), None),
        (spent(cost_usd=0.10), "cost_ceiling"),
        (spent(cost_usd=0.25), "cost_ceiling"),
        (spent(elapsed_s=59.9), None),
        (spent(elapsed_s=60.0), "timeout"),
        (spent(elapsed_s=300.0), "timeout"),
    ],
)
def test_a_turn_is_refused_once_the_money_or_the_time_is_gone(
    so_far: Spent, reason: LimitReached | None
) -> None:
    assert stop_before_turn(so_far, LIMITS) == reason


def test_a_spent_call_budget_does_not_cost_the_model_its_last_word() -> None:
    """The turn after the last permitted call is where it reads the result and closes."""
    assert stop_before_turn(spent(tool_calls=10, searches=4), LIMITS) is None


# --- Before running a call the model asked for --------------------------------------


@pytest.mark.parametrize(
    ("so_far", "is_search", "reason"),
    [
        (NOTHING, True, None),
        (spent(tool_calls=9), False, None),
        (spent(tool_calls=10), False, "tool_budget"),
        (spent(tool_calls=11), False, "tool_budget"),
        (spent(tool_calls=3, searches=3), True, None),
        (spent(tool_calls=4, searches=4), True, "search_budget"),
        (spent(tool_calls=4, searches=5), True, "search_budget"),
    ],
)
def test_a_call_is_refused_once_its_budget_is_gone(
    so_far: Spent, is_search: bool, reason: LimitReached | None
) -> None:
    assert stop_before_call(so_far, LIMITS, is_search=is_search) == reason


def test_a_spent_search_budget_leaves_the_other_tools_usable() -> None:
    assert stop_before_call(spent(tool_calls=4, searches=4), LIMITS, is_search=False) is None


@pytest.mark.parametrize(
    ("so_far", "reason"),
    [(spent(cost_usd=0.10), "cost_ceiling"), (spent(elapsed_s=60.0), "timeout")],
)
def test_the_money_and_the_time_are_checked_before_a_call_too(
    so_far: Spent, reason: LimitReached
) -> None:
    """The turn that asked may be the one that spent the last of either."""
    assert stop_before_call(so_far, LIMITS, is_search=False) == reason


def test_when_both_call_budgets_are_gone_the_overall_one_is_the_reason() -> None:
    so_far = spent(tool_calls=10, searches=4)
    assert stop_before_call(so_far, LIMITS, is_search=True) == "tool_budget"


# --- How many turns there can be ------------------------------------------------------


@pytest.mark.parametrize("tool_calls", [1, 10])
def test_the_turns_are_bounded_by_the_calls(tool_calls: int) -> None:
    """Every turn but the last makes at least one call, and then one turn closes."""
    assert max_turns(replace(LIMITS, tool_calls=tool_calls)) == tool_calls + 1


# --- What makes two calls the same --------------------------------------------------


def test_the_order_arguments_were_written_in_does_not_make_a_call_different() -> None:
    first = call_key("count_matches", {"max_price": 150.0, "min_accommodates": 2})
    second = call_key("count_matches", {"min_accommodates": 2, "max_price": 150.0})
    assert first == second
    assert hash(first) == hash(second)


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("field_stats", {"max_price": 150.0}),
        ("count_matches", {"max_price": 151.0}),
        ("count_matches", {"min_price": 150.0}),
        ("count_matches", {"max_price": 150.0, "min_bedrooms": 0}),
        ("count_matches", {}),
    ],
    ids=["another tool", "another value", "another filter", "one more filter", "no filters"],
)
def test_a_call_that_differs_anywhere_is_a_different_call(
    tool: str, arguments: dict[str, object]
) -> None:
    assert call_key(tool, arguments) != call_key("count_matches", {"max_price": 150.0})


def test_a_key_can_be_made_from_whatever_a_model_sent() -> None:
    """A malformed call is keyed on its raw arguments, so none may break the key."""
    odd = {
        "neighbourhoods": ["Hackney", None, {"a": [1]}],
        "max_price": float("inf"),
        "\ud800": "x",
    }
    assert call_key("count_matches", odd) == call_key("count_matches", dict(reversed(odd.items())))
