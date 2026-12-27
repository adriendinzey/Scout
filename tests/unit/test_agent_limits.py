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

import psycopg
import pytest
from pydantic import ValidationError

from scout.config import LEAST_ANSWER_S, Settings
from scout.graph.limits import (
    ANSWER_CHECKS_S,
    ANSWER_READS_S,
    LimitReached,
    Limits,
    Spent,
    answer_call_s,
    answer_deadline_s,
    call_key,
    max_turns,
    out_of_time,
    ran_out_the_clock,
    stop_before_call,
    stop_before_turn,
    time_is_about_up,
)
from scout.graph.state import RunContext, RunStopReason, Services
from scout.llm.backend import WORTH_TRYING_S
from scout.llm.fake_backend import FakeBackend
from scout.llm.usage import UsageAccumulator
from scout.retrieval.search import RetrievalError
from tests.unit.tool_fakes import VOCABULARY, FakeListings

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
        query_timeout_s=22.5,
        answer_timeout_s=12.5,
    )

    assert Limits.from_settings(settings) == Limits(
        tool_calls=7, searches=3, cost_usd=0.02, elapsed_s=10.0
    )


def test_every_limit_is_a_way_a_run_can_end() -> None:
    assert set(get_args(LimitReached)) == set(get_args(RunStopReason)) - {"finished", "error"}


# --- The clock, which both search modes run on --------------------------------------


@pytest.mark.parametrize(("remaining_s", "over"), [(0.001, False), (0.0, True), (-5.0, True)])
def test_nothing_starts_once_the_time_is_gone(remaining_s: float, over: bool) -> None:
    assert out_of_time(remaining_s) is over


@pytest.mark.parametrize(
    ("remaining_s", "about_up"), [(30.0, False), (2.1, False), (2.0, True), (-0.3, True)]
)
def test_the_time_is_about_up_two_seconds_early(remaining_s: float, about_up: bool) -> None:
    """Postgres times a statement on a clock that can jump ahead of ours."""
    assert time_is_about_up(remaining_s) is about_up


@pytest.mark.parametrize(
    ("cause", "remaining_s", "ran_out"),
    [
        (psycopg.errors.QueryCanceled(), 0.1, True),
        (psycopg.errors.QueryCanceled(), 30.0, False),
        (psycopg.OperationalError(), 0.1, False),
        (None, 0.1, False),
    ],
    ids=["cancelled at the end", "cancelled with time to spare", "gone at the end", "no cause"],
)
def test_only_a_statement_cancelled_at_the_end_is_the_clock(
    cause: Exception | None, remaining_s: float, ran_out: bool
) -> None:
    failure = RetrievalError("count_matches could not count listings")
    failure.__cause__ = cause

    assert ran_out_the_clock(failure, remaining_s) is ran_out


# --- The answer's own clock ----------------------------------------------------------

#: A minute for the query and the last twenty seconds of it for the answer.
SHIPPED = Settings(  # type: ignore[call-arg]
    _env_file=None, query_timeout_s=60.0, answer_timeout_s=20.0
)


@pytest.mark.parametrize(
    ("elapsed_s", "deadline_s"),
    [(9.7, 29.7), (40.0, 60.0), (41.4, 60.0), (61.0, 60.0)],
    ids=["a quick search", "one that used its time", "one that ran a little over", "far over"],
)
def test_an_answer_has_twenty_seconds_or_what_is_left_of_the_query(
    elapsed_s: float, deadline_s: float
) -> None:
    """Twenty even when more is left, so a call that hangs does not take the rest."""
    assert answer_deadline_s(elapsed_s, SHIPPED) == pytest.approx(deadline_s)


@pytest.mark.parametrize(
    ("remaining_s", "allowed_s"),
    [(20.0, 19.5), (17.0, 16.5), (5.5, 5.0), (5.4, None), (0.0, None), (-3.0, None)],
)
def test_the_model_is_given_what_is_left_or_not_asked(
    remaining_s: float, allowed_s: float | None
) -> None:
    """Half a second is kept to check the reply in, and under five no reply would come."""
    assert answer_call_s(remaining_s) == allowed_s


def test_the_answer_s_worst_case_leaves_its_model_call_time_to_be_answered() -> None:
    left_s = SHIPPED.answer_timeout_s - ANSWER_READS_S
    assert answer_call_s(left_s) == 16.5


def test_a_setting_that_could_never_leave_the_model_time_is_refused() -> None:
    """The least there may be is the answer's three parts, each at its own limit."""
    least = ANSWER_READS_S + ANSWER_CHECKS_S + WORTH_TRYING_S
    allowed = Settings(_env_file=None, answer_timeout_s=least)  # type: ignore[call-arg]
    assert least == LEAST_ANSWER_S
    assert answer_call_s(allowed.answer_timeout_s - ANSWER_READS_S) == WORTH_TRYING_S
    with pytest.raises(ValidationError, match="answer_timeout_s"):
        Settings(_env_file=None, answer_timeout_s=least - 0.1)  # type: ignore[call-arg]


class FrozenContext(RunContext):
    """A run's context at a moment the test sets, rather than the machine's."""

    now_s = 0.0

    def elapsed_s(self) -> float:
        return type(self).now_s


def test_a_run_s_two_clocks_are_told_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    """The search's has run out at 40 seconds. The answer's starts there, and has 20."""
    services = Services(
        settings=SHIPPED, backend=FakeBackend(), grounding=VOCABULARY, retriever=FakeListings()
    )
    context = FrozenContext(services=services, usage=UsageAccumulator())
    monkeypatch.setattr(FrozenContext, "now_s", 40.0)
    assert context.search_remaining_s() == 0.0

    left = context.answer_clock()
    assert left() == 20.0
    monkeypatch.setattr(FrozenContext, "now_s", 52.0)
    assert left() == 8.0, "it counts down from when it was started"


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
