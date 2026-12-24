"""The record of a tool call: one shape, whichever mode made the call.

The evaluation compares an agent with a hardcoded path by reading these records,
and a run's record may be posted in public. So two things are asserted here. A
call that ran, one that was refused and one answered from an earlier call are all
recorded the same way, by one function. And a record holds what the tool
validated and counted, never what a listing is called or what the caller sent.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from scout.graph.state import ToolCall, ToolRefusal
from scout.tools import REGISTRY, TOOLS, UNKNOWN_TOOL, call_tool, canonical_call
from tests.unit.tool_fakes import SETTINGS, FakeListings, context, every_tool_answered


def test_a_call_that_ran_records_its_arguments_in_canonical_form() -> None:
    """Two calls that mean the same thing are recorded the same way."""
    sent = {
        "neighbourhoods": ["Islington", "Hackney", "Hackney"],
        "max_price": 150,
        "min_beds": None,
    }
    outcome = call_tool("count_matches", sent, context(FakeListings(reads=[[(57,)]])))

    call = ToolCall.from_outcome(outcome)

    assert call.name == "count_matches"
    assert call.arguments == {"neighbourhoods": ["Hackney", "Islington"], "max_price": 150.0}
    assert call.result == {"count": 57}
    assert call.error is None
    assert call.latency_ms == outcome.latency_ms
    assert call.repeated is False
    assert call.turn is None


def test_every_tool_summarises_its_result_in_numbers() -> None:
    answered = every_tool_answered()
    assert set(answered) == {tool.name for tool in TOOLS}

    summaries = {name: ToolCall.from_outcome(outcome).result for name, outcome in answered.items()}

    assert summaries == {
        "search_listings": {"returned": 1, "limit": 10},
        "count_matches": {"count": 57},
        "field_stats": {"matches": 57, "non_null": 41, "min": 45.0, "median": 120.0, "max": 150.0},
        "get_listing": {"amenities": 3},
        "get_reviews": {"returned": 1, "stored": 5},
    }


def test_no_summary_carries_a_listing_s_id() -> None:
    """An id is a number too, so the type alone does not keep one out."""
    for name, outcome in every_tool_answered().items():
        summary = ToolCall.from_outcome(outcome).result
        assert summary is not None
        assert 7 not in summary.values(), name


def test_a_refused_call_records_the_mistake_and_nothing_that_was_sent() -> None:
    planted = "Sarah's cosy flat"
    outcome = call_tool(
        "search_listings", {"semantic_query": "a flat", "neighbourhoods": [planted]}, context()
    )
    assert planted in outcome.content()

    call = ToolCall.from_outcome(outcome)

    assert call.arguments is None
    assert call.result is None
    assert call.error == ToolRefusal(code="unknown_name", fields=("neighbourhoods",))
    assert planted not in repr(call)


@pytest.mark.parametrize(
    ("name", "arguments", "error"),
    [
        (
            "count_matches",
            {"Sarah's cosy flat": 987654321},
            ToolRefusal("invalid_argument", ("<unexpected argument>",)),
        ),
        ("Sarah's cosy flat", {}, ToolRefusal("unknown_tool", ())),
    ],
    ids=["an invented argument", "an invented tool"],
)
def test_a_name_the_model_invented_is_not_recorded(
    name: str, arguments: dict[str, object], error: ToolRefusal
) -> None:
    call = ToolCall.from_outcome(call_tool(name, arguments, context()))

    assert call.error == error
    assert call.name in {"count_matches", UNKNOWN_TOOL}
    assert "Sarah" not in repr(call)
    assert "987654321" not in repr(call)


def test_a_repeated_call_is_marked_and_costs_no_time() -> None:
    """Its first answer's latency would be counted twice in the run's total."""
    outcome = every_tool_answered()["count_matches"]

    call = ToolCall.from_outcome(outcome, repeated=True, turn=3)

    assert call.repeated is True
    assert call.latency_ms == 0.0
    assert call.turn == 3
    assert call.result == {"count": 57}


@pytest.mark.parametrize(
    "arguments",
    [
        {"max_price": 150, "neighbourhoods": ["Islington", "Hackney"]},
        {"neighbourhoods": ["Hackney", "Islington", "Hackney"], "max_price": 150.0},
        {"neighbourhoods": ["Hackney", "Islington"], "max_price": 150, "min_beds": None},
    ],
)
def test_a_call_is_known_before_it_runs_by_what_it_would_be_recorded_with(
    arguments: dict[str, object],
) -> None:
    listings = FakeListings(reads=[[(57,)]])

    known = canonical_call("count_matches", arguments, context(listings))

    assert not listings.touched
    assert known == call_tool("count_matches", arguments, context(listings)).arguments
    assert known == {"neighbourhoods": ["Hackney", "Islington"], "max_price": 150.0}


def test_a_limit_the_pool_holds_down_is_known_as_it_would_run() -> None:
    """Asked for 20 or for 5, a pool of 5 runs the same search."""
    small = context(settings=SETTINGS.model_copy(update={"candidate_pool": 5}))
    asked = {"semantic_query": "a loft"}

    known = canonical_call("search_listings", {**asked, "limit": 20}, small)

    assert known == canonical_call("search_listings", {**asked, "limit": 5}, small)
    assert known == {"semantic_query": "a loft", "limit": 5}


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("count_matches", {"max_price": "cheap"}),
        ("count_matches", {"min_rating": 7}),
        ("search_listings", {"semantic_query": "a loft", "neighbourhoods": ["Atlantis"]}),
        ("field_stats", {"field": "price", "min_accommodates": 1}),
        ("relax", {}),
    ],
    ids=[
        "does not fit the schema",
        "breaks a filter's bound",
        "a name the database does not hold",
        "the group size lowered",
        "no such tool",
    ],
)
def test_a_call_that_will_be_refused_unrun_has_no_canonical_form(
    name: str, arguments: dict[str, object]
) -> None:
    listings = FakeListings()
    asked = context(listings, guest_floor=2)
    arguments = {"min_accommodates": 2, **arguments} if name in REGISTRY else arguments

    assert canonical_call(name, arguments, asked) is None
    assert call_tool(name, arguments, asked).is_error
    assert not listings.touched


def test_the_tools_do_not_import_the_graph() -> None:
    """The graph's state is typed by the tools, so the reverse would be a cycle.

    Asked of a fresh interpreter, because this one has imported both.
    """
    source = (
        "import sys, scout.tools; "
        "sys.exit(any(name.startswith('scout.graph') for name in sys.modules))"
    )
    subprocess.run([sys.executable, "-c", source], check=True)  # noqa: S603
