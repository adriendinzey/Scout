"""Both modes on one request nothing matches, against a real database.

"A private room in Harbour" asks for two things that each match listings and
together match none, so neither mode can answer it without deciding something.
The agent decides as a model does, by a scripted conversation that reads each
result before choosing. The fixed path decides by rule. Everything around them is
what `scout ask` runs: real counts and searches, `open_services` and `run_query`.

What is asserted is that each step the trace shows really happened: its counts are
the database's own, its searches returned listings that meet what they searched
for, and what it says was given up is what was.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from psycopg import sql

from scout.config import SearchMode
from scout.graph.build import open_services, run_query
from scout.graph.fixed import without_relaxing
from scout.graph.state import RunResult, Services
from scout.graph.trace import LookupNames, redact_for_posting, render_run, run_to_json
from scout.llm.backend import LlmRequest, ToolResultBlock
from scout.llm.fake_backend import FakeBackend, FakeTurn, json_turn, text_turn, tool_use_turn
from scout.tools.search import MAX_SEARCH_LIMIT
from tests.documented_shape import (
    documented_example,
    documented_relaxation,
    documented_tool_calls,
)
from tests.integration.graph_corpus import (
    NO_PRIVATE_ROOMS,
    NOTHING_MATCHES_BODY,
    NOTHING_MATCHES_QUERY,
    SCHEMA,
    Connection,
    asks_for_an_answer,
    corpus,
    count_where,
    from_the_index,
    graph_settings,
    not_matching,
    outbound_connections,
    stand_in_encoder,
    the_answer,
)

#: Fixtures, named here because pytest finds them by name rather than by use.
__all__ = ["corpus", "outbound_connections", "stand_in_encoder"]

pytestmark = pytest.mark.integration

ASKED = {"neighbourhoods": [NO_PRIVATE_ROOMS], "room_types": ["Private room"]}
ANYWHERE = {"room_types": ["Private room"]}
REWORDED = "calm room"
CLOSING = "Harbour has no private rooms, so I looked everywhere else."


def the_model(request: LlmRequest) -> FakeTurn:
    """A parse, then an agent that finds what is in the way before it searches, then an answer."""
    if asks_for_an_answer(request):
        return the_answer(request)
    if request.response_schema is not None:
        return json_turn(NOTHING_MATCHES_BODY)
    results = [
        json.loads(block.content)
        for message in request.messages
        for block in message.content
        if isinstance(block, ToolResultBlock)
    ]
    match len(results):
        case 0:
            return tool_use_turn("count_matches", ASKED)
        case 1:
            assert results[0]["count"] == 0
            return tool_use_turn("count_matches", ANYWHERE)
        case 2:
            assert results[1]["count"] > 0
            return tool_use_turn("field_stats", {**ANYWHERE, "field": "price"})
        case 3:
            return tool_use_turn("search_listings", {**ANYWHERE, "semantic_query": REWORDED})
        case 4:
            closest = results[3]["listings"][0]["id"]
            return tool_use_turn("get_reviews", {"listing_id": closest})
        case _:
            return text_turn(CLOSING)


@pytest.fixture(scope="module")
def private_rooms(corpus: Connection) -> int:
    """How many there are, by a query of the test's own."""
    return count_where(corpus, *_is_private())


def _is_private() -> tuple[sql.Composable, dict[str, Any]]:
    rooms = sql.Identifier(SCHEMA, "room_types")
    condition = sql.SQL("room_type_id = (SELECT id FROM {} WHERE name = 'Private room')")
    return condition.format(rooms), {}


@pytest.fixture
def services(corpus: Connection) -> Iterator[Services]:
    """Opened as `scout ask` opens them, for one test."""
    settings = graph_settings()
    # `open_services` is given a stand-in for the encoder before each test.
    with open_services(settings, FakeBackend(router=the_model)) as opened:
        yield opened


def in_mode(services: Services, mode: SearchMode, *, relax: bool = True) -> Services:
    """The same services, run another way, as the evaluation harness will."""
    settings = services.settings.model_copy(update={"mode": mode})
    return dataclasses.replace(services, settings=settings if relax else without_relaxing(settings))


def trace_of(result: RunResult, services: Services) -> str:
    """What `scout ask` prints, on one line, for a sentence that wraps."""
    names = LookupNames.from_grounding(services.grounding)
    return " ".join(render_run(result, names).split())


def test_the_agent_finds_what_is_in_the_way_and_the_trace_shows_how(
    corpus: Connection, services: Services, private_rooms: int
) -> None:
    result = run_query(NOTHING_MATCHES_QUERY, in_mode(services, "agent"))

    assert (result.mode, result.stop_reason) == ("agent", "finished")
    assert [(call.name, call.turn) for call in result.tool_calls] == [
        ("count_matches", 1),
        ("count_matches", 2),
        ("field_stats", 3),
        ("search_listings", 4),
        ("get_reviews", 5),
    ]
    as_asked, anywhere = result.tool_calls[:2]
    assert (as_asked.result, anywhere.result) == ({"count": 0}, {"count": private_rooms})

    # What it found is what it searched for, and not all of what was asked.
    found = [candidate.id for candidate in result.candidates]
    assert found
    assert not_matching(corpus, found, *_is_private()) == []
    assert NO_PRIVATE_ROOMS not in {candidate.neighbourhood for candidate in result.candidates}
    assert result.unmet_filters == ("neighbourhoods",)
    assert result.explanation == CLOSING
    assert [call.label for call in result.usage.calls] == ["parse", *["agent"] * 6, "answer"]

    shown = trace_of(result, services)
    assert "1 count_matches as asked 0 matches" in shown
    assert f"2 count_matches without neighbourhoods {private_rooms:,} matches" in shown
    assert "3 field_stats price: without neighbourhoods median £" in shown
    assert f'4 search_listings without neighbourhoods, ranked by "{REWORDED}"' in shown
    assert "5 get_reviews listing 1 in the results 0 of 0 stored reviews" in shown
    assert "Stopped: the agent decided it was done (finished)" in shown
    assert f"Agent says: {CLOSING}" in shown
    assert f"Not met: neighbourhoods=[{NO_PRIVATE_ROOMS}]." in shown
    assert "8 model calls: 1 to parse ($" in shown and "6 by the agent ($" in shown
    # It counted none as asked, and no search looked, so it says no more than this.
    assert "I may not have seen every place that fits, so there may be better ones." in shown
    # The area each one is in, and not the one that was asked for.
    for item in result.answer.recommendations:
        area = item.listing.candidate.neighbourhood
        assert area != NO_PRIVATE_ROOMS
        assert item.trade == f"If you would stay in {area} instead"
        assert f"{item.trade}:" in shown
    assert "5 tool calls" in shown and "(1 of them a search)" in shown


def test_the_fixed_path_loosens_by_rule_and_the_trace_shows_that(
    corpus: Connection, services: Services, private_rooms: int
) -> None:
    result = run_query(NOTHING_MATCHES_QUERY, in_mode(services, "fixed"))

    assert (result.mode, result.stop_reason) == ("fixed", "finished")
    assert [attempt.rows for attempt in result.attempts] == [0, MAX_SEARCH_LIMIT]
    (step,) = result.relaxations
    assert (step.matches_before, step.matches_after) == (0, private_rooms)
    assert result.relaxations_searched == 1
    found = [candidate.id for candidate in result.candidates]
    assert not_matching(corpus, found, *_is_private()) == []
    assert result.unmet_filters == ("neighbourhoods",)
    assert [call.label for call in result.usage.calls] == ["parse", "answer"]

    shown = trace_of(result, services)
    assert "1 search_listings as asked 0 listings" in shown
    assert f"loosened: dropped neighbourhoods [{NO_PRIVATE_ROOMS}] (matching listings: 0" in shown
    assert f"5 search_listings without neighbourhoods {MAX_SEARCH_LIMIT} listings (limit)" in shown
    assert "Stopped: the last search found enough, meaning 5 or more (finished)" in shown
    assert f"Not met: neighbourhoods=[{NO_PRIVATE_ROOMS}]." in shown
    assert "for 2 model calls: 1 to parse ($" in shown and "1 for the answer ($" in shown


def test_the_same_request_can_be_compared_across_modes_on_one_set_of_services(
    services: Services,
) -> None:
    """How the evaluation harness will use it: one pool, one encoder, three runs."""
    agent, fixed, control = (
        run_query(NOTHING_MATCHES_QUERY, in_mode(services, mode, relax=relax))
        for mode, relax in (("agent", True), ("fixed", True), ("fixed", False))
    )

    # Parsed alike, so what differs is what came after.
    assert agent.parsed.filters == fixed.parsed.filters == control.parsed.filters
    assert agent.candidates and fixed.candidates
    assert control.candidates == ()
    assert [len(run.attempts) for run in (agent, fixed, control)] == [1, 2, 1]
    assert control.stop_reason == "search_budget"
    # The control found nothing, so it was not billed for an answer.
    assert control.usage.total_cost_usd < fixed.usage.total_cost_usd < agent.usage.total_cost_usd
    # One node answers for both, so what they are compared on is what they found.
    assert len(agent.answer.recommendations) == len(fixed.answer.recommendations) == 2
    assert control.answer.opening[0].startswith("None of the listings I can search")


@pytest.mark.parametrize("by_index", [True, False])
@pytest.mark.parametrize("mode", ["agent", "fixed"])
def test_either_mode_says_whether_the_index_answered(
    corpus: Connection, mode: SearchMode, by_index: bool
) -> None:
    """The rows look the same, and one of the two is exact."""
    settings = graph_settings()
    with open_services(
        from_the_index(settings) if by_index else settings, FakeBackend(router=the_model)
    ) as services:
        result = run_query(NOTHING_MATCHES_QUERY, in_mode(services, mode))
        document = run_to_json(result, LookupNames.from_grounding(services.grounding))
        shown = trace_of(result, services)

    found = document["attempts"][-1]
    assert found["rows"] > 0
    assert [branch["from_index"] for branch in found["branches"]] == [by_index]
    whole = "every searchable listing was checked: these are the closest"
    if by_index:
        assert (found["exact"], found["index_rows"]) == (False, found["rows"])
        assert whole not in shown
    else:
        assert (found["exact"], found["index_rows"], found["ef_search"]) == (True, None, None)
        assert whole in shown and "the index" not in shown


@pytest.mark.parametrize("mode", ["agent", "fixed"])
def test_the_json_of_either_mode_has_the_documented_shape_and_redacts_the_same_way(
    services: Services, mode: SearchMode
) -> None:
    result = run_query(NOTHING_MATCHES_QUERY, in_mode(services, mode))
    document = run_to_json(result, LookupNames.from_grounding(services.grounding))

    assert list(document) == list(documented_example())
    assert list(document["attempts"][0]) == list(documented_example()["attempts"][0])
    for call in document["tool_calls"]:
        assert list(call) == list(documented_tool_calls()[0])
    for step in document["relaxations"]:
        assert list(step) == list(documented_relaxation())
    assert bool(document["relaxations"]) is (mode == "fixed")
    printed = json.dumps(document, ensure_ascii=False, allow_nan=False)
    assert json.loads(printed) == document

    redacted = redact_for_posting(document)
    assert set(document) - set(redacted) == {"explanation"}
    assert REWORDED not in json.dumps(redacted)
    for key in ("mode", "relaxations", "stop_reason", "unmet_filters", "usage"):
        assert redacted[key] == document[key]


# --- How long the guest is staying ----------------------------------------------------------

#: Few enough places in Northside cost this little that a search returns every one.
CHEAP = {"neighbourhoods": ["Northside"], "max_price": 48}


def a_stay_of(nights: int | None) -> Callable[[LlmRequest], FakeTurn]:
    """A model that parses a stay of ``nights``, then lets go of it in every way it can."""
    stays: list[dict[str, Any]] = [{"max_minimum_nights": nights}, {"max_minimum_nights": 30}, {}]
    # Three counts and then three searches, one for each.
    steps = [
        *(("count_matches", {**CHEAP, **stay}) for stay in stays),
        *(
            ("search_listings", {**CHEAP, **stay, "semantic_query": "flat", "limit": 20})
            for stay in stays
        ),
    ]
    parsed = {**CHEAP, "max_minimum_nights": nights, "semantic_query": "flat"}

    def model(request: LlmRequest) -> FakeTurn:
        if asks_for_an_answer(request):
            return the_answer(request)
        if request.response_schema is not None:
            return json_turn({**parsed, "unsupported_constraints": []})
        done = sum(
            isinstance(block, ToolResultBlock)
            for turn in request.messages
            for block in turn.content
        )
        return tool_use_turn(*steps[done]) if done < len(steps) else text_turn(CLOSING)

    return model


@pytest.mark.parametrize("mode", ["agent", "fixed"])
@pytest.mark.parametrize("nights", [14, 7, None])
def test_a_place_that_takes_a_week_is_found_for_a_week_and_never_for_a_fortnight(
    corpus: Connection, services: Services, mode: SearchMode, nights: int | None
) -> None:
    services = dataclasses.replace(services, backend=FakeBackend(router=a_stay_of(nights)))
    # So few match that the fixed path counts every way to loosen this, and searches again.
    settings = services.settings.model_copy(update={"thin_result_threshold": 20})
    result = run_query(
        "somewhere cheap in Northside",
        in_mode(dataclasses.replace(services, settings=settings), mode),
    )

    assert result.parsed.filters.stay_nights == nights
    assert len(result.attempts) > 1
    found = {candidate.id for candidate in result.candidates}
    recommended = {item.listing.candidate.id for item in result.answer.recommendations}
    other = not_matching(corpus, list(found), sql.SQL("maximum_nights = 7"), {})
    takes_a_week = found - set(other)
    assert bool(takes_a_week) is (nights != 14)
    assert recommended and recommended <= found

    # The counts the model or the rules went by leave the same places out.
    cheap = sql.SQL(
        "neighbourhood_id = (SELECT id FROM {} WHERE name = 'Northside') AND price_gbp <= 48 "
        "AND (maximum_nights IS NULL OR maximum_nights >= %(nights)s)"
    ).format(sql.Identifier(SCHEMA, "neighbourhoods"))
    if mode == "agent":
        # With no stay in the request, a count's own is the only one there is.
        held = [nights, nights or 30, nights or 1]
        assert [call.result for call in result.tool_calls[:3]] == [
            {"count": count_where(corpus, cheap, {"nights": stay or 1})} for stay in held
        ]
    assert {attempt.filters.stay_nights for attempt in result.attempts} == (
        {nights} if nights or mode == "fixed" else {None, 30}
    )
