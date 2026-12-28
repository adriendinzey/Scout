"""The agent loop, driven by a scripted model through every way it can end.

Every limit gets two kinds of test here. One proves it fires, and one proves
that the run still ends properly when it does: the listings found so far, the
reason it stopped, and what the request asked for that they may not meet. The
limits' own arithmetic is `test_agent_limits.py`'s. What is asserted here is
that the loop asks, and that nothing the model does gets past the answer.

No network, no database. The model is a `FakeBackend`, the listings are canned,
and the clock is a number the test moves.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

import psycopg
import pytest
from langgraph.graph import END, START, StateGraph

from scout.graph.agent import (
    AGENT_EFFORT,
    AGENT_MAX_TOKENS,
    AgentUpdate,
    agent_node,
    build_request,
    run_agent,
)
from scout.graph.build import parse_node
from scout.graph.parse import ParseResult, UnsupportedConstraint
from scout.graph.state import RunContext, ScoutState, Services, ToolRefusal
from scout.llm.anthropic_backend import to_create_params
from scout.llm.backend import (
    LlmApiError,
    LlmRefusalError,
    LlmRequest,
    LlmTimeoutError,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from scout.llm.fake_backend import (
    FakeBackend,
    FakeTurn,
    empty_turn,
    error_turn,
    json_turn,
    refusal_turn,
    text_turn,
    tool_use_turn,
)
from scout.llm.pricing import UnknownModelError, Usage, cost_usd
from scout.llm.usage import UsageAccumulator
from scout.retrieval.filters import Filters
from scout.retrieval.search import RetrievalError
from scout.tools import TOOLS
from tests.unit.tool_fakes import SETTINGS, VOCABULARY, FakeListings, candidate

QUERY = "quiet flat for two in Hackney under 150 a night with wifi"
PARSED = ParseResult(
    filters=Filters(neighbourhood_ids=(1,), max_price=150, min_accommodates=2),
    semantic_query="quiet flat",
    unsupported_constraints=(
        UnsupportedConstraint(constraint="with wifi", reason="Scout has no filter for wifi"),
    ),
    ungrounded=(),
)
#: Parse's filters, as a tool takes them.
ASKED = {"neighbourhoods": ["Hackney"], "max_price": 150.0, "min_accommodates": 2}
CLOSING = "I searched Hackney up to £150 and changed nothing. Scout cannot filter on wifi."


class Clock:
    """The query's elapsed time, which moves only when a test moves it."""

    def __init__(self, at: float = 0.0) -> None:
        self.at = at

    def __call__(self) -> float:
        return self.at


def count(**changed: Any) -> dict[str, Any]:
    return {**ASKED, **changed}


def search(text: str = "quiet flat", **changed: Any) -> dict[str, Any]:
    return {**ASKED, "semantic_query": text, **changed}


def calls_turn(*calls: tuple[str, Mapping[str, Any]], usage: Usage | None = None) -> FakeTurn:
    """One turn asking for several tools at once."""
    blocks = tuple(ToolUseBlock(id="", name=name, arguments=args) for name, args in calls)
    turn = FakeTurn(content=blocks, stop_reason="tool_use")
    return turn if usage is None else replace(turn, usage=usage)


def counts(number: int) -> list[list[tuple[Any, ...]] | Exception]:
    """What the database answers to ``number`` counts."""
    return [[(57,)] for _ in range(number)]


def services(backend: FakeBackend, listings: FakeListings, **settings: Any) -> Services:
    return Services(
        settings=SETTINGS.model_copy(update=settings),
        backend=backend,
        grounding=VOCABULARY,
        retriever=listings,
    )


def run(
    backend: FakeBackend,
    listings: FakeListings | None = None,
    *,
    parsed: ParseResult = PARSED,
    clock: Callable[[], float] | None = None,
    usage: UsageAccumulator | None = None,
    **settings: Any,
) -> AgentUpdate:
    return run_agent(
        QUERY,
        parsed,
        services=services(backend, listings or FakeListings(), **settings),
        usage=usage if usage is not None else UsageAccumulator(),
        elapsed_s=clock or Clock(),
    )


def results_sent(request: LlmRequest) -> list[ToolResultBlock]:
    """The tool results in the last message of ``request``."""
    return [block for block in request.messages[-1].content if isinstance(block, ToolResultBlock)]


def endless(make: Callable[[int], FakeTurn]) -> FakeBackend:
    """A model that never finishes: ``make`` writes its next turn from the turn's number."""
    turns = 0

    def router(request: LlmRequest) -> FakeTurn:
        nonlocal turns
        turns += 1
        return make(turns)

    return FakeBackend(router=router)


# --- A run that goes well -----------------------------------------------------------


def test_the_model_counts_then_searches_then_says_what_it_did() -> None:
    backend = FakeBackend(
        [
            tool_use_turn("count_matches", ASKED),
            tool_use_turn("search_listings", search()),
            text_turn(CLOSING),
        ]
    )
    listings = FakeListings(search_candidates=[candidate(1), candidate(2, 0.2)], reads=counts(1))
    usage = UsageAccumulator()

    update = run(backend, listings, usage=usage)

    assert update["stop_reason"] == "finished"
    assert update["explanation"] == CLOSING
    assert [found.id for found in update["candidates"]] == [1, 2]
    assert [attempt.rows for attempt in update["attempts"]] == [2]
    assert [(call.name, call.turn) for call in update["tool_calls"]] == [
        ("count_matches", 1),
        ("search_listings", 2),
    ]
    assert update["tool_calls"][0].arguments == ASKED
    assert update["tool_calls"][0].result == {"count": 57}
    assert update["unmet_filters"] == ()
    assert backend.pending == 0
    assert [call.label for call in usage.calls] == ["agent"] * 3


def test_every_search_result_says_which_of_the_request_s_filters_it_let_go() -> None:
    """On its first real run the agent searched without a filter and then denied it."""
    asked = replace(PARSED, filters=PARSED.filters.model_copy(update={"min_rating": 4.5}))
    kept, dropped = search(min_rating=4.5), search()
    # Loosened first, so that comparing with the search before cannot pass for it.
    backend = FakeBackend(
        [
            calls_turn(("count_matches", ASKED), ("search_listings", dropped)),
            calls_turn(("search_listings", kept), ("search_listings", dropped)),
            text_turn(CLOSING),
        ]
    )

    run(backend, FakeListings(search_candidates=[candidate(1)], reads=counts(1)), parsed=asked)

    counted, loosened = (json.loads(block.content) for block in results_sent(backend.calls[1]))
    as_asked, repeated = (json.loads(block.content) for block in results_sent(backend.calls[2]))
    assert "loosened_from_request" not in counted
    assert as_asked["loosened_from_request"] == []
    assert loosened["loosened_from_request"] == ["min_rating"]
    assert repeated == loosened


def test_the_instructions_name_the_fields_the_model_is_sent() -> None:
    """Renamed in one place only, either would be ignored without a sound."""
    backend = FakeBackend(
        [calls_turn(("search_listings", search())), text_turn(CLOSING)],
    )
    unsupported = PARSED.unsupported_constraints
    assert unsupported, "the opening message has to carry the heading"

    run(backend, FakeListings(search_candidates=[candidate(1)]))

    (sent,) = results_sent(backend.calls[1])
    (opening,) = backend.calls[0].messages[0].content
    assert isinstance(opening, TextBlock)
    instructions = backend.calls[0].system
    assert instructions is not None
    assert "loosened_from_request" in json.loads(sent.content)
    assert "loosened_from_request" in instructions
    heading = "Parts of the request, as worded, that Scout has no filter for"
    assert f"{heading}:" in opening.text
    assert heading in instructions


def test_the_agent_is_told_of_an_amenity_the_request_only_hints_at() -> None:
    """Told nothing, it reported a workspace as something Scout cannot filter on."""

    def opening(parsed: ParseResult) -> str:
        backend = FakeBackend([text_turn(CLOSING)])
        run(backend, parsed=parsed)
        (block,) = backend.calls[0].messages[0].content
        assert isinstance(block, TextBlock)
        return block.text

    hinted = opening(replace(PARSED, suggested_amenities=("Dedicated workspace",)))

    assert 'suggests but does not ask for, each with a filter:\n["Dedicated workspace"]' in hinted
    assert "suggests" not in opening(PARSED)


def test_each_result_goes_back_under_the_id_of_the_call_it_answers() -> None:
    backend = FakeBackend(
        [
            calls_turn(("count_matches", ASKED), ("search_listings", search())),
            text_turn(CLOSING),
        ]
    )
    listings = FakeListings(search_candidates=[candidate(1)], reads=counts(1))

    run(backend, listings)

    asked, answered = backend.calls[1].messages[-2:]
    ids = [block.id for block in asked.content if isinstance(block, ToolUseBlock)]
    results = [block for block in answered.content if isinstance(block, ToolResultBlock)]
    # Both in one message: split across two, a model learns not to ask for two.
    assert [result.tool_use_id for result in results] == ids
    assert len(set(ids)) == 2
    assert json.loads(results[0].content)["count"] == 57
    assert json.loads(results[1].content)["returned"] == 1


def test_the_conversation_only_grows_and_the_prefix_never_moves() -> None:
    """A model that thinks refuses its earlier thinking once anything before it changed."""
    thinking = ThinkingBlock(thinking="", signature="sig")
    first = FakeTurn(
        content=(thinking, TextBlock("Checking."), ToolUseBlock("", "count_matches", ASKED)),
        stop_reason="tool_use",
    )
    backend = FakeBackend(
        [first, tool_use_turn("search_listings", search()), text_turn(CLOSING)],
    )

    run(backend, FakeListings(search_candidates=[candidate(1)], reads=counts(1)))

    for earlier, later in zip(backend.calls, backend.calls[1:], strict=False):
        assert later.messages[: len(earlier.messages)] == earlier.messages
        assert len(later.messages) == len(earlier.messages) + 2
        assert (later.model, later.system, later.tools, later.effort, later.max_tokens) == (
            earlier.model,
            earlier.system,
            earlier.tools,
            earlier.effort,
            earlier.max_tokens,
        )
    # The whole turn went back, thinking first and untouched.
    assert backend.calls[1].messages[1].content[:2] == (thinking, TextBlock("Checking."))


def test_every_listing_the_searches_found_is_handed_on() -> None:
    """A loosened search is a different twenty, not a longer list."""

    class TwoSearches(FakeListings):
        def search(self, *args: Any, **kwargs: Any) -> Any:
            found = [candidate(1), candidate(2)] if not self.searches else [candidate(3)]
            self.search_candidates = tuple(found)
            return super().search(*args, **kwargs)

    backend = FakeBackend(
        [
            tool_use_turn("search_listings", search()),
            tool_use_turn("search_listings", search("flat by a park", max_price=185)),
            text_turn(CLOSING),
        ]
    )

    update = run(backend, TwoSearches())

    assert [found.id for found in update["candidates"]] == [3, 1, 2]
    assert [attempt.filters.max_price for attempt in update["attempts"]] == [150, 185]
    # Some of them were found at up to £185, so none may be sold as under £150.
    assert update["unmet_filters"] == ("max_price",)


# --- The tool-call budget --------------------------------------------------------------


def test_a_model_that_calls_tools_forever_is_stopped_at_the_budget() -> None:
    backend = endless(lambda turn: tool_use_turn("count_matches", count(max_price=100 + turn)))
    listings = FakeListings(reads=counts(50))

    update = run(backend, listings)

    assert update["stop_reason"] == "tool_budget"
    assert len(update["tool_calls"]) == 10
    assert len(listings.transactions) == 10


def test_a_run_stopped_at_the_tool_budget_still_hands_on_what_it_found() -> None:
    def turn(number: int) -> FakeTurn:
        if number == 1:
            return tool_use_turn("search_listings", search())
        return tool_use_turn("count_matches", count(max_price=100 + number))

    listings = FakeListings(search_candidates=[candidate(1)], reads=counts(50))

    update = run(endless(turn), listings)

    assert update["stop_reason"] == "tool_budget"
    assert [found.id for found in update["candidates"]] == [1]
    assert len(update["attempts"]) == 1
    assert update["explanation"] is None


def test_every_call_in_a_turn_counts_not_every_turn() -> None:
    """Fifteen calls in one turn are fifteen calls: ten run, and the run ends."""
    many = [("count_matches", count(max_price=100 + number)) for number in range(15)]
    backend = FakeBackend([calls_turn(*many)])
    listings = FakeListings(reads=counts(50))

    update = run(backend, listings)

    assert update["stop_reason"] == "tool_budget"
    assert len(update["tool_calls"]) == len(listings.transactions) == 10
    assert {call.turn for call in update["tool_calls"]} == {1}


def test_a_model_that_uses_exactly_its_budget_still_gets_to_finish() -> None:
    backend = FakeBackend(
        [
            *(tool_use_turn("count_matches", count(max_price=100 + n)) for n in range(10)),
            text_turn(CLOSING),
        ]
    )

    update = run(backend, FakeListings(reads=counts(10)))

    assert update["stop_reason"] == "finished"
    assert len(update["tool_calls"]) == 10
    assert update["explanation"] == CLOSING


# --- The search budget -----------------------------------------------------------------


def test_a_model_that_only_searches_is_stopped_at_the_search_budget() -> None:
    backend = endless(lambda turn: tool_use_turn("search_listings", search(max_price=100 + turn)))
    listings = FakeListings(search_candidates=[candidate(1)])

    update = run(backend, listings)

    assert update["stop_reason"] == "search_budget"
    assert len(listings.searches) == len(update["attempts"]) == 4


def test_a_run_stopped_at_the_search_budget_still_hands_on_what_it_found() -> None:
    backend = endless(lambda turn: tool_use_turn("search_listings", search(max_price=100 + turn)))

    update = run(backend, FakeListings(search_candidates=[candidate(1), candidate(2)]))

    assert [found.id for found in update["candidates"]] == [1, 2]
    assert len(update["tool_calls"]) == 4
    assert update["explanation"] is None


def test_with_no_searches_left_the_other_tools_still_answer() -> None:
    backend = FakeBackend(
        [
            *(tool_use_turn("search_listings", search(max_price=100 + n)) for n in range(4)),
            tool_use_turn("count_matches", ASKED),
            # A search already made costs nothing to repeat.
            tool_use_turn("search_listings", search(max_price=100)),
            text_turn(CLOSING),
        ]
    )
    listings = FakeListings(search_candidates=[candidate(1)], reads=counts(1))

    update = run(backend, listings)

    assert update["stop_reason"] == "finished"
    assert len(listings.searches) == 4


def test_a_refused_search_does_not_use_one_up() -> None:
    """It never reached the database, which is what this budget protects."""
    misspelt = search(neighbourhoods=["Hackny"])
    backend = FakeBackend(
        [
            tool_use_turn("search_listings", misspelt),
            *(tool_use_turn("search_listings", search(max_price=100 + n)) for n in range(4)),
            text_turn(CLOSING),
        ]
    )
    listings = FakeListings(search_candidates=[candidate(1)])

    update = run(backend, listings)

    assert update["stop_reason"] == "finished"
    assert len(listings.searches) == 4
    assert len(update["tool_calls"]) == 5


def test_with_no_searches_left_a_search_that_would_be_refused_still_is() -> None:
    """It would not have used a search, so the budget has nothing to say about it."""
    backend = FakeBackend(
        [
            *(tool_use_turn("search_listings", search(max_price=100 + n)) for n in range(4)),
            calls_turn(
                ("search_listings", search(neighbourhoods=["Atlantis"])),
                ("search_listings", search(min_accommodates=1)),
                ("search_listings", search(max_price="cheap")),
            ),
            text_turn(CLOSING),
        ]
    )

    update = run(backend, FakeListings(search_candidates=[candidate(1)]))

    assert update["stop_reason"] == "finished"
    assert [call.error.code for call in update["tool_calls"] if call.error] == [
        "unknown_name",
        "guest_floor",
        "invalid_argument",
    ]


# --- The cost ceiling -------------------------------------------------------------------

#: One turn at Haiku 5.5's price: 90,000 x $0.10 + 2,000 x $0.50, per million.
DEAR = Usage(input_tokens=90_000, output_tokens=2_000)
DEAR_USD = 0.01


def test_a_model_that_burns_tokens_is_stopped_at_the_ceiling() -> None:
    backend = endless(
        lambda turn: tool_use_turn("count_matches", count(max_price=100 + turn), usage=DEAR)
    )
    listings = FakeListings(reads=counts(50))
    usage = UsageAccumulator()

    update = run(backend, listings, usage=usage, max_query_cost_usd=0.035)

    assert cost_usd(SETTINGS.model_agent, DEAR) == pytest.approx(DEAR_USD)
    assert update["stop_reason"] == "cost_ceiling"
    # The fourth turn passed $0.035, so what it asked for was not run and there
    # was no fifth.
    assert len(backend.calls) == 4
    assert len(update["tool_calls"]) == len(listings.transactions) == 3
    assert usage.total_cost_usd == pytest.approx(4 * DEAR_USD)


def test_a_run_stopped_at_the_ceiling_still_hands_on_what_it_found() -> None:
    backend = endless(
        lambda turn: tool_use_turn("search_listings", search(max_price=100 + turn), usage=DEAR)
    )

    update = run(backend, FakeListings(search_candidates=[candidate(1)]), max_query_cost_usd=0.015)

    assert update["stop_reason"] == "cost_ceiling"
    assert [found.id for found in update["candidates"]] == [1]
    assert update["explanation"] is None


def test_the_ceiling_is_the_query_s_so_parse_s_spend_counts() -> None:
    usage = UsageAccumulator()
    usage.record_usage("parse", "claude-haiku-5-5", Usage(input_tokens=95_000, output_tokens=1000))
    backend = FakeBackend()

    update = run(backend, usage=usage, max_query_cost_usd=0.01)

    assert update["stop_reason"] == "cost_ceiling"
    assert backend.calls == []


def test_an_answer_already_paid_for_is_kept_even_if_it_passed_the_ceiling() -> None:
    backend = FakeBackend([text_turn(CLOSING, usage=DEAR)])

    update = run(backend, max_query_cost_usd=0.001)

    assert update["stop_reason"] == "finished"
    assert update["explanation"] == CLOSING


def test_an_unpriced_model_is_refused_before_anything_is_spent() -> None:
    """A ceiling cannot be held on calls that cannot be priced."""
    backend = FakeBackend([text_turn(CLOSING)])

    with pytest.raises(UnknownModelError):
        run(backend, model_agent="claude-unpriced-1")
    assert backend.calls == []


# --- The wall clock ---------------------------------------------------------------------


def test_a_model_that_stalls_past_the_time_limit_is_stopped() -> None:
    clock = Clock()

    def stall(turn: int) -> FakeTurn:
        clock.at += 15
        return tool_use_turn("count_matches", count(max_price=100 + turn))

    backend = endless(stall)
    listings = FakeListings(reads=counts(50))

    update = run(backend, listings, clock=clock)

    assert update["stop_reason"] == "timeout"
    # The third turn came back at 45 s, so what it asked for was not run.
    assert len(backend.calls) == 3
    assert len(update["tool_calls"]) == len(listings.transactions) == 2


def test_a_run_stopped_by_the_clock_still_hands_on_what_it_found() -> None:
    clock = Clock()

    def stall(turn: int) -> FakeTurn:
        clock.at += 25
        return tool_use_turn("search_listings", search(max_price=100 + turn))

    update = run(endless(stall), FakeListings(search_candidates=[candidate(1)]), clock=clock)

    assert update["stop_reason"] == "timeout"
    assert [found.id for found in update["candidates"]] == [1]
    assert update["explanation"] is None


def test_the_clock_is_checked_between_the_calls_of_one_turn() -> None:
    clock = Clock()

    class SlowListings(FakeListings):
        def read_transaction(self) -> Any:
            clock.at += 35
            return super().read_transaction()

    several = [("count_matches", count(max_price=100 + number)) for number in range(5)]

    update = run(FakeBackend([calls_turn(*several)]), SlowListings(reads=counts(5)), clock=clock)

    assert update["stop_reason"] == "timeout"
    assert len(update["tool_calls"]) == 2


def test_a_query_whose_time_to_search_went_on_parsing_makes_no_call_at_all() -> None:
    """40 seconds in, with 20 of the query's 60 still to go. Those are the answer's."""
    backend = FakeBackend()

    update = run(backend, clock=Clock(at=40.0))

    assert update["stop_reason"] == "timeout"
    assert backend.calls == []
    assert update["candidates"] == ()


def test_the_model_call_and_the_database_are_given_only_the_time_that_is_left() -> None:
    """A clock checked between steps cannot interrupt one, so each step has its own limit."""
    clock = Clock(at=10.0)
    backend = FakeBackend([tool_use_turn("count_matches", ASKED), text_turn(CLOSING)])
    listings = FakeListings(reads=counts(1))

    run(backend, listings, clock=clock)

    assert [request.timeout_s for request in backend.calls] == [30.0, 30.0]
    (remaining_s,) = listings.deadlines
    clock.at = 33.0
    assert remaining_s() == 7.0


@pytest.mark.parametrize("elapsed_s", [40.0, 38.6], ids=["on time", "a little early"])
def test_a_model_call_cut_off_by_the_search_s_clock_is_that_limit(elapsed_s: float) -> None:
    clock = Clock()

    def hang(request: LlmRequest) -> FakeTurn:
        if len(backend.calls) == 1:
            return tool_use_turn("search_listings", search())
        clock.at = elapsed_s
        return error_turn(LlmTimeoutError("the call timed out"))

    backend = FakeBackend(router=hang)

    update = run(backend, FakeListings(search_candidates=[candidate(1)]), clock=clock)

    assert update["stop_reason"] == "timeout"
    assert [found.id for found in update["candidates"]] == [1]


def test_a_model_call_that_hangs_with_time_to_spare_is_a_failure() -> None:
    backend = FakeBackend([error_turn(LlmTimeoutError("the call timed out"))])

    with pytest.raises(LlmTimeoutError):
        run(backend, clock=Clock(at=20.0))


def timed_out_search() -> RetrievalError:
    error = RetrievalError('the search for "Sarah\'s cosy flat" failed at branch 2 of 3')
    error.__cause__ = psycopg.errors.QueryCanceled("canceling statement due to statement timeout")
    return error


def cancelled_at(elapsed_s: float) -> tuple[FakeBackend, FakeListings, Clock]:
    """A run whose first search answers and whose second is cancelled at ``elapsed_s``."""
    clock = Clock()

    class SecondIsCancelled(FakeListings):
        def search(self, *args: Any, **kwargs: Any) -> Any:
            if self.searches:
                clock.at = elapsed_s
                raise timed_out_search()
            return super().search(*args, **kwargs)

    backend = FakeBackend(
        [
            tool_use_turn("search_listings", search()),
            tool_use_turn("search_listings", search("Sarah's cosy flat", max_price=185)),
        ]
    )
    return backend, SecondIsCancelled(search_candidates=[candidate(1)]), clock


@pytest.mark.parametrize("elapsed_s", [40.2, 38.6], ids=["on time", "early, by a clock jump"])
def test_a_search_the_clock_cut_off_ends_the_run_with_what_came_before(elapsed_s: float) -> None:
    """Postgres times a statement on the wall clock, which can jump ahead of ours."""
    backend, listings, clock = cancelled_at(elapsed_s)

    update = run(backend, listings, clock=clock)

    assert update["stop_reason"] == "timeout"
    assert [found.id for found in update["candidates"]] == [1]
    assert len(update["attempts"]) == 1


@pytest.mark.parametrize("elapsed_s", [0.5, 37.0])
def test_a_statement_cancelled_with_time_to_spare_is_a_failure(elapsed_s: float) -> None:
    """An operator cancelled it. Called a timeout, that would hide it."""
    backend, listings, clock = cancelled_at(elapsed_s)

    with pytest.raises(RetrievalError):
        run(backend, listings, clock=clock)


def test_the_log_of_a_timeout_names_the_tool_and_nothing_the_agent_wrote(
    caplog: pytest.LogCaptureFixture,
) -> None:
    backend, listings, clock = cancelled_at(40.0)

    run(backend, listings, clock=clock)

    assert "ran out of time during search_listings (RetrievalError)" in caplog.text
    assert "Sarah" not in caplog.text
    assert "branch 2 of 3" not in caplog.text


def test_the_log_of_a_refusal_leaves_out_the_api_s_account_of_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    refusal = LlmRefusalError("declined: it mentions Sarah's cosy flat", category="cyber")

    update = run(FakeBackend([error_turn(refusal)]))

    assert update["stop_reason"] == "error"
    assert "refused (cyber)" in caplog.text
    assert "Sarah" not in caplog.text


# --- An identical call is not run twice -----------------------------------------------


def test_a_repeated_call_is_answered_from_the_first_and_recorded() -> None:
    """However it is written: order, a duplicate and a spelled-out null are not differences."""
    again = {
        "min_accommodates": 2,
        "semantic_query": "  quiet flat ",
        "max_price": 150,
        "neighbourhoods": ["Hackney", "Hackney"],
        "min_bedrooms": None,
        "limit": 10,
    }
    backend = FakeBackend(
        [
            tool_use_turn("search_listings", search()),
            tool_use_turn("search_listings", again),
            text_turn(CLOSING),
        ]
    )
    listings = FakeListings(search_candidates=[candidate(1)])

    update = run(backend, listings)

    assert len(listings.searches) == 1
    assert len(update["attempts"]) == 1
    first, second = update["tool_calls"]
    assert (first.repeated, second.repeated) == (False, True)
    assert second.arguments == first.arguments
    assert second.result == first.result
    (answer,) = results_sent(backend.calls[1])
    (repeated_answer,) = results_sent(backend.calls[2])
    assert repeated_answer.content == answer.content


def test_a_model_stuck_on_one_call_still_runs_out_of_calls() -> None:
    backend = endless(lambda turn: tool_use_turn("count_matches", ASKED))
    listings = FakeListings(reads=counts(1))

    update = run(backend, listings)

    assert update["stop_reason"] == "tool_budget"
    assert len(listings.transactions) == 1
    assert [call.repeated for call in update["tool_calls"]] == [False] + [True] * 9


def test_a_zero_bound_is_not_the_same_call_as_no_bound() -> None:
    backend = FakeBackend(
        [
            tool_use_turn("count_matches", ASKED),
            tool_use_turn("count_matches", count(min_bedrooms=0)),
            text_turn(CLOSING),
        ]
    )
    listings = FakeListings(reads=counts(2))

    update = run(backend, listings)

    assert len(listings.transactions) == 2
    assert not any(call.repeated for call in update["tool_calls"])


@pytest.mark.parametrize(
    "refused",
    [count(max_price="cheap"), count(neighbourhoods=["Atlantis"])],
    ids=["does not fit the schema", "a name the database does not hold"],
)
def test_a_repeated_mistake_is_recorded_as_a_repeat_too(refused: dict[str, Any]) -> None:
    backend = FakeBackend(
        [
            tool_use_turn("count_matches", refused),
            tool_use_turn("count_matches", dict(reversed(refused.items()))),
            text_turn(CLOSING),
        ]
    )

    update = run(backend)

    assert [call.repeated for call in update["tool_calls"]] == [False, True]
    assert update["tool_calls"][0].error == update["tool_calls"][1].error


# --- A call the tool refuses ------------------------------------------------------------


def test_a_mistake_goes_back_to_the_model_which_can_correct_it() -> None:
    backend = FakeBackend(
        [
            tool_use_turn("search_listings", search(neighbourhoods=["Hackny"])),
            tool_use_turn("search_listings", search()),
            text_turn(CLOSING),
        ]
    )
    listings = FakeListings(search_candidates=[candidate(1)])

    update = run(backend, listings)

    (refusal,) = results_sent(backend.calls[1])
    assert refusal.is_error
    assert json.loads(refusal.content)["error"]["code"] == "unknown_name"
    assert "Hackney" in refusal.content  # the closest real name, to correct it with
    refused, ran = update["tool_calls"]
    assert refused.error == ToolRefusal("unknown_name", ("neighbourhoods",))
    assert (refused.arguments, refused.result) == (None, None)
    assert ran.error is None
    assert update["stop_reason"] == "finished"


def test_a_broken_character_goes_back_as_a_mistake_and_the_run_carries_on() -> None:
    """The tool refuses it. The turn that sent it still has to be sent back."""
    backend = FakeBackend(
        [
            tool_use_turn("search_listings", search("quiet \ud83d flat")),
            tool_use_turn("search_listings", search()),
            text_turn(CLOSING),
        ]
    )

    update = run(backend, FakeListings(search_candidates=[candidate(1)]))

    assert update["stop_reason"] == "finished"
    assert update["tool_calls"][0].error == ToolRefusal("invalid_argument", ("semantic_query",))
    for request in backend.calls:
        json.dumps(to_create_params(request), ensure_ascii=False).encode("utf-8")


def test_mistakes_count_against_the_budget() -> None:
    backend = endless(lambda turn: tool_use_turn("count_matches", {"max_price": -turn}))

    update = run(backend)

    assert update["stop_reason"] == "tool_budget"
    assert len(update["tool_calls"]) == 10
    assert {call.error.code for call in update["tool_calls"] if call.error} == {"invalid_argument"}


@pytest.mark.parametrize("lowered", [count(min_accommodates=1), {"max_price": 150}])
def test_the_group_size_cannot_be_talked_down(lowered: dict[str, Any]) -> None:
    listings = FakeListings()
    backend = FakeBackend([tool_use_turn("count_matches", lowered), text_turn(CLOSING)])

    update = run(backend, listings)

    assert not listings.touched
    assert update["tool_calls"][0].error == ToolRefusal("guest_floor", ("min_accommodates",))


@pytest.mark.parametrize("loosened", [{"max_minimum_nights": 30}, {}])
def test_the_length_of_the_stay_is_held_when_the_model_loosens_it(
    loosened: dict[str, Any],
) -> None:
    asked = replace(PARSED, filters=Filters(max_minimum_nights=14, stay_nights=14))
    listings = FakeListings(search_candidates=[candidate(1)])
    arguments = {"semantic_query": "quiet flat", **loosened}
    backend = FakeBackend([tool_use_turn("search_listings", arguments), text_turn(CLOSING)])

    update = run(backend, listings, parsed=asked)

    ((used, _, _),) = listings.searches
    assert used.max_minimum_nights == loosened.get("max_minimum_nights")
    assert used.stay_nights == 14
    assert update["unmet_filters"] == ("max_minimum_nights",)


def test_the_model_is_told_who_a_length_of_stay_left_out() -> None:
    """The tools say that a filter it leaves out is unconstrained, and this one never is."""
    asked = replace(PARSED, filters=Filters(max_minimum_nights=14, stay_nights=14))
    calls = (
        ("search_listings", {"semantic_query": "quiet flat"}),
        ("count_matches", {}),
        ("field_stats", {"field": "price"}),
        ("get_reviews", {"listing_id": 1}),
    )

    def told(parsed: ParseResult) -> list[str | None]:
        reads: list[Any] = [*counts(1), [(5, 4, 90.0, 120.0, 180.0)], [(0,)], []]
        listings = FakeListings(search_candidates=[candidate(1)], reads=reads)
        backend = FakeBackend([calls_turn(*calls), text_turn(CLOSING)])
        run(backend, listings, parsed=parsed)
        return [json.loads(it.content).get("left_out") for it in results_sent(backend.calls[1])]

    assert told(asked) == ["places whose longest stay, in nights, is under 14"] * 3 + [None]
    assert told(replace(PARSED, filters=Filters())) == [None] * 4


def test_a_tool_that_does_not_exist_is_a_mistake_not_a_crash() -> None:
    backend = FakeBackend([tool_use_turn("relax", {}), text_turn(CLOSING)])

    update = run(backend)

    assert update["tool_calls"][0].error == ToolRefusal("unknown_tool", ())
    assert update["stop_reason"] == "finished"


# --- A turn that cannot be used, and a failure -------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        empty_turn(),
        refusal_turn(category="general_harms"),
        FakeTurn(content=(ThinkingBlock("", "sig"),)),
        FakeTurn(content=(ThinkingBlock("", "sig"),), stop_reason="max_tokens"),
        FakeTurn(content=(TextBlock("I searched for"),), stop_reason="max_tokens"),
        FakeTurn(
            content=(ToolUseBlock("", "search_listings", {"semantic_query": "a qu"}),),
            stop_reason="max_tokens",
        ),
        FakeTurn(content=(TextBlock("Let me search."),), stop_reason="tool_use"),
    ],
    ids=[
        "nothing at all",
        "a refusal",
        "only thinking",
        "cut short while thinking",
        "cut short mid-sentence",
        "cut short mid-call",
        "a tool turn with no tool",
    ],
)
def test_a_turn_that_cannot_be_used_ends_the_run_as_an_error(bad: FakeTurn) -> None:
    backend = FakeBackend([tool_use_turn("search_listings", search()), bad])
    listings = FakeListings(search_candidates=[candidate(1)])
    usage = UsageAccumulator()

    update = run(backend, listings, usage=usage)

    assert update["stop_reason"] == "error"
    assert update["explanation"] is None  # half a sentence is not an explanation
    assert [found.id for found in update["candidates"]] == [1]
    assert len(listings.searches) == 1
    assert usage.call_count == 2  # it was billed, so it is counted


def test_an_api_failure_raises() -> None:
    """Ending the run quietly would report a broken connection as a finished search."""
    backend = FakeBackend(
        [
            tool_use_turn("count_matches", ASKED),
            error_turn(LlmApiError("overloaded", retryable=True, status_code=529)),
        ]
    )

    with pytest.raises(LlmApiError, match="overloaded"):
        run(backend, FakeListings(reads=counts(1)))


def test_a_database_failure_raises_and_never_reaches_the_model() -> None:
    """Told "no listings", it would start loosening filters to fix a dead connection."""
    backend = FakeBackend([tool_use_turn("search_listings", search())])
    listings = FakeListings(search_error=RetrievalError("the search failed at branch 1 of 1"))

    with pytest.raises(RetrievalError, match="branch 1 of 1"):
        run(backend, listings)
    assert len(backend.calls) == 1


# --- What could not be satisfied, however the run ended ---------------------------------


def test_a_run_that_found_nothing_met_nothing() -> None:
    backend = endless(lambda turn: tool_use_turn("count_matches", count(max_price=100 + turn)))

    update = run(backend, FakeListings(reads=counts(10)))

    assert update["candidates"] == ()
    assert update["unmet_filters"] == ("neighbourhoods", "max_price", "min_accommodates")


# --- What the model is sent ---------------------------------------------------------------


def opening(request: LlmRequest) -> str:
    (message,) = request.messages
    (block,) = message.content
    assert isinstance(block, TextBlock)
    return block.text


def test_two_queries_share_everything_before_the_question() -> None:
    shared = services(FakeBackend(), FakeListings())
    other = replace(PARSED, filters=Filters(min_rating=4.5), semantic_query="a loft")

    first = build_request(QUERY, PARSED, services=shared)
    second = build_request("a loft for a week", other, services=shared)

    assert replace(first, messages=()) == replace(second, messages=())
    assert first.tools is second.tools  # built once for the process
    assert opening(first) != opening(second)
    assert QUERY not in first.system


def test_the_question_carries_what_parse_understood_in_the_tools_own_words() -> None:
    text = opening(build_request(QUERY, PARSED, services=services(FakeBackend(), FakeListings())))

    assert QUERY in text
    assert json.dumps(ASKED) in text
    assert "Semantic query: quiet flat" in text
    assert "- with wifi (Scout has no filter for wifi)" in text


def test_the_filters_it_is_given_are_a_call_it_can_make() -> None:
    """Copied straight into a tool they must run, or the first call is always refused."""
    text = opening(build_request(QUERY, PARSED, services=services(FakeBackend(), FakeListings())))
    given = json.loads(next(line for line in text.splitlines() if line.startswith("{")))
    backend = FakeBackend([tool_use_turn("count_matches", given), text_turn(CLOSING)])

    update = run(backend, FakeListings(reads=counts(1)))

    assert update["tool_calls"][0].arguments == ASKED


def test_every_tool_is_offered_in_the_registry_s_order() -> None:
    request = build_request(QUERY, PARSED, services=services(FakeBackend(), FakeListings()))

    assert [tool.name for tool in request.tools] == [tool.name for tool in TOOLS]


def test_the_model_is_told_the_limits_it_is_held_to() -> None:
    request = build_request(
        QUERY,
        PARSED,
        services=services(FakeBackend(), FakeListings(), max_tool_calls=7, max_searches=3),
    )

    assert "At most 7 tool calls" in request.system
    assert "at most 3 of them may be searches" in request.system


def test_the_model_is_told_that_clearing_a_filter_beats_zeroing_it() -> None:
    system = build_request(QUERY, PARSED, services=services(FakeBackend(), FakeListings())).system

    assert "Clearing a filter beats zeroing it." in system
    assert "min_bedrooms 0 still excludes every listing whose bedroom count is unknown" in system


@pytest.mark.parametrize(
    ("model", "effort"), [("claude-haiku-5-5", AGENT_EFFORT), ("claude-haiku-4-5", None)]
)
def test_an_effort_level_goes_only_to_a_model_that_takes_one(
    model: str, effort: str | None
) -> None:
    backend = FakeBackend([text_turn(CLOSING)])

    run(backend, model_agent=model)

    (request,) = backend.calls
    assert (request.model, request.effort) == (model, effort)
    assert request.max_tokens == AGENT_MAX_TOKENS


# --- As a node in a graph ------------------------------------------------------------------


def as_a_graph() -> Any:
    """Parse then the agent, which is how the agent mode will wire them."""
    graph = StateGraph(ScoutState, context_schema=RunContext)
    graph.add_node("parse", parse_node)
    graph.add_node("agent", agent_node)
    graph.add_edge(START, "parse")
    graph.add_edge("parse", "agent")
    graph.add_edge("agent", END)
    return graph.compile()


PARSE_BODY = {**ASKED, "semantic_query": "quiet flat", "unsupported_constraints": []}


def test_the_node_writes_a_finished_run_to_the_state() -> None:
    backend = FakeBackend(
        [
            json_turn(PARSE_BODY),
            tool_use_turn("search_listings", search()),
            text_turn(CLOSING),
        ]
    )
    shared = services(backend, FakeListings(search_candidates=[candidate(1)]))
    usage = UsageAccumulator()

    final = as_a_graph().invoke({"query": QUERY}, context=RunContext(services=shared, usage=usage))

    assert final["stop_reason"] == "finished"
    assert final["explanation"] == CLOSING
    assert final["unmet_filters"] == ()
    assert [found.id for found in final["candidates"]] == [1]
    assert len(final["attempts"]) == len(final["tool_calls"]) == 1
    assert [call.label for call in usage.calls] == ["parse", "agent", "agent"]


def test_parse_is_held_to_the_same_clock() -> None:
    backend = FakeBackend([json_turn(PARSE_BODY), text_turn(CLOSING)])
    shared = services(backend, FakeListings())
    context = RunContext(services=shared, usage=UsageAccumulator())
    late = replace(context, started=context.started - 35.0)

    as_a_graph().invoke({"query": QUERY}, context=late)

    given = [request.timeout_s for request in backend.calls]
    assert len(given) == 2
    assert all(timeout_s is not None and 0 < timeout_s <= 10.0 for timeout_s in given)


def test_the_node_s_clock_starts_before_parse() -> None:
    """The limit is the query's. A run that began 40 seconds ago may not search."""
    backend = FakeBackend([json_turn(PARSE_BODY)])
    shared = services(backend, FakeListings())
    context = RunContext(services=shared, usage=UsageAccumulator())
    late = replace(context, started=context.started - 40.0)

    final = as_a_graph().invoke({"query": QUERY}, context=late)

    assert final["stop_reason"] == "timeout"
    assert [request.model for request in backend.calls] == [SETTINGS.model_parse]
