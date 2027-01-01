"""The fixed path, run end to end on a corpus of made-up listings held in memory.

The corpus answers a search and a count from the same list, so "thin", "opens up
the most" and "nothing matches" are facts about listings rather than canned
replies. Everything goes through the real tools and a real LangGraph loop. The
one thing replaced is the SQL a count runs, which
`tests/integration/test_fixed_mode.py` covers.

No model is scripted, so any call to one fails the test that made it.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any

import psycopg
import pytest
from langgraph.graph import END, START, StateGraph

from scout.config import Settings
from scout.graph import fixed
from scout.graph.fixed import (
    FixedState,
    check_node,
    database_queries,
    next_step,
    search_node,
    without_relaxing,
)
from scout.graph.parse import ParseResult
from scout.graph.relaxation import moves
from scout.graph.state import RunContext, RunResult, Services, ToolCall, is_thin
from scout.graph.trace import (
    LookupNames,
    redact_for_posting,
    render_trace,
    run_to_json,
    tool_arguments,
)
from scout.llm.fake_backend import FakeBackend
from scout.llm.usage import UsageAccumulator
from scout.retrieval.filters import Filters, NearFilter
from scout.retrieval.search import BranchRun, Candidate, Lookups, RetrievalError, SearchResult
from scout.tools import counts
from scout.tools.counts import CountResult
from scout.tools.search import MAX_SEARCH_LIMIT
from tests.unit.tool_fakes import (
    LOOKUPS,
    NO_ANSWER,
    NO_TIME,
    VOCABULARY,
    FakeListings,
    candidate,
    search_result,
)

NAMES = LookupNames.from_grounding(VOCABULARY)
SEMANTIC_QUERY = "a quiet place to work"
WORKSPACE = "Dedicated workspace"
HACKNEY, CAMDEN = 1, 3

#: Every constraint the rules could loosen, on a request nothing can meet.
IMPOSSIBLE = Filters(
    neighbourhood_ids=(HACKNEY,),
    room_type_ids=(1,),
    property_type_ids=(2,),
    min_price=20.0,
    max_price=40.0,
    min_accommodates=4,
    min_bedrooms=3,
    min_beds=4,
    min_bathrooms=2.0,
    max_minimum_nights=2,
    stay_nights=2,
    min_rating=4.9,
    min_location_score=4.9,
    min_reviews=100,
    instant_bookable=True,
    host_is_superhost=True,
    amenities=("Elevator", "Pets allowed"),
)


def settings(**overrides: Any) -> Settings:
    """The shipped defaults, whatever the shell exports."""
    pinned = (
        "ef_search",
        "candidate_pool",
        "query_timeout_s",
        "answer_timeout_s",
        "thin_result_threshold",
        "max_relaxations",
    )
    defaults = {name: Settings.model_fields[name].default for name in pinned}
    return Settings(_env_file=None, **{**defaults, **overrides})  # type: ignore[call-arg]


def time_to_search(seconds: float, **overrides: Any) -> Settings:
    """Settings that stop the searching ``seconds`` in, with time after it for an answer."""
    return settings(query_timeout_s=seconds + 20.0, answer_timeout_s=20.0, **overrides)


@dataclass
class Clock:
    """How long the query has been running. It moves only when something takes time."""

    at: float = 0.0


@dataclass(frozen=True)
class ClockedContext(RunContext):
    """The run's context, on the test's clock instead of the machine's."""

    clock: Clock = field(default_factory=Clock)

    def elapsed_s(self) -> float:
        return self.clock.at


def cancelled() -> RetrievalError:
    """What a tool raises when the server cancels its statement."""
    error = RetrievalError(f"the search for {SEMANTIC_QUERY!r} failed at branch 1 of 1")
    error.__cause__ = psycopg.errors.QueryCanceled("canceling statement due to statement timeout")
    return error


@dataclass
class Corpus:
    """A `ListingSource` over a function from filters to the listings that match."""

    matching: Callable[[Filters], Sequence[Candidate]]
    #: How long each search and each count takes.
    call_s: float = 0.0
    #: Which call the server cancels, from 1, and the time on the clock when it does.
    cancels: tuple[int, float] | None = None
    clock: Clock = field(default_factory=Clock)
    deadlines: list[Callable[[], float]] = field(default_factory=list)
    calls: int = 0
    searched: list[Filters] = field(default_factory=list)
    counted: list[Filters] = field(default_factory=list)
    limits: list[int | None] = field(default_factory=list)

    @property
    def lookups(self) -> Lookups:
        return LOOKUPS

    def search(
        self, filters: Filters, semantic_query: str, *, limit: int | None = None
    ) -> SearchResult:
        assert semantic_query == SEMANTIC_QUERY
        assert limit is not None
        self._take_time()
        self.searched.append(filters)
        self.limits.append(limit)
        ranked = sorted(self.matching(filters), key=lambda c: c.distance)
        areas = filters.neighbourhood_ids
        found = search_result(
            filters,
            ranked[:limit],
            semantic_query=semantic_query,
            limit=limit,
            ef_search=100 if len(areas) > 1 else None,
        )
        # One branch per neighbourhood asked for, as a search with Brindle's index fans out.
        branches = tuple(
            BranchRun({"neighbourhood_ids": area}, rows=0, latency_ms=1.0, from_index=True)
            for area in areas
        )
        if len(areas) < 2:
            return found
        return replace(found, attempt=replace(found.attempt, branches=branches))

    @contextmanager
    def read_transaction(self) -> Iterator[Any]:
        raise AssertionError("a count is answered from the corpus, not from SQL")
        yield

    def with_deadline(self, remaining_s: Callable[[], float]) -> Corpus:
        self.deadlines.append(remaining_s)
        return self

    def _take_time(self) -> None:
        self.calls += 1
        if self.cancels is not None and self.calls == self.cancels[0]:
            self.clock.at = self.cancels[1]
            raise cancelled()
        self.clock.at += self.call_s

    def count(self, filters: Filters) -> CountResult:
        self._take_time()
        self.counted.append(filters)
        return CountResult(
            filters=filters, count=len(self.matching(filters)), null_excluding_columns=()
        )


@pytest.fixture(autouse=True)
def count_from_the_corpus(monkeypatch: pytest.MonkeyPatch) -> None:
    """`count_matches` runs whole, except for its one SQL statement."""
    real = counts.count_listings

    def count(filters: Filters, listings: Any) -> CountResult:
        return listings.count(filters) if isinstance(listings, Corpus) else real(filters, listings)

    monkeypatch.setattr(counts, "count_listings", count)


def run(
    filters: Filters,
    listings: Any,
    config: Settings | None = None,
    *,
    semantic_query: str = SEMANTIC_QUERY,
    parse_s: float = 0.0,
) -> FixedState:
    """The path as the graph wires it, after a parse that took ``parse_s`` seconds.

    The recursion limit is exactly what `max_relaxations` permits: a step for
    the parse, a search and a check for each search allowed, and the one more
    LangGraph wants in hand to finish. A loop that ran on would raise.
    """
    config = config if config is not None else settings()
    parsed = ParseResult(
        filters=filters,
        semantic_query=semantic_query,
        unsupported_constraints=(),
        ungrounded=(),
    )
    clock = listings.clock if isinstance(listings, Corpus) else Clock()

    def parse(state: FixedState) -> dict[str, Any]:
        clock.at += parse_s
        return {"parsed": parsed, "parse_ms": parse_s * 1000}

    graph = StateGraph(FixedState, context_schema=ClockedContext)
    graph.add_node("parse", parse)
    graph.add_node("retrieve", search_node)
    graph.add_node("check", check_node)
    graph.add_edge(START, "parse")
    graph.add_edge("parse", "retrieve")
    graph.add_edge("retrieve", "check")
    graph.add_conditional_edges("check", next_step, {"relax": "retrieve", "answer": END})
    usage = UsageAccumulator()
    services = Services(
        settings=config, backend=FakeBackend([]), grounding=VOCABULARY, retriever=listings
    )
    final = graph.compile().invoke(
        {"query": "anything"},
        context=ClockedContext(services=services, usage=usage, clock=clock),
        config={"recursion_limit": 2 + 2 * (config.max_relaxations + 1)},
    )
    assert usage.call_count == 0
    return final  # type: ignore[return-value]


def recorded(final: FixedState) -> RunResult:
    """The state as `run_query` hands it on."""
    return RunResult(
        query="anything",
        mode="fixed",
        parsed=final["parsed"],
        candidates=final["candidates"],
        attempts=tuple(final["attempts"]),
        tool_calls=tuple(final["tool_calls"]),
        relaxations=tuple(final["relaxations"]),
        stop_reason=final["stop_reason"] or "error",
        explanation=final["explanation"],
        unmet_filters=final["unmet_filters"],
        answer=NO_ANSWER,
        answer_times=NO_TIME,
        thin_threshold=5,
        usage=UsageAccumulator(),
        parse_ms=final["parse_ms"],
        elapsed_ms=2.0,
    )


def listings_up_to(prices: Sequence[float]) -> Callable[[Filters], list[Candidate]]:
    """A corpus where only the price ceiling matters."""
    stock = [candidate(i, 0.01 * i, price_gbp=price) for i, price in enumerate(prices, start=1)]

    def matching(filters: Filters) -> list[Candidate]:
        ceiling = filters.max_price
        return [c for c in stock if ceiling is None or (c.price_gbp or 0) <= ceiling]

    return matching


def nothing(filters: Filters) -> list[Candidate]:
    return []


# --- Enough, first time ---------------------------------------------------------------


def test_a_search_that_finds_enough_ends_the_run() -> None:
    corpus = Corpus(listings_up_to([50.0] * 5))

    final = run(Filters(max_price=60), corpus)

    assert corpus.searched == [Filters(max_price=60)]
    assert corpus.counted == []
    assert final["stop_reason"] == "finished"
    assert [c.id for c in final["candidates"]] == [1, 2, 3, 4, 5]
    assert final["relaxations"] == []
    assert final["explanation"] == "Found 5 listings in 1 search. Every filter was held as asked."
    assert final["unmet_filters"] == ()
    assert (
        "Stopped:     the last search found enough, meaning 5 or more (finished)"
        in render_trace(recorded(final), NAMES)
    )


@pytest.mark.parametrize(
    ("rows", "limit", "thin"),
    [(4, 20, True), (5, 20, False), (0, 20, True), (3, 3, False), (2, 3, True)],
)
def test_thin_is_under_the_threshold_unless_the_search_was_full(
    rows: int, limit: int, thin: bool
) -> None:
    found = search_result(Filters(), [candidate(i) for i in range(rows)], limit=limit)

    assert is_thin(found.attempt, threshold=5) is thin


# --- Thin, so one filter is loosened ------------------------------------------------------


def test_a_thin_search_loosens_a_filter_and_says_what_changed() -> None:
    corpus = Corpus(listings_up_to([95.0, 105.0, 110.0, 112.0, 114.0, 200.0]))

    final = run(Filters(max_price=100, min_accommodates=2), corpus)

    assert corpus.searched == [
        Filters(max_price=100, min_accommodates=2),
        Filters(max_price=115, min_accommodates=2),
    ]
    (step,) = final["relaxations"]
    assert step.filters == corpus.searched[1]
    assert (step.matches_before, step.matches_after) == (1, 5)
    assert step.reason == (
        "raised max_price from £100 to £115 (matching listings: 1 before, 5 after)"
    )
    assert final["stop_reason"] == "finished"
    assert final["explanation"] == (
        "Found 5 listings in 2 searches. To find more, it raised max_price from £100 to £115."
    )
    assert final["unmet_filters"] == ("max_price",)


def test_the_filter_that_opens_up_the_most_is_the_one_loosened() -> None:
    def matching(filters: Filters) -> list[Candidate]:
        rows = 2 + 3 * ((filters.min_rating or 0) < 4.7) + 10 * (not filters.amenities)
        return [candidate(i) for i in range(1, rows + 1)]

    final = run(Filters(min_rating=4.7, amenities=(WORKSPACE,)), Corpus(matching))

    (step,) = final["relaxations"]
    assert step.reason == (
        "dropped amenities [Dedicated workspace] (matching listings: 2 before, 12 after)"
    )


def test_each_relaxation_records_the_counts_either_side_of_it() -> None:
    """Every round, not only the first: a later round starts from the last one's count."""
    corpus = Corpus(listings_up_to([110.0, 130.0, 150.0, 170.0, 190.0]))

    final = run(
        Filters(max_price=100, min_rating=4.9, min_reviews=50),
        corpus,
        settings(max_relaxations=5, thin_result_threshold=10),
    )

    recorded = [(step.matches_before, step.matches_after) for step in final["relaxations"]]
    assert recorded == [(0, 1), (1, 1), (1, 2), (2, 2), (2, 3)]
    matching = [len(corpus.matching(filters)) for filters in corpus.searched]
    assert recorded == list(pairwise(matching))


def test_the_area_goes_if_the_price_was_moved_last_time() -> None:
    """The cost of never loosening one constraint twice running, pinned so the
    documentation of it stays true: a second price step would have been enough."""
    hackney = [candidate(i, price_gbp=p) for i, p in enumerate((95, 110, 128, 129, 130), start=1)]
    elsewhere = [candidate(i, price_gbp=90) for i in range(50, 90)]

    def matching(filters: Filters) -> list[Candidate]:
        stock = hackney if filters.neighbourhood_ids else [*hackney, *elsewhere]
        return [c for c in stock if (c.price_gbp or 0) <= (filters.max_price or 0)]

    final = run(Filters(max_price=100, neighbourhood_ids=(HACKNEY,)), Corpus(matching))

    assert [step.relaxation.constraint for step in final["relaxations"]] == [
        "max_price",
        "neighbourhood_ids",
    ]


def test_every_reason_names_exactly_what_changed_between_two_searches() -> None:
    """The reason is read back against what was searched, field by field."""
    corpus = Corpus(nothing)

    final = run(IMPOSSIBLE, corpus, settings(max_relaxations=8))

    assert len(final["relaxations"]) == 8
    for step, (before, after) in zip(final["relaxations"], pairwise(corpus.searched), strict=True):
        assert step.filters == after
        old, new = (tool_arguments(filters, NAMES) for filters in (before, after))
        changed = [name for name in old if old[name] != new.get(name)]
        assert len(changed) == 1
        named = [name for name in tool_arguments(IMPOSSIBLE, NAMES) if name in step.reason]
        assert named == changed


def test_the_latest_search_decides_whether_to_go_on_not_everything_gathered() -> None:
    """Six listings gathered, but the last search itself returned only four."""
    ids_by_ceiling = {100.0: (1, 2), 115.0: (3, 4, 5, 6)}

    def matching(filters: Filters) -> list[Candidate]:
        return [candidate(i, 0.1 * i) for i in ids_by_ceiling[filters.max_price or 0]]

    final = run(Filters(max_price=100), Corpus(matching))

    assert len(final["candidates"]) == 6
    assert final["explanation"] == (
        "Found 6 listings in 2 searches. To find more, it raised max_price from £100 to £115. "
        "The last search returned only 4, and there is nothing else it may loosen."
    )


# --- What earlier searches found is kept ---------------------------------------------------


def test_a_listing_the_looser_search_misses_is_kept_and_one_it_repeats_appears_once() -> None:
    """The first search's match is far away, so twenty closer ones crowd it out."""
    met_as_asked = [candidate(1, 0.9), candidate(2, 0.15)]
    closer = [candidate(i, 0.01 * i) for i in range(3, 40)]

    def matching(filters: Filters) -> list[Candidate]:
        return met_as_asked if filters.max_price == 100 else [*met_as_asked, *closer]

    final = run(Filters(max_price=100), Corpus(matching))

    ids = [c.id for c in final["candidates"]]
    assert final["attempts"][-1].rows == MAX_SEARCH_LIMIT
    assert ids.count(1) == 1, "found by the first search only"
    assert ids.count(2) == 1, "found by both"
    assert len(ids) == MAX_SEARCH_LIMIT + 1
    assert [c.distance for c in final["candidates"]] == sorted(
        c.distance for c in final["candidates"]
    )


# --- The limits ------------------------------------------------------------------------------


@pytest.mark.parametrize("allowed", [1, 2, 3, 6])
def test_no_run_relaxes_more_than_max_relaxations_times(allowed: int) -> None:
    corpus = Corpus(nothing)

    final = run(IMPOSSIBLE, corpus, settings(max_relaxations=allowed))

    assert len(final["relaxations"]) == allowed
    assert len(corpus.searched) == allowed + 1
    assert final["stop_reason"] == "search_budget"
    assert final["explanation"].endswith(f"used every relaxation allowed ({allowed}).")


def test_the_same_constraint_is_never_loosened_twice_running() -> None:
    """Even when it is the only one that ever helps, as the price is here."""
    corpus = Corpus(listings_up_to([110.0, 130.0, 150.0, 170.0, 190.0]))

    final = run(
        Filters(max_price=100, min_rating=4.9, min_reviews=50),
        corpus,
        settings(max_relaxations=6, thin_result_threshold=10),
    )

    loosened = [step.relaxation.constraint for step in final["relaxations"]]
    assert len(loosened) == 6
    assert loosened.count("max_price") == 3, "every other turn, which is all it may have"
    assert all(a != b for a, b in pairwise(loosened))


def test_the_group_size_is_held_in_every_search_and_every_count() -> None:
    corpus = Corpus(nothing)

    run(IMPOSSIBLE, corpus, settings(max_relaxations=8))

    assert {filters.min_accommodates for filters in corpus.searched + corpus.counted} == {4}


def test_lengthening_the_stay_never_brings_back_a_place_that_does_not_take_it() -> None:
    corpus = Corpus(nothing)

    run(Filters(max_minimum_nights=14, stay_nights=14), corpus, settings(max_relaxations=1))

    asked_for = {(used.max_minimum_nights, used.stay_nights) for used in corpus.searched}
    assert asked_for == {(14, 14), (15, 14)}
    assert {used.stay_nights for used in corpus.counted} == {14}


@pytest.mark.parametrize("guests", [3, None])
def test_a_rule_that_loosened_the_group_size_would_be_refused_by_the_tool(
    guests: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The second guard: the rules cannot write it, and the tool would not run it."""
    monkeypatch.setattr(
        fixed,
        "apply",
        lambda move, filters: filters.model_copy(update={"min_accommodates": guests}),
    )
    corpus = Corpus(nothing)

    with pytest.raises(RetrievalError, match=r"guest_floor \(min_accommodates\)"):
        run(IMPOSSIBLE, corpus)
    assert len(corpus.searched) == 1


def test_running_out_of_filters_to_loosen_still_ends_with_an_answer() -> None:
    corpus = Corpus(nothing)

    final = run(Filters(max_price=100, min_accommodates=2), corpus)

    assert len(corpus.searched) == 2
    assert final["stop_reason"] == "finished"
    assert final["candidates"] == ()
    assert final["explanation"] == (
        "Found 0 listings in 2 searches. To find more, it raised max_price from £100 to £115. "
        "The last search returned only 0, and there is nothing else it may loosen."
    )


@pytest.mark.parametrize("allowed", [0, 3])
def test_a_request_with_nothing_to_loosen_was_not_stopped_by_the_budget(allowed: int) -> None:
    corpus = Corpus(nothing)

    final = run(Filters(min_accommodates=2), corpus, settings(max_relaxations=allowed))

    assert len(corpus.searched) == 1
    assert corpus.counted == []
    assert final["stop_reason"] == "finished"


def test_when_nothing_ever_matches_the_budget_ends_the_run() -> None:
    """Price and length of stay could take turns rising for ever. The filters do
    not run out here, so `max_relaxations` is what guarantees an end."""
    filters = Filters(max_price=100, max_minimum_nights=2)

    final = run(filters, Corpus(nothing), settings(max_relaxations=50))

    assert len(final["relaxations"]) == 50
    assert final["stop_reason"] == "search_budget"
    assert final["candidates"] == ()


def test_filters_that_run_out_before_the_budget_end_the_run_too() -> None:
    filters = IMPOSSIBLE.model_copy(update={"max_minimum_nights": None})

    final = run(filters, Corpus(nothing), settings(max_relaxations=200))

    assert len(final["relaxations"]) < 200
    assert final["stop_reason"] == "finished"
    assert "nothing else it may loosen" in final["explanation"]
    assert final["relaxations"][-1].filters.min_accommodates == 4


@pytest.mark.parametrize("found", [0, 2])
def test_a_run_that_finishes_thin_still_says_what_was_not_met(found: int) -> None:
    """`finished` is not "enough": the rules ran out, and the listings are not all as asked."""

    def matching(filters: Filters) -> list[Candidate]:
        return [candidate(i) for i in range(found)] if (filters.max_price or 0) > 100 else []

    final = run(Filters(max_price=100, min_accommodates=2), Corpus(matching))

    assert final["stop_reason"] == "finished"
    assert len(final["candidates"]) == found
    # With nothing found nothing was met. With two, only the price was moved.
    assert final["unmet_filters"] == (
        ("max_price",) if found else ("max_price", "min_accommodates")
    )


# --- The clock -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("timeout_s", "counted"), [(1.0, 0), (1.5, 1), (5.0, 4)], ids=["none", "one", "part-way"]
)
def test_a_query_out_of_time_stops_counting_and_searches_no_more(
    timeout_s: float, counted: int
) -> None:
    """Every call takes a second. Counts made before the clock ran out are recorded."""
    corpus = Corpus(nothing, call_s=1.0)

    final = run(IMPOSSIBLE, corpus, time_to_search(timeout_s))

    assert len(corpus.searched) == 1
    assert len(corpus.counted) == counted
    assert len(final["tool_calls"]) == 1 + counted
    assert final["relaxations"] == []
    assert final["stop_reason"] == "timeout"
    assert final["explanation"] == (
        "Found 0 listings in 1 search. Every filter was held as asked. "
        "The last search returned only 0, and the time allowed for searching ran out."
    )


def test_a_relaxation_there_was_no_time_to_search_with_is_not_claimed() -> None:
    """The last count uses up the clock: the move is recorded, the search never runs."""
    corpus = Corpus(listings_up_to([95.0]), call_s=1.0)

    final = run(Filters(max_price=100), corpus, time_to_search(3.0))

    assert len(corpus.counted) == 2, "both the counts there were to make"
    assert len(corpus.searched) == 1
    assert len(final["relaxations"]) == 1
    assert final["stop_reason"] == "timeout"
    assert [c.id for c in final["candidates"]] == [1]
    assert final["explanation"] == (
        "Found 1 listing in 1 search. Every filter was held as asked. "
        "The last search returned only 1, and the time allowed for searching ran out."
    )
    assert final["unmet_filters"] == ()

    result = recorded(final)
    assert result.relaxations_searched == 0
    assert [step["searched"] for step in run_to_json(result, NAMES)["relaxations"]] == [False]
    trace = " ".join(render_trace(result, NAMES).split())
    assert "loosened:" not in trace
    assert "time ran out before a search used it: raised max_price from £100 to £115" in trace


@pytest.mark.parametrize(
    ("parse_s", "searched", "counted"),
    [(60.0, 0, 0), (59.0, 1, 0), (57.0, 1, 2)],
    ids=["none left", "one second left", "three seconds left"],
)
def test_the_time_parse_took_is_on_the_same_clock(
    parse_s: float, searched: int, counted: int
) -> None:
    corpus = Corpus(nothing, call_s=1.0)

    final = run(IMPOSSIBLE, corpus, time_to_search(60.0), parse_s=parse_s)

    assert len(corpus.searched) == searched
    assert len(corpus.counted) == counted
    assert final["stop_reason"] == "timeout"


def test_a_run_with_no_time_to_search_ends_with_nothing_met() -> None:
    final = run(Filters(max_price=100), Corpus(nothing), parse_s=40.0)

    assert final["candidates"] == ()
    assert final["attempts"] == []
    assert final["stop_reason"] == "timeout"
    assert final["unmet_filters"] == ("max_price",)
    assert final["explanation"] == ("Nothing was searched: the time allowed for searching ran out.")


def test_every_call_is_held_to_the_time_the_query_has_left() -> None:
    corpus = Corpus(nothing, call_s=1.0)

    run(IMPOSSIBLE, corpus, time_to_search(60.0, max_relaxations=1), parse_s=5.0)

    assert len(corpus.deadlines) == corpus.calls == len(corpus.searched) + len(corpus.counted)
    assert {deadline() for deadline in corpus.deadlines} == {60.0 - 5.0 - corpus.calls}


#: The first search, a count part-way through a round, and the search after it.
FIRST_SEARCH, A_COUNT, SECOND_SEARCH = 1, 3, 4


@pytest.mark.parametrize("at", [40.2, 38.1], ids=["on time", "early, by a clock jump"])
@pytest.mark.parametrize(
    ("call", "found", "recorded"), [(FIRST_SEARCH, 0, 0), (A_COUNT, 1, 2), (SECOND_SEARCH, 1, 3)]
)
def test_a_call_the_clock_cut_off_ends_the_run_with_what_came_before(
    call: int, found: int, recorded: int, at: float, caplog: pytest.LogCaptureFixture
) -> None:
    corpus = Corpus(listings_up_to([95.0]), cancels=(call, at))

    final = run(Filters(max_price=100), corpus)

    assert final["stop_reason"] == "timeout"
    assert len(final["candidates"]) == len(final["attempts"]) == found
    assert len(final["tool_calls"]) == recorded
    assert corpus.calls == call, "nothing is tried after it"
    assert final["unmet_filters"] == (() if found else ("max_price",))
    tool = "count_matches" if call == A_COUNT else "search_listings"
    assert f"ran out of time during {tool} (RetrievalError)" in caplog.text
    assert SEMANTIC_QUERY not in caplog.text


@pytest.mark.parametrize("at", [0.5, 37.9])
@pytest.mark.parametrize("call", [FIRST_SEARCH, A_COUNT, SECOND_SEARCH])
def test_a_statement_cancelled_with_time_to_spare_is_a_failure(call: int, at: float) -> None:
    """An operator cancelled it. Called a timeout, that would hide it."""
    corpus = Corpus(listings_up_to([95.0]), cancels=(call, at))

    with pytest.raises(RetrievalError):
        run(Filters(max_price=100), corpus)
    assert corpus.calls == call


def test_a_database_that_fails_as_time_runs_out_is_still_a_failure() -> None:
    """Only a cancelled statement can be the clock. This one never answered."""
    listings = FakeListings(search_error=RetrievalError("the database is down"))

    with pytest.raises(RetrievalError, match="the database is down"):
        run(Filters(max_price=100), listings, parse_s=39.9)


def test_no_relax_searches_exactly_once() -> None:
    corpus = Corpus(nothing)
    config = settings(max_relaxations=3)

    final = run(IMPOSSIBLE, corpus, without_relaxing(config))

    assert corpus.searched == [IMPOSSIBLE]
    assert corpus.counted == []
    assert final["stop_reason"] == "search_budget"
    assert final["explanation"] == (
        "Found 0 listings in 1 search. Every filter was held as asked. "
        "The last search returned only 0, and relaxing is turned off."
    )
    assert config.max_relaxations == 3, "the shared settings are not edited"


# --- The same tools, limits and record as the agent's -----------------------------------------


def test_every_search_asks_for_the_most_the_search_tool_returns() -> None:
    corpus = Corpus(nothing)

    final = run(IMPOSSIBLE, corpus)

    assert corpus.limits == [MAX_SEARCH_LIMIT] * 4
    searches = [call for call in final["tool_calls"] if call.name == "search_listings"]
    assert [call.arguments and call.arguments["limit"] for call in searches] == corpus.limits


def test_by_default_both_modes_may_search_the_same_number_of_times() -> None:
    """The agent's search budget does not bind this path, so only the defaults make it so."""
    default = {name: field.default for name, field in Settings.model_fields.items()}

    assert default["max_searches"] == 1 + default["max_relaxations"]


def test_a_full_search_is_not_thin_however_small_the_pool() -> None:
    """Three rows asked for and three returned: loosening could not return more."""
    corpus = Corpus(listings_up_to([50.0] * 9))

    final = run(Filters(max_price=60), corpus, settings(candidate_pool=3))

    assert len(corpus.searched) == 1
    assert final["stop_reason"] == "finished"


def test_every_search_and_count_is_recorded_as_a_tool_call_no_model_asked_for() -> None:
    corpus = Corpus(nothing)

    final = run(IMPOSSIBLE, corpus)

    calls = final["tool_calls"]
    names = [call.name for call in calls]
    assert names.count("search_listings") == len(corpus.searched) == len(final["attempts"]) == 4
    assert names.count("count_matches") == len(corpus.counted)
    assert len(names) == len(corpus.searched) + len(corpus.counted)
    for call in calls:
        assert isinstance(call, ToolCall)
        assert (call.turn, call.repeated, call.error) == (None, False, None)
        assert call.result is not None
        assert call.arguments is not None


def test_each_filter_that_could_be_loosened_is_counted_once_a_round() -> None:
    corpus = Corpus(nothing)

    final = run(IMPOSSIBLE, corpus)

    rounds = [
        len(moves(filters, [step.relaxation for step in final["relaxations"][:used]]))
        for used, filters in enumerate(corpus.searched[:-1])
    ]
    # And one more, for what the request matches as it stands.
    assert len(corpus.counted) == 1 + sum(rounds)
    assert corpus.counted[0] == IMPOSSIBLE


def test_the_queries_a_run_made_are_read_from_its_record() -> None:
    corpus = Corpus(nothing)

    final = run(IMPOSSIBLE, corpus)

    made = database_queries(final["attempts"], final["tool_calls"])
    assert made == len(corpus.searched) + len(corpus.counted)


def test_a_search_of_several_areas_with_brindle_s_index_is_a_query_for_each() -> None:
    corpus = Corpus(nothing)

    final = run(Filters(neighbourhood_ids=(1, 2, 3), max_price=100), corpus)

    # Two searches of three areas, then, once the area was given up, two of one.
    assert [len(attempt.branches) for attempt in final["attempts"]] == [3, 3, 1, 1]
    assert len(corpus.counted) == 5
    assert database_queries(final["attempts"], final["tool_calls"]) == 8 + 5


def test_the_trace_and_the_json_take_a_fixed_run_as_they_are() -> None:
    final = run(
        Filters(max_price=100, amenities=(WORKSPACE,)),
        Corpus(listings_up_to([95.0, 105.0, 110.0, 112.0, 114.0])),
    )
    result = recorded(final)

    document = json.loads(json.dumps(run_to_json(result, NAMES)))
    assert document["stop_reason"] == "finished"
    assert {call["name"] for call in document["tool_calls"]} == {
        "search_listings",
        "count_matches",
    }
    # Nothing a fixed run records is dropped for being unclassified, search text apart.
    for kept, call in zip(
        redact_for_posting(document)["tool_calls"], document["tool_calls"], strict=True
    ):
        call["arguments"].pop("semantic_query", None)
        assert kept == call
    assert redact_for_posting(document)["relaxations"] == document["relaxations"]
    assert "search_listings  max_price £100 → £115" in render_trace(result, NAMES)


# --- A failure is never a thin result ----------------------------------------------------------


def test_a_search_that_fails_ends_the_run_and_loosens_nothing() -> None:
    listings = FakeListings(search_error=RetrievalError("the database is down"))

    with pytest.raises(RetrievalError, match="the database is down"):
        run(IMPOSSIBLE, listings)
    assert len(listings.searches) == 1
    assert listings.transactions == []


def test_a_count_that_fails_ends_the_run_and_loosens_nothing() -> None:
    listings = FakeListings(reads=[[(0,)], psycopg.OperationalError("connection lost")])

    with pytest.raises(RetrievalError, match="could not count"):
        run(IMPOSSIBLE, listings)
    assert len(listings.searches) == 1
    assert len(listings.transactions) == 2


def test_a_call_the_tool_refuses_ends_the_run_rather_than_searching_for_less() -> None:
    """Half a surrogate pair: Parse lets it through and the search tool will not."""
    corpus = Corpus(nothing)

    with pytest.raises(RetrievalError, match=r"invalid_argument \(semantic_query\)"):
        run(Filters(max_price=100), corpus, semantic_query="a flat \ud83d")
    assert corpus.searched == []


def test_a_radius_is_refused_rather_than_dropped() -> None:
    near = NearFilter(latitude=51.5, longitude=-0.1, radius_km=2.0)

    with pytest.raises(ValueError, match="near"):
        run(Filters(max_price=100, near=near), Corpus(nothing))


def test_arguments_are_named_and_leave_out_only_what_is_unconstrained() -> None:
    filters = Filters(neighbourhood_ids=(CAMDEN, HACKNEY), min_bedrooms=0, host_is_superhost=False)

    assert tool_arguments(filters, NAMES) == {
        "neighbourhoods": ["Hackney", "Camden"],
        "min_bedrooms": 0,
        "host_is_superhost": False,
    }
