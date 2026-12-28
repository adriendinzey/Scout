"""The Answer node: its reads, its one call, its clock, and how it ends whatever happens.

What the call sends and how its reply is held to that are `test_answer.py`'s. Here time
stands still unless a test moves it, so each limit is met exactly.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import psycopg
import pytest
from langgraph.runtime import Runtime

from scout.graph.answer import USAGE_LABEL, AnswerUpdate, answer_node
from scout.graph.parse import ParseResult
from scout.graph.state import RunContext, RunStopReason, Services
from scout.llm.backend import LlmApiError, LlmRequest, LlmTimeoutError, TextBlock
from scout.llm.fake_backend import (
    FakeBackend,
    FakeTurn,
    empty_turn,
    error_turn,
    json_turn,
    refusal_turn,
)
from scout.llm.pricing import UnknownModelError, Usage
from scout.llm.usage import UsageAccumulator
from scout.retrieval.filters import Filters
from scout.retrieval.search import Candidate, Measurement, RetrievalError
from tests.unit.tool_fakes import (
    SETTINGS,
    VOCABULARY,
    FakeListings,
    answer_turn,
    candidate,
    search_result,
    stored_listing,
)

ASKED = Filters(max_price=150)
PARSED = ParseResult(
    filters=ASKED, semantic_query="quiet flat", unsupported_constraints=(), ungrounded=()
)
FOUND = tuple(candidate(n) for n in (1, 2, 3, 4))


class Clock:
    """`time.perf_counter`, moved by hand."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(time, "perf_counter", clock)
    return clock


class Slow(FakeListings):
    """Takes time to rank, or for each of the two reads a listing needs."""

    def __init__(self, clock: Clock, *, rank_s: float = 0.0, read_s: float = 0.0) -> None:
        super().__init__()
        self.clock, self.rank_s, self.read_s = clock, rank_s, read_s

    def measure(self, *args: Any) -> Any:
        self.clock.now += self.rank_s
        return super().measure(*args)

    def read_transaction(self) -> Any:
        self.clock.now += self.read_s
        return super().read_transaction()


def answer(
    clock: Clock,
    backend: FakeBackend,
    listings: FakeListings | None = None,
    *,
    found: tuple[Candidate, ...] = FOUND,
    elapsed_s: float = 10.0,
    spent: Usage | None = None,
    parsed: ParseResult = PARSED,
    usage: UsageAccumulator | None = None,
    stop_reason: RunStopReason | None = "finished",
    **settings: Any,
) -> AnswerUpdate:
    """The node, reached ``elapsed_s`` into the query with ``spent`` already on the meter."""
    usage = usage if usage is not None else UsageAccumulator()
    if spent is not None:
        usage.record_usage("agent", "claude-haiku-5-5", spent)
    context = RunContext(
        services=Services(
            settings=SETTINGS.model_copy(update=settings),
            backend=backend,
            grounding=VOCABULARY,
            retriever=listings if listings is not None else FakeListings(),
        ),
        usage=usage,
        started=clock.now - elapsed_s,
    )
    return answer_node(
        {
            "query": "a quiet flat",
            "parsed": parsed,
            "candidates": found,
            "attempts": [search_result(parsed.filters, found, exact=True).attempt],
            "stop_reason": stop_reason,
        },
        Runtime(context=context),
    )


# --- What it does ----------------------------------------------------------------------


def test_it_ranks_what_was_found_against_the_request_and_shows_what_the_model_chose(
    clock: Clock,
) -> None:
    listings = FakeListings(
        measurements={
            n: Measurement(0.5 - n / 10, () if n != 4 else ("max_price",)) for n in (1, 2, 3, 4)
        }
    )
    usage = UsageAccumulator()

    update = answer(clock, FakeBackend([answer_turn(2, 1)]), listings, usage=usage)

    assert listings.measured == [([1, 2, 3, 4], ASKED, "quiet flat")]
    # Closest first among those that meet the request: 3, 2, 1, and then 4.
    shown = [item.listing.candidate.id for item in update["answer"].recommendations]
    assert shown == [2, 3]
    assert update["answer"].no_reasons is None
    assert [call.label for call in usage.calls] == [USAGE_LABEL] == ["answer"]


def test_the_amenities_asked_for_are_looked_up_for_the_listings_considered(clock: Clock) -> None:
    held = stored_listing(id=1, amenities=["Elevator"])
    listings = FakeListings(reads=[[(0,)], [], [held]])
    asked = ParseResult(
        filters=Filters(amenities=("Elevator",)),
        semantic_query="a flat",
        unsupported_constraints=(),
        ungrounded=(),
        suggested_amenities=("Dedicated workspace",),
    )

    update = answer(clock, FakeBackend([answer_turn()]), listings, found=FOUND[:1], parsed=asked)

    (item,) = update["answer"].recommendations
    assert (item.listed, item.not_listed) == (("Elevator",), ("Dedicated workspace",))


def test_each_part_is_timed(clock: Clock) -> None:
    def think(request: LlmRequest) -> FakeTurn:
        clock.now += 4.0
        return answer_turn()

    listings = Slow(clock, rank_s=0.5, read_s=0.125)
    times = answer(clock, FakeBackend(router=think), listings)["answer_times"]

    assert (times.rank_ms, times.reviews_ms, times.write_ms) == (500.0, 1000.0, 4000.0)
    assert times.total_ms == 5500.0


def test_nothing_found_asks_nobody_and_reads_nothing(clock: Clock) -> None:
    backend, listings = FakeBackend(), FakeListings()

    update = answer(clock, backend, listings, found=())

    assert update["answer"].recommendations == ()
    assert update["answer"].opening[0].startswith("None of the listings I can search")
    assert update["answer_times"].write_ms is None
    assert backend.calls == []
    assert not listings.touched


def test_listings_too_small_for_the_group_are_no_answer(clock: Clock) -> None:
    """The tools refuse a search that could find one, so this is the second lock."""
    small = FakeListings(
        measurements={n: Measurement(0.1, ("min_accommodates",)) for n in (1, 2, 3, 4)}
    )
    backend = FakeBackend()

    update = answer(clock, backend, small)

    assert update["answer"].recommendations == ()
    assert update["answer"].opening[0].startswith("None of the listings I can search meets")
    assert backend.calls == []


@pytest.mark.parametrize(
    ("stop_reason", "said"),
    [
        ("finished", None),
        ("timeout", "I ran out of time, so there may be better ones."),
        ("search_budget", "I had to stop searching early, so there may be better ones."),
        (None, "I had to stop searching early, so there may be better ones."),
    ],
)
def test_a_search_that_was_cut_short_never_reads_like_a_whole_one(
    clock: Clock, stop_reason: RunStopReason | None, said: str | None
) -> None:
    update = answer(clock, FakeBackend([answer_turn(1, 2, 3)]), stop_reason=stop_reason)
    budget = "I searched up to £150 a night."
    assert update["answer"].opening == ((budget,) if said is None else (budget, said))


# --- Its time ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("elapsed_s", "given_s"),
    [(10.0, 19.5), (40.0, 19.5), (42.0, 17.5), (54.5, 5.0)],
    ids=["a quick search", "one that used all its time", "one that ran over", "barely time"],
)
def test_the_model_is_given_what_is_left_of_the_answer_s_time(
    clock: Clock, elapsed_s: float, given_s: float
) -> None:
    """The search's clock has run out by 40 seconds. The answer's starts there."""
    backend = FakeBackend([answer_turn()])

    update = answer(clock, backend, elapsed_s=elapsed_s)

    assert [request.timeout_s for request in backend.calls] == [given_s]
    assert update["answer"].no_reasons is None


def test_the_reads_come_out_of_the_time_the_model_gets(clock: Clock) -> None:
    backend = FakeBackend([answer_turn()])
    answer(clock, backend, Slow(clock, rank_s=0.9, read_s=0.25))
    assert [request.timeout_s for request in backend.calls] == [pytest.approx(16.6)]


def test_the_model_is_not_asked_with_too_little_time_for_a_reply(clock: Clock) -> None:
    backend = FakeBackend()

    update = answer(clock, backend, elapsed_s=54.6)

    assert backend.calls == []
    assert update["answer"].no_reasons == "no_time"
    assert len(update["answer"].recommendations) == 3
    assert update["answer_times"].write_ms is None


@pytest.mark.parametrize(
    "elapsed_s", [40.0, 58.0, 63.0], ids=["on time", "nearly out of time", "after the query's end"]
)
def test_ranking_and_the_reviews_share_one_short_limit_however_late_it_is(
    clock: Clock, elapsed_s: float
) -> None:
    """A search can end late, and what it found is still ranked and shown."""
    listings = Slow(clock, rank_s=0.5, read_s=0.125)

    update = answer(clock, FakeBackend([answer_turn()]), listings, elapsed_s=elapsed_s)

    (remaining_s,) = listings.deadlines
    # Half a second to rank, and a quarter for each of four listings.
    assert remaining_s() == pytest.approx(3.0 - 1.5)
    assert update["answer"].recommendations
    assert update["answer"].no_reasons == (None if elapsed_s == 40.0 else "no_time")


@pytest.mark.parametrize(
    ("rank_s", "read_s"), [(3.0, 0.0), (0.1, 0.375)], ids=["ranking", "reviews"]
)
def test_reads_that_pass_their_limit_raise(clock: Clock, rank_s: float, read_s: float) -> None:
    """Even if they came back: whatever took so long, the answer has no time to spare."""
    backend = FakeBackend()
    with pytest.raises(RetrievalError, match="passed their limit of 3 s"):
        answer(clock, backend, Slow(clock, rank_s=rank_s, read_s=read_s))
    assert backend.calls == []


# --- When something goes wrong ------------------------------------------------------------


def failing(**kwargs: Any) -> FakeListings:
    return FakeListings(**kwargs)


@pytest.mark.parametrize(
    "listings",
    [
        failing(measurements=RetrievalError("the server went away")),
        failing(reads=[psycopg.OperationalError("the server went away")]),
        failing(reads=[[]]),
    ],
    ids=["ranking", "reviews", "a listing that is gone"],
)
def test_a_database_failure_raises_and_is_never_an_unranked_answer(
    clock: Clock, listings: FakeListings
) -> None:
    backend = FakeBackend()
    with pytest.raises(RetrievalError):
        answer(clock, backend, listings)
    assert backend.calls == []


def cut_short() -> FakeTurn:
    return replace(json_turn('{"first": {"evidence": ['), stop_reason="max_tokens")


@pytest.mark.parametrize(
    ("turn", "why", "billed"),
    [
        (error_turn(LlmTimeoutError("no answer in 14 s")), "timed_out", False),
        (error_turn(LlmApiError("overloaded", retryable=True)), "call_failed", False),
        (refusal_turn(), "refused", True),
        (cut_short(), "cut_short", True),
        (empty_turn(), "unreadable", True),
        (json_turn("not json"), "unreadable", True),
        (json_turn({"answer": "Listing 1."}), "unreadable", True),
    ],
    ids=["too slow", "API down", "refused", "cut short", "empty", "not JSON", "another shape"],
)
def test_a_call_that_gives_nothing_usable_still_ends_in_an_answer(
    clock: Clock, turn: FakeTurn, why: str, billed: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """The same listings and facts, no reasons, and why. What it cost is still counted."""
    usage = UsageAccumulator()

    update = answer(clock, FakeBackend([turn]), usage=usage)

    assert update["answer"].no_reasons == why
    assert [item.listing.candidate.id for item in update["answer"].recommendations] == [1, 2, 3]
    assert all(item.reason is None for item in update["answer"].recommendations)
    assert usage.call_count == billed
    assert "the model declined" not in caplog.text


def test_the_log_of_a_failed_call_says_how_it_failed_and_quotes_nothing(
    clock: Clock, caplog: pytest.LogCaptureFixture
) -> None:
    failure = LlmApiError("the request held a review", retryable=True, status_code=529)
    answer(clock, FakeBackend([error_turn(failure)]))
    assert "LlmApiError (status 529, retryable True)" in caplog.text
    assert "review" not in caplog.text


def test_what_was_finished_of_a_reply_cut_short_is_shown_and_all_of_it_is_priced(
    clock: Clock,
) -> None:
    usage = UsageAccumulator()

    (block,) = answer_turn(2, 1).content
    assert isinstance(block, TextBlock)
    turn = replace(json_turn(block.text[: block.text.index('"third"')]), stop_reason="max_tokens")

    update = answer(clock, FakeBackend([turn]), usage=usage)

    assert update["answer"].cut_short
    assert [item.listing.candidate.id for item in update["answer"].recommendations] == [2, 1]
    assert all(item.reason for item in update["answer"].recommendations)
    assert usage.call_count == 1


def test_a_query_that_reached_its_cost_ceiling_is_not_billed_for_an_answer_too(
    clock: Clock,
) -> None:
    backend, at_the_ceiling = FakeBackend(), Usage(output_tokens=200_000)  # $0.10

    update = answer(clock, backend, spent=at_the_ceiling)

    assert backend.calls == []
    assert update["answer"].no_reasons == "cost_ceiling"
    assert len(update["answer"].recommendations) == 3


def test_one_just_under_its_ceiling_is(clock: Clock) -> None:
    under = Usage(output_tokens=199_999)
    update = answer(clock, FakeBackend([answer_turn()]), spent=under)
    assert update["answer"].no_reasons is None


def test_a_model_with_no_rate_is_refused_before_it_is_asked(clock: Clock) -> None:
    backend = FakeBackend()
    with pytest.raises(UnknownModelError):
        answer(clock, backend, model_answer="claude-mystery-9")
    assert backend.calls == []


def test_a_bug_is_not_mistaken_for_a_failed_call(clock: Clock) -> None:
    def broken(request: LlmRequest) -> FakeTurn:
        raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        answer(clock, FakeBackend(router=broken))
