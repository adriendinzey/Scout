"""The search path's pure parts, and every refusal that fires before a query runs.

The merge decides the ranking every later stage sees, so it is asserted exactly:
order, tie-breaking, which copy of a duplicate survives, truncation. The rest
asserts that each way a search can go wrong *before* the database is reached --
a limit the index would silently cut short, a query the encoder cannot embed, a
vector of the wrong shape -- raises instead of producing a plausible empty
result. No database and no model: the pool and the encoder are stand-ins that
fail the test if they are touched when they should not be.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, NoReturn

import psycopg
import pytest
from psycopg_pool import PoolTimeout

from scout.config import Settings
from scout.graph.parse import ParseResult
from scout.graph.retrieve import retrieve
from scout.retrieval.filters import Filters
from scout.retrieval.search import (
    Attempt,
    Candidate,
    Lookups,
    RetrievalError,
    Retriever,
    SearchResult,
    _candidate,
    _require_brindle_index,
    merge_candidates,
)

DIMS = 4
SETTINGS = Settings(  # type: ignore[call-arg]
    _env_file=None, embedding_dims=DIMS, ef_search=100, candidate_pool=50
)
LOOKUPS = Lookups(
    indexed_amenities={"Pets allowed": "has_pets_allowed"},
    neighbourhoods={1: "Hackney", 2: "Islington"},
    room_types={1: "Entire home/apt"},
    property_types={1: "Entire rental unit"},
)
UNIT = [0.5, 0.5, 0.5, 0.5]


def candidate(listing_id: int, distance: float, **fields: Any) -> Candidate:
    base = Candidate(
        id=listing_id,
        source_listing_id=10_000 + listing_id,
        name=f"Listing {listing_id}",
        distance=distance,
        neighbourhood="Hackney",
        room_type="Entire home/apt",
        property_type="Entire rental unit",
        latitude=51.5,
        longitude=-0.1,
        price_gbp=120.0,
        accommodates=2,
        bedrooms=1,
        beds=1,
        bathrooms=1.0,
        minimum_nights=1,
        rating=4.8,
        location_score=4.9,
        number_of_reviews=12,
        instant_bookable=None,
        host_is_superhost=False,
    )
    return replace(base, **fields)


class FixedEncoder:
    """Returns one canned vector per text, and remembers what it was asked."""

    def __init__(self, vector: Sequence[float] = UNIT) -> None:
        self.vector = list(vector)
        self.calls: list[list[str]] = []

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        self.calls.append(list(texts))
        return [self.vector for _ in texts]


class FailingEncoder:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def encode(self, texts: Sequence[str]) -> NoReturn:
        raise self.error


class UntouchablePool:
    """A pool the test asserts is never drawn from."""

    def connection(self) -> NoReturn:
        raise AssertionError("the search reached the database when it should have refused first")


class DeadPool:
    """A pool whose every checkout fails the way an unreachable server does."""

    @contextmanager
    def connection(self) -> Iterator[NoReturn]:
        raise psycopg.OperationalError("connection to server at localhost failed: refused")
        yield  # pragma: no cover


def retriever(pool: object = None, encoder: object = None, **settings: Any) -> Retriever:
    return Retriever(
        pool if pool is not None else UntouchablePool(),  # type: ignore[arg-type]
        encoder if encoder is not None else FixedEncoder(),  # type: ignore[arg-type]
        settings=SETTINGS.model_copy(update=settings),
        lookups=LOOKUPS,
    )


# ------------------------------------------------------------------- merge --


def test_the_merge_ranks_every_branch_together_by_distance() -> None:
    merged = merge_candidates(
        [[candidate(1, 0.30), candidate(2, 0.50)], [candidate(3, 0.10), candidate(4, 0.40)]],
        limit=10,
    )
    assert [c.id for c in merged] == [3, 1, 4, 2]


def test_a_tie_on_distance_breaks_on_listing_id() -> None:
    """Otherwise two runs over the same rows can rank them differently, and an
    evaluation that cannot be repeated cannot be trusted."""
    first = merge_candidates([[candidate(9, 0.2), candidate(2, 0.2)], [candidate(5, 0.2)]], 10)
    second = merge_candidates([[candidate(5, 0.2)], [candidate(2, 0.2), candidate(9, 0.2)]], 10)
    assert [c.id for c in first] == [c.id for c in second] == [2, 5, 9]


def test_a_listing_two_branches_returned_is_kept_once_at_its_smallest_distance() -> None:
    merged = merge_candidates(
        [[candidate(7, 0.40, name="far copy")], [candidate(7, 0.25, name="near copy")]], 10
    )
    assert len(merged) == 1
    assert merged[0].distance == 0.25
    assert merged[0].name == "near copy"


def test_the_merge_keeps_at_most_the_limit_and_keeps_the_closest() -> None:
    branches = [
        [candidate(i, i / 100) for i in range(0, 40, 2)],
        [candidate(i, i / 100) for i in range(1, 40, 2)],
    ]
    merged = merge_candidates(branches, limit=5)
    assert [c.id for c in merged] == [0, 1, 2, 3, 4]


def test_merging_nothing_is_nothing() -> None:
    assert merge_candidates([], limit=5) == ()
    assert merge_candidates([[], []], limit=5) == ()


# ------------------------------------------------------------------ records --


def test_an_attempt_is_post_filtered_exactly_when_a_column_was() -> None:
    attempt = Attempt(
        filters=Filters(),
        semantic_query="quiet",
        limit=10,
        ef_search=100,
        branches=(),
        requested_branches=1,
        fanout_capped=False,
        post_filter_columns=(),
        null_excluding_columns=(),
        rows=0,
        cold=False,
        embed_ms=1.0,
        latency_ms=2.0,
    )
    assert not attempt.post_filtered
    assert replace(attempt, post_filter_columns=("amenities",)).post_filtered


def test_lookups_cannot_be_edited_under_the_searches_sharing_them() -> None:
    with pytest.raises(TypeError):
        LOOKUPS.neighbourhoods[3] = "Camden"  # type: ignore[index]


def row(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "id": 1,
        "source_listing_id": 10_001,
        "name": "Listing 1",
        "distance": 0.1,
        "neighbourhood_id": 2,
        "room_type_id": 1,
        "property_type_id": 1,
        "latitude": 51.5,
        "longitude": -0.1,
        "price_gbp": None,
        "accommodates": 2,
        "bedrooms": None,
        "beds": 1,
        "bathrooms": 1.0,
        "minimum_nights": 2,
        "rating": None,
        "location_score": None,
        "number_of_reviews": 0,
        "instant_bookable": None,
        "host_is_superhost": None,
    }
    return {**values, **overrides}


def test_a_row_becomes_a_candidate_with_names_not_lookup_ids() -> None:
    built = _candidate(row(), LOOKUPS)
    assert (built.neighbourhood, built.room_type, built.property_type) == (
        "Islington",
        "Entire home/apt",
        "Entire rental unit",
    )
    # Unpublished stays unpublished; it is not turned into a zero.
    assert built.price_gbp is None and built.rating is None and built.bedrooms is None


def test_float4_values_read_as_written_not_as_their_widened_binary() -> None:
    """A rating stored as 4.7 comes back from a float4 column as 4.69999981.
    Shown to a model or a person, it should say 4.7."""
    built = _candidate(
        row(
            price_gbp=119.98999786376953,
            rating=4.699999809265137,
            location_score=4.949999809265137,
            bathrooms=1.5,
        ),
        LOOKUPS,
    )
    assert (built.price_gbp, built.rating, built.location_score, built.bathrooms) == (
        119.99,
        4.7,
        4.95,
        1.5,
    )


def test_a_title_reads_as_text_not_as_the_markup_the_snapshot_wrote() -> None:
    """The embedded document strips it, so the name shown should too."""
    built = _candidate(row(name="Cosy flat &amp; garden<br />near the canal"), LOOKUPS)
    assert built.name == "Cosy flat & garden near the canal"


def test_a_lookup_id_the_process_has_never_seen_is_an_error_not_a_blank() -> None:
    """The data was reloaded under a running process. Showing a blank or a
    stale name would be a quiet lie; refusing says what to do about it."""
    with pytest.raises(RetrievalError, match=r"neighbourhood id 99.*restart"):
        _candidate(row(neighbourhood_id=99), LOOKUPS)


# ------------------------------------------------ measuring known listings --


def test_measuring_no_listings_touches_neither_the_encoder_nor_the_database() -> None:
    never = FailingEncoder(AssertionError("nothing needed encoding"))
    assert retriever(encoder=never).measure([], Filters(), "quiet") == {}


def test_measuring_against_a_blank_request_is_refused() -> None:
    with pytest.raises(ValueError, match="semantic_query is blank"):
        retriever().measure([1], Filters(), "  ")


def test_an_encoder_failure_while_measuring_raises_before_the_database() -> None:
    error = RuntimeError("out of memory")
    with pytest.raises(RetrievalError, match="could not embed the semantic query 'quiet'") as info:
        retriever(encoder=FailingEncoder(error)).measure([1], Filters(), "quiet")
    assert info.value.__cause__ is error


def test_a_database_failure_while_measuring_raises_with_context() -> None:
    with pytest.raises(RetrievalError, match=r"could not measure 2 listing\(s\) against 'quiet'"):
        retriever(pool=DeadPool()).measure([1, 2, 1], Filters(), "quiet")


# --------------------------------------------------- refusals before the DB --


def test_a_limit_above_ef_search_is_refused_rather_than_silently_cut_short() -> None:
    """A ranked scan returns at most ef_search rows. Asked for more it returns
    fewer without an error, which reads exactly like a thin result."""
    encoder = FixedEncoder()
    with pytest.raises(ValueError, match=r"limit \(101\) exceeds ef_search \(100\)"):
        retriever(encoder=encoder).search(Filters(), "quiet", limit=101)
    assert encoder.calls == [], "the query was embedded before the limit was checked"


@pytest.mark.parametrize("limit", [0, -3])
def test_a_limit_below_one_is_refused(limit: int) -> None:
    with pytest.raises(ValueError, match="limit must be at least 1"):
        retriever().search(Filters(), "quiet", limit=limit)


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_a_blank_semantic_query_is_refused(query: str) -> None:
    with pytest.raises(ValueError, match="semantic_query is blank"):
        retriever().search(Filters(), query)


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("CUDA out of memory, or anything else torch raises"),
        OSError("tokenizer files missing from the model cache"),
        TypeError("object of type 'NoneType' has no len()"),
    ],
)
def test_an_encoder_failure_raises_with_the_query_and_never_reaches_the_database(
    error: Exception,
) -> None:
    with pytest.raises(RetrievalError, match="could not embed the semantic query 'quiet'") as info:
        retriever(encoder=FailingEncoder(error)).search(Filters(), "quiet")
    assert info.value.__cause__ is error


@pytest.mark.parametrize(
    ("vector", "problem"),
    [
        ([0.5, 0.5, 0.5, 0.5, 0.0], "has 5 dimensions, expected 4"),
        ([1.0, 1.0, 1.0, 1.0], "has norm 2.0000, expected 1.0"),
        ([math.nan, 0.0, 0.0, 1.0], "NaN or infinite"),
    ],
)
def test_a_query_vector_is_checked_like_every_corpus_vector(
    vector: list[float], problem: str
) -> None:
    """The index ranks unit vectors by cosine distance. A query vector of the
    wrong width or length would still be ranked against -- wrongly."""
    with pytest.raises(RetrievalError, match=problem):
        retriever(encoder=FixedEncoder(vector)).search(Filters(), "quiet")


def test_a_database_failure_raises_with_context_and_is_never_an_empty_result() -> None:
    """The agent cannot tell "nothing matched" from "the database is down", and
    would loosen filters to fix a dead connection. So this must raise."""
    with pytest.raises(RetrievalError, match="search for 'quiet' failed before the first branch"):
        retriever(pool=DeadPool()).search(Filters(), "quiet")


# ---------------------------------------------------------------- the node --


class RecordingRetriever:
    def __init__(self) -> None:
        self.calls: list[tuple[Filters, str, int | None]] = []

    def search(self, filters: Filters, semantic_query: str, *, limit: int | None = None) -> Any:
        self.calls.append((filters, semantic_query, limit))
        return "the result"


def test_the_node_searches_for_exactly_what_parse_understood() -> None:
    parsed = ParseResult(
        filters=Filters(max_price=150.0, min_accommodates=2),
        semantic_query="quiet flat near a park",
        unsupported_constraints=(),
        ungrounded=(),
    )
    searcher = RecordingRetriever()
    result: SearchResult = retrieve(parsed, retriever=searcher)  # type: ignore[arg-type]
    assert result == "the result"
    # No limit: the retriever applies the configured candidate pool.
    assert searcher.calls == [(parsed.filters, "quiet flat near a park", None)]


# ----------------------------------------------------------- the index guard --


def test_a_missing_brindle_index_is_refused() -> None:
    """The search would still return rows -- from an exact scan, slowly, and
    reported as Brindle's."""
    with pytest.raises(RetrievalError, match=r"is not on the listings table.*scout data index"):
        _require_brindle_index(None)


def test_an_invalid_brindle_index_is_refused() -> None:
    with pytest.raises(RetrievalError, match="exists but is not valid"):
        _require_brindle_index((False, 41))


def test_a_valid_brindle_index_is_accepted_and_named_by_oid() -> None:
    """The oid is what tells a warm connection a rebuilt index is new to it."""
    assert _require_brindle_index((True, 41)) == 41


@pytest.mark.parametrize(
    ("budget_s", "expected_ms"),
    [(60.0, "60000"), (0.0001, "1"), (3_000_000.0, "2147483647"), (math.inf, "2147483647")],
)
def test_the_statement_timeout_is_the_query_budget_within_what_postgres_accepts(
    budget_s: float, expected_ms: str
) -> None:
    """Above INT_MAX milliseconds Postgres refuses the setting, and every
    search would then fail before its first branch, looking like a dead
    database. Below one millisecond it would mean no timeout at all."""
    assert retriever(query_timeout_s=budget_s)._statement_timeout_ms == expected_ms


# --------------------------------------------------------------- the deadline --


@pytest.mark.parametrize(
    ("remaining_s", "expected_ms"),
    [
        (12.5, "12500"),
        (0.0101, "11"),  # up, so rounding never takes time away
        (90.0, "60000"),  # never more than the whole budget
        (0.0, "1"),  # 0 would mean no limit at all
        (-3.0, "1"),
    ],
)
def test_with_a_deadline_a_statement_gets_only_what_the_query_has_left(
    remaining_s: float, expected_ms: str
) -> None:
    held = retriever(query_timeout_s=60.0).with_deadline(lambda: remaining_s)
    assert held._statement_timeout_ms == expected_ms


def test_the_time_left_is_asked_for_afresh_each_time() -> None:
    clock = iter([5.0, 2.0])
    held = retriever().with_deadline(lambda: next(clock))
    assert [held._statement_timeout_ms, held._statement_timeout_ms] == ["5000", "2000"]


class BusyPool:
    """Never has a connection to give, and records how long each caller would wait."""

    timeout = 30.0

    def __init__(self) -> None:
        self.waits: list[float | None] = []

    @contextmanager
    def connection(self, timeout: float | None = None) -> Iterator[NoReturn]:
        self.waits.append(timeout)
        raise PoolTimeout("couldn't get a connection")
        yield  # pragma: no cover


@pytest.mark.parametrize(
    ("remaining_s", "wait_s"),
    [(12.5, 12.5), (45.0, 30.0), (0.002, 1.0), (-3.0, 1.0)],
    ids=["what is left", "the pool's own limit", "a floor near the end", "a floor past it"],
)
def test_with_a_deadline_a_connection_is_waited_for_only_that_long(
    remaining_s: float, wait_s: float
) -> None:
    pool = BusyPool()
    held = retriever(pool).with_deadline(lambda: remaining_s)

    with pytest.raises(RetrievalError) as info:
        held.search(Filters(), "anything")
    with pytest.raises(PoolTimeout), held.read_transaction():
        pass

    assert pool.waits == [wait_s, wait_s]
    # A busy pool and a database that has gone look the same from here.
    assert not info.value.timed_out


def test_without_a_deadline_nothing_about_a_checkout_changes() -> None:
    pool = BusyPool()
    with pytest.raises(RetrievalError):
        retriever(pool).search(Filters(), "anything")
    assert pool.waits == [None]


def test_a_deadline_is_one_query_s_and_leaves_the_shared_retriever_alone() -> None:
    shared = retriever(query_timeout_s=60.0)
    held = shared.with_deadline(lambda: 1.0)
    assert held is not shared
    assert held.lookups is shared.lookups
    assert shared._statement_timeout_ms == "60000"


def test_only_a_cancelled_statement_reads_as_out_of_time() -> None:
    def raised_from(cause: Exception | None) -> RetrievalError:
        error = RetrievalError("the search failed")
        error.__cause__ = cause
        return error

    assert raised_from(psycopg.errors.QueryCanceled()).timed_out
    assert not raised_from(psycopg.OperationalError()).timed_out
    assert not raised_from(None).timed_out
