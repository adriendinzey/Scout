"""Ranking what a run found, and reading its reviews, with no database behind either."""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import psycopg
import pytest

import scout.graph.evidence
import scout.retrieval.ranking
from scout.graph.evidence import REVIEWS_PER_LISTING, fetch_evidence, rank_candidates
from scout.graph.parse import ParseResult
from scout.retrieval.filters import Filters
from scout.retrieval.ranking import RankedListing
from scout.retrieval.search import Measurement, RetrievalError
from tests.unit.tool_fakes import FakeListings, candidate, stored_listing

PARSED = ParseResult(
    filters=Filters(max_price=150, min_accommodates=2),
    semantic_query="quiet flat by the canal",
    unsupported_constraints=(),
    ungrounded=(),
)


class FakeMeasurer:
    """Answers from canned measurements, and records what it was asked."""

    def __init__(self, measurements: Mapping[int, Measurement] | Exception) -> None:
        self._measurements = measurements
        self.calls: list[tuple[list[int], Filters, str]] = []

    def measure(
        self, listing_ids: Sequence[int], filters: Filters, semantic_query: str
    ) -> Mapping[int, Measurement]:
        self.calls.append((list(listing_ids), filters, semantic_query))
        if isinstance(self._measurements, Exception):
            raise self._measurements
        return self._measurements


def ranked(listing_id: int) -> RankedListing:
    return RankedListing(candidate=candidate(listing_id), meets_request=True)


# ----------------------------------------------------------- rank_candidates --


def test_what_a_run_found_is_measured_against_the_request_and_ranked() -> None:
    measurer = FakeMeasurer(
        {1: Measurement(0.2, False), 2: Measurement(0.6, True), 3: Measurement(0.4, True)}
    )
    result = rank_candidates([candidate(1), candidate(2), candidate(3)], PARSED, retriever=measurer)
    assert measurer.calls == [([1, 2, 3], PARSED.filters, PARSED.semantic_query)]
    assert [r.candidate.id for r in result] == [3, 2, 1]


def test_a_failure_to_measure_raises_and_is_never_a_shorter_ranking() -> None:
    measurer = FakeMeasurer(RetrievalError("the server went away"))
    with pytest.raises(RetrievalError, match="went away"):
        rank_candidates([candidate(1)], PARSED, retriever=measurer)


# ------------------------------------------------------------ fetch_evidence --


def test_each_listing_carries_its_own_newest_reviews_in_rank_order() -> None:
    source = FakeListings(
        reads=[
            [(4,)],
            [(date(2026, 1, day), f"stayed {day} nights.") for day in (9, 8, 7, 6)],
            [stored_listing(id=5, amenities=["Kitchen"])],
            [(1,)],
            [(date(2025, 3, 2), "Lovely.")],
            [stored_listing(id=3, amenities=["Wifi"])],
        ]
    )
    evidence = fetch_evidence([ranked(5), ranked(3)], source=source)
    assert [item.listing.candidate.id for item in evidence] == [5, 3]
    assert REVIEWS_PER_LISTING == 3
    assert [review.text for review in evidence[0].reviews] == [
        "stayed 9 nights.",
        "stayed 8 nights.",
        "stayed 7 nights.",
    ]
    assert [review.text for review in evidence[1].reviews] == ["Lovely."]
    assert [item.ordinary for item in evidence] == [("Kitchen",), ("Wifi",)]


def test_a_listing_nobody_has_reviewed_is_kept_with_no_reviews() -> None:
    (item,) = fetch_evidence([ranked(5)], source=FakeListings(reads=[[(0,)], []]))
    assert item.listing.candidate.id == 5
    assert item.reviews == ()


def test_a_listing_that_vanished_raises_rather_than_reading_as_unreviewed() -> None:
    with pytest.raises(RetrievalError, match=r"listing 5 .* no longer in the database"):
        fetch_evidence([ranked(5)], source=FakeListings(reads=[[]]))


def test_a_database_failure_raises_and_discards_the_reviews_already_read() -> None:
    failure = psycopg.OperationalError("server closed the connection")
    source = FakeListings(
        reads=[[(1,)], [(date(2025, 3, 2), "Lovely.")], [stored_listing()], failure]
    )
    with pytest.raises(RetrievalError, match="listing 3") as info:
        fetch_evidence([ranked(5), ranked(3)], source=source)
    assert info.value.__cause__ is failure


def test_no_listings_reads_nothing() -> None:
    source = FakeListings()
    assert fetch_evidence([], source=source) == ()
    assert not source.touched


# ------------------------------------------------------------------ no model --


@pytest.mark.parametrize("module", [scout.graph.evidence, scout.retrieval.ranking])
def test_ranking_and_evidence_name_no_model_code(module: object) -> None:
    """The order can be evaluated on its own only while no model has a say in it."""
    path = getattr(module, "__file__", None)
    assert path is not None
    imported: set[str] = set()
    for node in ast.walk(ast.parse(Path(path).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    assert imported
    assert not {name for name in imported if name.startswith(("anthropic", "scout.llm"))}
