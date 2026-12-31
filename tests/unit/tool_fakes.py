"""Stand-ins the tool tests share: a vocabulary, and a database that is not there.

Not a test module. The tool layer's unit tests run every tool through the same
`call` path the agent will, against a `ListingSource` that records what it was
asked and answers from canned rows -- or fails, which is the case that matters.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date
from itertools import zip_longest
from typing import Any

from scout.config import Settings
from scout.graph.parse import Grounding
from scout.graph.state import Answer, AnswerTimes
from scout.llm.fake_backend import DEFAULT_FAKE_USAGE, FakeTurn, json_turn
from scout.llm.pricing import Usage
from scout.retrieval.filters import Filters
from scout.retrieval.search import (
    Attempt,
    BranchRun,
    Candidate,
    Lookups,
    Measurement,
    SearchResult,
)
from scout.tools import ToolContext, ToolOutcome, ToolServices, call_tool
from scout.tools.detail import _LISTING, _LISTING_COLUMNS, _NEWEST_REVIEWS, _STORED_REVIEWS

# Insertion order deliberately not sorted, so anything that relied on it
# rather than sorting would render differently from London's real tables.
VOCABULARY = Grounding(
    city="London",
    neighbourhoods={"Islington": 2, "Hackney": 1, "Camden": 3},
    room_types={"Private room": 2, "Entire home/apt": 1},
    property_types={"Loft": 2, "Entire rental unit": 1},
    amenities=frozenset({"Elevator", "Dedicated workspace", "Pets allowed"}),
)

LOOKUPS = Lookups(
    indexed_amenities={
        "Dedicated workspace": "has_dedicated_workspace",
        "Elevator": "has_elevator",
        "Pets allowed": "has_pets_allowed",
    },
    neighbourhoods={1: "Hackney", 2: "Islington", 3: "Camden"},
    room_types={1: "Entire home/apt", 2: "Private room"},
    property_types={1: "Entire rental unit", 2: "Loft"},
)

SETTINGS = Settings(_env_file=None, ef_search=100, candidate_pool=100)  # type: ignore[call-arg]


def candidate(listing_id: int, distance: float = 0.1, **fields: Any) -> Candidate:
    values: dict[str, Any] = {
        "id": listing_id,
        "source_listing_id": 900_000 + listing_id,
        "name": f"Listing {listing_id}",
        "distance": distance,
        "neighbourhood": "Hackney",
        "room_type": "Entire home/apt",
        "property_type": "Entire rental unit",
        "latitude": 51.54,
        "longitude": -0.05,
        "price_gbp": 120.0,
        "accommodates": 2,
        "bedrooms": 1,
        "beds": 1,
        "bathrooms": 1.0,
        "minimum_nights": 2,
        "rating": 4.8,
        "location_score": 4.9,
        "number_of_reviews": 30,
        "instant_bookable": None,
        "host_is_superhost": True,
    }
    values.update(fields)
    return Candidate(**values)


def search_result(
    filters: Filters,
    candidates: Sequence[Candidate] = (),
    *,
    semantic_query: str = "anything",
    limit: int = 10,
    ef_search: int | None = None,
    post_filter_columns: tuple[str, ...] = (),
    null_excluding_columns: tuple[str, ...] = (),
    exact: bool | None = None,
) -> SearchResult:
    """What a search hands back. With ``ef_search``, one that Brindle's index answered."""
    by_index = ef_search is not None
    attempt = Attempt(
        filters=filters,
        semantic_query=semantic_query,
        limit=limit,
        ef_search=ef_search,
        branches=(BranchRun({}, rows=len(candidates), latency_ms=1.0, from_index=by_index),),
        post_filter_columns=post_filter_columns,
        null_excluding_columns=null_excluding_columns,
        index_rows=len(candidates) if by_index else None,
        exact=not by_index if exact is None else exact,
        rows=len(candidates),
        embed_ms=1.0,
        latency_ms=2.0,
    )
    return SearchResult(candidates=tuple(candidates), attempt=attempt)


class FakeCursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class FakeConnection:
    """Answers each statement with the next canned result, or raises the given error."""

    def __init__(
        self, results: list[list[tuple[Any, ...]] | Exception], *, count: int | None = None
    ) -> None:
        self._results = results
        self._count = count
        self.statements: list[tuple[object, object]] = []

    def execute(self, statement: object, params: object = None) -> FakeCursor:
        self.statements.append((statement, params))
        if not self._results and statement in (_STORED_REVIEWS, _NEWEST_REVIEWS):
            # What a test that has not said finds in a listing's reviews: none. The answer
            # reads them at the end of every run, whatever the run is there to test.
            return FakeCursor([(0,)] if statement == _STORED_REVIEWS else [])
        if not self._results and statement == _LISTING:
            return FakeCursor([stored_listing(amenities=[])])  # Nor any amenities.
        if not self._results and self._count is not None:
            return FakeCursor([(self._count,)])
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return FakeCursor(result)


class FakeListings:
    """A `ListingSource` with no database behind it.

    ``search`` returns ``search_candidates`` (or raises ``search_error``);
    each read transaction answers its statements from ``reads`` in order, and once they are
    used up any count with ``count``; and
    ``measure`` answers from ``measurements``, or that every listing meets the request.
    Everything asked of it is recorded, so a test can prove a refused call
    never reached the database at all.
    """

    def __init__(
        self,
        *,
        search_candidates: Sequence[Candidate] = (),
        search_error: Exception | None = None,
        reads: list[list[tuple[Any, ...]] | Exception] | None = None,
        measurements: Mapping[int, Measurement] | Exception | None = None,
        count: int | None = None,
    ) -> None:
        self.search_candidates = tuple(search_candidates)
        self.search_error = search_error
        self.reads = reads if reads is not None else []
        self.count = count
        self.measurements = measurements
        self.measured: list[tuple[list[int], Filters, str]] = []
        self.searches: list[tuple[Filters, str, int | None]] = []
        self.transactions: list[FakeConnection] = []
        self.deadlines: list[Callable[[], float]] = []

    @property
    def lookups(self) -> Lookups:
        return LOOKUPS

    def search(
        self, filters: Filters, semantic_query: str, *, limit: int | None = None
    ) -> SearchResult:
        self.searches.append((filters, semantic_query, limit))
        if self.search_error is not None:
            raise self.search_error
        return search_result(
            filters, self.search_candidates, semantic_query=semantic_query, limit=limit or 100
        )

    @contextmanager
    def read_transaction(self) -> Iterator[FakeConnection]:
        connection = FakeConnection(self.reads, count=self.count)
        self.transactions.append(connection)
        yield connection

    def measure(
        self, listing_ids: Sequence[int], filters: Filters, semantic_query: str
    ) -> Mapping[int, Measurement]:
        self.measured.append((list(listing_ids), filters, semantic_query))
        if isinstance(self.measurements, Exception):
            raise self.measurements
        if self.measurements is not None:
            return self.measurements
        return {listing_id: Measurement(0.1, ()) for listing_id in listing_ids}

    def with_deadline(self, remaining_s: Callable[[], float]) -> FakeListings:
        """Itself, so a test sees everything one run asked for in one place."""
        self.deadlines.append(remaining_s)
        return self

    @property
    def touched(self) -> bool:
        """Whether anything reached the database side at all."""
        return bool(self.searches or self.transactions or self.measured)


def answer_turn(*listings: int, usage: Usage = DEFAULT_FAKE_USAGE) -> FakeTurn:
    """The answer's model recommending ``listings``, by number, on a fact each one has."""
    picked = [
        {
            "evidence": [{"document": f"listing {number} facts", "words": "Sleeps 2 guests."}],
            "reason": "Room for the two of you.",
            "listing": number,
        }
        for number in listings or (1,)
    ]
    places = dict(zip_longest(("first", "second", "third"), picked))
    return json_turn(places, usage=usage)


#: An answer with nothing in it, for a run built by hand to test something else.
NO_ANSWER = Answer(opening=("My search found nothing.",), recommendations=())
NO_TIME = AnswerTimes(rank_ms=0.0, reviews_ms=0.0, write_ms=None)


def context(
    listings: FakeListings | None = None,
    *,
    guest_floor: int | None = None,
    stay_nights: int | None = None,
    settings: Settings = SETTINGS,
) -> ToolContext:
    return ToolContext(
        services=ToolServices(
            listings=listings if listings is not None else FakeListings(),
            vocabulary=VOCABULARY,
            settings=settings,
        ),
        guest_floor=guest_floor,
        stay_nights=stay_nights,
    )


def stored_listing(**overrides: object) -> tuple[object, ...]:
    """One row of `get_listing`'s query, as Postgres hands it back."""
    values: dict[str, object] = {
        "id": 7,
        "name": "Loft &amp; garden<br />by the canal",
        "neighbourhood_id": 1,
        "room_type_id": 1,
        "property_type_id": 2,
        "price_gbp": 149.99000549316406,
        "accommodates": 3,
        "bedrooms": 1,
        "beds": None,
        "bathrooms": 1.5,
        "minimum_nights": 2,
        "maximum_nights": 90,
        "rating": 4.699999809265137,
        "location_score": None,
        "cleanliness_score": 4.900000095367432,
        "number_of_reviews": 12,
        "instant_bookable": None,
        "host_is_superhost": False,
        "amenities": ["Wifi", "elevator", "Dedicated workspace"],
    }
    values.update(overrides)
    return tuple(values[column] for column in _LISTING_COLUMNS)


def every_tool_answered(
    *, title: str = "Loft by the canal", review: str = "Quiet."
) -> dict[str, ToolOutcome]:
    """One call to each tool that ran, by tool name, with ``title`` and ``review`` behind it."""
    calls: dict[str, tuple[dict[str, object], FakeListings]] = {
        "search_listings": (
            {"semantic_query": "a loft", "max_price": 150},
            FakeListings(search_candidates=[candidate(7, name=title)]),
        ),
        "count_matches": ({"max_price": 150}, FakeListings(reads=[[(57,)]])),
        "field_stats": (
            {"field": "price", "max_price": 150},
            FakeListings(reads=[[(57, 41, 45.0, 120.0, 150.0)]]),
        ),
        "get_listing": (
            {"listing_id": 7},
            FakeListings(reads=[[stored_listing(name=title)]]),
        ),
        "get_reviews": (
            {"listing_id": 7},
            FakeListings(reads=[[(5,)], [(date(2026, 5, 1), review)]]),
        ),
    }
    return {
        tool: call_tool(tool, arguments, context(listings))
        for tool, (arguments, listings) in calls.items()
    }
