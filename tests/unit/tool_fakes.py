"""Stand-ins the tool tests share: a vocabulary, and a database that is not there.

Not a test module. The tool layer's unit tests run every tool through the same
`call` path the agent will, against a `ListingSource` that records what it was
asked and answers from canned rows -- or fails, which is the case that matters.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from scout.config import Settings
from scout.graph.parse import Grounding
from scout.retrieval.filters import Filters
from scout.retrieval.search import Attempt, BranchRun, Candidate, Lookups, SearchResult
from scout.tools import ToolContext, ToolServices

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
    limit: int = 10,
    ef_search: int = 100,
    post_filter_columns: tuple[str, ...] = (),
    null_excluding_columns: tuple[str, ...] = (),
) -> SearchResult:
    attempt = Attempt(
        filters=filters,
        semantic_query="anything",
        limit=limit,
        ef_search=ef_search,
        branches=(BranchRun(branch={}, rows=len(candidates), latency_ms=1.0),),
        requested_branches=1,
        fanout_capped=bool(post_filter_columns),
        post_filter_columns=post_filter_columns,
        null_excluding_columns=null_excluding_columns,
        rows=len(candidates),
        cold=False,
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

    def __init__(self, results: list[list[tuple[Any, ...]] | Exception]) -> None:
        self._results = results
        self.statements: list[tuple[object, object]] = []

    def execute(self, statement: object, params: object = None) -> FakeCursor:
        self.statements.append((statement, params))
        result = self._results.pop(0)
        if isinstance(result, Exception):
            raise result
        return FakeCursor(result)


class FakeListings:
    """A `ListingSource` with no database behind it.

    ``search`` returns ``search_candidates`` (or raises ``search_error``);
    each read transaction answers its statements from ``reads`` in order.
    Everything asked of it is recorded, so a test can prove a refused call
    never reached the database at all.
    """

    def __init__(
        self,
        *,
        search_candidates: Sequence[Candidate] = (),
        search_error: Exception | None = None,
        reads: list[list[tuple[Any, ...]] | Exception] | None = None,
    ) -> None:
        self.search_candidates = tuple(search_candidates)
        self.search_error = search_error
        self.reads = reads if reads is not None else []
        self.searches: list[tuple[Filters, str, int | None]] = []
        self.transactions: list[FakeConnection] = []

    @property
    def lookups(self) -> Lookups:
        return LOOKUPS

    def search(
        self, filters: Filters, semantic_query: str, *, limit: int | None = None
    ) -> SearchResult:
        self.searches.append((filters, semantic_query, limit))
        if self.search_error is not None:
            raise self.search_error
        return search_result(filters, self.search_candidates, limit=limit or 100)

    @contextmanager
    def read_transaction(self) -> Iterator[FakeConnection]:
        connection = FakeConnection(self.reads)
        self.transactions.append(connection)
        yield connection

    @property
    def touched(self) -> bool:
        """Whether anything reached the database side at all."""
        return bool(self.searches or self.transactions)


def context(
    listings: FakeListings | None = None,
    *,
    guest_floor: int | None = None,
    settings: Settings = SETTINGS,
) -> ToolContext:
    return ToolContext(
        services=ToolServices(
            listings=listings if listings is not None else FakeListings(),
            vocabulary=VOCABULARY,
            settings=settings,
        ),
        guest_floor=guest_floor,
    )
