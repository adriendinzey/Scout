"""The tools against a real database: Scout's migrations, a real Brindle index, made-up rows.

What only a real database can show:

* **`count_matches` counts what a search would rank.** Not "a similar
  predicate": the search's own statements, every fan-out branch of them, are
  run as an exact scan with no limit, and the ids they return are counted. If
  the two ever disagree -- a `float4` bound rounded differently, a disjunction
  expressed differently -- every relaxation the agent reasons about from a
  count is built on a wrong number.
* **`field_stats` describes the rows it claims to**, NULLs included, checked
  against values read independently and summarised in Python.
* **Review text leaves scrubbed**, from real rows.
* **Ranking judges a listing as a search would.** Whether a listing meets the
  request is compared, for every row, with what the search's own statements
  match, and its distance with the one the search reports.
* **A real database failure raises**, with the server's own error as the cause,
  and never comes back as an empty answer or as a refusal.

The vocabulary is read with `load_grounding`, the loader Parse uses, so the
names a tool accepts are the ones the database really holds.
"""

from __future__ import annotations

import contextlib
import json
import math
import statistics
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import date
from typing import Any

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import TupleRow

from scout.config import Settings, get_settings
from scout.data.amenities import indexed_amenity_columns, indexed_amenity_names
from scout.data.document import NAME_PLACEHOLDER
from scout.data.index import build_indexes
from scout.data.migrate import apply_migrations
from scout.graph.agent import AgentUpdate, run_agent
from scout.graph.evidence import fetch_evidence, rank_candidates
from scout.graph.parse import Grounding, ParseResult, load_grounding
from scout.graph.state import Services
from scout.llm.backend import LlmRequest
from scout.llm.fake_backend import FakeBackend, FakeTurn, text_turn, tool_use_turn
from scout.llm.usage import UsageAccumulator
from scout.retrieval import search as search_module
from scout.retrieval.filters import Filters, NearFilter
from scout.retrieval.pool import Pool, open_pool
from scout.retrieval.query import RetrievalQuery, filters_to_sql
from scout.retrieval.search import Lookups, RetrievalError, Retriever, float4_value
from scout.retrieval.vocabulary import NamedFilters, resolve_names
from scout.tools import ToolContext, ToolOutcome, ToolServices, call_tool
from scout.tools.counts import STATS_COLUMNS, count_listings
from scout.tools.search import SearchListingsResult
from tests.integration.graph_corpus import FROM_THE_INDEX

pytestmark = pytest.mark.integration

Connection = psycopg.Connection[TupleRow]

SCHEMA = "scout_tools_test"
DIMS = 8
LISTINGS = 3_000
EF_SEARCH = 100
NEIGHBOURHOODS = ("Northside", "Harbour", "Old Town", "Riverside")
ROOM_TYPES = ("Entire home/apt", "Private room")
PROPERTY_TYPES = ("Entire rental unit", "Loft")
PETS = "Pets allowed"
#: Invented, so that some rows have the column set and an array without the
#: canonical name, and so that one amenity has no column of its own to filter on.
#: The first is real for amenities with several spellings, such as a dryer.
OTHER_PETS = "Dogs and cats welcome"
UNINDEXED = "Wifi"

SETTINGS = Settings(  # type: ignore[call-arg]
    _env_file=None,
    embedding_dims=DIMS,
    ef_search=EF_SEARCH,
    candidate_pool=EF_SEARCH,
    disjunction_fanout_cap=4,
)

#: The listing whose reviews the review tests read, one with none, and one whose
#: reviews all carry the same date.
REVIEWED = 1
UNREVIEWED = 2
SAME_DAY = 3
SAME_DAY_REVIEWS = ("First in.", "Second in.", "Third in.")
#: Oldest first, as written; the tool shows them newest first.
REVIEWS = (
    (date(2026, 1, 10), "Fine for a weekend."),
    (date(2026, 2, 11), "Great location, a little noisy at night."),
    (date(2026, 3, 12), "Spotless.<br/>Would book again."),
    (date(2026, 4, 13), "Marisol was a wonderful host.<br/>Quiet street, thanks Marisol!"),
)


class UnitEncoder:
    """The same unit vector for any text. Ranking is not what these tests measure."""

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return [[1 / math.sqrt(DIMS)] * DIMS for _ in texts]


# ------------------------------------------------------------------ fixture --


def _conninfo() -> str:
    """Postgres would read a table this small. Here it answers from the index, as on a city's."""
    options = f"-c search_path={SCHEMA},public {FROM_THE_INDEX}"
    return make_conninfo(get_settings().database_url, options=options)


def _drop_schema(conn: Connection) -> None:
    conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(SCHEMA)))


@pytest.fixture(scope="module")
def corpus() -> Iterator[Connection]:
    """The migrated schema, its rows and its index. Read-only once built."""
    try:
        conn = psycopg.connect(_conninfo(), connect_timeout=5, autocommit=True)
    except psycopg.Error as exc:
        # The error names the host and port; the DSN would print its password.
        pytest.skip(f"database not reachable: {exc}")
    with conn:
        _drop_schema(conn)
        try:
            conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(SCHEMA)))
            conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(SCHEMA)))
            apply_migrations(conn)
            _insert_lookups(conn)
            _insert_listings(conn)
            _insert_reviews(conn)
            conn.execute("ANALYZE listings")
            build_indexes(conn, dims=DIMS, ef_search=EF_SEARCH)
            yield conn
        finally:
            _drop_schema(conn)


def _insert_lookups(conn: Connection) -> None:
    conn.execute(
        "INSERT INTO data_snapshot (snapshot_date, city, listing_count, review_count) "
        "VALUES (%s, %s, %s, %s)",
        (date(2026, 1, 1), "Synthetic City", LISTINGS, len(REVIEWS)),
    )
    for table, names in (
        ("neighbourhoods", NEIGHBOURHOODS),
        ("room_types", ROOM_TYPES),
        ("property_types", PROPERTY_TYPES),
    ):
        for name in names:
            conn.execute(
                sql.SQL("INSERT INTO {} (name) VALUES (%s)").format(sql.Identifier(table)),
                (name,),
            )
    for name, column in zip(indexed_amenity_names(), indexed_amenity_columns(), strict=True):
        conn.execute(
            "INSERT INTO amenities (name, indexed_column, is_canonical) VALUES (%s, %s, true)",
            (name, column),
        )
    conn.execute("INSERT INTO amenities (name) VALUES (%s)", (UNINDEXED,))


def _insert_listings(conn: Connection) -> None:
    """Every filterable column varied, with NULLs where the source has them.

    One in eleven has no price, one in thirteen no bedroom count, one in nine
    no rating. One in eight does not state a longest stay, and as many take 7, 14
    and 28 nights at most. Ratings step by 0.1 from 3.5, so many sit exactly on 4.7 --
    the value a `float4` bound once silently dropped. Vectors are md5-random, so
    Brindle's filtered traversal is not confounded by a curve.
    """
    conn.execute(
        """
        INSERT INTO listings (
            source_listing_id, name, neighbourhood_id, room_type_id, property_type_id,
            latitude, longitude, price_gbp, accommodates, bedrooms, beds, bathrooms,
            minimum_nights, maximum_nights, rating, location_score, cleanliness_score,
            number_of_reviews, instant_bookable, host_is_superhost, amenities,
            has_pets_allowed, embedding
        )
        SELECT 700000 + g,
               'Listing ' || (g + 1) || CASE WHEN g = 0 THEN ' &amp; garden' ELSE '' END,
               (SELECT id FROM neighbourhoods
                 WHERE name = (%(neighbourhoods)s::text[])[1 + g %% 4]),
               (SELECT id FROM room_types WHERE name = (%(rooms)s::text[])[1 + g %% 2]),
               (SELECT id FROM property_types
                 WHERE name = (%(properties)s::text[])[1 + (g / 3) %% 2]),
               51.3 + (g %% 40) * 0.01, -0.5 + (g %% 80) * 0.01,
               CASE WHEN g %% 11 = 0 THEN NULL ELSE (40 + (g * 37) %% 300)::float4 END,
               (1 + g %% 6)::int2,
               CASE WHEN g %% 13 = 0 THEN NULL ELSE (g %% 4)::int2 END,
               (g %% 5)::int2,
               (1 + g %% 3)::float4,
               1 + g %% 7,
               CASE g %% 8 WHEN 0 THEN NULL WHEN 1 THEN 7 WHEN 2 THEN 14 WHEN 3 THEN 28
                    ELSE 365 END,
               CASE WHEN g %% 9 = 0 THEN NULL ELSE (3.5 + (g %% 16) / 10.0)::float4 END,
               (4.0 + (g %% 11) / 10.0)::float4,
               (4.2 + (g %% 8) / 10.0)::float4,
               (g * 7) %% 60,
               NULL,
               g %% 3 = 1,
               CASE WHEN g %% 10 = 0 THEN ARRAY[%(unindexed)s, %(pets)s, 'Bathtub']
                    WHEN g %% 10 = 5 THEN ARRAY[%(unindexed)s, %(other_pets)s]
                    ELSE ARRAY[%(unindexed)s] END,
               g %% 5 = 0,
               (SELECT array_agg(
                           (('x' || substr(md5(g || ':' || d), 1, 8))::bit(32)::int
                            / 2147483648.0)::real ORDER BY d)
                  FROM generate_series(0, %(dims)s - 1) d)::real[]::brindle_vector
        FROM generate_series(0, %(listings)s - 1) AS g
        ORDER BY g
        """,
        {
            "neighbourhoods": list(NEIGHBOURHOODS),
            "rooms": list(ROOM_TYPES),
            "properties": list(PROPERTY_TYPES),
            "unindexed": UNINDEXED,
            "pets": PETS,
            "other_pets": OTHER_PETS,
            "dims": DIMS,
            "listings": LISTINGS,
        },
    )
    conn.execute(
        """
        UPDATE listings SET embedding = (
            SELECT array_agg(v / norm ORDER BY o)::real[]::brindle_vector
            FROM unnest(embedding::real[]) WITH ORDINALITY AS u(v, o),
                 (SELECT sqrt(sum(x * x)) AS norm FROM unnest(embedding::real[]) x) s
        )
        """
    )


def _insert_reviews(conn: Connection) -> None:
    for written, comments in REVIEWS:
        conn.execute(
            "INSERT INTO reviews (listing_id, date, comments) VALUES (%s, %s, %s)",
            (REVIEWED, written, comments),
        )
    for comments in SAME_DAY_REVIEWS:
        conn.execute(
            "INSERT INTO reviews (listing_id, date, comments) VALUES (%s, %s, %s)",
            (SAME_DAY, date(2026, 5, 1), comments),
        )


@pytest.fixture(scope="module")
def vocabulary(corpus: Connection) -> Grounding:
    return load_grounding(corpus)


@pytest.fixture
def pool(corpus: Connection) -> Iterator[Pool]:
    with open_pool(_conninfo(), max_size=2) as opened:
        yield opened


@pytest.fixture
def retriever(pool: Pool) -> Retriever:
    return Retriever.from_pool(pool, UnitEncoder(), settings=SETTINGS)


def _context(
    listings: Any,
    vocabulary: Grounding,
    *,
    guest_floor: int | None = None,
    stay_nights: int | None = None,
) -> ToolContext:
    return ToolContext(
        services=ToolServices(listings=listings, vocabulary=vocabulary, settings=SETTINGS),
        guest_floor=guest_floor,
        stay_nights=stay_nights,
    )


@pytest.fixture
def tools(retriever: Retriever, vocabulary: Grounding) -> ToolContext:
    return _context(retriever, vocabulary)


def _ok(outcome: ToolOutcome) -> dict[str, Any]:
    assert outcome.error is None, outcome.error
    body: dict[str, Any] = json.loads(outcome.content())
    return body


# --------------------------------------------------------- count_matches --

#: Filter sets covering every way a predicate is composed: plain bounds, a
#: `float4` bound sitting on stored values, a fan-out, a fan-out past the cap
#: (one `= ANY` statement), an indexed amenity, NULL exclusion, booleans.
COUNTED: dict[str, dict[str, Any]] = {
    "everything": {},
    "price and guests": {"max_price": 200, "min_accommodates": 2},
    "a float4 bound on stored values": {"min_rating": 4.7},
    "a disjunction that fans out": {
        "neighbourhoods": ["Northside", "Harbour"],
        "room_types": ["Private room"],
    },
    "a disjunction past the fan-out cap": {
        "neighbourhoods": ["Northside", "Harbour", "Old Town"],
        "room_types": ["Private room", "Entire home/apt"],
    },
    "an indexed amenity": {"amenities": [PETS], "min_bedrooms": 1},
    "a zero bound that still excludes unknowns": {"min_bedrooms": 0},
    "booleans and a stay": {"host_is_superhost": True, "max_minimum_nights": 3},
    "a stay that some places do not take": {"max_minimum_nights": 14},
    "nothing at all": {"neighbourhoods": ["Riverside"], "min_price": 10_000},
}


def _unlimited_search_ids(
    conn: Connection, retriever: Retriever, vocabulary: Grounding, arguments: dict[str, Any]
) -> set[int]:
    """Every listing the search's own statements match, with no limit and no index.

    The statements `Retriever.search` would run for these filters, every
    branch, with the limit lifted past the table and index scans forbidden so
    each is an exact scan: nothing is lost to `ef_search` or to the graph.
    """
    return _ids_matching(
        conn,
        retriever,
        resolve_names(NamedFilters.model_validate(arguments), vocabulary).filters,
    )


def _ids_matching(conn: Connection, retriever: Retriever, filters: Filters) -> set[int]:
    plan = filters_to_sql(
        filters,
        indexed_amenities=retriever.lookups.indexed_amenities,
        query_embedding=UnitEncoder().encode(["x"])[0],
        limit=LISTINGS * 10,
        fanout_cap=SETTINGS.disjunction_fanout_cap,
    )
    ids: set[int] = set()
    with conn.transaction():
        conn.execute("SET LOCAL enable_indexscan = off")
        conn.execute("SET LOCAL enable_bitmapscan = off")
        for query in plan.queries:
            assert _scans_exactly(conn, query)
            ids.update(int(row[0]) for row in conn.execute(query.statement, query.params))
    return ids


def _scans_exactly(conn: Connection, query: RetrievalQuery) -> bool:
    plan = conn.execute(sql.SQL("EXPLAIN ") + query.statement, query.params).fetchall()
    return not any("Index" in str(line[0]) for line in plan)


@pytest.mark.parametrize("arguments", list(COUNTED.values()), ids=list(COUNTED))
def test_count_matches_counts_exactly_what_an_unlimited_search_would_match(
    corpus: Connection,
    retriever: Retriever,
    vocabulary: Grounding,
    tools: ToolContext,
    arguments: dict[str, Any],
) -> None:
    counted = _ok(call_tool("count_matches", arguments, tools))["count"]
    matched = _unlimited_search_ids(corpus, retriever, vocabulary, arguments)
    assert counted == len(matched)


def test_the_counted_filter_sets_are_not_trivial(
    corpus: Connection, retriever: Retriever, vocabulary: Grounding
) -> None:
    """A comparison of empty sets proves nothing: every filter set but the one
    meant to match nothing matches some listings, and fewer than all of them."""
    for name, arguments in COUNTED.items():
        matched = len(_unlimited_search_ids(corpus, retriever, vocabulary, arguments))
        if name == "nothing at all":
            assert matched == 0
        elif name == "everything":
            assert matched == LISTINGS
        else:
            assert 0 < matched < LISTINGS, name


def test_a_listing_rated_exactly_on_the_bound_is_counted(
    corpus: Connection, tools: ToolContext
) -> None:
    """Stored as `float4`, 4.7 reads back as 4.69999981. Compared with a
    `float8` 4.7 it would fail `>=`, and every listing rated 4.70 would vanish."""
    on_the_bound = corpus.execute(
        "SELECT count(*) FROM listings WHERE rating = 4.7::real"
    ).fetchone()
    at_least = corpus.execute("SELECT count(*) FROM listings WHERE rating >= 4.7::real").fetchone()
    assert on_the_bound is not None and on_the_bound[0] > 0
    assert at_least is not None
    assert _ok(call_tool("count_matches", {"min_rating": 4.7}, tools))["count"] == at_least[0]


# ------------------------------------------------- how long a place can be had --


def _that_take(conn: Connection, nights: int, *, asked: int | None = None) -> set[int]:
    """Who can be booked for that long, by a query that shares nothing with the search.

    ``asked`` is the shortest stay allowed, when it is not ``nights``.
    """
    rows = conn.execute(
        "SELECT id FROM listings WHERE minimum_nights <= %s "
        "AND (maximum_nights IS NULL OR maximum_nights >= %s)",
        (nights if asked is None else asked, nights),
    )
    return {int(row[0]) for row in rows}


@pytest.mark.parametrize("nights", [6, 7, 8, 14, 15, 28, 29, 365, 366])
def test_a_place_is_counted_for_a_stay_only_if_it_takes_one_that_long(
    corpus: Connection, tools: ToolContext, nights: int
) -> None:
    """On the longest stay each listing states, and a night either side of it."""
    counted = _ok(call_tool("count_matches", {"max_minimum_nights": nights}, tools))
    stats = _ok(call_tool("field_stats", {"field": "price", "max_minimum_nights": nights}, tools))

    assert counted["count"] == stats["matches"] == len(_that_take(corpus, nights)) > 0
    # One stating no longest stay takes any, and is not said to have been left out.
    assert "excludes_unknown" not in counted


@pytest.mark.parametrize("sent", [{"max_minimum_nights": 30}, {}], ids=["raised", "left out"])
def test_loosening_the_shortest_stay_does_not_bring_back_a_place_that_takes_less(
    corpus: Connection, retriever: Retriever, vocabulary: Grounding, sent: dict[str, Any]
) -> None:
    asked = _context(retriever, vocabulary, stay_nights=14)
    bookable = _that_take(corpus, 14, asked=sent.get("max_minimum_nights", 1_000))
    assert _ok(call_tool("count_matches", sent, asked))["count"] == len(bookable)

    # Half of Harbour takes a week at most, and few listings meet the rest, so all are found.
    narrow = {"neighbourhoods": ["Harbour"], "min_rating": 4.4, "max_price": 55}
    harbour = _ids_matching(
        corpus,
        retriever,
        resolve_names(NamedFilters.model_validate(narrow), vocabulary).filters,
    )
    arguments = {**sent, **narrow, "semantic_query": "flat", "limit": 20}
    found = {row["id"] for row in _ok(call_tool("search_listings", arguments, asked))["listings"]}
    assert found == harbour & bookable
    assert found and harbour - bookable


def test_a_search_the_stay_leaves_short_still_finds_every_place_that_matches(
    corpus: Connection, pool: Pool, retriever: Retriever
) -> None:
    """It is tested on what the scan returned, so the index alone comes back short."""
    asked = Filters(max_minimum_nights=14, stay_nights=14)
    by_index = SETTINGS.model_copy(update={"search_method": "brindle_index"})
    index_alone = Retriever.from_pool(
        pool, UnitEncoder(), settings=by_index.model_copy(update={"exact_when_short": False})
    )
    alone = index_alone.search(asked, "flat", limit=EF_SEARCH)
    assert 0 < alone.attempt.rows < EF_SEARCH

    few = asked.model_copy(update={"min_price": 330.0})
    dear = corpus.execute("SELECT id FROM listings WHERE price_gbp >= 330::real")
    matching = _that_take(corpus, 14) & {int(row[0]) for row in dear}
    assert 0 < len(matching) < EF_SEARCH

    for either in (retriever, Retriever.from_pool(pool, UnitEncoder(), settings=by_index)):
        checked = either.search(asked, "flat", limit=EF_SEARCH)
        assert (checked.attempt.exact, checked.attempt.rows) == (True, EF_SEARCH)
        assert checked.candidates == retriever.search_exact(asked, "flat", limit=EF_SEARCH)

        result = either.search(few, "flat", limit=EF_SEARCH)
        assert result.attempt.found_all
        assert {candidate.id for candidate in result.candidates} == matching


class _OnConnection:
    """A `ListingSource` reading through one connection the test controls."""

    def __init__(self, conn: Connection, lookups: Lookups) -> None:
        self._conn = conn
        self._lookups = lookups

    @property
    def lookups(self) -> Lookups:
        return self._lookups

    def search(self, *args: object, **kwargs: object) -> Any:
        raise AssertionError("not searched in this test")

    @contextmanager
    def read_transaction(self) -> Iterator[Connection]:
        with self._conn.transaction():
            yield self._conn


def test_a_listing_with_no_embedding_is_not_counted(
    corpus: Connection, retriever: Retriever, vocabulary: Grounding
) -> None:
    """A ranked scan never returns one, so a count that included it would
    promise the agent a listing no search can find. Added and rolled back."""
    filters = resolve_names(NamedFilters(neighbourhoods=("Riverside",)), vocabulary).filters
    with psycopg.connect(_conninfo(), connect_timeout=5) as conn:
        source = _OnConnection(conn, retriever.lookups)
        before = count_listings(filters, source).count
        conn.execute(
            "INSERT INTO listings (source_listing_id, name, neighbourhood_id, room_type_id, "
            "property_type_id, latitude, longitude, accommodates, minimum_nights, "
            "number_of_reviews) VALUES (1, 'Unembedded', %s, 1, 1, 51.5, -0.1, 2, 1, 0)",
            (filters.neighbourhood_ids[0],),
        )
        unembedded = conn.execute(
            "SELECT count(*) FROM listings WHERE neighbourhood_id = %s",
            (filters.neighbourhood_ids[0],),
        ).fetchone()
        assert unembedded is not None and unembedded[0] == before + 1
        assert count_listings(filters, source).count == before
        conn.rollback()


# ------------------------------------------------------------ field_stats --


#: Written out rather than read back from the code, which is what it checks.
COLUMN_OF = {
    "price": "price_gbp",
    "accommodates": "accommodates",
    "bedrooms": "bedrooms",
    "beds": "beds",
    "bathrooms": "bathrooms",
    "minimum_nights": "minimum_nights",
    "rating": "rating",
    "location_score": "location_score",
    "reviews": "number_of_reviews",
}


def _independent_values(
    corpus: Connection, column: str, neighbourhood: int | None, min_accommodates: int | None
) -> list[Any]:
    """The column's values over a simple filter set, by a query written out by hand."""
    query = sql.SQL(
        "SELECT {column} FROM listings WHERE embedding IS NOT NULL "
        "AND (%(n)s::int IS NULL OR neighbourhood_id = %(n)s) "
        "AND (%(a)s::int IS NULL OR accommodates >= %(a)s)"
    ).format(column=sql.Identifier(column))
    return [row[0] for row in corpus.execute(query, {"n": neighbourhood, "a": min_accommodates})]


@pytest.mark.parametrize("field", list(STATS_COLUMNS))
@pytest.mark.parametrize("narrowed", [False, True], ids=["everything", "harbour for two"])
def test_field_stats_match_the_values_read_and_summarised_independently(
    corpus: Connection,
    vocabulary: Grounding,
    tools: ToolContext,
    field: str,
    narrowed: bool,
) -> None:
    arguments: dict[str, Any] = {"field": field}
    neighbourhood = min_accommodates = None
    if narrowed:
        arguments |= {"neighbourhoods": ["Harbour"], "min_accommodates": 2}
        neighbourhood, min_accommodates = vocabulary.neighbourhoods["Harbour"], 2
    values = _independent_values(corpus, COLUMN_OF[field], neighbourhood, min_accommodates)
    published = [
        float4_value(value) if isinstance(value, float) else value
        for value in values
        if value is not None
    ]

    stats = _ok(call_tool("field_stats", arguments, tools))

    assert stats["matches"] == len(values)
    assert stats["non_null"] == len(published)
    assert (stats["non_null"] < stats["matches"]) == (field in ("price", "bedrooms", "rating"))
    assert stats["min"] == pytest.approx(min(published), abs=0.005)
    assert stats["max"] == pytest.approx(max(published), abs=0.005)
    assert stats["median"] == pytest.approx(statistics.median(published), abs=0.005)


def test_the_fixture_tells_every_field_apart(corpus: Connection) -> None:
    """So a field reading its neighbour's column could not pass by coincidence."""
    summaries = {}
    for field, column in COLUMN_OF.items():
        values = [v for v in _independent_values(corpus, column, None, None) if v is not None]
        summaries[field] = (round(min(values), 2), statistics.median(values), round(max(values), 2))
    assert len(set(summaries.values())) == len(summaries), summaries


def test_the_median_is_interpolated_between_the_two_middle_values(
    corpus: Connection, tools: ToolContext
) -> None:
    """Over values where the two ways of taking a median really differ."""
    for floor in range(40, 300):
        arguments = {"min_price": floor, "max_price": floor + 1}
        values = [
            row[0]
            for row in corpus.execute(
                "SELECT price_gbp FROM listings WHERE price_gbp >= %s AND price_gbp <= %s",
                (floor, floor + 1),
            )
        ]
        if values and statistics.median(values) != statistics.median_low(values):
            stats = _ok(call_tool("field_stats", {"field": "price", **arguments}, tools))
            assert stats["median"] == statistics.median(values) == floor + 0.5
            return
    pytest.fail("no price window in the fixture has two different middle values")


def test_stats_over_no_listings_are_null(tools: ToolContext) -> None:
    stats = _ok(
        call_tool(
            "field_stats",
            {"field": "price", "neighbourhoods": ["Riverside"], "min_price": 10_000},
            tools,
        )
    )
    assert stats == {
        "field": "price",
        "matches": 0,
        "non_null": 0,
        "min": None,
        "median": None,
        "max": None,
        "excludes_unknown": ["min_price"],
    }


def test_every_field_on_the_allowlist_is_a_numeric_column_of_listings(corpus: Connection) -> None:
    types = dict(
        corpus.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = %s AND table_name = 'listings'",
            (SCHEMA,),
        ).fetchall()
    )
    numeric = {"smallint", "integer", "bigint", "real", "double precision"}
    for field, column in STATS_COLUMNS.items():
        assert types.get(column) in numeric, f"{field} -> {column} is {types.get(column)}"


# -------------------------------------------------------- search_listings --


def test_a_search_returns_no_more_than_the_count_and_every_row_fits_the_filters(
    corpus: Connection, tools: ToolContext
) -> None:
    arguments = {"neighbourhoods": ["Harbour"], "max_price": 150, "min_accommodates": 3}
    count = _ok(call_tool("count_matches", arguments, tools))["count"]
    outcome = call_tool(
        "search_listings", {**arguments, "semantic_query": "flat", "limit": 20}, tools
    )
    body = _ok(outcome)

    assert 0 < body["returned"] <= min(count, 20)
    assert isinstance(outcome.result, SearchListingsResult)
    assert outcome.result.search.attempt.rows == body["returned"]
    for row in body["listings"]:
        assert row["neighbourhood"] == "Harbour"
        assert row["price"] is not None and row["price"] <= 150
        assert row["accommodates"] >= 3
    assert body["excludes_unknown"] == ["max_price"]


def test_a_search_of_many_areas_has_nothing_to_warn_of(tools: ToolContext) -> None:
    arguments = COUNTED["a disjunction past the fan-out cap"]
    body = _ok(call_tool("search_listings", {**arguments, "semantic_query": "flat"}, tools))
    assert body["returned"] == body["limit"]
    assert "post_filtered" not in body and "note" not in body


def test_a_search_that_fails_raises_and_is_never_an_empty_result(
    monkeypatch: pytest.MonkeyPatch, tools: ToolContext
) -> None:
    def refuse(*args: object) -> list[Any]:
        raise psycopg.OperationalError("server closed the connection unexpectedly")

    monkeypatch.setattr(search_module, "_fetch_branch", refuse)
    with pytest.raises(RetrievalError, match="failed, and nothing is returned"):
        call_tool("search_listings", {"semantic_query": "flat"}, tools)


# ------------------------------------------------------------ get_listing --


def test_get_listing_returns_the_stored_fields_by_name(
    corpus: Connection, tools: ToolContext
) -> None:
    body = _ok(call_tool("get_listing", {"listing_id": 1}, tools))
    stored = corpus.execute(
        "SELECT price_gbp, accommodates, rating, number_of_reviews, amenities "
        "FROM listings WHERE id = 1"
    ).fetchone()
    assert stored is not None
    price, accommodates, rating, reviews, amenities = stored

    assert body["id"] == 1
    assert body["name"] == "Listing 1 & garden"
    assert body["neighbourhood"] == NEIGHBOURHOODS[0]
    assert body["price"] == float4_value(price)
    assert body["accommodates"] == accommodates
    assert body["rating"] == float4_value(rating)
    assert body["reviews"] == reviews
    assert body["amenities"] == sorted(amenities, key=lambda name: (name.casefold(), name))
    assert not {"description", "source_listing_id", "latitude", "longitude"} & set(body)


def test_get_listing_refuses_an_id_that_does_not_exist(tools: ToolContext) -> None:
    outcome = call_tool("get_listing", {"listing_id": LISTINGS + 1_000}, tools)
    assert outcome.error is not None
    assert outcome.error.code == "not_found"


# ------------------------------------------------------------ get_reviews --


def test_get_reviews_returns_the_newest_first_with_names_removed(tools: ToolContext) -> None:
    body = _ok(call_tool("get_reviews", {"listing_id": REVIEWED, "limit": 3}, tools))
    assert body["stored"] == len(REVIEWS)
    assert [review["date"] for review in body["reviews"]] == [
        written.isoformat() for written, _ in reversed(REVIEWS[1:])
    ]
    newest = body["reviews"][0]["text"]
    assert "Marisol" not in newest
    assert newest.count(NAME_PLACEHOLDER) == 2
    assert "<br" not in newest
    assert "Quiet street" in newest


def test_reviews_of_the_same_day_come_back_in_one_fixed_order(tools: ToolContext) -> None:
    body = _ok(call_tool("get_reviews", {"listing_id": SAME_DAY, "limit": 3}, tools))
    assert [review["text"] for review in body["reviews"]] == list(reversed(SAME_DAY_REVIEWS))


def test_a_listing_with_no_reviews_returns_none(tools: ToolContext) -> None:
    assert _ok(call_tool("get_reviews", {"listing_id": UNREVIEWED}, tools)) == {
        "stored": 0,
        "reviews": [],
    }


def test_get_reviews_refuses_an_id_that_does_not_exist(tools: ToolContext) -> None:
    outcome = call_tool("get_reviews", {"listing_id": LISTINGS + 1_000}, tools)
    assert outcome.error is not None
    assert outcome.error.code == "not_found"


# ------------------------------------------- ranking, and what may be cited --


class _OneConnectionPool:
    """A pool that hands out the one connection the test controls."""

    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    @contextmanager
    def connection(self) -> Iterator[Connection]:
        yield self._conn


@pytest.mark.parametrize("arguments", list(COUNTED.values()), ids=list(COUNTED))
def test_a_listing_meets_the_request_exactly_when_an_unlimited_search_would_match_it(
    corpus: Connection, retriever: Retriever, vocabulary: Grounding, arguments: dict[str, Any]
) -> None:
    """Every listing in the table, so NULLs and values exactly on a bound are covered."""
    filters = resolve_names(NamedFilters.model_validate(arguments), vocabulary).filters
    measured = retriever.measure(range(1, LISTINGS + 1), filters, "flat")
    assert len(measured) == LISTINGS
    meets = {listing_id for listing_id, found in measured.items() if not found.missed}
    assert meets == _unlimited_search_ids(corpus, retriever, vocabulary, arguments)
    # And a listing is said to break a filter when a search on that one alone leaves it out.
    for name, alone in filters.apart().items():
        broken = {listing_id for listing_id, found in measured.items() if name in found.missed}
        assert broken == set(measured) - _ids_matching(corpus, retriever, alone), name


@pytest.mark.parametrize(
    "filters",
    [
        Filters(amenities=(OTHER_PETS,)),
        Filters(near=NearFilter(latitude=51.5, longitude=-0.3, radius_km=8)),
        Filters(amenities=(OTHER_PETS,), max_price=200, min_rating=4.2),
    ],
    ids=["an amenity with no column", "a radius", "an amenity with no column, and bounds"],
)
def test_filters_no_tool_argument_expresses_agree_with_a_search_too(
    corpus: Connection, retriever: Retriever, filters: Filters
) -> None:
    measured = retriever.measure(range(1, LISTINGS + 1), filters, "flat")
    meets = {listing_id for listing_id, found in measured.items() if not found.missed}
    assert meets == _ids_matching(corpus, retriever, filters)
    assert 0 < len(meets) < LISTINGS


def test_measuring_that_outlasts_the_query_budget_raises(
    corpus: Connection, retriever: Retriever
) -> None:
    """Held up by a lock, as a reload would hold it. `lock_timeout` only keeps a
    measurement with no time limit of its own from hanging the suite."""
    with (
        psycopg.connect(_conninfo(), connect_timeout=5) as reload,
        psycopg.connect(_conninfo(), connect_timeout=5, autocommit=True) as conn,
    ):
        conn.execute("SET lock_timeout = '5s'")
        reload.execute("LOCK TABLE listings IN ACCESS EXCLUSIVE MODE")
        impatient = Retriever(
            _OneConnectionPool(conn),  # type: ignore[arg-type]
            UnitEncoder(),
            settings=SETTINGS.model_copy(update={"query_timeout_s": 0.2}),
            lookups=retriever.lookups,
        )
        with pytest.raises(RetrievalError, match="could not measure 1 listing") as info:
            impatient.measure([1], Filters(), "flat")
        reload.rollback()
    assert isinstance(info.value.__cause__, psycopg.errors.QueryCanceled)


def test_a_measured_distance_is_the_one_a_search_reports_for_the_same_text(
    retriever: Retriever,
) -> None:
    found = retriever.search(Filters(min_accommodates=2), "flat").candidates
    measured = retriever.measure([c.id for c in found], Filters(), "flat")
    assert len(found) == EF_SEARCH
    assert {c.id: c.distance for c in found} == {
        listing_id: measurement.distance for listing_id, measurement in measured.items()
    }


def test_more_listings_than_ef_search_can_be_measured(retriever: Retriever) -> None:
    ids = range(1, EF_SEARCH * 4)
    assert retriever.measure(ids, Filters(), "flat").keys() == set(ids)


def test_a_listing_that_is_gone_raises_rather_than_going_unmeasured(retriever: Retriever) -> None:
    with pytest.raises(RetrievalError, match=rf"1 of the listings .*first: {LISTINGS + 1}"):
        retriever.measure([1, LISTINGS + 1], Filters(), "flat")


def test_a_listing_with_no_embedding_raises_rather_than_going_unmeasured(
    corpus: Connection, retriever: Retriever
) -> None:
    """It has no distance to rank by. Added and rolled back."""
    with psycopg.connect(_conninfo(), connect_timeout=5) as conn:
        added = conn.execute(
            "INSERT INTO listings (source_listing_id, name, neighbourhood_id, room_type_id, "
            "property_type_id, latitude, longitude, accommodates, minimum_nights, "
            "number_of_reviews) VALUES (1, 'Unembedded', 1, 1, 1, 51.5, -0.1, 2, 1, 0) "
            "RETURNING id"
        ).fetchone()
        assert added is not None
        reader = Retriever(
            _OneConnectionPool(conn),  # type: ignore[arg-type]
            UnitEncoder(),
            settings=SETTINGS,
            lookups=retriever.lookups,
        )
        with pytest.raises(RetrievalError, match=f"no longer have an embedding .first: {added[0]}"):
            reader.measure([1, added[0]], Filters(), "flat")
        conn.rollback()


def test_a_loosened_search_ranks_what_was_asked_for_first(retriever: Retriever) -> None:
    """Two searches, as a loop would run them: the second gives up the price ceiling."""
    asked = Filters(max_price=60, min_accommodates=2)
    parsed = ParseResult(
        filters=asked, semantic_query="flat", unsupported_constraints=(), ungrounded=()
    )
    strict = retriever.search(asked, "flat", limit=5).candidates
    loosened = retriever.search(Filters(min_accommodates=2), "a flat, any price").candidates
    ranked = rank_candidates([*loosened, *strict], parsed, retriever=retriever)

    assert {r.candidate.id for r in ranked} == {c.id for c in (*strict, *loosened)}
    for listing in ranked:
        price = listing.candidate.price_gbp
        assert listing.meets_request == (price is not None and price <= 60)
    meets = [listing.meets_request for listing in ranked]
    assert meets == sorted(meets, reverse=True)
    assert 0 < sum(meets) < len(meets)


def test_the_evidence_for_ranked_listings_is_their_newest_reviews_scrubbed(
    retriever: Retriever,
) -> None:
    parsed = ParseResult(
        filters=Filters(), semantic_query="flat", unsupported_constraints=(), ungrounded=()
    )
    (any_listing,) = retriever.search(Filters(), "flat", limit=1).candidates
    found = [replace(any_listing, id=n) for n in (REVIEWED, UNREVIEWED, SAME_DAY)]
    evidence = fetch_evidence(rank_candidates(found, parsed, retriever=retriever), source=retriever)
    reviews = {item.listing.candidate.id: item.reviews for item in evidence}

    assert [review.date for review in reviews[REVIEWED]] == [
        written for written, _ in reversed(REVIEWS[1:])
    ]
    assert not any("Marisol" in review.text for review in reviews[REVIEWED])
    assert reviews[UNREVIEWED] == ()
    assert [review.text for review in reviews[SAME_DAY]] == list(reversed(SAME_DAY_REVIEWS))


# --------------------------------------------------------------- failures --


@pytest.fixture
def broken(pool: Pool, vocabulary: Grounding) -> ToolContext:
    """Tools whose lookups send an amenity to a column the table does not have.

    The server refuses the statement for real -- the cause is Postgres's own
    error, not a stand-in.
    """
    retriever = Retriever(
        pool,
        UnitEncoder(),
        settings=SETTINGS,
        lookups=Lookups(
            indexed_amenities={PETS: "has_hot_tub"},
            neighbourhoods={},
            room_types={},
            property_types={},
        ),
    )
    return _context(retriever, vocabulary)


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("count_matches", {"amenities": [PETS]}),
        ("field_stats", {"field": "price", "amenities": [PETS]}),
        ("search_listings", {"semantic_query": "flat", "amenities": [PETS]}),
    ],
)
def test_a_statement_the_server_refuses_raises_with_its_error(
    broken: ToolContext, tool: str, arguments: dict[str, Any]
) -> None:
    with pytest.raises(RetrievalError) as info:
        call_tool(tool, arguments, broken)
    assert isinstance(info.value.__cause__, psycopg.errors.UndefinedColumn)


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("count_matches", {}),
        ("field_stats", {"field": "rating"}),
        ("get_listing", {"listing_id": 1}),
        ("get_reviews", {"listing_id": 1}),
        ("search_listings", {"semantic_query": "flat"}),
    ],
)
def test_a_database_that_is_gone_raises_for_every_tool(
    pool: Pool, tools: ToolContext, tool: str, arguments: dict[str, Any]
) -> None:
    pool.close()
    with pytest.raises(RetrievalError) as info:
        call_tool(tool, arguments, tools)
    assert isinstance(info.value.__cause__, psycopg.Error)


def test_a_tool_s_read_is_read_only_and_bounded(retriever: Retriever) -> None:
    with retriever.read_transaction() as conn:
        assert conn.execute("SHOW transaction_read_only").fetchone() == ("on",)
        assert conn.execute("SHOW statement_timeout").fetchone() == ("1min",)
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction), retriever.read_transaction() as conn:
        conn.execute("DELETE FROM reviews")


def test_a_read_outlasting_the_query_budget_is_cancelled(pool: Pool) -> None:
    impatient = Retriever.from_pool(
        pool, UnitEncoder(), settings=SETTINGS.model_copy(update={"query_timeout_s": 0.2})
    )
    with pytest.raises(psycopg.errors.QueryCanceled), impatient.read_transaction() as conn:
        conn.execute("SELECT pg_sleep(5)")


# ------------------------------------------------- the agent, on this database --


@contextmanager
def _everyone_waits() -> Iterator[None]:
    """Hold a lock no read of `listings` can get past, as a stuck migration would."""
    with psycopg.connect(_conninfo()) as blocker:
        blocker.execute("LOCK TABLE listings IN ACCESS EXCLUSIVE MODE")
        yield
        blocker.rollback()


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("count_matches", {}),
        ("field_stats", {"field": "rating"}),
        ("get_listing", {"listing_id": 1}),
        ("get_reviews", {"listing_id": 1}),
        ("search_listings", {"semantic_query": "flat"}),
    ],
)
def test_every_tool_gives_up_when_the_query_s_time_does_and_says_that_was_why(
    retriever: Retriever, vocabulary: Grounding, tool: str, arguments: dict[str, Any]
) -> None:
    """The run ends as out of time rather than as broken only if each one says so."""
    started = time.monotonic()
    held = retriever.with_deadline(lambda: started + 0.3 - time.monotonic())
    with _everyone_waits(), pytest.raises(RetrievalError) as info:
        call_tool(tool, arguments, _context(held, vocabulary))
    assert info.value.timed_out
    assert time.monotonic() - started < 5


def test_measuring_gives_up_when_the_query_s_time_does_and_says_that_was_why(
    retriever: Retriever,
) -> None:
    started = time.monotonic()
    held = retriever.with_deadline(lambda: started + 0.3 - time.monotonic())
    with _everyone_waits(), pytest.raises(RetrievalError) as info:
        held.measure([1], Filters(), "flat")
    assert info.value.timed_out
    assert time.monotonic() - started < 5


def _agent(
    backend: FakeBackend,
    retriever: Retriever,
    vocabulary: Grounding,
    *,
    asked: Filters | None = None,
    **settings: Any,
) -> AgentUpdate:
    parsed = _asking_for(asked or Filters(min_accommodates=2))
    started = time.monotonic()
    return run_agent(
        "a quiet flat for two",
        parsed,
        services=Services(
            settings=SETTINGS.model_copy(update=settings),
            backend=backend,
            grounding=vocabulary,
            retriever=retriever,
        ),
        usage=UsageAccumulator(),
        elapsed_s=lambda: time.monotonic() - started,
    )


def _asking_for(filters: Filters) -> ParseResult:
    return ParseResult(
        filters=filters,
        semantic_query="quiet flat",
        unsupported_constraints=(),
        ungrounded=(),
    )


def test_the_agent_runs_every_tool_against_the_real_thing(
    retriever: Retriever, vocabulary: Grounding
) -> None:
    asked = {"min_accommodates": 2}
    backend = FakeBackend(
        [
            tool_use_turn("count_matches", {**asked, "max_price": 200}),
            tool_use_turn("field_stats", {**asked, "field": "price"}),
            tool_use_turn("search_listings", {**asked, "semantic_query": "quiet flat"}),
            tool_use_turn("get_listing", {"listing_id": REVIEWED}),
            tool_use_turn("get_reviews", {"listing_id": REVIEWED}),
            text_turn("I searched for a quiet flat for two and changed nothing."),
        ]
    )

    update = _agent(backend, retriever, vocabulary)

    assert update["stop_reason"] == "finished"
    assert [call.name for call in update["tool_calls"]] == [
        "count_matches",
        "field_stats",
        "search_listings",
        "get_listing",
        "get_reviews",
    ]
    assert all(call.error is None for call in update["tool_calls"])
    assert len(update["candidates"]) == 10
    assert all(found.accommodates >= 2 for found in update["candidates"])
    assert update["unmet_filters"] == ()


def test_a_database_that_stalls_ends_the_agent_s_run_on_time_with_what_it_had(
    retriever: Retriever, vocabulary: Grounding
) -> None:
    asked = {"min_accommodates": 2, "semantic_query": "quiet flat"}
    with contextlib.ExitStack() as held:

        def search_then_stall(request: LlmRequest) -> FakeTurn:
            if len(backend.calls) == 1:
                return tool_use_turn("search_listings", asked)
            held.enter_context(_everyone_waits())
            return tool_use_turn("search_listings", {**asked, "max_price": 200})

        backend = FakeBackend(router=search_then_stall)
        started = time.monotonic()
        update = _agent(backend, retriever, vocabulary, query_timeout_s=22.0)

    assert update["stop_reason"] == "timeout"
    assert len(update["attempts"]) == 1
    assert len(update["candidates"]) == 10
    # No lower bound: the server times it on the wall clock, which can jump.
    assert time.monotonic() - started < 10


def test_what_a_run_out_of_time_found_can_still_be_ranked_and_quoted(
    retriever: Retriever, vocabulary: Grounding
) -> None:
    """The agent searches as asked, then with no ceiling and in other words, then stalls."""
    asked = Filters(min_accommodates=2, max_price=100)
    with contextlib.ExitStack() as held:

        def search_twice_then_stall(request: LlmRequest) -> FakeTurn:
            search = {"min_accommodates": 2, "semantic_query": "quiet flat"}
            if len(backend.calls) == 1:
                return tool_use_turn("search_listings", {**search, "max_price": 100})
            if len(backend.calls) == 2:
                return tool_use_turn("search_listings", {**search, "semantic_query": "calm home"})
            held.enter_context(_everyone_waits())
            return tool_use_turn("search_listings", {**search, "max_price": 200})

        backend = FakeBackend(router=search_twice_then_stall)
        update = _agent(backend, retriever, vocabulary, asked=asked, query_timeout_s=22.0)

    assert update["stop_reason"] == "timeout"
    found = {candidate.id for candidate in update["candidates"]}
    assert len(found) > max(attempt.rows for attempt in update["attempts"]), (
        "each search must have found something the other did not"
    )
    ranked = rank_candidates(update["candidates"], _asking_for(asked), retriever=retriever)

    assert {listing.candidate.id for listing in ranked} == found
    met = [listing.meets_request for listing in ranked]
    assert met == sorted(met, reverse=True)
    assert set(met) == {True, False}, "the second search must find something over the ceiling"
    for listing in ranked:
        price = listing.candidate.price_gbp
        assert listing.meets_request == (price is not None and price <= 100)

    evidence = fetch_evidence(ranked[:5], source=retriever)
    assert [item.listing for item in evidence] == list(ranked[:5])
