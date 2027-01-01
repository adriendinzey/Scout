"""The search path, end to end, against a real Brindle index on a synthetic fixture.

Scout's real migrations in a throwaway schema, listings invented here, and the
index built by the same code `scout data index` runs -- never real data. The
encoder is a deterministic stand-in of the configured width, so no model is
loaded.

What is asserted is what fails *silently* everywhere else:

* `brindle.ef_search` actually in force -- without it a 100-row search returns
  64 rows and no error;
* every returned row satisfying every filter, and the plan still taking each
  pushed-down filter as `Index Cond` -- checked on the statements the search
  really executed, in the transaction it really executed them in;
* a database failure raising rather than coming back as "no results", including
  a failure partway through a fan-out;
* the record of a search saying truly whether the index answered it;
* one pooled connection serving search after search.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Final

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import DictRow, TupleRow

from scout.config import Settings, get_settings
from scout.data.amenities import indexed_amenity_columns, indexed_amenity_names
from scout.data.index import BRINDLE_INDEX, build_indexes, plan_nodes, render_plan
from scout.data.migrate import apply_migrations, default_migrations_dir
from scout.retrieval import search as search_module
from scout.retrieval.filters import Filters, NearFilter
from scout.retrieval.pool import APPLICATION_NAME, Pool, open_pool
from scout.retrieval.query import (
    _SCALAR_FILTERS,
    FLOAT4_COLUMNS,
    RetrievalQuery,
    where_clause,
)
from scout.retrieval.search import (
    Lookups,
    RetrievalError,
    Retriever,
    SearchResult,
    merge_candidates,
)
from tests.integration.graph_corpus import FROM_THE_INDEX

pytestmark = pytest.mark.integration

Connection = psycopg.Connection[TupleRow]

TEST_SCHEMA = "scout_retrieve_test"
BARE_SCHEMA = "scout_retrieve_test_unindexed"
DIMS = 8
LISTINGS = 3_000
EF_SEARCH = 100
# Brindle's own default, which is what a search would run at if it forgot to
# set its own. A test relying on the gap needs the pool to be larger than this.
BRINDLE_DEFAULT_EF_SEARCH = 64

SETTINGS = Settings(  # type: ignore[call-arg]
    _env_file=None,
    search_method="brindle_index",
    embedding_dims=DIMS,
    ef_search=EF_SEARCH,
    candidate_pool=EF_SEARCH,
    disjunction_fanout_cap=4,
)
#: A search that is the index's own, however little it finds.
INDEX_ALONE = SETTINGS.model_copy(update={"exact_when_short": False})

# A second spelling of an indexed amenity, as the snapshot has dozens of: a
# filter naming it must reach the same column as the canonical name.
PETS_ALIAS = "Pets welcome"


class TextEncoder:
    """A deterministic unit vector per text, shaped like the fixture's vectors."""

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        vectors = []
        for text in texts:
            seed = sum(map(ord, text)) * 0.013
            raw = [math.sin(seed + d) + 1.1 for d in range(DIMS)]
            norm = math.sqrt(sum(x * x for x in raw))
            vectors.append([x / norm for x in raw])
        return vectors


def _search_path(schema: str) -> sql.Composed:
    return sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema))


def _conninfo(schema: str, *, steered: bool = True) -> str:
    """This sandbox's database, with `listings` resolving to the test schema.

    ``steered``, Postgres answers from the index, as it does on a table the size of a
    city's. One this small it reads instead, because that is quicker.
    """
    options = f"-c search_path={schema},public {FROM_THE_INDEX if steered else ''}"
    return make_conninfo(get_settings().database_url, options=options)


@pytest.fixture(scope="module")
def admin() -> Iterator[Connection]:
    dsn = get_settings().database_url
    try:
        connection = psycopg.connect(dsn, connect_timeout=5, autocommit=True)
    except psycopg.Error as exc:
        pytest.skip(f"database not reachable at {dsn}: {exc}")
    with connection:
        for schema in (TEST_SCHEMA, BARE_SCHEMA):
            connection.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema))
            )
        yield connection
        for schema in (TEST_SCHEMA, BARE_SCHEMA):
            connection.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema))
            )


def _schema_exists(conn: Connection, schema: str) -> bool:
    row = conn.execute("SELECT to_regnamespace(%s) IS NOT NULL", (schema,)).fetchone()
    return row == (True,)


def _migrate(conn: Connection, schema: str, directory: Path | None = None) -> None:
    conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    conn.execute(_search_path(schema))
    apply_migrations(conn, directory)


@pytest.fixture(scope="module")
def corpus(admin: Connection, tmp_path_factory: pytest.TempPathFactory) -> Connection:
    """`LISTINGS` embedded listings with every filterable column varied, indexed.

    Read-only once built, so one build serves the module. Every 9th rating,
    11th price and 13th bedroom count is NULL, so NULL exclusion has something
    to exclude; every 7th listing allows pets -- not every 5th, which would
    put them all in one neighbourhood -- and every 2nd has wifi.

    Its longest stays are not filled in: the rows and the indexes are here before the
    column is, as in a database loaded before Scout read it.
    """
    before = tmp_path_factory.mktemp("migrations")
    for migration in default_migrations_dir().glob("*.sql"):
        if migration.name < "0005":
            (before / migration.name).write_bytes(migration.read_bytes())
    _migrate(admin, TEST_SCHEMA, before)
    admin.execute(
        "INSERT INTO neighbourhoods (name) SELECT 'Area ' || g FROM generate_series(1, 5) g"
    )
    admin.execute("INSERT INTO room_types (name) VALUES ('Entire home/apt'), ('Private room')")
    admin.execute("INSERT INTO property_types (name) VALUES ('Entire rental unit'), ('Loft')")
    for name, column in zip(indexed_amenity_names(), indexed_amenity_columns(), strict=True):
        admin.execute(
            "INSERT INTO amenities (name, indexed_column, is_canonical) VALUES (%s, %s, true)",
            (name, column),
        )
    admin.execute(
        "INSERT INTO amenities (name, indexed_column) VALUES (%s, 'has_pets_allowed')",
        (PETS_ALIAS,),
    )
    # Spellings with no column: a filter on one is an array post-filter.
    admin.execute("INSERT INTO amenities (name) VALUES ('Wifi'), ('Kitchen')")

    admin.execute(
        """
        INSERT INTO listings (
            source_listing_id, name, neighbourhood_id, room_type_id, property_type_id,
            latitude, longitude, price_gbp, accommodates, bedrooms, beds, bathrooms,
            minimum_nights, rating, location_score, number_of_reviews, instant_bookable,
            host_is_superhost, amenities, has_pets_allowed, embedding
        )
        SELECT 10000 + g, 'Listing ' || g,
               n.ids[1 + g %% 5], r.ids[1 + g %% 2], p.ids[1 + (g / 7) %% 2],
               51.3 + (g %% 40) * 0.01, -0.5 + (g %% 80) * 0.01,
               CASE WHEN g %% 11 = 0 THEN NULL ELSE (40 + (g * 7) %% 400)::float4 END,
               (g %% 6 + 1)::int2,
               CASE WHEN g %% 13 = 0 THEN NULL ELSE (g %% 4)::int2 END,
               (g %% 5)::int2, (1 + g %% 3)::float4, 1 + g %% 10,
               CASE WHEN g %% 9 = 0 THEN NULL ELSE (3.0 + (g %% 20) / 10.0)::float4 END,
               (3.5 + (g %% 15) / 10.0)::float4, g %% 50, g %% 4 = 0, g %% 3 = 0,
               array_remove(ARRAY[
                   CASE WHEN g %% 2 = 0 THEN 'Wifi' END,
                   CASE WHEN g %% 3 = 0 THEN 'Kitchen' END,
                   CASE WHEN g %% 7 = 0 THEN 'Pets allowed' END
               ], NULL),
               g %% 7 = 0,
               (SELECT array_agg((sin(g * 0.37 + d) + 1.1)::real ORDER BY d)
                  FROM generate_series(0, %s - 1) d)::real[]::brindle_vector
        FROM generate_series(0, %s - 1) g,
             (SELECT array_agg(id ORDER BY id) AS ids FROM neighbourhoods) n,
             (SELECT array_agg(id ORDER BY id) AS ids FROM room_types) r,
             (SELECT array_agg(id ORDER BY id) AS ids FROM property_types) p
        """,
        (DIMS, LISTINGS),
    )
    # Unit length, as the embed step guarantees.
    admin.execute(
        """
        UPDATE listings SET embedding = (
            SELECT array_agg(v / norm ORDER BY o)::real[]::brindle_vector
            FROM unnest(embedding::real[]) WITH ORDINALITY AS u(v, o),
                 (SELECT sqrt(sum(x * x)) AS norm FROM unnest(embedding::real[]) x) s
        )
        """
    )
    admin.execute("ANALYZE listings")
    build_indexes(admin, dims=DIMS, ef_search=EF_SEARCH)
    # Before the migration nothing can be searched, and it says what to do before anything is
    # paid for.
    with (
        open_pool(_conninfo(TEST_SCHEMA), max_size=1) as opened,
        pytest.raises(RetrievalError, match="no maximum_nights column; run `scout data migrate`"),
    ):
        Retriever.from_pool(opened, TextEncoder(), settings=SETTINGS)
    assert apply_migrations(admin) == ["0005"]
    return admin


def _ids(conn: Connection, table: str) -> dict[str, int]:
    query = sql.SQL("SELECT name, id FROM {}").format(sql.Identifier(TEST_SCHEMA, table))
    return {str(name): int(lookup_id) for name, lookup_id in conn.execute(query)}


@pytest.fixture(scope="module")
def neighbourhoods(corpus: Connection) -> dict[str, int]:
    return _ids(corpus, "neighbourhoods")


@pytest.fixture(scope="module")
def room_types(corpus: Connection) -> dict[str, int]:
    return _ids(corpus, "room_types")


@pytest.fixture
def pool(corpus: Connection) -> Iterator[Pool]:
    with open_pool(_conninfo(TEST_SCHEMA), max_size=2) as opened:
        yield opened


@pytest.fixture
def retriever(pool: Pool) -> Retriever:
    return Retriever.from_pool(pool, TextEncoder(), settings=SETTINGS)


def _listing_rows(conn: Connection, ids: Sequence[int], where: str) -> int:
    """How many of `ids` satisfy a condition, read independently of the search."""
    row = conn.execute(
        sql.SQL("SELECT count(*) FROM {} WHERE id = ANY(%s) AND ({})").format(
            sql.Identifier(TEST_SCHEMA, "listings"), sql.SQL(where)
        ),
        (list(ids),),
    ).fetchone()
    assert row is not None
    return int(row[0])


# --------------------------------------------------------------- results --


def test_a_search_returns_ranked_candidates_that_satisfy_every_filter(
    corpus: Connection, retriever: Retriever, neighbourhoods: dict[str, int]
) -> None:
    filters = Filters(
        neighbourhood_ids=(neighbourhoods["Area 2"],),
        max_price=300.0,
        min_accommodates=2,
        min_rating=3.5,
        amenities=("Pets allowed",),
    )
    result = retriever.search(filters, "quiet flat with a garden", limit=20)

    assert result.candidates, "a filter set with many matches returned nothing"
    for candidate in result.candidates:
        assert candidate.neighbourhood == "Area 2"
        assert candidate.price_gbp is not None and candidate.price_gbp <= 300.0
        assert candidate.accommodates >= 2
        assert candidate.rating is not None and candidate.rating >= 3.5
    ids = [c.id for c in result.candidates]
    assert _listing_rows(corpus, ids, "NOT has_pets_allowed") == 0
    distances = [(c.distance, c.id) for c in result.candidates]
    assert distances == sorted(distances), "candidates are not in rank order"
    # NULL semantics, recorded so the answer can say who was left out.
    assert set(result.attempt.null_excluding_columns) == {"price_gbp", "rating"}
    assert not result.attempt.post_filtered


def test_a_search_matching_nothing_is_an_empty_result_not_an_error(
    retriever: Retriever,
) -> None:
    """Over-constrained is a normal outcome, and distinct from a failure."""
    result = retriever.search(Filters(min_price=5_000.0), "anything at all")
    assert result.candidates == ()
    assert result.attempt.rows == 0
    assert [branch.rows for branch in result.attempt.branches] == [0]


def test_the_attempt_records_what_was_searched_and_what_came_back(
    retriever: Retriever,
) -> None:
    filters = Filters(max_price=200.0, min_accommodates=3)
    result = retriever.search(filters, "bright loft", limit=15)
    attempt = result.attempt

    assert attempt.filters == filters
    assert attempt.semantic_query == "bright loft"
    assert (attempt.limit, attempt.ef_search) == (15, EF_SEARCH)
    # The real count, not the requested one.
    assert attempt.rows == len(result.candidates) == 15
    assert len(attempt.branches) == 1
    assert attempt.branches[0].branch == {}
    assert attempt.branches[0].from_index
    assert attempt.branches[0].rows == 15
    assert attempt.branches[0].latency_ms > 0
    assert attempt.embed_ms >= 0
    assert attempt.latency_ms >= attempt.embed_ms + attempt.branches[0].latency_ms
    assert not attempt.exact and not attempt.post_filtered


# ------------------------------------------------------------ ef_search --


def test_ef_search_is_raised_for_the_search_and_reset_after_it(
    pool: Pool, retriever: Retriever
) -> None:
    """Brindle's default is 64, and a ranked scan returns at most ef_search rows."""
    assert EF_SEARCH > BRINDLE_DEFAULT_EF_SEARCH
    # The retriever was prepared without a ranked scan, so the extension is not
    # loaded on this backend yet and the search sets a placeholder. It has to
    # survive the extension loading partway through the same transaction.
    with pool.connection() as conn:
        assert conn.execute("SELECT current_setting('brindle.ef_search', true)").fetchone() == (
            None,
        )

    result = retriever.search(Filters(), "anywhere", limit=EF_SEARCH)

    assert result.attempt.rows == EF_SEARCH, (
        f"asked for {EF_SEARCH} with no filter over {LISTINGS} listings and got "
        f"{result.attempt.rows}; brindle.ef_search was not in force"
    )
    # Transaction-local: the pooled connection is handed back at the default.
    with pool.connection() as conn:
        assert conn.execute("SHOW brindle.ef_search").fetchone() == (
            str(BRINDLE_DEFAULT_EF_SEARCH),
        )


def test_a_repeated_search_is_planned_with_its_values_every_time(
    monkeypatch: pytest.MonkeyPatch, pool: Pool, retriever: Retriever
) -> None:
    """After five runs psycopg prepares a statement, and Postgres may then use
    a generic plan the EXPLAIN tests never saw. Each attempt forces a custom
    plan, for its own transaction only."""
    seen: list[object] = []
    run_branch = search_module._fetch_branch

    def note_plan_mode(cursor: psycopg.Cursor[DictRow], query: RetrievalQuery) -> list[DictRow]:
        row = cursor.execute("SELECT current_setting('plan_cache_mode') AS mode").fetchone()
        assert row is not None
        seen.append(row["mode"])
        return run_branch(cursor, query)

    monkeypatch.setattr(search_module, "_fetch_branch", note_plan_mode)
    with pool.connection() as conn:
        before = conn.execute("SHOW plan_cache_mode").fetchone()
    for _ in range(12):
        retriever.search(Filters(max_price=150.0, min_accommodates=2), "anything", limit=5)

    assert seen == ["force_custom_plan"] * 12
    with pool.connection() as conn:
        assert conn.execute("SHOW plan_cache_mode").fetchone() == before


def test_a_lower_ef_search_left_on_a_pooled_connection_does_not_leak_into_a_search(
    pool: Pool, retriever: Retriever
) -> None:
    """A pooled connection keeps session state. Someone's earlier session-level
    SET must not cap the next search drawn on it."""
    with pool.connection() as conn:
        conn.execute("SET brindle.ef_search = 10")
        conn.commit()
    try:
        result = retriever.search(Filters(), "anywhere", limit=EF_SEARCH)
        assert result.attempt.rows == EF_SEARCH
    finally:
        with pool.connection() as conn:
            conn.execute("RESET brindle.ef_search")
            conn.commit()


# ------------------------------------------------------- fan-out and merge --


def test_disjunctions_fan_out_one_branch_each_and_merge_by_distance(
    retriever: Retriever, neighbourhoods: dict[str, int], room_types: dict[str, int]
) -> None:
    hoods = (neighbourhoods["Area 1"], neighbourhoods["Area 4"])
    rooms = (room_types["Entire home/apt"], room_types["Private room"])
    filters = Filters(neighbourhood_ids=hoods, room_type_ids=rooms, max_price=250.0)
    result = retriever.search(filters, "family house", limit=30)
    attempt = result.attempt

    assert len(attempt.branches) == 4
    assert not attempt.post_filtered
    assert {
        (b.branch["neighbourhood_ids"], b.branch["room_type_ids"]) for b in attempt.branches
    } == {(hood, room) for hood in hoods for room in rooms}
    ids = [c.id for c in result.candidates]
    assert len(ids) == len(set(ids)) == 30, "a listing appears twice, or the pool was not filled"
    assert {c.neighbourhood for c in result.candidates} <= {"Area 1", "Area 4"}
    ranked = [(c.distance, c.id) for c in result.candidates]
    assert ranked == sorted(ranked)
    # Each branch asks for the whole limit and records what it really got. On a
    # filter this selective -- about 150 of 3,000 listings per branch -- Brindle
    # returns fewer than it was asked for, so the count is not assumed.
    assert all(0 < b.rows <= 30 for b in attempt.branches)
    assert sum(b.rows for b in attempt.branches) >= attempt.rows == 30

    # The fan-out is exactly the merge of the four single-branch searches.
    singles: list[SearchResult] = [
        retriever.search(
            Filters(neighbourhood_ids=(hood,), room_type_ids=(room,), max_price=250.0),
            "family house",
            limit=30,
        )
        for hood in hoods
        for room in rooms
    ]
    expected = merge_candidates((single.candidates for single in singles), limit=30)
    assert result.candidates == expected


def test_past_the_fanout_cap_one_query_takes_the_whole_list_into_the_index(
    retriever: Retriever, neighbourhoods: dict[str, int], executed_plans: list[dict[str, Any]]
) -> None:
    every = tuple(neighbourhoods.values())
    assert len(every) > SETTINGS.disjunction_fanout_cap
    attempt = retriever.search(Filters(neighbourhood_ids=every), "anything", limit=20).attempt

    assert (attempt.rows, attempt.exact, attempt.post_filter_columns) == (20, False, ())
    (plan,) = executed_plans
    scan = _brindle_scan(plan)
    assert "neighbourhood_id = ANY" in str(scan["Index Cond"]), render_plan(plan)
    assert "neighbourhood_id" not in str(scan.get("Filter", "")), render_plan(plan)


def _true_nearest(
    conn: Connection, retriever: Retriever, filters: Filters, where: str
) -> list[int]:
    """Every listing satisfying `where`, nearest first, found without the search's SQL."""
    table = sql.Identifier(TEST_SCHEMA, "listings")
    ids = [
        int(row[0])
        for row in conn.execute(
            sql.SQL("SELECT id FROM {} WHERE {}").format(table, sql.SQL(where))
        ).fetchall()
    ]
    measured = retriever.measure(ids, filters, QUERY_TEXT)
    assert not any(found.missed for found in measured.values())
    return sorted(ids, key=lambda listing_id: (measured[listing_id].distance, listing_id))


def _index_alone(retriever: Retriever) -> Retriever:
    return Retriever.from_pool(retriever._pool, TextEncoder(), settings=INDEX_ALONE)


QUERY_TEXT = "anything"
#: Few listings meet both, so the index's walk ends before it has reached them all.
FEW: Final = Filters(max_price=60, min_rating=4.5)
FEW_SQL: Final = "price_gbp <= 60 AND rating >= 4.5::float4"


def test_a_search_the_index_cuts_short_still_returns_every_match(
    corpus: Connection, retriever: Retriever
) -> None:
    truth = _true_nearest(corpus, retriever, FEW, FEW_SQL)
    alone = _index_alone(retriever).search(FEW, QUERY_TEXT, limit=EF_SEARCH).attempt
    assert 0 < len(truth) < EF_SEARCH
    assert alone.rows < len(truth), "the index found them all, so this proves nothing"

    result = retriever.search(FEW, QUERY_TEXT, limit=EF_SEARCH)

    assert [found.id for found in result.candidates] == truth
    assert result.attempt.exact and result.attempt.found_all
    assert result.attempt.index_rows == alone.rows


def test_a_condition_checked_after_the_scan_cannot_leave_a_search_short(
    corpus: Connection, retriever: Retriever
) -> None:
    """Hundreds match, but few of the closest 100 do. The closest 50 of them come back."""
    filters, limit = Filters(amenities=("Wifi", "Kitchen")), 50
    truth = _true_nearest(corpus, retriever, filters, "amenities @> ARRAY['Wifi', 'Kitchen']")
    alone = _index_alone(retriever).search(filters, QUERY_TEXT, limit=limit).attempt
    assert alone.rows < limit < len(truth)

    result = retriever.search(filters, QUERY_TEXT, limit=limit)

    assert [found.id for found in result.candidates] == truth[:limit]
    assert result.attempt.exact
    assert not result.attempt.found_all, "it filled its limit, so more may match"


def test_past_the_fanout_cap_a_short_result_is_every_match_too(
    corpus: Connection, retriever: Retriever, neighbourhoods: dict[str, int]
) -> None:
    filters = FEW.model_copy(update={"neighbourhood_ids": tuple(neighbourhoods.values())})

    result = retriever.search(filters, QUERY_TEXT, limit=EF_SEARCH)

    assert len(result.attempt.branches) == 1
    assert [found.id for found in result.candidates] == _true_nearest(
        corpus, retriever, filters, FEW_SQL
    )


def test_a_search_that_fills_its_limit_reads_no_more_than_the_index(
    retriever: Retriever, executed_plans: list[dict[str, Any]]
) -> None:
    result = retriever.search(Filters(max_price=200), QUERY_TEXT, limit=10)

    assert result.attempt.rows == result.attempt.index_rows == 10
    assert not result.attempt.exact and not result.attempt.found_all
    assert len(executed_plans) == 1


def test_with_the_check_off_a_short_result_is_the_index_s_own(
    retriever: Retriever, executed_plans: list[dict[str, Any]]
) -> None:
    """How the index is measured: nothing exact may be counted as its work."""
    result = _index_alone(retriever).search(FEW, QUERY_TEXT, limit=EF_SEARCH)

    assert result.attempt.rows == result.attempt.index_rows < EF_SEARCH
    assert not result.attempt.exact and not result.attempt.found_all
    assert len(executed_plans) == 1


def test_a_check_that_fails_raises_rather_than_returning_what_the_index_found(
    retriever: Retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(conn: Connection, query: RetrievalQuery) -> None:
        raise psycopg.errors.QueryCanceled("canceling statement due to statement timeout")

    monkeypatch.setattr(search_module, "_refuse_an_index", refuse)

    with pytest.raises(RetrievalError) as caught:
        retriever.search(FEW, QUERY_TEXT, limit=EF_SEARCH)
    assert caught.value.timed_out


def test_the_check_gets_only_the_time_the_query_has_left(
    retriever: Retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_branch = search_module._fetch_branch
    limits: list[str] = []

    def note_the_limit(cursor: psycopg.Cursor[DictRow], query: RetrievalQuery) -> list[DictRow]:
        row = cursor.execute("SHOW statement_timeout").fetchone()
        assert row is not None
        limits.append(str(row["statement_timeout"]))
        return run_branch(cursor, query)

    monkeypatch.setattr(search_module, "_fetch_branch", note_the_limit)

    held = retriever.with_deadline(lambda: 7.0)
    assert held.search(FEW, QUERY_TEXT, limit=EF_SEARCH).attempt.exact

    assert limits == ["7s", "7s"]


def test_a_pool_of_one_connection_can_still_check_every_listing(corpus: Connection) -> None:
    """The search gives its connection back first, or the check would wait for ever."""
    with open_pool(_conninfo(TEST_SCHEMA), max_size=1) as single:
        only = Retriever.from_pool(single, TextEncoder(), settings=SETTINGS)
        found = only.with_deadline(lambda: 2.0).search(FEW, QUERY_TEXT, limit=EF_SEARCH)
    assert found.attempt.exact


def test_listings_that_vanish_before_the_check_are_an_error_not_a_complete_answer(
    retriever: Retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One gone is enough, however many others the check found instead."""
    run_branch = search_module._fetch_branch

    def reloaded_in_between(
        cursor: psycopg.Cursor[DictRow], query: RetrievalQuery
    ) -> list[DictRow]:
        rows = run_branch(cursor, query)
        reads.append(rows)
        if len(reads) == 1:
            return rows
        assert len(rows) > len(reads[0])
        return [row for row in rows if row["id"] != reads[0][0]["id"]]

    reads: list[list[DictRow]] = []
    monkeypatch.setattr(search_module, "_fetch_branch", reloaded_in_between)

    with pytest.raises(RetrievalError, match=r"1 of the \d+ listings the index found"):
        retriever.search(FEW, QUERY_TEXT, limit=EF_SEARCH)


def test_a_check_the_query_has_no_time_for_keeps_what_the_index_found(
    retriever: Retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Those listings match. Only the claim that they are all of them is lost."""
    alone = _index_alone(retriever).search(FEW, QUERY_TEXT, limit=EF_SEARCH)

    def cancelled(conn: Connection, query: RetrievalQuery) -> None:
        raise psycopg.errors.QueryCanceled("canceling statement due to statement timeout")

    monkeypatch.setattr(search_module, "_refuse_an_index", cancelled)
    result = retriever.with_deadline(lambda: 1.0).search(FEW, QUERY_TEXT, limit=EF_SEARCH)

    assert alone.candidates and result.candidates == alone.candidates
    assert not result.attempt.exact and not result.attempt.found_all

    with pytest.raises(RetrievalError):  # Cancelled with time to spare: the database failing.
        retriever.with_deadline(lambda: 30.0).search(FEW, QUERY_TEXT, limit=EF_SEARCH)


def test_a_database_that_fails_during_the_check_is_a_failure_however_little_time_is_left(
    retriever: Retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone(conn: Connection, query: RetrievalQuery) -> None:
        raise psycopg.OperationalError("server closed the connection unexpectedly")

    monkeypatch.setattr(search_module, "_refuse_an_index", gone)

    with pytest.raises(RetrievalError):
        retriever.with_deadline(lambda: 1.0).search(FEW, QUERY_TEXT, limit=EF_SEARCH)


# ------------------------------------------- what answered, and saying so --


@pytest.fixture
def unsteered(corpus: Connection) -> Iterator[Retriever]:
    """On connections where Postgres is free to read this small a table, as it then does."""
    with open_pool(_conninfo(TEST_SCHEMA, steered=False), max_size=1) as opened:
        yield Retriever.from_pool(opened, TextEncoder(), settings=SETTINGS)


def test_a_search_postgres_answers_by_reading_the_table_is_recorded_as_exact(
    corpus: Connection, unsteered: Retriever, executed_plans: list[dict[str, Any]]
) -> None:
    """The index did none of it, so it gets no credit, and nothing is left to check."""
    truth = _true_nearest(corpus, unsteered, FEW, FEW_SQL)
    short = unsteered.search(FEW, QUERY_TEXT, limit=EF_SEARCH)
    full = unsteered.search(FEW, QUERY_TEXT, limit=10)

    assert [found.id for found in short.candidates] == truth
    assert [found.id for found in full.candidates] == truth[:10]
    for attempt in (short.attempt, full.attempt):
        assert (attempt.exact, attempt.index_rows, attempt.scans) == (True, None, 1)
        assert [branch.from_index for branch in attempt.branches] == [False]
    assert (short.attempt.found_all, full.attempt.found_all) == (True, False)
    # One statement each, and the plan it ran agrees with the record.
    assert len(executed_plans) == 2
    assert not [
        node for plan in executed_plans for node in plan_nodes(plan) if "Index Name" in node
    ]


def test_more_rows_than_the_index_can_return_are_read_from_the_table(
    corpus: Connection, unsteered: Retriever
) -> None:
    """An index scan stops at `ef_search`, and Postgres knows it."""
    result = unsteered.search(Filters(), QUERY_TEXT, limit=EF_SEARCH + 50)
    assert (result.attempt.rows, result.attempt.exact) == (EF_SEARCH + 50, True)
    assert result.candidates == unsteered.search_exact(Filters(), QUERY_TEXT, limit=EF_SEARCH + 50)


def test_a_listing_waiting_for_its_embedding_is_in_no_search_however_it_is_answered(
    corpus: Connection, retriever: Retriever, unsteered: Retriever
) -> None:
    """The index has none to return. Reading the table would bring it last, with no distance."""
    before = unsteered.search(FEW, QUERY_TEXT, limit=EF_SEARCH).candidates
    waiting = before[0].id
    set_embedding = sql.SQL("UPDATE {} SET embedding = %s::real[]::brindle_vector WHERE id = %s")
    set_embedding = set_embedding.format(sql.Identifier(TEST_SCHEMA, "listings"))
    ((vector,),) = corpus.execute(
        sql.SQL("SELECT embedding::real[] FROM {} WHERE id = %s").format(
            sql.Identifier(TEST_SCHEMA, "listings")
        ),
        (waiting,),
    ).fetchall()
    corpus.execute(set_embedding, (None, waiting))
    try:
        for either in (retriever, unsteered):
            found = either.search(FEW, QUERY_TEXT, limit=EF_SEARCH)
            assert found.attempt.found_all
            assert [candidate.id for candidate in found.candidates] == [c.id for c in before[1:]]
    finally:
        corpus.execute(set_embedding, (vector, waiting))


@pytest.mark.parametrize(
    ("asked", "limit", "checked"), [(Filters(max_price=300), 10, False), (FEW, EF_SEARCH, True)]
)
def test_a_search_answered_in_two_ways_credits_the_index_with_its_own_part(
    retriever: Retriever,
    neighbourhoods: dict[str, int],
    monkeypatch: pytest.MonkeyPatch,
    asked: Filters,
    limit: int,
    checked: bool,
) -> None:
    """Postgres chooses for each branch. If the search comes back short, what the index did
    has to be checked, whoever answered the rest."""
    first, second = neighbourhoods["Area 1"], neighbourhoods["Area 2"]
    run_branch = search_module._fetch_branch

    def the_second_from_the_table(
        cursor: psycopg.Cursor[DictRow], query: RetrievalQuery
    ) -> list[DictRow]:
        if second in query.params:
            for name, to in (("indexscan", "off"), ("seqscan", "on"), ("sort", "on")):
                cursor.execute("SELECT set_config(%s, %s, true)", (f"enable_{name}", to))
        return run_branch(cursor, query)

    monkeypatch.setattr(search_module, "_fetch_branch", the_second_from_the_table)
    areas = asked.model_copy(update={"neighbourhood_ids": (first, second)})
    attempt = retriever.search(areas, QUERY_TEXT, limit=limit).attempt

    by_index, read_whole = attempt.branches
    assert (by_index.from_index, read_whole.from_index) == (True, False)
    assert by_index.rows and read_whole.rows
    assert attempt.index_rows == by_index.rows
    assert (attempt.exact, attempt.scans) == (checked, 3 if checked else 2)
    assert attempt.found_all is checked


def test_what_answered_is_what_ran_and_not_what_was_planned_beside_it(
    corpus: Connection, unsteered: Retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New statistics can land at any moment, and change Postgres's mind between a plan that is
    read and the one that runs. Then an answer of the index's would be called complete."""
    run_branch = search_module._fetch_branch

    def changes_its_mind(cursor: psycopg.Cursor[DictRow], query: RetrievalQuery) -> list[DictRow]:
        for name in ("enable_seqscan", "enable_sort"):
            cursor.execute("SELECT set_config(%s, 'off', true)", (name,))
        rows = run_branch(cursor, query)
        monkeypatch.setattr(search_module, "_fetch_branch", run_branch)
        return rows

    monkeypatch.setattr(search_module, "_fetch_branch", changes_its_mind)
    attempt = unsteered.search(FEW, QUERY_TEXT, limit=EF_SEARCH).attempt
    assert attempt.branches[0].from_index and attempt.index_rows is not None
    assert attempt.index_rows < attempt.rows, "the index found them all, so this proves nothing"
    assert (attempt.found_all, attempt.scans) == (True, 2)


@pytest.mark.parametrize(
    "unseen",
    ["track_counts=off", "debug_parallel_query=on", "enable_indexscan=off -c enable_seqscan=off"],
    ids=["nothing is counted", "a worker ran it", "another index served it"],
)
@pytest.mark.parametrize("steered", [True, False], ids=["by the index", "as Postgres likes"])
def test_what_nobody_saw_is_neither_called_complete_nor_credited_to_the_index(
    corpus: Connection, retriever: Retriever, unseen: str, steered: bool
) -> None:
    """The index may have answered or not. Both would be a guess, so a short answer is checked."""
    options = f"-c search_path={TEST_SCHEMA},public {FROM_THE_INDEX if steered else ''} -c {unseen}"
    table = sql.Identifier(TEST_SCHEMA, "listings")
    corpus.execute(sql.SQL("CREATE INDEX an_ordinary_one ON {} (price_gbp)").format(table))
    try:
        with open_pool(
            make_conninfo(get_settings().database_url, options=options), max_size=1
        ) as opened:
            searched = Retriever.from_pool(opened, TextEncoder(), settings=SETTINGS)
            short = searched.search(FEW, QUERY_TEXT, limit=EF_SEARCH)
            full = searched.search(Filters(max_price=200), QUERY_TEXT, limit=10).attempt
    finally:
        corpus.execute(
            sql.SQL("DROP INDEX {}").format(sql.Identifier(TEST_SCHEMA, "an_ordinary_one"))
        )
    assert [branch.from_index for branch in short.attempt.branches] == [None]
    assert (short.attempt.found_all, short.attempt.scans) == (True, 2)
    truth = _true_nearest(corpus, retriever, FEW, FEW_SQL)
    assert [found.id for found in short.candidates] == truth
    assert (full.rows, full.exact, full.index_rows, full.scans) == (10, False, None, 1)


def test_a_table_read_by_several_processes_is_seen(corpus: Connection) -> None:
    """As on a table the size of a city's. Only what this connection did can be counted."""
    several = ["parallel_setup_cost=0", "parallel_tuple_cost=0", "min_parallel_table_scan_size=0"]
    for leader in ("on", "off"):
        options = " ".join(
            f"-c {option}"
            for option in (
                f"search_path={TEST_SCHEMA},public",
                "enable_indexscan=off",
                f"parallel_leader_participation={leader}",
                *several,
            )
        )
        with open_pool(
            make_conninfo(get_settings().database_url, options=options), max_size=1
        ) as opened:
            searched = Retriever.from_pool(opened, TextEncoder(), settings=SETTINGS)
            with opened.connection() as conn:
                plan = conn.execute("EXPLAIN SELECT id FROM listings ORDER BY name").fetchall()
            attempt = searched.search(FEW, QUERY_TEXT, limit=EF_SEARCH).attempt
        assert any("Parallel Seq Scan" in line for (line,) in plan), plan
        assert (attempt.found_all, attempt.scans, attempt.index_rows) == (True, 1, None)


def test_an_amenity_without_a_column_is_a_recorded_post_filter(
    corpus: Connection, retriever: Retriever
) -> None:
    result = retriever.search(Filters(amenities=("Wifi",)), "anything", limit=20)
    assert result.attempt.post_filter_columns == ("amenities",)
    assert result.attempt.post_filtered
    ids = [c.id for c in result.candidates]
    assert ids
    assert _listing_rows(corpus, ids, "NOT ('Wifi' = ANY(amenities))") == 0


def test_any_spelling_of_an_indexed_amenity_reaches_its_column(
    corpus: Connection, retriever: Retriever
) -> None:
    """Not only the canonical name: every spelling the lookup maps to a column
    is pushed into the index, rather than matched against the array."""
    result = retriever.search(Filters(amenities=(PETS_ALIAS,)), "anything", limit=20)
    assert not result.attempt.post_filtered
    ids = [c.id for c in result.candidates]
    assert len(ids) == 20
    assert _listing_rows(corpus, ids, "NOT has_pets_allowed") == 0


# ------------------------------------------------------------------ plans --


@pytest.fixture
def executed_plans(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The plan of every statement a search executes, captured as it runs.

    EXPLAINed on the search's own cursor just before the statement itself, so
    in the same transaction with the same `brindle.ef_search` -- the plan the
    search actually got, not one reconstructed beside it.
    """
    plans: list[dict[str, Any]] = []
    run_branch = search_module._fetch_branch

    def explain_then_run(cursor: psycopg.Cursor[DictRow], query: RetrievalQuery) -> list[DictRow]:
        cursor.execute(
            sql.SQL("EXPLAIN (COSTS OFF, FORMAT JSON) {}").format(query.statement), query.params
        )
        row = cursor.fetchone()
        assert row is not None
        plans.append(row["QUERY PLAN"][0]["Plan"])
        return run_branch(cursor, query)

    monkeypatch.setattr(search_module, "_fetch_branch", explain_then_run)
    return plans


def _brindle_scan(plan: dict[str, Any]) -> dict[str, Any]:
    scans = [node for node in plan_nodes(plan) if node.get("Index Name") == BRINDLE_INDEX]
    assert scans, f"the search did not use {BRINDLE_INDEX}:\n{render_plan(plan)}"
    return scans[0]


PUSHED_COLUMNS = (
    "neighbourhood_id",
    "room_type_id",
    "property_type_id",
    "price_gbp",
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "minimum_nights",
    "rating",
    "location_score",
    "number_of_reviews",
    "host_is_superhost",
    "instant_bookable",
    "latitude",
    "longitude",
    "has_pets_allowed",
)


def test_every_statement_a_search_runs_takes_its_filters_as_index_cond(
    retriever: Retriever,
    executed_plans: list[dict[str, Any]],
    neighbourhoods: dict[str, int],
    room_types: dict[str, int],
) -> None:
    """A plan that applies the filter after the scan returns the same kind of
    rows, so nothing downstream would notice. Every shape the search composes --
    equality, both range directions, BETWEEN from a bounding box, a boolean,
    an amenity column, and the equality each fan-out branch pins -- has to be
    inside the index scan, with the ordering served by it too."""
    filters = Filters(
        neighbourhood_ids=(neighbourhoods["Area 3"],),
        room_type_ids=tuple(room_types.values()),
        property_type_ids=(1,),
        min_price=20.0,
        max_price=400.0,
        min_accommodates=1,
        min_bedrooms=0,
        min_beds=0,
        min_bathrooms=1.0,
        max_minimum_nights=10,
        min_rating=3.0,
        min_location_score=3.0,
        min_reviews=0,
        host_is_superhost=False,
        instant_bookable=True,
        amenities=("Pets allowed",),
        near=NearFilter(latitude=51.5, longitude=-0.1, radius_km=25.0),
    )
    result = retriever.search(filters, "anything", limit=10)

    *scans, every_row = executed_plans
    assert len(scans) == len(result.attempt.branches) == 2
    # The index fell short on so narrow a filter, so every row was read as well.
    assert result.attempt.exact
    assert not [node for node in plan_nodes(every_row) if "Index Name" in node]
    for plan in scans:
        scan = _brindle_scan(plan)
        text = render_plan(plan)
        condition = str(scan.get("Index Cond", ""))
        missing = [column for column in PUSHED_COLUMNS if column not in condition]
        assert not missing, f"{missing} applied outside the index:\n{text}"
        # That a listing has a vector is the one thing left to ask, and in the index each has.
        assert scan.get("Filter") == "(embedding IS NOT NULL)", text
        assert "Order By" in scan, f"the ranking was not served by the index:\n{text}"


def test_a_post_filter_shows_in_the_plan_as_exactly_that(
    retriever: Retriever, executed_plans: list[dict[str, Any]]
) -> None:
    """The attempt's claim that a condition ran after the scan is checked
    against the plan, so the record and the reality cannot drift apart."""
    retriever.search(Filters(max_price=300.0, amenities=("Kitchen",)), "anything", limit=10)
    (plan,) = executed_plans
    scan = _brindle_scan(plan)
    text = render_plan(plan)
    assert "price_gbp" in str(scan.get("Index Cond", "")), text
    assert "amenities" in str(scan.get("Filter", "")), text
    assert "price_gbp" not in str(scan.get("Filter", "")), text


@pytest.mark.parametrize("nights", [1, 3, 400])
def test_a_database_migrated_and_not_filled_in_searches_as_it_did(
    corpus: Connection,
    retriever: Retriever,
    executed_plans: list[dict[str, Any]],
    nights: int,
) -> None:
    """No listing states a longest stay, so none is left out, and the index still serves."""
    assert corpus.execute(
        sql.SQL("SELECT count(maximum_nights) FROM {}").format(
            sql.Identifier(TEST_SCHEMA, "listings")
        )
    ).fetchone() == (0,)
    before = retriever.search(Filters(max_minimum_nights=nights), "quiet flat", limit=20)
    after = retriever.search(
        Filters(max_minimum_nights=nights, stay_nights=nights), "quiet flat", limit=20
    )

    assert len(after.candidates) == 20
    assert after.candidates == before.candidates
    assert (after.attempt.index_rows, after.attempt.exact) == (20, False)
    scan = _brindle_scan(executed_plans[-1])
    assert "minimum_nights" in str(scan["Index Cond"])
    assert "maximum_nights" in str(scan["Filter"])
    assert after.attempt.post_filter_columns == ("maximum_nights",)


def test_a_listing_exactly_on_a_float4_bound_is_kept(
    corpus: Connection, retriever: Retriever
) -> None:
    """`rating` is float4, so the 4.7 a listing was rated is stored as
    4.69999981, and compared with a float8 4.7 it falls short of "4.7 or
    above". The bound is rounded the way the column stored it, so it is kept."""
    on_the_bound = corpus.execute(
        sql.SQL("SELECT count(*) FROM {} WHERE rating = 4.7::real").format(
            sql.Identifier(TEST_SCHEMA, "listings")
        )
    ).fetchone()
    widened = corpus.execute(
        sql.SQL(
            "SELECT count(*) FROM {} WHERE rating = 4.7::real AND rating >= 4.7::float8"
        ).format(sql.Identifier(TEST_SCHEMA, "listings"))
    ).fetchone()
    assert on_the_bound is not None and on_the_bound[0] > 0
    assert widened == (0,), "the fixture no longer shows the trap this test guards against"

    result = retriever.search(Filters(min_rating=4.7), "anything", limit=EF_SEARCH)
    assert any(candidate.rating == 4.7 for candidate in result.candidates)

    # The un-ranked form a count uses rounds it the same way, so a count and a
    # search agree about who is on the bound.
    where = where_clause(Filters(min_rating=4.7), indexed_amenities={})
    assert where.clause is not None
    counted = corpus.execute(
        sql.SQL("SELECT count(*) FROM {} WHERE {}").format(
            sql.Identifier(TEST_SCHEMA, "listings"), where.clause
        ),
        where.params,
    ).fetchone()
    exact = corpus.execute(
        sql.SQL("SELECT count(*) FROM {} WHERE rating >= 4.7::real").format(
            sql.Identifier(TEST_SCHEMA, "listings")
        )
    ).fetchone()
    assert counted == exact


@pytest.mark.parametrize(
    "filters",
    [Filters(max_price=1e39), Filters(min_price=1e-50), Filters(min_rating=1e-45)],
    ids=["a ceiling past float4's range", "a floor below it", "a denormal floor"],
)
def test_a_bound_beyond_single_precision_searches_rather_than_erroring(
    retriever: Retriever, filters: Filters
) -> None:
    """Valid `Filters`, and a model may send them. Cast with `::real` they
    would overflow or underflow and end the run as a database failure."""
    assert retriever.search(filters, "anything", limit=5).attempt.rows == 5


def test_the_float4_columns_the_mapping_rounds_are_the_table_s_float4_columns(
    corpus: Connection,
) -> None:
    """Hand-maintained, so tied to the migrations here: a column a filter
    compares that is float4 without being in the set would bring the boundary
    trap back. Every column a scalar filter maps to is checked, indexed or not."""
    rows = corpus.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = %s AND table_name = 'listings' AND data_type = 'real'",
        (TEST_SCHEMA,),
    ).fetchall()
    float4 = {str(name) for (name,) in rows}
    compared = {spec.column for spec in _SCALAR_FILTERS.values()}
    assert compared & float4 == FLOAT4_COLUMNS


# --------------------------------------------------------------- failures --


def test_a_database_error_raises_with_context_and_is_never_an_empty_result(
    pool: Pool,
) -> None:
    """A real error from the real server: a lookup pointing at a column the
    table does not have. Whatever the cause, it must not read as "no listings"."""
    broken = Retriever(
        pool,
        TextEncoder(),
        settings=SETTINGS,
        lookups=Lookups(
            indexed_amenities={"Hot tub": "has_hot_tub"},
            neighbourhoods={},
            room_types={},
            property_types={},
        ),
    )
    with pytest.raises(
        RetrievalError, match=r"search for 'spa weekend' failed at branch 1 of 1"
    ) as info:
        broken.search(Filters(amenities=("Hot tub",)), "spa weekend")
    assert isinstance(info.value.__cause__, psycopg.errors.UndefinedColumn)


def test_a_branch_that_fails_discards_the_branches_that_succeeded(
    monkeypatch: pytest.MonkeyPatch, retriever: Retriever, neighbourhoods: dict[str, int]
) -> None:
    """Returning the first branch's rows would present half a disjunction as
    the whole answer. And the failed transaction must not poison the pooled
    connection for the next search."""
    run_branch = search_module._fetch_branch
    calls: list[int] = []

    def second_branch_fails(
        cursor: psycopg.Cursor[DictRow], query: RetrievalQuery
    ) -> list[DictRow]:
        calls.append(1)
        if len(calls) == 2:
            raise psycopg.OperationalError("server closed the connection unexpectedly")
        return run_branch(cursor, query)

    monkeypatch.setattr(search_module, "_fetch_branch", second_branch_fails)
    filters = Filters(neighbourhood_ids=(neighbourhoods["Area 1"], neighbourhoods["Area 2"]))
    with pytest.raises(RetrievalError, match="failed at branch 2 of 2; nothing from this attempt"):
        retriever.search(filters, "anything")

    monkeypatch.setattr(search_module, "_fetch_branch", run_branch)
    assert retriever.search(filters, "anything", limit=10).attempt.rows == 10


def test_a_reload_cannot_drop_the_index_between_the_check_and_the_search(
    monkeypatch: pytest.MonkeyPatch, retriever: Retriever
) -> None:
    """The check alone would race: a DROP INDEX committing just after it would
    leave the first branch to plan an exact scan. The attempt holds a lock on
    the table from before the check, so a drop tried at that moment waits."""
    outcomes: list[str] = []
    check = search_module._require_brindle_index

    def check_then_try_to_drop(valid: object) -> None:
        check(valid)
        with psycopg.connect(_conninfo(TEST_SCHEMA)) as reloader:
            try:
                reloader.execute("SET LOCAL lock_timeout = '200ms'")
                reloader.execute(
                    sql.SQL("DROP INDEX {}").format(sql.Identifier(TEST_SCHEMA, BRINDLE_INDEX))
                )
                outcomes.append("dropped")
            except psycopg.errors.LockNotAvailable:
                outcomes.append("waited")
            finally:
                # Never kept: this test must not drop the shared index.
                reloader.rollback()

    monkeypatch.setattr(search_module, "_require_brindle_index", check_then_try_to_drop)
    retriever.search(Filters(), "anything", limit=5)
    assert outcomes == ["waited"], "a reload could drop the index between the check and the search"


def test_a_database_set_up_under_another_version_is_refused_at_startup(
    monkeypatch: pytest.MonkeyPatch, pool: Pool
) -> None:
    """Its index cannot be read, and the first search would only say so once Parse is paid for."""
    monkeypatch.setattr(search_module, "stale_extensions", lambda conn: "see docs/DEVELOPMENT.md")
    with pytest.raises(RetrievalError, match=r"docs/DEVELOPMENT\.md"):
        Retriever.from_pool(pool, TextEncoder(), settings=SETTINGS)


def test_a_table_without_the_brindle_index_is_refused(
    admin: Connection, corpus: Connection
) -> None:
    """Without the index nothing errors: every search reads the whole table, slowly."""
    if not _schema_exists(admin, BARE_SCHEMA):
        _migrate(admin, BARE_SCHEMA)
        admin.execute(_search_path(TEST_SCHEMA))
    with (
        open_pool(_conninfo(BARE_SCHEMA), max_size=1) as bare,
        pytest.raises(RetrievalError, match=f"{BRINDLE_INDEX} is not on the listings table"),
    ):
        Retriever.from_pool(bare, TextEncoder(), settings=SETTINGS)


def test_an_index_dropped_under_a_running_retriever_stops_the_next_search(
    admin: Connection, corpus: Connection
) -> None:
    """The startup check is not enough: a reload drops the index under a
    process that is already running. Every search checks again, so the first
    one after the drop says what is missing."""
    if not _schema_exists(admin, BARE_SCHEMA):
        _migrate(admin, BARE_SCHEMA)
        admin.execute(_search_path(TEST_SCHEMA))
    with open_pool(_conninfo(BARE_SCHEMA), max_size=1) as bare:
        # Built as a running process holds it -- past the startup check.
        running = Retriever(
            bare,
            TextEncoder(),
            settings=SETTINGS,
            lookups=Lookups(
                indexed_amenities={}, neighbourhoods={}, room_types={}, property_types={}
            ),
        )
        with pytest.raises(RetrievalError, match=f"{BRINDLE_INDEX} is not on the listings table"):
            running.search(Filters(), "anything")


def test_a_statement_outlasting_the_query_budget_is_cancelled_and_raised(
    monkeypatch: pytest.MonkeyPatch, pool: Pool
) -> None:
    """No one statement may outlast the whole query's wall-clock budget; a
    stuck branch has to end as an error, not hold the loop past its limit."""
    impatient = Retriever.from_pool(
        pool, TextEncoder(), settings=SETTINGS.model_copy(update={"query_timeout_s": 0.2})
    )
    with pool.connection() as conn:
        before = conn.execute("SHOW statement_timeout").fetchone()
    run_branch = search_module._fetch_branch

    def stuck_then_run(cursor: psycopg.Cursor[DictRow], query: RetrievalQuery) -> list[DictRow]:
        cursor.execute("SELECT pg_sleep(5)")
        return run_branch(cursor, query)

    monkeypatch.setattr(search_module, "_fetch_branch", stuck_then_run)
    started = time.monotonic()
    with pytest.raises(RetrievalError, match="failed at branch 1 of 1") as info:
        impatient.search(Filters(), "anything")
    assert isinstance(info.value.__cause__, psycopg.errors.QueryCanceled)
    assert time.monotonic() - started < 4
    # Transaction-local: the pooled connection keeps no timeout afterwards.
    with pool.connection() as conn:
        assert conn.execute("SHOW statement_timeout").fetchone() == before


def test_with_a_deadline_each_branch_gets_only_the_time_that_is_left(
    monkeypatch: pytest.MonkeyPatch, retriever: Retriever, neighbourhoods: dict[str, int]
) -> None:
    """The server's own setting, read as each branch starts: a search begun with
    ten seconds left must not hand ten to every branch."""
    run_branch = search_module._fetch_branch
    limits: list[str] = []

    def note_the_limit(cursor: psycopg.Cursor[DictRow], query: RetrievalQuery) -> list[DictRow]:
        row = cursor.execute("SHOW statement_timeout").fetchone()
        assert row is not None
        limits.append(str(row["statement_timeout"]))
        return run_branch(cursor, query)

    monkeypatch.setattr(search_module, "_fetch_branch", note_the_limit)
    left = iter([12.0, 11.0, 10.0, 7.0])
    held = retriever.with_deadline(lambda: next(left))
    held.search(
        Filters(neighbourhood_ids=(neighbourhoods["Area 1"], neighbourhoods["Area 2"])),
        "anything",
        limit=5,
    )
    # The first two answers went to the checkout and the start of the attempt.
    assert limits == ["10s", "7s"]


def test_a_search_that_outlasts_the_deadline_is_cancelled_and_says_so(
    monkeypatch: pytest.MonkeyPatch, retriever: Retriever
) -> None:
    def stuck(cursor: psycopg.Cursor[DictRow], query: RetrievalQuery) -> list[DictRow]:
        cursor.execute("SELECT pg_sleep(5)")
        return []

    monkeypatch.setattr(search_module, "_fetch_branch", stuck)
    started = time.monotonic()
    held = retriever.with_deadline(lambda: started + 0.3 - time.monotonic())
    with pytest.raises(RetrievalError) as info:
        held.search(Filters(), "anything")
    assert info.value.timed_out
    # No lower bound: the server times it on the wall clock, which can jump.
    assert time.monotonic() - started < 4


def test_a_read_that_outlasts_the_deadline_is_cancelled_too(retriever: Retriever) -> None:
    """A count and a listing read run on the same clock as a search."""
    started = time.monotonic()
    held = retriever.with_deadline(lambda: started + 0.3 - time.monotonic())
    with pytest.raises(psycopg.errors.QueryCanceled), held.read_transaction() as conn:
        conn.execute("SELECT pg_sleep(5)")
    assert time.monotonic() - started < 4


def test_an_unreachable_database_fails_to_open_rather_than_hanging(corpus: Connection) -> None:
    started = time.monotonic()
    with pytest.raises(psycopg.OperationalError):
        open_pool(
            make_conninfo(get_settings().database_url, port=1), max_size=1, connect_timeout_s=1
        )
    assert time.monotonic() - started < 10


# ------------------------------------------------------------------- pool --


def test_one_pooled_connection_serves_every_search(pool: Pool, retriever: Retriever) -> None:
    for query in ("one", "two", "three", "four"):
        retriever.search(Filters(max_price=150.0), query, limit=5)
    stats = pool.get_stats()
    # One checkout to prepare the retriever, then one per search.
    assert stats["requests_num"] == 5
    assert stats["connections_num"] == 1, "searches were served by more than one connection"


def test_a_connection_the_server_dropped_is_replaced_not_reported_as_a_failure(
    admin: Connection, pool: Pool, retriever: Retriever
) -> None:
    with pool.connection() as conn:
        pid = conn.info.backend_pid
    admin.execute("SELECT pg_terminate_backend(%s)", (pid,))
    _wait_until_gone(admin, pid)

    result = retriever.search(Filters(), "anything", limit=5)

    assert result.attempt.rows == 5
    assert pool.get_stats().get("connections_lost", 0) == 1


def _wait_until_gone(admin: Connection, pid: int, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    gone: Callable[[], bool] = lambda: (  # noqa: E731
        admin.execute(
            "SELECT count(*) FROM pg_stat_activity WHERE pid = %s AND application_name = %s",
            (pid, APPLICATION_NAME),
        ).fetchone()
        == (0,)
    )
    while not gone():
        assert time.monotonic() < deadline, f"backend {pid} did not exit"
        time.sleep(0.05)


def test_a_rebuild_under_a_running_process_is_searched_on_the_same_connection(
    corpus: Connection, pool: Pool, retriever: Retriever
) -> None:
    """Last in the module: it replaces the index the other tests search."""
    before = retriever.search(Filters(), "anything", limit=5)
    build_indexes(corpus, dims=DIMS, ef_search=EF_SEARCH)

    after = retriever.search(Filters(), "anything", limit=5)
    assert after.attempt.index_rows == 5
    assert after.candidates == before.candidates
    assert pool.get_stats()["connections_num"] == 1
