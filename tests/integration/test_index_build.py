"""`scout data index`, end to end on a synthetic fixture.

The build runs against Scout's real migrations in a throwaway schema, over
listings invented here -- never real data. What is asserted is what fails
silently everywhere else: that the built index takes the filter as `Index Cond`
rather than `Filter`, that the baseline query reaches the HNSW index instead of
quietly scanning exactly, and that every refusal fires before any DDL.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
import pytest
from psycopg import sql
from psycopg.rows import TupleRow
from typer.testing import CliRunner

from scout import cli
from scout.config import get_settings
from scout.data import index as index_module
from scout.data.amenities import indexed_amenity_columns
from scout.data.index import (
    BRINDLE_INDEX,
    EF_CONSTRUCTION,
    FILTER_COLUMN_ORDER,
    PARALLEL_WORKERS,
    PGVECTOR_INDEX,
    IndexBuildError,
    M,
    build_indexes,
    explain,
    pgvector_embedding,
    plan_key_columns,
    render_plan,
    stale_extensions,
)
from scout.data.migrate import apply_migrations

pytestmark = pytest.mark.integration

TEST_SCHEMA = "scout_index_test"
DIMS = 8
LISTINGS = 3_000
EF_SEARCH = 100

Connection = psycopg.Connection[TupleRow]


def _use_test_schema(conn: Connection) -> None:
    conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(TEST_SCHEMA)))


@pytest.fixture(scope="module")
def conn() -> Iterator[Connection]:
    dsn = get_settings().database_url
    try:
        connection = psycopg.connect(dsn, connect_timeout=5, autocommit=True)
    except psycopg.Error as exc:
        pytest.skip(f"database not reachable at {dsn}: {exc}")
    with connection:
        drop = sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(TEST_SCHEMA))
        connection.execute(drop)
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(TEST_SCHEMA)))
        _use_test_schema(connection)
        apply_migrations(connection)
        yield connection
        connection.execute(drop)


def _drop_indexes(conn: Connection) -> None:
    for index_name in (BRINDLE_INDEX, PGVECTOR_INDEX):
        for name in (index_name, f"{index_name}_building"):
            conn.execute(
                sql.SQL("DROP INDEX IF EXISTS {}").format(sql.Identifier(TEST_SCHEMA, name))
            )


@pytest.fixture
def listings(conn: Connection) -> Connection:
    """`LISTINGS` embedded listings, every amenity column mapped, no index."""
    _drop_indexes(conn)
    conn.execute("TRUNCATE listings, neighbourhoods, room_types, property_types, amenities CASCADE")
    conn.execute("TRUNCATE index_builds")
    conn.execute(
        "INSERT INTO neighbourhoods (name) SELECT 'Area ' || g FROM generate_series(1, 5) g"
    )
    conn.execute("INSERT INTO room_types (name) VALUES ('Entire home/apt'), ('Private room')")
    conn.execute("INSERT INTO property_types (name) VALUES ('Entire rental unit')")
    for column in indexed_amenity_columns():
        conn.execute(
            "INSERT INTO amenities (name, indexed_column) VALUES (%s, %s)",
            (column.removeprefix("has_").replace("_", " "), column),
        )
    # A spelling with no column, which the build must not try to index.
    conn.execute("INSERT INTO amenities (name) VALUES ('Wifi')")

    # Few enough that Postgres would rather read them than search an index, which must not
    # fail the build. Every 9th rating is NULL and every 5th listing allows pets.
    conn.execute(
        """
        INSERT INTO listings (
            source_listing_id, name, neighbourhood_id, room_type_id, property_type_id,
            latitude, longitude, price_gbp, accommodates, rating, minimum_nights,
            number_of_reviews, has_pets_allowed, embedding
        )
        SELECT 10000 + g, 'Listing ' || g,
               n.ids[1 + g %% 5], r.ids[1 + g %% 2], p.id,
               51.5, -0.1, (40 + (g * 7) %% 400)::float4, (g %% 6 + 1)::int2,
               CASE WHEN g %% 9 = 0 THEN NULL ELSE (3.0 + (g %% 20) / 10.0)::float4 END,
               1, 0, g %% 5 = 0,
               (SELECT array_agg((sin(g * 0.37 + d) + 1.1)::real ORDER BY d)
                  FROM generate_series(0, %s - 1) d)::real[]::brindle_vector
        FROM generate_series(0, %s - 1) g,
             (SELECT array_agg(id ORDER BY id) AS ids FROM neighbourhoods) n,
             (SELECT array_agg(id ORDER BY id) AS ids FROM room_types) r,
             (SELECT id FROM property_types LIMIT 1) p
        """,
        (DIMS, LISTINGS),
    )
    # Unit length, as the embed step guarantees: cosine over unnormalized
    # vectors would still rank, but it would not be the data Scout indexes.
    conn.execute(
        """
        UPDATE listings SET embedding = (
            SELECT array_agg(v / norm ORDER BY o)::real[]::brindle_vector
            FROM unnest(embedding::real[]) WITH ORDINALITY AS u(v, o),
                 (SELECT sqrt(sum(x * x)) AS norm FROM unnest(embedding::real[]) x) s
        )
        """
    )
    conn.execute("ANALYZE listings")
    return conn


def _index_names(conn: Connection) -> set[str]:
    rows = conn.execute(
        "SELECT indexname FROM pg_indexes WHERE schemaname = %s", (TEST_SCHEMA,)
    ).fetchall()
    return {str(row[0]) for row in rows}


def _builds(conn: Connection) -> list[tuple[object, ...]]:
    return conn.execute(
        "SELECT index_name, access_method, cardinality(key_columns), m, ef_construction, "
        "ef_search, dims, parallel_workers, rows_indexed, build_seconds, size_bytes "
        "FROM index_builds ORDER BY id"
    ).fetchall()


def test_both_indexes_are_built_recorded_and_used(listings: Connection) -> None:
    report = build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)

    assert {BRINDLE_INDEX, PGVECTOR_INDEX} <= _index_names(listings)

    brindle, baseline = report.builds
    expected_keys = 1 + len(FILTER_COLUMN_ORDER) + len(indexed_amenity_columns())
    assert brindle.key_columns[0] == "embedding"
    assert len(brindle.key_columns) == expected_keys == 30
    assert "Wifi" not in brindle.key_columns
    # The same build parameters, so the comparison is about filtering.
    assert (brindle.m, brindle.ef_construction) == (baseline.m, baseline.ef_construction)
    assert (brindle.m, brindle.ef_construction) == (M, EF_CONSTRUCTION)
    assert brindle.parallel_workers == baseline.parallel_workers == PARALLEL_WORKERS

    recorded = _builds(listings)
    assert [row[:9] for row in recorded] == [
        (BRINDLE_INDEX, "brindle", 30, M, EF_CONSTRUCTION, EF_SEARCH, DIMS, 0, LISTINGS),
        (PGVECTOR_INDEX, "hnsw", 1, M, EF_CONSTRUCTION, EF_SEARCH, DIMS, 0, LISTINGS),
    ]
    # Read back from the server, so these fail if the build stops setting them.
    applied = listings.execute(
        "SELECT DISTINCT maintenance_work_mem, parallel_workers FROM index_builds"
    ).fetchall()
    assert applied == [("2GB", 0)]
    for row in recorded:
        build_seconds, size_bytes = row[9], row[10]
        assert isinstance(build_seconds, float) and build_seconds >= 0
        assert isinstance(size_bytes, int) and size_bytes > 0

    assert "Index Cond" in report.brindle_plan
    assert BRINDLE_INDEX in report.brindle_plan
    assert PGVECTOR_INDEX in report.pgvector_plan


def test_an_amenity_filter_is_pushed_into_the_built_index(listings: Connection) -> None:
    """The amenity columns are keys, not payload: they reach the index too."""
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    plan = render_plan(
        explain(
            listings,
            sql.SQL(
                "SELECT id FROM listings WHERE has_pets_allowed AND neighbourhood_id = "
                "(SELECT min(id) FROM neighbourhoods) "
                "ORDER BY embedding <=> (SELECT embedding FROM listings ORDER BY id LIMIT 1) "
                "LIMIT 10"
            ),
            ef_search=EF_SEARCH,
        )
    )
    assert BRINDLE_INDEX in plan and "Index Cond" in plan, plan


def test_the_filtered_rows_satisfy_the_filter(listings: Connection) -> None:
    """A row that violates a pushed filter is never acceptable."""
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    with listings.transaction():
        listings.execute("SET LOCAL brindle.ef_search = 100")
        rows = listings.execute(
            "SELECT price_gbp, accommodates, has_pets_allowed FROM listings "
            "WHERE price_gbp < 200 AND accommodates >= 2 AND has_pets_allowed "
            "ORDER BY embedding <=> (SELECT embedding FROM listings ORDER BY id LIMIT 1) LIMIT 10"
        ).fetchall()
    assert rows
    for price, accommodates, pets in rows:
        assert price < 200 and accommodates >= 2 and pets is True


def test_the_baseline_ranks_the_same_vectors(listings: Connection) -> None:
    """The HNSW expression is computed from `embedding`, so the neighbours agree."""
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    expression = pgvector_embedding(DIMS)
    with listings.transaction():
        # Exact on both sides: this compares the vectors, not the two graphs.
        listings.execute("SET LOCAL enable_indexscan = off")
        listings.execute("SET LOCAL enable_bitmapscan = off")
        brindle = listings.execute(
            "SELECT id FROM listings "
            "ORDER BY embedding <=> (SELECT embedding FROM listings ORDER BY id LIMIT 1), id "
            "LIMIT 20"
        ).fetchall()
        pgvector = listings.execute(
            sql.SQL(
                "SELECT id FROM listings ORDER BY {e} <=> "
                "(SELECT {e} FROM listings ORDER BY id LIMIT 1), id LIMIT 20"
            ).format(e=expression)
        ).fetchall()
    assert brindle == pgvector


def test_a_rebuild_replaces_the_indexes_and_appends_a_record(listings: Connection) -> None:
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    assert {BRINDLE_INDEX, PGVECTOR_INDEX} <= _index_names(listings)
    assert [row[0] for row in _builds(listings)] == [BRINDLE_INDEX, PGVECTOR_INDEX] * 2


def test_the_build_never_touches_an_index_outside_its_own_schema(
    listings: Connection,
) -> None:
    """`DROP INDEX IF EXISTS` walks the search path; the build qualifies every name.

    `public` is on this connection's path after the test schema. Had the build
    dropped an unqualified name, a test run would have dropped the real index.
    """
    decoy = "scout_index_decoy"
    listings.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(decoy)))
    listings.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(decoy)))
    try:
        listings.execute(
            sql.SQL("CREATE TABLE {} (id int4)").format(sql.Identifier(decoy, "decoy"))
        )
        listings.execute(
            sql.SQL("CREATE INDEX {} ON {} (id)").format(
                sql.Identifier(PGVECTOR_INDEX), sql.Identifier(decoy, "decoy")
            )
        )
        listings.execute(
            sql.SQL("SET search_path TO {}, {}, public").format(
                sql.Identifier(TEST_SCHEMA), sql.Identifier(decoy)
            )
        )
        build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
        survived = listings.execute(
            "SELECT count(*) FROM pg_indexes WHERE schemaname = %s AND indexname = %s",
            (decoy, PGVECTOR_INDEX),
        ).fetchone()
        assert survived == (1,)
    finally:
        _use_test_schema(listings)
        listings.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(decoy)))


def test_the_index_declares_its_columns_in_the_planned_order(listings: Connection) -> None:
    """The order the unit tests pin is the order the database holds."""
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    rows = listings.execute(
        """
        SELECT a.attname
        FROM pg_index i
        JOIN unnest(i.indkey::int2[]) WITH ORDINALITY AS k(attnum, position) ON true
        JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum
        WHERE i.indexrelid = to_regclass(%s)
        ORDER BY k.position
        """,
        (f"{TEST_SCHEMA}.{BRINDLE_INDEX}",),
    ).fetchall()
    assert tuple(str(row[0]) for row in rows) == plan_key_columns(indexed_amenity_columns())


def test_a_connection_with_a_transaction_is_refused(listings: Connection) -> None:
    """Inside one transaction a late failure would roll back every finished build."""
    connection = psycopg.connect(get_settings().database_url, connect_timeout=5)
    with connection:
        _use_test_schema(connection)
        with pytest.raises(IndexBuildError, match="autocommit"):
            build_indexes(connection, dims=DIMS, ef_search=EF_SEARCH)
    assert not {BRINDLE_INDEX, PGVECTOR_INDEX} & _index_names(listings)


def test_readers_keep_the_old_index_while_a_rebuild_runs(
    listings: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rebuild builds beside the old index; only the swap needs an exclusive lock.

    A second connection holds a reader's lock on `listings` for the whole
    rebuild. Had the build dropped the old index first, it would have waited on
    that reader before building anything. Instead the build finishes, the swap
    gives up after its bounded wait, and the finished build is dropped rather
    than left behind as a second live index.
    """
    monkeypatch.setattr(index_module, "SWAP_LOCK_TIMEOUT_MS", 200)
    monkeypatch.setattr(index_module, "SWAP_ATTEMPTS", 2)
    monkeypatch.setattr(index_module, "SWAP_RETRY_PAUSE_S", 0.0)
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    stages: list[str] = []
    reader = psycopg.connect(get_settings().database_url, connect_timeout=5)
    with reader:
        _use_test_schema(reader)
        reader.execute("SELECT count(*) FROM listings").fetchone()  # holds ACCESS SHARE
        # Dropping the finished build needs the same lock, so with the reader
        # still there it is left -- and the error names it, rather than leaving
        # a second live index nobody was told about.
        with pytest.raises(
            IndexBuildError, match=rf"over 0.4s.*left as {TEST_SCHEMA}\.{BRINDLE_INDEX}_building"
        ):
            build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH, on_stage=stages.append)
        # Both builds ran to completion beside the reader; only the swap waited.
        assert [stage.split(" (")[0] for stage in stages] == [
            f"building {BRINDLE_INDEX}",
            f"building {PGVECTOR_INDEX}",
            "swapping the new indexes in",
        ]
        assert {BRINDLE_INDEX, f"{BRINDLE_INDEX}_building"} <= _index_names(listings)
        # A second run, with the reader still there, refuses to queue for the
        # leftover's lock rather than holding up every reader behind it.
        with pytest.raises(IndexBuildError, match=r"leftover .*_building .* cannot be dropped"):
            build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
        reader.rollback()
    # Once the reader is gone, the next run clears the leftover and goes through.
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    names = _index_names(listings)
    assert {BRINDLE_INDEX, PGVECTOR_INDEX} <= names
    assert not any(name.endswith("_building") for name in names)


def test_a_refused_swap_drops_the_finished_build_when_it_can(
    listings: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When only the swap is refused, the finished build is not left behind."""
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    # Bounded locks in order: the two leftover drops, the swap's single attempt,
    # then the cleanup. Only the swap is refused, as a reader would refuse it.
    refusals = iter([False, False, True])

    def refuse_once(conn: Connection) -> None:
        if next(refusals, False):
            raise psycopg.errors.LockNotAvailable("simulated: a reader holds listings")
        conn.execute("SELECT set_config('lock_timeout', '2s', true)")

    monkeypatch.setattr(index_module, "SWAP_ATTEMPTS", 1)
    monkeypatch.setattr(index_module, "_lock_bounded", refuse_once)
    with pytest.raises(IndexBuildError, match=r"finished builds were dropped.*unchanged"):
        build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    names = _index_names(listings)
    assert {BRINDLE_INDEX, PGVECTOR_INDEX} <= names
    assert not any(name.endswith("_building") for name in names)


def test_an_ef_search_pgvector_refuses_is_refused_before_building(listings: Connection) -> None:
    with pytest.raises(IndexBuildError, match=r"outside 1\.\.1000"):
        build_indexes(listings, dims=DIMS, ef_search=1_500)
    assert not {BRINDLE_INDEX, PGVECTOR_INDEX} & _index_names(listings)


@contextmanager
def _extensions(conn: Connection, *rows: tuple[str, str, str | None]) -> Iterator[None]:
    """A server that has these: each one's name, its own version, and the database's."""
    # Found before the real one, because `pg_catalog` comes later on the path.
    conn.execute(
        "CREATE TEMP TABLE pg_available_extensions "
        "(name text, default_version text, installed_version text)"
    )
    try:
        with conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO pg_temp.pg_available_extensions VALUES (%s,%s,%s)", rows
            )
        conn.execute(
            sql.SQL("SET search_path TO pg_temp, pg_catalog, {}, public").format(
                sql.Identifier(TEST_SCHEMA)
            )
        )
        yield
    finally:
        _use_test_schema(conn)
        conn.execute("DROP TABLE pg_temp.pg_available_extensions")


OLD_SERVER = "the database server runs Brindle {}, and Scout needs 0.5.0 or later. "
OLD_DATABASE = "this database was set up with {}. "


#: The server's version and the database's, of Brindle and then of pgvector.
@pytest.mark.parametrize(
    ("brindle", "vector", "says"),
    [
        (("0.0.1", "0.0.1"), ("0.8.0", "0.8.0"), OLD_SERVER.format("0.0.1")),
        (("0.4.0", "0.4.0"), ("1.0.0", "1.0.0"), OLD_SERVER.format("0.4.0")),
        (
            ("0.5.0", "0.0.1"),
            ("1.0.0", "0.8.0"),
            OLD_DATABASE.format(
                "brindle 0.0.1 (the server has 0.5.0) and vector 0.8.0 (the server has 1.0.0)"
            ),
        ),
        (
            ("0.5.0", "0.5.0"),
            ("1.0.0", "0.8.0"),
            OLD_DATABASE.format("vector 0.8.0 (the server has 1.0.0)"),
        ),
        (
            ("0.5.0", "0.5.1"),
            ("1.0.0", "1.0.0"),
            OLD_DATABASE.format("brindle 0.5.1 (the server has 0.5.0)"),
        ),
    ],
    ids=["an old server", "still too old", "an old database", "pgvector alone", "a newer database"],
)
def test_extensions_that_do_not_suit_the_code_are_refused_before_building(
    listings: Connection, brindle: tuple[str, str], vector: tuple[str, str], says: str
) -> None:
    """By a `git pull` with the old server still up, or with the new one on the old data."""
    with (
        _extensions(listings, ("brindle", *brindle), ("vector", *vector), ("other", "2", "1")),
        pytest.raises(IndexBuildError, match=r"docs/DEVELOPMENT\.md § 4") as refused,
    ):
        build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    assert says in str(refused.value)
    assert BRINDLE_INDEX not in _index_names(listings)


@pytest.mark.parametrize("version", ["0.5.0", "0.5.1", "0.10.0", "1.0.0"])
def test_a_server_and_a_database_of_one_version_suit_the_code(
    listings: Connection, version: str
) -> None:
    """From the oldest it is right about. Compared as numbers, or 0.10.0 would be too old."""
    assert stale_extensions(listings) is None
    with _extensions(listings, ("brindle", version, version), ("vector", "1.0.0", "1.0.0")):
        assert stale_extensions(listings) is None
    # What is not installed is for others to say.
    with _extensions(listings, ("brindle", "0.0.1", None)):
        assert stale_extensions(listings) is None


@pytest.mark.parametrize("stale", [None, "this database was set up with brindle 0.0.1"])
def test_doctor_names_both_versions_and_fails_on_an_out_of_date_database(
    monkeypatch: pytest.MonkeyPatch, listings: Connection, stale: str | None
) -> None:
    monkeypatch.setattr(cli, "stale_extensions", lambda conn: stale)
    result = CliRunner().invoke(cli.app, ["doctor"])

    versions = dict(
        listings.execute(
            "SELECT extname, extversion FROM pg_extension WHERE extname IN ('brindle', 'vector')"
        ).fetchall()
    )
    for extension, version in versions.items():
        assert re.search(rf"^  {extension} +: {re.escape(version)}$", result.stdout, re.MULTILINE)
    assert len(versions) == 2
    assert (result.exit_code, "set up with" in result.stderr) == (
        (1, True) if stale else (0, False)
    )


def test_a_second_concurrent_run_is_refused(listings: Connection) -> None:
    """Two runs would drop each other's temporary indexes; the second one waits its turn."""
    other = psycopg.connect(get_settings().database_url, connect_timeout=5, autocommit=True)
    with other:
        key = f"scout.data_index:{TEST_SCHEMA}"
        # A run on another schema shares no index names, and does not block. A
        # decoy name, never `public`: a real build there must not wait on a test.
        decoy = "scout.data_index:scout_index_elsewhere"
        assert other.execute("SELECT pg_try_advisory_lock(hashtext(%s))", (decoy,)).fetchone()
        build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
        other.execute("SELECT pg_advisory_unlock(hashtext(%s))", (decoy,))
        _drop_indexes(listings)
        held = other.execute("SELECT pg_try_advisory_lock(hashtext(%s))", (key,)).fetchone()
        assert held == (True,)
        with pytest.raises(IndexBuildError, match="another `scout data index` is running"):
            build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
        other.execute("SELECT pg_advisory_unlock(hashtext(%s))", (key,))
    assert not {BRINDLE_INDEX, PGVECTOR_INDEX} & _index_names(listings)
    # The lock is released after a run, finished or refused.
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)


def test_refuses_a_database_without_the_build_record(listings: Connection) -> None:
    """Found after the swap, the index would be live with no record of its build."""
    listings.execute("ALTER TABLE index_builds RENAME TO index_builds_moved")
    try:
        with pytest.raises(IndexBuildError, match=r"no index_builds table.*scout data migrate"):
            build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
        assert not {BRINDLE_INDEX, PGVECTOR_INDEX} & _index_names(listings)
    finally:
        listings.execute("ALTER TABLE index_builds_moved RENAME TO index_builds")


def test_refuses_vectors_too_wide_for_the_baseline_before_building(
    listings: Connection,
) -> None:
    with pytest.raises(IndexBuildError, match=r"3072-dimension .* before the Brindle build"):
        build_indexes(listings, dims=3_072, ef_search=EF_SEARCH)
    assert not {BRINDLE_INDEX, PGVECTOR_INDEX} & _index_names(listings)


def test_refuses_a_vector_the_baseline_cannot_rank(listings: Connection) -> None:
    """NaN fails pgvector's cast mid-build; a zero vector is silently left out."""
    listings.execute(
        "UPDATE listings SET embedding = array_fill(0::real, ARRAY[%s])::brindle_vector "
        "WHERE source_listing_id = 10003",
        (DIMS,),
    )
    with pytest.raises(IndexBuildError, match=r"1 listings have an embedding with a NaN"):
        build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    assert not {BRINDLE_INDEX, PGVECTOR_INDEX} & _index_names(listings)


def test_a_failed_baseline_build_leaves_the_previous_pair(
    listings: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Brindle index is never swapped in without its baseline."""
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    before = _builds(listings)

    def broken_baseline(schema: str, dims: int, *, index_name: str) -> sql.Composed:
        del schema, dims, index_name
        return sql.SQL("SELECT no_such_function()")

    monkeypatch.setattr(index_module, "pgvector_index_ddl", broken_baseline)
    with pytest.raises(IndexBuildError, match=r"(?s)no_such_function.*builds were dropped"):
        build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    names = _index_names(listings)
    assert {BRINDLE_INDEX, PGVECTOR_INDEX} <= names
    assert not any(name.endswith("_building") for name in names)
    assert _builds(listings) == before


def test_tiny_vector_components_are_not_mistaken_for_an_error(listings: Connection) -> None:
    """Squaring 1e-24 as a real underflows; the London embeddings have such components."""
    listings.execute(
        "UPDATE listings SET embedding = (array_fill(1e-24::real, ARRAY[%s - 1]) "
        "|| ARRAY[1::real])::brindle_vector WHERE source_listing_id = 10003",
        (DIMS,),
    )
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)


def test_an_interrupted_baseline_build_drops_the_finished_brindle_build(
    listings: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C after the Brindle build commits must not leave it as a live index."""
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)

    def interrupted(schema: str, dims: int, *, index_name: str) -> sql.Composed:
        raise KeyboardInterrupt

    monkeypatch.setattr(index_module, "pgvector_index_ddl", interrupted)
    with pytest.raises(KeyboardInterrupt) as raised:
        build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    assert raised.value.__notes__ == [
        "The finished builds were dropped; the previous indexes are unchanged"
    ]
    names = _index_names(listings)
    assert {BRINDLE_INDEX, PGVECTOR_INDEX} <= names
    assert not any(name.endswith("_building") for name in names)


def test_an_interrupt_after_the_swap_says_the_new_pair_is_live(
    listings: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(index_module, "explain", interrupted)
    with pytest.raises(KeyboardInterrupt) as raised:
        build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    assert raised.value.__notes__ == [
        "The new indexes are live and recorded; only the plan check did not finish"
    ]
    assert {BRINDLE_INDEX, PGVECTOR_INDEX} <= _index_names(listings)
    assert [row[0] for row in _builds(listings)] == [BRINDLE_INDEX, PGVECTOR_INDEX]


def test_a_failed_plan_check_says_the_new_pair_is_live(
    listings: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_plan: object, text: str) -> None:
        raise IndexBuildError(f"simulated: a Filter in\n{text}")

    monkeypatch.setattr(index_module, "check_brindle_plan", refuse)
    with pytest.raises(IndexBuildError, match=r"(?s)simulated.*new indexes are live.*check failed"):
        build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    assert [row[0] for row in _builds(listings)] == [BRINDLE_INDEX, PGVECTOR_INDEX]


def test_a_short_statement_timeout_does_not_cancel_the_build(listings: Connection) -> None:
    """A role default sized for queries must not cancel the lock waits or the build."""
    listings.execute("SET statement_timeout = '50ms'")
    try:
        build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
        build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    finally:
        listings.execute("RESET statement_timeout")


def test_refuses_a_listing_without_an_embedding(listings: Connection) -> None:
    listings.execute("UPDATE listings SET embedding = NULL WHERE source_listing_id = 10003")
    with pytest.raises(IndexBuildError, match=r"1 of 3,000 listings have no embedding"):
        build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    assert not {BRINDLE_INDEX, PGVECTOR_INDEX} & _index_names(listings)
    assert _builds(listings) == []


def test_refuses_vectors_of_the_wrong_width(listings: Connection) -> None:
    with pytest.raises(IndexBuildError, match=r"3,000 listings have an embedding that is not 16"):
        build_indexes(listings, dims=16, ef_search=EF_SEARCH)
    assert not {BRINDLE_INDEX, PGVECTOR_INDEX} & _index_names(listings)


def test_an_amenity_no_spelling_maps_to_is_still_indexed(listings: Connection) -> None:
    """The lookup only holds the snapshot's spellings; the column exists regardless."""
    listings.execute("DELETE FROM amenities WHERE indexed_column = 'has_gym'")
    report = build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    assert "has_gym" in report.builds[0].key_columns
    assert report.unnamed_amenity_columns == ("has_gym",)


def test_refuses_when_listings_lacks_an_amenity_column(listings: Connection) -> None:
    """An index without has_gym would turn a gym filter into a silent `Filter`."""
    listings.execute("ALTER TABLE listings DROP COLUMN has_gym")
    try:
        with pytest.raises(IndexBuildError, match=r"has_gym.*scout data migrate"):
            build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
        assert not {BRINDLE_INDEX, PGVECTOR_INDEX} & _index_names(listings)
    finally:
        listings.execute("ALTER TABLE listings ADD COLUMN has_gym bool NOT NULL DEFAULT false")


def test_refuses_an_empty_table(listings: Connection) -> None:
    listings.execute("TRUNCATE listings CASCADE")
    with pytest.raises(IndexBuildError, match=r"no listings to index"):
        build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)


def test_a_failed_refusal_keeps_the_previous_index(listings: Connection) -> None:
    """The checks run before the swap, so a refusal never drops the previous index."""
    build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    listings.execute("UPDATE listings SET embedding = NULL WHERE source_listing_id = 10003")
    builds_before = len(_builds(listings))
    with pytest.raises(IndexBuildError, match=r"no embedding"):
        build_indexes(listings, dims=DIMS, ef_search=EF_SEARCH)
    assert {BRINDLE_INDEX, PGVECTOR_INDEX} <= _index_names(listings)
    assert len(_builds(listings)) == builds_before
