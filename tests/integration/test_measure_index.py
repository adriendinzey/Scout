"""The index measurements, against a real Brindle index on a synthetic fixture.

What a measurement claims cannot be checked by looking at it: a "cold" query on
a used connection still returns a latency, just the wrong one. So these assert
the evidence each sample carries, on a live server. The numbers themselves come
from a run on the real index and are not asserted anywhere.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import TupleRow
from scripts.measure_index import QUERIES, measure, report

from scout.config import Settings, get_settings
from scout.data import measure as measure_module
from scout.data.amenities import indexed_amenity_columns, indexed_amenity_names
from scout.data.index import BRINDLE_INDEX, PGVECTOR_INDEX, build_indexes
from scout.data.measure import (
    LoadWatch,
    MeasurementError,
    Probe,
    Sample,
    check_all_decoded,
    check_none_decoded,
    explain_probe,
    index_size_pages,
    measure_cached_mb,
    measure_cold,
    measure_memory,
    measure_uncached,
    measure_warm,
    new_backend,
    pushed_condition,
    read_build_records,
    run_probe,
)
from scout.data.migrate import apply_migrations

pytestmark = pytest.mark.integration

Connection = psycopg.Connection[TupleRow]

TEST_SCHEMA = "scout_measure_test"
# Enough rows for `build_indexes`, which checks that the planner uses the
# pgvector baseline. On a small table it rightly scans and sorts instead.
DIMS = 8
LISTINGS = 6_000
EF_SEARCH = 100


class TextEncoder:
    """A deterministic unit vector per text, so no model is loaded."""

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        vectors = []
        for text in texts:
            raw = [math.sin(sum(map(ord, text)) * (d + 1)) for d in range(DIMS)]
            norm = math.sqrt(sum(x * x for x in raw))
            vectors.append([x / norm for x in raw])
        return vectors


@pytest.fixture(scope="module")
def admin() -> Iterator[Connection]:
    """A connection to a schema with invented listings and both indexes."""
    try:
        connection = psycopg.connect(
            get_settings().database_url, connect_timeout=5, autocommit=True
        )
    except psycopg.Error as exc:
        pytest.skip(f"database not reachable: {exc}")
    schema = sql.Identifier(TEST_SCHEMA)
    drop = sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(schema)
    with connection:
        connection.execute(drop)
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
        connection.execute(sql.SQL("SET search_path TO {}, public").format(schema))
        apply_migrations(connection)
        _fill(connection)
        connection.execute("ANALYZE listings")
        build_indexes(connection, dims=DIMS, ef_search=EF_SEARCH)
        yield connection
        connection.execute(drop)


def _fill(conn: Connection) -> None:
    conn.execute("INSERT INTO neighbourhoods (name) VALUES ('Northside'), ('Southside')")
    conn.execute("INSERT INTO room_types (name) VALUES ('Entire home/apt')")
    conn.execute("INSERT INTO property_types (name) VALUES ('Entire rental unit')")
    for name, column in zip(indexed_amenity_names(), indexed_amenity_columns(), strict=True):
        conn.execute("INSERT INTO amenities (name, indexed_column) VALUES (%s, %s)", (name, column))
    # Vectors from md5, so they point in unrelated directions as real ones do.
    conn.execute(
        """
        INSERT INTO listings (
            source_listing_id, name, neighbourhood_id, room_type_id, property_type_id,
            latitude, longitude, price_gbp, accommodates, rating, minimum_nights,
            number_of_reviews, has_dedicated_workspace, embedding
        )
        SELECT 10000 + g, 'Listing ' || g, n.ids[1 + (g %% 3) / 2], r.id, p.id,
               51.5, -0.1, (40 + (g * 7) %% 400)::float4, (g %% 6 + 1)::int2,
               (3.0 + (g %% 20) / 10.0)::float4, 1, 0, g %% 5 = 0,
               (SELECT array_agg((x / norm)::real ORDER BY d)
                  FROM (SELECT d, x, sqrt(sum(x * x) OVER ()) AS norm
                          FROM (SELECT d, ('x' || left(md5(g || ':' || d), 8))::bit(32)::int4
                                          / 2147483648.0::float8 AS x
                                  FROM generate_series(1, %s) d) raw) unit
               )::real[]::brindle_vector
        FROM generate_series(1, %s) g,
             (SELECT array_agg(id ORDER BY id) AS ids FROM neighbourhoods) n,
             room_types r, property_types p
        """,
        (DIMS, LISTINGS),
    )
    conn.execute(
        "INSERT INTO data_snapshot (snapshot_date, city, listing_count, review_count) "
        "VALUES ('2026-01-01', 'Testville', %s, 0)",
        (LISTINGS,),
    )


@pytest.fixture(scope="module")
def url(admin: Connection) -> str:
    return make_conninfo(
        get_settings().database_url, options=f"-c search_path={TEST_SCHEMA},public"
    )


@pytest.fixture(scope="module")
def size_pages(admin: Connection) -> int:
    return index_size_pages(admin)


def _probe(where: str = "true", name: str = "none", limit: int = 10) -> Probe:
    (vector,) = TextEncoder().encode(["somewhere quiet"])
    return Probe(
        name,
        sql.Composed(
            [
                sql.SQL("SELECT id FROM listings WHERE "),
                sql.SQL(where),  # type: ignore[arg-type]
                sql.SQL(" ORDER BY embedding <=> %s::real[]::brindle_vector LIMIT %s"),
            ]
        ),
        (list(vector), limit),
    )


PROBES = (_probe(), _probe("price_gbp < 200 AND accommodates >= 2", "filtered"))


def test_a_first_search_decodes_the_index_and_later_ones_do_not(url: str, size_pages: int) -> None:
    cold = measure_cold(url, PROBES, rounds=2, ef_search=EF_SEARCH, size_pages=size_pages)
    warm = measure_warm(url, PROBES, rounds=3, ef_search=EF_SEARCH, size_pages=size_pages)

    assert [len(cold), len(warm)] == [4, 6]
    assert all(sample.index_pages >= size_pages for sample in cold)
    assert {sample.index_pages for sample in warm} == {1}
    assert {sample.unbuffered_pages for sample in (*cold, *warm)} == {0}
    assert all(sample.rows == 10 and sample.latency_ms > 0 for sample in (*cold, *warm))


def test_a_search_on_a_used_connection_cannot_pass_for_cold(url: str, size_pages: int) -> None:
    with new_backend(url) as conn:
        samples = [run_probe(conn, PROBES[0], ef_search=EF_SEARCH) for _ in range(2)]
    with pytest.raises(MeasurementError, match="1 of 2 cold searches did not decode"):
        check_all_decoded(samples, size_pages, what="cold")


@pytest.mark.parametrize(
    ("what", "phase"), [("cold", measure_cold), ("uncached", measure_uncached)]
)
def test_a_measurement_of_decodes_that_did_not_decode_is_refused(
    url: str, size_pages: int, what: str, phase: Callable[..., list[Sample]]
) -> None:
    """Against an index said to be larger, the pages read no longer amount to a decode."""
    with pytest.raises(MeasurementError, match=f"{what} searches did not decode"):
        phase(url, PROBES, rounds=1, ef_search=EF_SEARCH, size_pages=size_pages * 3)


@pytest.mark.parametrize("ef_search", [20, 80])
def test_searches_run_at_the_ef_search_asked_for(url: str, ef_search: int) -> None:
    """Brindle returns at most ef_search rows, so the row count shows which was in force."""
    with new_backend(url) as conn:
        assert run_probe(conn, _probe(limit=100), ef_search=ef_search).rows == ef_search


def test_a_search_planned_without_the_index_cannot_pass_for_warm(url: str, size_pages: int) -> None:
    with new_backend(url) as conn:
        conn.execute("SET enable_indexscan = off")
        exact = run_probe(conn, PROBES[0], ef_search=EF_SEARCH)
    assert exact.rows == 10
    with pytest.raises(MeasurementError, match="not served by it"):
        check_none_decoded([exact], size_pages, what="warm")


def test_with_the_cache_off_every_search_decodes(url: str, size_pages: int) -> None:
    samples = measure_uncached(url, PROBES, rounds=2, ef_search=EF_SEARCH, size_pages=size_pages)
    assert all(sample.index_pages >= size_pages for sample in samples)


def test_the_cache_size_found_is_the_smallest_that_keeps_the_index(
    url: str, size_pages: int
) -> None:
    needed = measure_cached_mb(
        url, PROBES[0], start=256, ef_search=EF_SEARCH, size_pages=size_pages
    )
    assert needed > 1

    def second_search_pages(cache_max_mb: int) -> int:
        with new_backend(url) as conn:
            for _ in range(2):
                last = run_probe(conn, PROBES[0], ef_search=EF_SEARCH, cache_max_mb=cache_max_mb)
        return last.index_pages

    assert second_search_pages(needed) == 1
    assert second_search_pages(needed - 1) >= size_pages


def test_a_warm_measurement_of_an_index_over_the_cap_is_refused(url: str, size_pages: int) -> None:
    """Otherwise a cache that never holds anything would be published as warm latency."""
    capped = make_conninfo(
        url, options=f"-c search_path={TEST_SCHEMA},public -c brindle.cache_max_mb=1"
    )
    with pytest.raises(MeasurementError, match="cache_max_mb"):
        measure_warm(capped, PROBES, rounds=1, ef_search=EF_SEARCH, size_pages=size_pages)


def test_the_decoded_copy_is_private_memory_that_postgres_does_not_report(url: str) -> None:
    (run,) = measure_memory(url, PROBES, backends=1, ef_search=EF_SEARCH)
    # Each listing's vector, and 16 bytes for each of its 29 filter columns: a
    # decoded copy cannot be smaller than what it holds.
    least = LISTINGS * (DIMS * 4 + 29 * 16)
    assert run.after_first.private - run.before.private > least
    assert run.after_first.contexts - run.before.contexts < least


def test_the_probes_plan_reports_what_went_into_the_index(url: str) -> None:
    with new_backend(url) as conn:
        condition = pushed_condition(explain_probe(conn, PROBES[1], ef_search=EF_SEARCH))
        assert "price_gbp" in condition and "accommodates" in condition

        post_filtered = _probe("name <> 'Listing 1'")
        with pytest.raises(MeasurementError, match="after the scan"):
            pushed_condition(explain_probe(conn, post_filtered, ef_search=EF_SEARCH))


def test_a_measuring_connection_cannot_write(url: str) -> None:
    with new_backend(url) as conn, pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        conn.execute("DELETE FROM listings")


def test_build_records_describe_the_live_indexes(admin: Connection) -> None:
    records = read_build_records(admin)
    assert set(records) == {BRINDLE_INDEX, PGVECTOR_INDEX}
    brindle = records[BRINDLE_INDEX]
    assert (brindle.key_columns, brindle.rows_indexed, brindle.builds) == (30, LISTINGS, 1)
    assert brindle.fastest_seconds == brindle.build_seconds == brindle.slowest_seconds


def test_a_rebuild_is_described_by_its_own_record_and_the_spread_of_them_all(
    admin: Connection,
) -> None:
    first = read_build_records(admin)[BRINDLE_INDEX]
    with admin.transaction(force_rollback=True):
        admin.execute(
            "INSERT INTO index_builds (index_name, access_method, key_columns, m, "
            "ef_construction, ef_search, dims, maintenance_work_mem, parallel_workers, "
            "rows_indexed, build_seconds, size_bytes, extension_version) "
            "SELECT index_name, access_method, key_columns, m, ef_construction, ef_search, dims, "
            "maintenance_work_mem, parallel_workers, rows_indexed, build_seconds + 100, "
            "size_bytes, extension_version FROM index_builds WHERE index_name = %s",
            (BRINDLE_INDEX,),
        )
        rebuilt = read_build_records(admin)[BRINDLE_INDEX]
    assert rebuilt.build_seconds == pytest.approx(first.build_seconds + 100)
    assert (rebuilt.builds, rebuilt.fastest_seconds) == (2, first.build_seconds)
    assert rebuilt.slowest_seconds == rebuilt.build_seconds


def test_a_record_of_an_index_that_has_since_changed_is_refused(admin: Connection) -> None:
    with admin.transaction(force_rollback=True):
        admin.execute(
            "UPDATE index_builds SET size_bytes = size_bytes + 1 WHERE index_name = %s",
            (BRINDLE_INDEX,),
        )
        with pytest.raises(MeasurementError, match="record and the index agree"):
            read_build_records(admin)


def test_a_database_without_the_index_is_refused(admin: Connection) -> None:
    schema = sql.Identifier(TEST_SCHEMA)
    with admin.transaction(force_rollback=True):
        # This schema alone: a database that has been through `scout data index`
        # has an index of the same name in `public`, which would be found instead.
        admin.execute(sql.SQL("SET LOCAL search_path TO {}").format(schema))
        admin.execute(sql.SQL("DROP INDEX {}").format(sql.Identifier(BRINDLE_INDEX)))
        with pytest.raises(MeasurementError, match="scout data index"):
            index_size_pages(admin)


def test_load_is_read_from_the_server(admin: Connection) -> None:
    watch = LoadWatch(admin, limit_cores=math.inf, window_s=0.2)
    watch.check("now")
    assert watch.idle["now"] >= 0
    with pytest.raises(MeasurementError, match="when the machine is idle"):
        LoadWatch(admin, limit_cores=-1, window_s=0.2).check("now")


def _run(url: str) -> dict[str, Any]:
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, database_url=url, embedding_dims=DIMS, ef_search=EF_SEARCH
    )
    args = argparse.Namespace(cold_rounds=1, warm_rounds=2, backends=1, max_busy_cores=math.inf)
    return measure(settings, TextEncoder(), args)


def test_the_whole_run_measures_and_reports(
    url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The script end to end, on the statements Scout's retrieval composes."""
    monkeypatch.setattr(measure_module, "QUIET_WINDOW_S", 0.2)
    run = _run(url)

    assert run["snapshot"] == {"city": "Testville", "date": "2026-01-01", "listings": LISTINGS}
    probes = len(QUERIES) * 4
    counts = {kind: latency["samples"] for kind, latency in run["latency"].items()}
    assert counts == {"cold": probes, "warm": 2 * probes, "uncached": probes}
    assert [bool(f["index_cond"]) for f in run["filters"].values()] == [False, True, True, True]
    assert run["filters"]["none"]["matching"] == LISTINGS
    assert run["cached_mb"] <= run["cache_max_mb"]
    assert 0 < run["memory_limit_bytes"] <= run["machine"]["memory_bytes"]
    # Other work is watched for before the first timing, during each and after each.
    phases = ("cold", "warm", "uncached")
    assert set(run["other_work_cores"]["during_at_least"]) == set(phases)
    assert set(run["other_work_cores"]["between_phases"]) == {
        "before the timed searches",
        *(f"after the {phase} searches" for phase in phases),
    }
    # Nothing that signs in anywhere is written to disk.
    assert "password" not in str(run) and "database_url" not in run["settings"]

    report(run)
    printed = capsys.readouterr().out
    assert "Testville 2026-01-01, 6,000 listings indexed" in printed
    assert "it fits" in printed


def test_an_index_over_the_cap_is_reported_with_no_warm_latency(
    url: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The finding that matters most must reach the report, not end the run."""
    monkeypatch.setattr(measure_module, "QUIET_WINDOW_S", 0.2)
    capped = make_conninfo(
        url, options=f"-c search_path={TEST_SCHEMA},public -c brindle.cache_max_mb=1"
    )
    run = _run(capped)
    assert run["cached_mb"] > run["cache_max_mb"] == 1
    assert set(run["latency"]) == {"cold", "uncached"}

    report(run)
    assert "IT DOES NOT FIT" in capsys.readouterr().out
