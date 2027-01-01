"""A search as it runs by default, held against one worked out here in Python.

The rows are read once, filtered and ranked by this file, and every search has to come to
the same listings in the same order. It runs twice: over a database that was only loaded
and embedded, and over one that has both vector indexes, on connections where Postgres
answers from an index if it is let.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Final

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import DictRow, dict_row
from typer.testing import CliRunner

from scout import cli
from scout.config import SearchMode, Settings, get_settings
from scout.data.index import BRINDLE_INDEX, PGVECTOR_INDEX, build_indexes, plan_nodes
from scout.data.migrate import apply_migrations
from scout.graph.build import open_services, run_query
from scout.graph.parse import grounding_for
from scout.llm.backend import LlmRequest
from scout.llm.fake_backend import FakeBackend, FakeTurn, json_turn, text_turn, tool_use_turn
from scout.retrieval import search as search_module
from scout.retrieval.filters import Filters, NearFilter
from scout.retrieval.pool import open_pool
from scout.retrieval.query import RetrievalQuery
from scout.retrieval.search import RetrievalError, Retriever
from tests.integration.graph_corpus import (
    DIMS,
    EF_SEARCH,
    FROM_THE_INDEX,
    LISTINGS,
    NEIGHBOURHOODS,
    PROPERTY_TYPES,
    ROOM_TYPES,
    UNINDEXED_AMENITY,
    WORKSPACE,
    Connection,
    TextEncoder,
    _insert_listings,
    _insert_lookups,
    asks_for_an_answer,
    graph_settings,
    outbound_connections,
    stand_in_encoder,
    the_answer,
)

#: Fixtures, named here because pytest finds them by name rather than by use.
__all__ = ["outbound_connections", "stand_in_encoder"]

pytestmark = pytest.mark.integration

SCHEMA: Final = "scout_every_listing_test"
TEXT: Final = "somewhere calm"
#: More than there are, so that every match has to come back.
ALL_OF_THEM: Final = LISTINGS + 1

Row = dict[str, Any]


@dataclass(frozen=True)
class Searched:
    """One database, a retriever on it, and its embedded listings as Python has them."""

    conn: Connection
    settings: Settings
    retriever: Retriever
    rows: list[Row]
    #: Left without an embedding under the running process, as a reload can leave some.
    waiting: set[int]
    has_indexes: bool


def _table(name: str) -> sql.Identifier:
    return sql.Identifier(SCHEMA, name)


@pytest.fixture(scope="module", params=[False, True], ids=["no index", "both vector indexes"])
def searched(request: pytest.FixtureRequest) -> Iterator[Searched]:
    has_indexes: bool = request.param
    options = f"-c search_path={SCHEMA},public {FROM_THE_INDEX}"
    url = make_conninfo(get_settings().database_url, options=options)
    drop = sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(SCHEMA))
    try:
        conn = psycopg.connect(get_settings().database_url, connect_timeout=5, autocommit=True)
    except psycopg.Error as exc:
        pytest.skip(f"database not reachable: {exc}")
    with conn:
        conn.execute(drop)
        grounding_for.cache_clear()
        try:
            conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(SCHEMA)))
            conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(SCHEMA)))
            apply_migrations(conn)
            _insert_lookups(conn)
            _insert_listings(conn)
            # Every listing there has it, and a filter on it would then leave out none.
            conn.execute(
                sql.SQL(
                    "UPDATE {} SET amenities = array_remove(amenities, %s) WHERE id %% 3 = 0"
                ).format(_table("listings")),
                (UNINDEXED_AMENITY,),
            )
            conn.execute(sql.SQL("ANALYZE {}").format(_table("listings")))
            if has_indexes:
                build_indexes(conn, dims=DIMS, ef_search=EF_SEARCH)
            settings = graph_settings(database_url=url)
            with open_pool(url, max_size=1) as pool:
                retriever = Retriever.from_pool(pool, TextEncoder(), settings=settings)
                # The very closest, so that a search which did not leave them out would show it.
                waiting = {row["id"] for row in _ranked(_read_rows(conn))[:3]}
                conn.execute(
                    sql.SQL("UPDATE {} SET embedding = NULL WHERE id = ANY(%s)").format(
                        _table("listings")
                    ),
                    (list(waiting),),
                )
                rows = [row for row in _read_rows(conn) if row["id"] not in waiting]
                yield Searched(conn, settings, retriever, rows, waiting, has_indexes)
        finally:
            grounding_for.cache_clear()
            conn.execute(drop)


def _read_rows(conn: Connection) -> list[Row]:
    with conn.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(
            sql.SQL(
                "SELECT l.*, l.embedding::real[] AS vector, n.name AS area, r.name AS room, "
                "p.name AS kind FROM {} l JOIN {} n ON n.id = neighbourhood_id "
                "JOIN {} r ON r.id = room_type_id JOIN {} p ON p.id = property_type_id"
            ).format(*map(_table, ("listings", "neighbourhoods", "room_types", "property_types")))
        ).fetchall()


def _ranked(rows: list[Row]) -> list[Row]:
    """Nearest first by cosine distance, and by id where two are as near."""
    (target,) = TextEncoder().encode([TEXT])

    def distance(row: Row) -> float:
        dot = math.fsum(a * b for a, b in zip(target, row["vector"], strict=True))
        return 1.0 - dot / math.sqrt(math.fsum(b * b for b in row["vector"]))

    return sorted(rows, key=lambda row: (distance(row), row["id"]))


def _at_least(value: float | None, bound: float) -> bool:
    # A `real` of 4.7 reads back as 4.69999981, and what was stored is 4.7.
    return value is not None and round(value, 4) >= bound


def _at_most(value: float | None, bound: float) -> bool:
    return value is not None and round(value, 4) <= bound


#: Every kind of filter there is, as it is asked for and as this file tests it. The ids of the
#: lookups are their places in the fixture's lists, from 1.
SHAPES: Final[dict[str, tuple[Filters, Callable[[Row], bool]]]] = {
    "no filter": (Filters(), lambda row: True),
    "one area": (Filters(neighbourhood_ids=(2,)), lambda row: row["area"] == NEIGHBOURHOODS[1]),
    "any of two areas": (
        Filters(neighbourhood_ids=(1, 3)),
        lambda row: row["area"] in (NEIGHBOURHOODS[0], NEIGHBOURHOODS[2]),
    ),
    "lists of three kinds": (
        Filters(neighbourhood_ids=(1, 2, 3), room_type_ids=(1, 2), property_type_ids=(1, 2)),
        lambda row: row["area"] in NEIGHBOURHOODS[:3],
    ),
    "a kind of room and of building": (
        Filters(room_type_ids=(2,), property_type_ids=(2,)),
        lambda row: (row["room"], row["kind"]) == (ROOM_TYPES[1], PROPERTY_TYPES[1]),
    ),
    "a budget, which unpriced listings fail": (
        Filters(min_price=80, max_price=150),
        lambda row: _at_least(row["price_gbp"], 80) and _at_most(row["price_gbp"], 150),
    ),
    "a rating that some hold exactly": (
        Filters(min_rating=4.7),
        lambda row: _at_least(row["rating"], 4.7),
    ),
    "a bound of zero, which unknowns fail": (
        Filters(min_bedrooms=0),
        lambda row: row["bedrooms"] is not None,
    ),
    "sizes": (
        Filters(min_accommodates=3, min_bedrooms=2, min_beds=2, min_bathrooms=2),
        lambda row: (
            row["accommodates"] >= 3
            and _at_least(row["bedrooms"], 2)
            and row["beds"] >= 2
            and row["bathrooms"] >= 2
        ),
    ),
    "scores, reviews and flags": (
        Filters(
            min_location_score=4.5, min_reviews=20, instant_bookable=True, host_is_superhost=False
        ),
        lambda row: (
            _at_least(row["location_score"], 4.5)
            and row["number_of_reviews"] >= 20
            and row["instant_bookable"]
            and not row["host_is_superhost"]
        ),
    ),
    "an amenity with a column": (
        Filters(amenities=(WORKSPACE,)),
        lambda row: WORKSPACE in row["amenities"],
    ),
    "an amenity without one": (
        Filters(amenities=(UNINDEXED_AMENITY,)),
        lambda row: UNINDEXED_AMENITY in row["amenities"],
    ),
    "both amenities": (
        Filters(amenities=(WORKSPACE, UNINDEXED_AMENITY)),
        lambda row: {WORKSPACE, UNINDEXED_AMENITY} <= set(row["amenities"]),
    ),
    "a stay longer than some take": (
        Filters(max_minimum_nights=10, stay_nights=10),
        lambda row: (
            row["minimum_nights"] <= 10
            and (row["maximum_nights"] is None or row["maximum_nights"] >= 10)
        ),
    ),
    "an area on the map": (
        Filters(near=NearFilter(latitude=51.45, longitude=-0.35, radius_km=5)),
        lambda row: (
            abs(row["latitude"] - 51.45) <= 5 / 111
            and abs(row["longitude"] + 0.35) <= 5 / (111 * math.cos(math.radians(51.45 + 5 / 111)))
        ),
    ),
    "a handful of matches": (
        Filters(neighbourhood_ids=(1,), max_price=50, min_rating=4.5, stay_nights=30),
        lambda row: (
            row["area"] == NEIGHBOURHOODS[0]
            and _at_most(row["price_gbp"], 50)
            and _at_least(row["rating"], 4.5)
            and (row["maximum_nights"] is None or row["maximum_nights"] >= 30)
        ),
    ),
    "nothing": (Filters(min_price=5_000), lambda row: False),
}


@pytest.fixture
def plans(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """The plan of each statement a search runs, read as it runs, in its own transaction."""
    seen: list[dict[str, Any]] = []
    run = search_module._fetch_branch

    def explain_then_run(cursor: psycopg.Cursor[DictRow], query: RetrievalQuery) -> list[DictRow]:
        explain = sql.SQL("EXPLAIN (COSTS OFF, FORMAT JSON) {}").format(query.statement)
        row = cursor.execute(explain, query.params).fetchone()
        assert row is not None
        seen.append(row["QUERY PLAN"][0]["Plan"])
        return run(cursor, query)

    monkeypatch.setattr(search_module, "_fetch_branch", explain_then_run)
    return seen


def _indexes_in(plans: list[dict[str, Any]]) -> list[str]:
    return [
        node["Index Name"] for plan in plans for node in plan_nodes(plan) if "Index Name" in node
    ]


@pytest.mark.parametrize("limit", [10, ALL_OF_THEM], ids=["ten", "all of them"])
@pytest.mark.parametrize("shape", list(SHAPES))
def test_a_search_finds_what_comparing_every_listing_by_hand_finds(
    searched: Searched, plans: list[dict[str, Any]], shape: str, limit: int
) -> None:
    filters, keep = SHAPES[shape]
    truth = [row["id"] for row in _ranked([row for row in searched.rows if keep(row)])]

    result = searched.retriever.search(filters, TEXT, limit=limit)
    attempt = result.attempt

    assert [candidate.id for candidate in result.candidates] == truth[:limit]
    # What it says of itself: all there is when it came back short, and the closest when not.
    assert attempt.exact
    assert attempt.found_all == (len(truth) < limit)
    assert (attempt.rows, attempt.ef_search, attempt.index_rows) == (len(truth[:limit]), None, None)
    assert [(branch.rows, branch.from_index) for branch in attempt.branches] == [
        (len(truth[:limit]), False)
    ]
    # One statement, whatever the filters, and no index in it.
    assert len(plans) == 1
    assert _indexes_in(plans) == []


def test_the_shapes_leave_some_listings_in_and_some_out(searched: Searched) -> None:
    """Or agreeing on them would prove little."""
    matching = {
        name: sum(map(bool, map(keep, searched.rows))) for name, (_, keep) in SHAPES.items()
    }
    assert matching.pop("no filter") == len(searched.rows) == LISTINGS - len(searched.waiting)
    assert matching.pop("nothing") == 0
    assert 0 < matching.pop("a handful of matches") < 10
    # More than a search of ten returns, so that which ten is a question.
    assert {name: n for name, n in matching.items() if not 10 < n < len(searched.rows)} == {}


def test_the_same_connections_do_answer_from_an_index_when_that_is_the_method(
    searched: Searched, plans: list[dict[str, Any]]
) -> None:
    """So an index could have answered the searches above, and was kept from it."""
    there = searched.conn.execute(
        "SELECT to_regclass(%s) IS NOT NULL, to_regclass(%s) IS NOT NULL",
        (BRINDLE_INDEX, PGVECTOR_INDEX),
    ).fetchone()
    assert there == (searched.has_indexes, searched.has_indexes)
    by_index = searched.settings.model_copy(update={"search_method": "brindle_index"})
    pool = searched.retriever._pool
    if searched.has_indexes:
        method = Retriever.from_pool(pool, TextEncoder(), settings=by_index)
        assert method.search(Filters(max_price=150), TEXT, limit=10).attempt.index_rows == 10
        assert _indexes_in(plans) == [BRINDLE_INDEX]
    else:
        with pytest.raises(RetrievalError, match="Only SCOUT_SEARCH_METHOD=brindle_index"):
            Retriever.from_pool(pool, TextEncoder(), settings=by_index)


# ---------------------------------------------------- a database just set up --


@contextmanager
def _all_embedded(searched: Searched) -> Iterator[None]:
    """The listings that wait for an embedding have one, for as long as this lasts."""
    given = sql.SQL("UPDATE {} SET embedding = %s::real[]::brindle_vector WHERE id = ANY(%s)")
    statement = given.format(_table("listings"))
    try:
        searched.conn.execute(statement, (searched.rows[0]["vector"], list(searched.waiting)))
        yield
    finally:
        searched.conn.execute(statement, (None, list(searched.waiting)))


@pytest.mark.parametrize("mode", ["agent", "fixed"])
def test_a_whole_run_needs_nothing_but_loaded_and_embedded_listings(
    searched: Searched, mode: SearchMode
) -> None:
    asked = {"neighbourhoods": ["Harbour"], "max_price": 150, "semantic_query": TEXT}

    def model(request: LlmRequest) -> FakeTurn:
        if asks_for_an_answer(request):
            return the_answer(request)
        if request.response_schema is not None:
            return json_turn({**asked, "unsupported_constraints": []})
        first = len(request.messages) == 1
        return tool_use_turn("search_listings", asked) if first else text_turn("Found some.")

    settings = searched.settings.model_copy(update={"mode": mode})
    with (
        _all_embedded(searched),
        open_services(settings, FakeBackend(router=model)) as services,
    ):
        result = run_query("somewhere calm in Harbour under £150", services)

    assert result.stop_reason == "finished" and result.candidates
    assert [attempt.exact for attempt in result.attempts] == [True]


def test_listings_that_are_not_all_embedded_are_refused_before_anything_is_searched(
    searched: Searched, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Building an index used to refuse them. Now an interrupted `scout data embed` would leave a
    smaller city, of which every search said that no others match."""
    pool, encoder = searched.retriever._pool, TextEncoder()
    with pytest.raises(RetrievalError, match=r"3 of 3,000 .* run `scout data embed`"):
        Retriever.from_pool(pool, encoder, settings=searched.settings)
    # Embedding takes half an hour, so what has to be done before it is said first.
    with monkeypatch.context() as patched:
        patched.setattr(search_module, "stale_extensions", lambda conn: "move it across first")
        with pytest.raises(RetrievalError, match="move it across first"):
            Retriever.from_pool(pool, encoder, settings=searched.settings)
    with _all_embedded(searched):
        Retriever.from_pool(pool, encoder, settings=searched.settings)


def test_doctor_refuses_the_listings_a_search_would_refuse(
    searched: Searched, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """`scout ask` sends people to it, so it must not find nothing wrong."""

    def doctor(**chosen: str) -> tuple[int, str]:
        settings = searched.settings.model_copy(update=chosen)
        monkeypatch.setattr(cli, "get_settings", lambda: settings)
        result = CliRunner().invoke(cli.app, ["doctor"])
        return result.exit_code, result.stderr

    code, told = doctor()
    assert code == 1 and "3 of 3,000 listings have no embedding" in told
    with _all_embedded(searched):
        assert doctor() == (0, "")
        code, told = doctor(search_method="brindle_index")
        indexed = "no index" not in request.node.name
        assert (code, "run `scout data index`" in told) == ((0, False) if indexed else (1, True))
    # The setup runs it before there is a table.
    nowhere = make_conninfo(searched.settings.database_url, options="-c search_path=nowhere")
    assert doctor(database_url=nowhere) == (0, "")


# ------------------------------------------------------------------- failures --


def test_a_search_with_no_time_left_says_so_and_is_never_an_empty_result(
    searched: Searched,
) -> None:
    """Held up by a lock, as by a migration that is stuck, and given what the query had left."""
    started = time.monotonic()
    held = searched.retriever.with_deadline(lambda: started + 0.3 - time.monotonic())
    with psycopg.connect(searched.settings.database_url) as blocker:
        # Let go by the server if nothing else ends the wait, so that this fails and not hangs.
        blocker.execute("SET idle_in_transaction_session_timeout = '4s'")
        blocker.execute(
            sql.SQL("LOCK TABLE {} IN ACCESS EXCLUSIVE MODE").format(_table("listings"))
        )
        with pytest.raises(RetrievalError, match=f"search for '{TEXT}' failed") as caught:
            held.search(Filters(), TEXT, limit=10)
        blocker.rollback()
    assert caught.value.timed_out
    assert time.monotonic() - started < 4
    # The connection it ran on is good for the next one, with no limit left on it.
    assert searched.retriever.search(Filters(), TEXT, limit=10).attempt.rows == 10


def test_the_time_the_plan_took_to_read_is_not_given_back_to_the_search(
    searched: Searched, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Behind a lock let go of late, the plan can take most of what the query had left."""
    limits: list[str] = []
    run, refuse = search_module._fetch_branch, search_module._refuse_an_index

    def limit(conn: psycopg.Connection[Any]) -> str:
        return str(conn.execute("SELECT current_setting('statement_timeout')").fetchone()[0])

    def note_the_plan(conn: Connection, query: RetrievalQuery) -> None:
        limits.append(limit(conn))
        refuse(conn, query)

    def note_the_search(cursor: psycopg.Cursor[DictRow], query: RetrievalQuery) -> list[DictRow]:
        row = cursor.execute("SHOW statement_timeout").fetchone()
        assert row is not None
        limits.append(str(row["statement_timeout"]))
        return run(cursor, query)

    monkeypatch.setattr(search_module, "_refuse_an_index", note_the_plan)
    monkeypatch.setattr(search_module, "_fetch_branch", note_the_search)
    left = iter([12.0, 10.0, 3.0])
    searched.retriever.with_deadline(lambda: next(left)).search(Filters(), TEXT, limit=5)
    # The first answer went to waiting for a connection.
    assert limits == ["10s", "3s"]


def test_a_locked_table_is_not_waited_for_without_end_before_the_first_query(
    searched: Searched, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(search_module, "_STARTUP_READ_LIMIT", "300ms")
    with psycopg.connect(searched.settings.database_url) as blocker:
        blocker.execute("SET idle_in_transaction_session_timeout = '4s'")
        blocker.execute(
            sql.SQL("LOCK TABLE {} IN ACCESS EXCLUSIVE MODE").format(_table("listings"))
        )
        with pytest.raises(RetrievalError, match="could not read what a search needs"):
            Retriever.from_pool(searched.retriever._pool, TextEncoder(), settings=searched.settings)
        blocker.rollback()


def test_the_statement_itself_gets_only_the_time_the_query_has_left(
    searched: Searched, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stuck(cursor: psycopg.Cursor[DictRow], query: RetrievalQuery) -> list[DictRow]:
        cursor.execute("SELECT pg_sleep(5)")
        return []

    monkeypatch.setattr(search_module, "_fetch_branch", stuck)
    started = time.monotonic()
    held = searched.retriever.with_deadline(lambda: started + 0.3 - time.monotonic())
    with pytest.raises(RetrievalError) as caught:
        held.search(Filters(), TEXT, limit=10)
    assert caught.value.timed_out
    assert time.monotonic() - started < 4


def test_a_database_error_is_raised_and_is_never_an_empty_result(searched: Searched) -> None:
    """A real one from the real server: a column the table does not have."""
    lookups = replace(searched.retriever.lookups, indexed_amenities={"Hot tub": "has_hot_tub"})
    broken = Retriever(
        searched.retriever._pool, TextEncoder(), settings=searched.settings, lookups=lookups
    )
    with pytest.raises(RetrievalError, match="search for 'spa' failed, and nothing") as caught:
        broken.search(Filters(amenities=("Hot tub",)), "spa", limit=10)
    assert isinstance(caught.value.__cause__, psycopg.errors.UndefinedColumn)
    assert not caught.value.timed_out
