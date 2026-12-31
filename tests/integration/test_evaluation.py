"""Exact search and the `scout eval` commands on a real database with made-up rows.

* **Exact search is exact.** It is the ground truth every recall figure will be
  measured against, and a plan that used a vector index would still return
  plausible rows. So its ranking is compared with one worked out in Python from
  the stored vectors, and the plan it ran is read with both indexes present.
* **A labelling session, end to end**: what the judge is shown, what lands in
  the file, and that stopping partway loses nothing.
"""

from __future__ import annotations

import errno
import json
import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any, Final

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import DictRow, TupleRow
from typer.testing import CliRunner, Result

from scout.cli import app
from scout.config import Settings, get_settings
from scout.data.amenities import indexed_amenity_columns, indexed_amenity_names
from scout.data.embed import EmbeddingError
from scout.data.index import build_indexes, plan_nodes
from scout.data.migrate import apply_migrations
from scout.evaluation import cli as eval_cli
from scout.evaluation.labeling import render_listing
from scout.evaluation.labels import Snapshot, load_labels, only_session
from scout.evaluation.queries import load_eval_set
from scout.retrieval import search as search_module
from scout.retrieval.filters import Filters, NearFilter
from scout.retrieval.pool import open_pool
from scout.retrieval.query import RetrievalQuery
from scout.retrieval.search import RetrievalError, Retriever
from scout.tools.detail import fetch_listing, fetch_reviews

pytestmark = pytest.mark.integration

Connection = psycopg.Connection[TupleRow]

SCHEMA: Final = "scout_evaluation_test"
DIMS: Final = 8
#: No smaller: `build_indexes` checks that the planner uses the pgvector
#: baseline, and on a table of a few hundred rows it prefers to scan.
LISTINGS: Final = 3_000
NEIGHBOURHOODS: Final = ("Northside", "Harbour", "Old Town")
ROOM_TYPES: Final = ("Entire home/apt", "Private room")
PROPERTY_TYPES: Final = ("Entire rental unit", "Boat")
PETS: Final = "Pets allowed"
UNINDEXED: Final = "Wifi"
SNAPSHOT: Final = Snapshot(city="Synthetic City", released=date(2026, 1, 1))
#: Listings that share one vector, the one this text embeds to.
TWINS: Final = tuple(range(50, 90))
TWIN_TEXT: Final = "forty of a kind"

QUERY_TEXT: Final = "somewhere calm"
DESCRIPTION: Final = "The host's own words about the harbour."
REVIEW: Final = "Marisol was a wonderful host.<br/>Quiet street."


class TextEncoder:
    """A deterministic unit vector per text, in place of the real model."""

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        vectors = []
        for text in texts:
            seed = sum(map(ord, text)) * 0.013
            raw = [math.sin(seed + d) for d in range(DIMS)]
            norm = math.sqrt(sum(x * x for x in raw))
            vectors.append([x / norm for x in raw])
        return vectors


# ------------------------------------------------------------------ fixture --


def _conninfo() -> str:
    return make_conninfo(get_settings().database_url, options=f"-c search_path={SCHEMA},public")


def _drop_schema(conn: Connection) -> None:
    conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(SCHEMA)))


@pytest.fixture(scope="module")
def corpus() -> Iterator[Connection]:
    """The migrated schema, its rows and both indexes. Read-only once built."""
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
            conn.execute("ANALYZE listings")
            build_indexes(conn, dims=DIMS, ef_search=100)
            yield conn
        finally:
            _drop_schema(conn)


def _insert_lookups(conn: Connection) -> None:
    conn.execute(
        "INSERT INTO data_snapshot (snapshot_date, city, listing_count, review_count) "
        "VALUES (%s, %s, %s, %s)",
        (SNAPSHOT.released, SNAPSHOT.city, LISTINGS, LISTINGS),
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
    """Each listing a fixed function of its position, with a pseudo-random vector.

    One in eleven has no price and one in nine no rating, so a filter on either
    has rows to exclude. Boats are rare: three, all in Harbour.
    """
    conn.execute(
        """
        INSERT INTO listings (
            source_listing_id, name, description, neighbourhood_id, room_type_id,
            property_type_id, latitude, longitude, price_gbp, accommodates, bedrooms, beds,
            bathrooms, minimum_nights, rating, location_score, number_of_reviews,
            instant_bookable, host_is_superhost, amenities, has_pets_allowed, embedding
        )
        SELECT 70000000 + g, 'Listing ' || (g + 1), %(description)s,
               (SELECT id FROM neighbourhoods
                 WHERE name = (%(neighbourhoods)s::text[])[1 + g %% 3]),
               (SELECT id FROM room_types
                 WHERE name = (%(room_types)s::text[])[1 + g / 3 %% 2]),
               (SELECT id FROM property_types WHERE name =
                    CASE WHEN g IN (301, 1201, 2401) THEN 'Boat' ELSE 'Entire rental unit' END),
               51.234567, -0.123456,
               CASE WHEN g %% 11 = 0 THEN NULL ELSE (40 + g * 37 %% 300)::float4 END,
               (1 + g %% 5)::int2, (g %% 4)::int2, 1::int2, 1::float4, 1 + g %% 5,
               CASE WHEN g %% 9 = 0 THEN NULL ELSE (3.5 + g %% 16 / 10.0)::float4 END,
               4.5::float4, 1, NULL, g %% 3 = 1,
               CASE WHEN g %% 2 = 0 THEN ARRAY[%(wifi)s, %(pets)s] ELSE ARRAY[%(pets)s] END,
               true,
               (SELECT array_agg(
                           (('x' || substr(md5(g || ':' || d), 1, 8))::bit(32)::int
                            / 2147483648.0)::real ORDER BY d)
                  FROM generate_series(0, %(dims)s - 1) d)::real[]::brindle_vector
        FROM generate_series(0, %(listings)s - 1) AS g
        ORDER BY g
        """,
        {
            "description": DESCRIPTION,
            "neighbourhoods": list(NEIGHBOURHOODS),
            "room_types": list(ROOM_TYPES),
            "wifi": UNINDEXED,
            "pets": PETS,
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
    # Highest id first, so that the order they sit in is not the order they rank in.
    (shared,) = TextEncoder().encode([TWIN_TEXT])
    for listing_id in reversed(TWINS):
        conn.execute(
            "UPDATE listings SET embedding = %s::real[]::brindle_vector WHERE id = %s",
            (list(shared), listing_id),
        )
    conn.execute(
        "INSERT INTO reviews (listing_id, date, comments) SELECT id, %s, %s FROM listings",
        (date(2025, 6, 1), REVIEW),
    )


@pytest.fixture(scope="module")
def settings(corpus: Connection) -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        database_url=_conninfo(),
        llm_backend="fake",
        embedding_dims=DIMS,
        ef_search=100,
        candidate_pool=100,
        query_timeout_s=60.0,
        thin_result_threshold=5,
    )


@pytest.fixture(scope="module")
def retriever(settings: Settings) -> Iterator[Retriever]:
    with open_pool(settings.database_url, max_size=1) as pool:
        yield Retriever.from_pool(pool, TextEncoder(), settings=settings)


# -------------------------------------------------------------- exact search --


def _ids(conn: Connection, table: str) -> dict[str, int]:
    query = sql.SQL("SELECT name, id FROM {}").format(sql.Identifier(table))
    return {str(name): int(lookup_id) for name, lookup_id in conn.execute(query)}


Row = dict[str, Any]
Keep = Callable[[Row], bool]


def _nearest(conn: Connection, keep: Keep, limit: int) -> list[int]:
    """The nearest listings that pass `keep`, filtered and ranked here rather than in SQL."""
    (target,) = TextEncoder().encode([QUERY_TEXT])
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cursor:
        rows = cursor.execute(
            "SELECT l.id, n.name AS area, r.name AS room, price_gbp, rating, accommodates, "
            "amenities, embedding::real[] AS vector FROM listings l "
            "JOIN neighbourhoods n ON n.id = neighbourhood_id "
            "JOIN room_types r ON r.id = room_type_id"
        ).fetchall()

    def distance(row: Row) -> float:
        dot = math.fsum(a * b for a, b in zip(target, row["vector"], strict=True))
        length = math.sqrt(math.fsum(b * b for b in row["vector"]))
        return 1.0 - dot / length

    ranked = sorted((distance(row), row["id"]) for row in rows if keep(row))
    return [listing_id for _, listing_id in ranked[:limit]]


def _filter_sets(conn: Connection) -> dict[str, tuple[Filters, Keep]]:
    areas = _ids(conn, "neighbourhoods")
    rooms = _ids(conn, "room_types")
    return {
        "nothing": (Filters(), lambda row: True),
        "bounds that exclude unknowns": (
            Filters(max_price=150, min_rating=4.5, min_accommodates=3),
            lambda row: (
                row["price_gbp"] is not None
                and row["price_gbp"] <= 150
                and row["rating"] is not None
                and row["rating"] >= 4.5
                and row["accommodates"] >= 3
            ),
        ),
        # Six branches, past the cap: the ranked search post-filters this one.
        "a disjunction past the fan-out cap": (
            Filters(
                neighbourhood_ids=tuple(areas.values()),
                room_type_ids=tuple(rooms.values()),
                max_price=60,
            ),
            lambda row: row["price_gbp"] is not None and row["price_gbp"] <= 60,
        ),
        "an amenity with no column": (
            Filters(neighbourhood_ids=(areas["Harbour"],), amenities=(UNINDEXED, PETS)),
            lambda row: row["area"] == "Harbour" and UNINDEXED in row["amenities"],
        ),
    }


@pytest.mark.parametrize(
    "name",
    [
        "nothing",
        "bounds that exclude unknowns",
        "a disjunction past the fan-out cap",
        "an amenity with no column",
    ],
)
def test_exact_search_returns_the_true_nearest_in_order(
    corpus: Connection, retriever: Retriever, name: str
) -> None:
    filters, keep = _filter_sets(corpus)[name]
    expected = _nearest(corpus, keep, 50)
    assert len(expected) == 50
    found = retriever.search_exact(filters, QUERY_TEXT, limit=50)
    assert [candidate.id for candidate in found] == expected


def test_exact_search_returns_every_match_when_fewer_than_the_limit(
    corpus: Connection, retriever: Retriever
) -> None:
    """Past `ef_search`, which bounds an index scan and must not bound this."""
    filters, keep = _filter_sets(corpus)["bounds that exclude unknowns"]
    expected = _nearest(corpus, keep, LISTINGS)
    assert len(expected) > 100
    found = retriever.search_exact(filters, QUERY_TEXT, limit=LISTINGS)
    assert [candidate.id for candidate in found] == expected


def test_listings_at_the_same_distance_come_back_in_id_order(retriever: Retriever) -> None:
    """Otherwise which of them made the cut, and so was judged, could change between runs."""
    found = retriever.search_exact(Filters(), TWIN_TEXT, limit=10)
    assert [candidate.id for candidate in found] == list(TWINS[:10])


def test_a_listing_with_no_embedding_is_left_out(corpus: Connection, retriever: Retriever) -> None:
    """No ranked scan returns one, so counting it would charge every index a miss. A reload
    can leave one waiting under a running process, and one that starts then is refused."""
    waiting = 1
    with corpus.transaction(force_rollback=True):
        corpus.execute("UPDATE listings SET embedding = NULL WHERE id = %s", (waiting,))
        reader = Retriever(
            _OnlyConnection(corpus),  # type: ignore[arg-type]
            TextEncoder(),
            settings=retriever._settings,
            lookups=retriever.lookups,
        )
        found = reader.search_exact(Filters(), QUERY_TEXT, limit=LISTINGS)
    assert len(found) == LISTINGS - 1
    assert waiting not in {candidate.id for candidate in found}


class _OnlyConnection:
    """A pool of the one connection that sees what its transaction has changed."""

    def __init__(self, conn: Connection) -> None:
        self._conn = conn

    @contextmanager
    def connection(self) -> Iterator[Connection]:
        yield self._conn


EXPLAIN: Final = sql.SQL("EXPLAIN (COSTS OFF, FORMAT JSON) {}")


def _indexes(plan: Any) -> list[str]:
    return [node["Index Name"] for node in plan_nodes(plan) if "Index Name" in node]


@pytest.fixture
def executed(monkeypatch: pytest.MonkeyPatch) -> list[tuple[RetrievalQuery, Any]]:
    """Each statement a search runs, with the plan its own connection gave it."""
    recorded: list[tuple[RetrievalQuery, Any]] = []
    run = search_module._fetch_branch

    def explained(cursor: psycopg.Cursor[DictRow], query: RetrievalQuery) -> list[DictRow]:
        row = cursor.execute(EXPLAIN.format(query.statement), query.params).fetchone()
        assert row is not None
        recorded.append((query, row["QUERY PLAN"][0]["Plan"]))
        return run(cursor, query)

    monkeypatch.setattr(search_module, "_fetch_branch", explained)
    return recorded


def test_exact_search_uses_no_index_and_would_without_the_guard(
    corpus: Connection, retriever: Retriever, executed: list[tuple[RetrievalQuery, Any]]
) -> None:
    """The plan it runs, and the plan the same statement gets otherwise.

    The second half is what keeps the first honest: on a table where the
    planner could not use an index anyway, the guard could be deleted unnoticed.
    """
    retriever.search_exact(Filters(max_price=150), QUERY_TEXT, limit=10)
    ((query, plan),) = executed
    assert _indexes(plan) == []
    assert "Seq Scan" in {node["Node Type"] for node in plan_nodes(plan)}

    with corpus.transaction():
        corpus.execute("SET LOCAL enable_seqscan = off")
        unguarded = corpus.execute(EXPLAIN.format(query.statement), query.params).fetchone()
    assert unguarded is not None
    assert _indexes(unguarded[0][0]["Plan"]) != []


#: Few enough matches that an index scan and a small sort can win.
SELECTIVE: Final = Filters(max_price=45)


@contextmanager
def _retriever_with(settings: Settings, *options: str) -> Iterator[Retriever]:
    """A retriever whose connections start with these server settings."""
    given = " ".join(f"-c {option}" for option in (f"search_path={SCHEMA},public", *options))
    with open_pool(make_conninfo(settings.database_url, options=given), max_size=1) as pool:
        with pool.connection() as conn:
            for name, _, value in (option.partition("=") for option in options):
                assert conn.execute(f"SHOW {name}").fetchone() == (value,)
        yield Retriever.from_pool(pool, TextEncoder(), settings=settings)


@pytest.mark.parametrize(
    "options",
    [
        ("enable_seqscan=off",),
        ("enable_sort=off",),
        ("enable_seqscan=off", "enable_sort=off"),
    ],
)
def test_exact_search_is_exact_whatever_the_connection_switched_off(
    corpus: Connection,
    settings: Settings,
    executed: list[tuple[RetrievalQuery, Any]],
    options: tuple[str, ...],
) -> None:
    """A setting left over from debugging an index must not bring the index back."""
    expected = _nearest(
        corpus, lambda row: row["price_gbp"] is not None and row["price_gbp"] <= 45, 100
    )
    with _retriever_with(settings, *options) as retriever:
        found = retriever.search_exact(SELECTIVE, QUERY_TEXT, limit=100)
    assert [candidate.id for candidate in found] == expected
    ((_, plan),) = executed
    assert _indexes(plan) == []


def test_the_next_ordinary_search_uses_the_index_again(
    corpus: Connection, settings: Settings, executed: list[tuple[RetrievalQuery, Any]]
) -> None:
    """They share a pooled connection. A switch left behind would make every later
    search exact, and recall would compare exact search with itself."""
    by_index = settings.model_copy(update={"search_method": "brindle_index"})
    with _retriever_with(by_index, "enable_seqscan=off", "enable_sort=off") as retriever:
        retriever.search_exact(Filters(), QUERY_TEXT, limit=10)
        retriever.search(Filters(), QUERY_TEXT, limit=10)
    (_, exact), (_, ordinary) = executed
    assert _indexes(exact) == []
    assert _indexes(ordinary) == ["listings_embedding_brindle"]


def test_an_area_is_one_of_the_conditions(retriever: Retriever) -> None:
    here = NearFilter(latitude=51.234567, longitude=-0.123456, radius_km=1)
    elsewhere = NearFilter(latitude=52.5, longitude=-0.123456, radius_km=1)
    assert len(retriever.search_exact(Filters(near=here), QUERY_TEXT, limit=5)) == 5
    assert retriever.search_exact(Filters(near=elsewhere), QUERY_TEXT, limit=5) == ()


@pytest.mark.parametrize("search", [Retriever.search_exact, Retriever.search])
def test_exact_search_refuses_to_answer_from_an_index(
    settings: Settings, search: Callable[..., object]
) -> None:
    """Where the switches are not enough, an error: the rows would look fine."""
    with (
        _retriever_with(settings, "seq_page_cost=1e+09") as retriever,
        pytest.raises(RetrievalError, match="would have used listings_embedding_brindle"),
    ):
        search(retriever, SELECTIVE, QUERY_TEXT, limit=10)


def test_an_exact_search_that_fails_raises(
    retriever: Retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object) -> list[DictRow]:
        raise psycopg.OperationalError("server closed the connection")

    monkeypatch.setattr(search_module, "_fetch_branch", refuse)
    with pytest.raises(RetrievalError, match="server closed the connection"):
        retriever.search_exact(Filters(), QUERY_TEXT, limit=5)


def test_an_exact_search_refuses_nothing_to_rank_by_and_no_limit(retriever: Retriever) -> None:
    with pytest.raises(ValueError, match="blank"):
        retriever.search_exact(Filters(), "  ", limit=5)
    with pytest.raises(ValueError, match="limit"):
        retriever.search_exact(Filters(), QUERY_TEXT, limit=0)


# ----------------------------------------------------------------- the commands --


QUERIES: Final = """
[[query]]
slug = "harbour-boat"
text = "A boat in Harbour"
kinds = ["few_matches"]
semantic_query = "boat in Harbour"
filters = { neighbourhoods = ["Harbour"], property_types = ["Boat"] }

[[query]]
slug = "calm"
text = "Somewhere calm"
kinds = ["character"]
semantic_query = "somewhere calm"

[[query]]
slug = "free-boat"
text = "A boat in Harbour for £1 a night"
kinds = ["contradiction"]
semantic_query = "boat in Harbour"
filters = { neighbourhoods = ["Harbour"], property_types = ["Boat"], max_price = 1 }
"""


@pytest.fixture
def workspace(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    """A directory laid out as the repository is, with the commands aimed at the fixture."""
    (tmp_path / "eval" / "queries").mkdir(parents=True)
    (tmp_path / "eval" / "queries" / "queries.toml").write_text(QUERIES, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(eval_cli, "get_settings", lambda: settings)
    monkeypatch.setattr(eval_cli, "load_encoder", lambda model, batch_size: TextEncoder())
    yield tmp_path


def _run(*args: str, keys: str = "") -> Result:
    return CliRunner().invoke(app, ["eval", *args], input=keys)


def _edit(workspace: Path, old: str, new: str) -> None:
    path = workspace / "eval" / "queries" / "queries.toml"
    body = path.read_text(encoding="utf-8")
    assert old in body
    path.write_text(body.replace(old, new), encoding="utf-8")


def _judgements(workspace: Path, slug: str) -> dict[int, bool]:
    path = workspace / "eval" / "labels" / f"{slug}.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    return {j["source_listing_id"]: j["relevant"] for j in body["judgements"]}


def test_check_passes_a_set_the_database_can_score(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object) -> None:
        raise AssertionError("checking embeds nothing, so it must not load the model")

    monkeypatch.setattr(eval_cli, "load_encoder", refuse)
    result = _run("check")
    assert result.exit_code == 0, result.output
    counts = {
        line.split()[0]: line.split()[1]
        for line in result.stdout.splitlines()
        if line.startswith(("harbour-boat", "calm", "free-boat"))
    }
    assert counts == {"harbour-boat": "3", "calm": f"{LISTINGS:,}", "free-boat": "0"}


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ('["Boat"] }', '["Submarine"] }', "'Submarine'"),
        ('kinds = ["character"]', 'kinds = ["few_matches"]', "calm is tagged few_matches"),
        ('kinds = ["contradiction"]', 'kinds = ["few_matches"]', "0 listings match"),
        ('slug = "calm"', 'slug = "free-boat"', "repeats a slug"),
    ],
)
def test_check_fails_a_set_it_cannot(workspace: Path, old: str, new: str, reason: str) -> None:
    _edit(workspace, old, new)
    result = _run("check")
    assert result.exit_code == 1
    assert reason in result.stderr
    assert "every query can be scored" not in result.stdout


def test_labels_of_a_query_that_cannot_be_checked_are_missed_out_loud(workspace: Path) -> None:
    """Left out of the totals in silence, they would read as never judged."""
    assert "not counted" not in _run("check").stdout
    _edit(
        workspace,
        '["Boat"] }\n\n[[query]]\nslug = "calm"',
        '["Submarine"] }\n\n[[query]]\nslug = "calm"',
    )
    assert "not counted: 1 of the queries" in _run("check").stdout


def test_a_session_judges_the_exact_nearest_and_resumes_where_it_stopped(
    workspace: Path, retriever: Retriever
) -> None:
    nearest = retriever.search_exact(Filters(), "somewhere calm", limit=4)
    expected = {candidate.source_listing_id for candidate in nearest}

    stopped = _run("label", "--query", "calm", "--depth", "4", keys="ynq")
    assert stopped.exit_code == 0, stopped.output
    first = _judgements(workspace, "calm")
    assert sorted(first.values()) == [False, True]
    assert set(first) < expected

    finished = _run("label", "--query", "calm", "--depth", "4", keys="nnx")
    assert finished.exit_code == 0, finished.output
    both = _judgements(workspace, "calm")
    assert set(both) == expected
    assert first.items() <= both.items()
    assert "calm: 4 judged, 1 relevant" in finished.stdout

    # Nothing left: it asks nothing, where a question would meet the end of input.
    again = _run("label", "--query", "calm", "--depth", "4")
    assert again.exit_code == 0, again.output

    # What was written is what a metric will read.
    query = next(q for q in load_eval_set(Path("eval/queries/queries.toml")) if q.slug == "calm")
    labels = load_labels(Path("eval/labels"), query, SNAPSHOT)
    assert labels.judged == expected
    assert labels.relevant == {listing for listing, relevant in both.items() if relevant}


@pytest.mark.parametrize("ending", [KeyboardInterrupt, EOFError])
def test_an_interrupt_keeps_the_answers_given(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, ending: type[BaseException]
) -> None:
    keys = iter("y")

    def key() -> str:
        for pressed in keys:
            return pressed
        raise ending

    monkeypatch.setattr(eval_cli.typer, "getchar", key)
    result = _run("label", "--query", "calm")
    assert result.exit_code == 130
    assert "the answers saved so far are kept" in result.stderr
    assert list(_judgements(workspace, "calm").values()) == [True]


def test_input_that_ends_partway_keeps_the_answers_given(workspace: Path) -> None:
    result = _run("label", "--query", "calm", keys="y")
    assert result.exit_code == 130
    assert "the answers saved so far are kept" in result.stderr
    assert list(_judgements(workspace, "calm").values()) == [True]


def test_a_key_that_means_nothing_is_ignored(workspace: Path) -> None:
    result = _run("label", "--query", "calm", keys="z\rYq")
    assert result.exit_code == 0, result.output
    assert list(_judgements(workspace, "calm").values()) == [True]


def test_a_query_nothing_matches_has_nothing_to_judge(workspace: Path) -> None:
    result = _run("label", "--query", "free-boat")
    assert result.exit_code == 0, result.output
    assert "nothing to judge" in result.stdout
    assert not (workspace / "eval" / "labels" / "free-boat.json").exists()


def test_the_judge_sees_exactly_this(workspace: Path, retriever: Retriever) -> None:
    """The whole screen, so that nothing can be added to it unnoticed: a rank or a
    distance, however it is written, would tell the judge what is being scored."""
    ((boat,),) = (
        retriever.search_exact(Filters(property_type_ids=(2,)), "boat in Harbour", limit=1),
    )
    detail = fetch_listing(boat.id, retriever)
    reviews = fetch_reviews(boat.id, 5, retriever)
    assert detail is not None
    assert reviews is not None
    result = _run("label", "--query", "harbour-boat", "--depth", "1", keys="yx")
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "─" * 88,
        "harbour-boat, listing 1 of 1",
        "A boat in Harbour",
        "",
        *render_listing(detail, reviews).splitlines(),
        f"Full document: scout data show-doc {boat.id}",
        "",
        "[y] relevant  [n] not relevant  [s] skip  [u] undo  [x] next query  [q] quit",
        "-> relevant",
        "",
        "",
        "[u] undo  [x] next query  [q] quit",
        "-> next query",
        "",
        "harbour-boat: 1 judged, 1 relevant",
        "reached the end; run it again for any listing you skipped",
    ]


def test_the_judge_sees_no_identity_and_no_unscrubbed_text(
    workspace: Path, retriever: Retriever
) -> None:
    result = _run("label", "--query", "harbour-boat", keys="yyyx")
    assert result.exit_code == 0, result.output
    shown = result.stdout
    assert "[name] was a wonderful host. Quiet street." in shown
    assert "Marisol" not in shown
    assert DESCRIPTION not in shown
    assert "51.23" not in shown
    assert "0.123" not in shown
    assert "distance" not in shown.casefold()
    boats = retriever.search_exact(
        Filters(property_type_ids=(2,)), "boat in Harbour", limit=LISTINGS
    )
    assert len(boats) == 3
    for boat in boats:
        assert boat.name in shown
        assert str(boat.source_listing_id) not in shown
        assert f"{boat.distance:.3f}" not in shown


def test_labels_for_a_query_that_was_reworded_stop_the_session(workspace: Path) -> None:
    assert _run("label", "--query", "calm", keys="yq").exit_code == 0
    before = _judgements(workspace, "calm")
    _edit(workspace, 'text = "Somewhere calm"', 'text = "Somewhere lively"')
    for command in (("label", "--query", "calm"), ("check",)):
        result = _run(*command, keys="n")
        assert result.exit_code == 1
        assert "Somewhere lively" in result.stderr
    assert _judgements(workspace, "calm") == before


def test_labels_whose_query_was_renamed_are_not_judged_again(workspace: Path) -> None:
    assert _run("label", "--query", "calm", keys="yq").exit_code == 0
    _edit(workspace, 'slug = "calm"', 'slug = "calm-place"')
    for command in (("check",), ("label", "--query", "calm-place"), ("label",)):
        result = _run(*command, keys="yq")
        assert result.exit_code == 1
        assert "calm.json belongs to no query" in result.stderr
    assert not (workspace / "eval" / "labels" / "calm-place.json").exists()


def test_a_second_session_is_refused(workspace: Path) -> None:
    with only_session(workspace / "eval" / "labels"):
        result = _run("label", "--query", "calm", keys="y")
    assert result.exit_code == 1
    assert "another labelling session" in result.stderr
    assert not (workspace / "eval" / "labels" / "calm.json").exists()


@pytest.mark.parametrize(("threshold", "exit_code"), [(3, 1), (4, 0)])
def test_few_matches_means_fewer_than_the_thin_result_threshold(
    workspace: Path,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    threshold: int,
    exit_code: int,
) -> None:
    """Three boats: what the loop would call thin at four, and enough at three."""
    changed = settings.model_copy(update={"thin_result_threshold": threshold})
    monkeypatch.setattr(eval_cli, "get_settings", lambda: changed)
    assert _run("check").exit_code == exit_code


def test_check_counts_what_was_judged_and_what_was_relevant(workspace: Path) -> None:
    assert _run("label", "--query", "calm", keys="ynq").exit_code == 0
    printed = _run("check").stdout
    (row,) = [line for line in printed.splitlines() if line.startswith("calm ")]
    assert row.split()[2:5] == ["2", "1", "person"]
    assert "judged by a person: 2 listings, in 1 of the queries; by Claude: 0" in printed


def test_a_judgement_by_claude_is_shown_as_one_and_is_not_asked_about_again(
    workspace: Path,
) -> None:
    """Counted with a person's, it would be read as one."""
    assert _run("label", "--query", "calm", "--depth", "2", keys="ynx").exit_code == 0
    path = workspace / "eval" / "labels" / "calm.json"
    body = json.loads(path.read_text(encoding="utf-8"))

    def by_in_check() -> str:
        path.write_text(json.dumps(body), encoding="utf-8")
        (row,) = [line for line in _run("check").stdout.splitlines() if line.startswith("calm ")]
        return row.split()[4]

    body["judgements"][0]["judged_by"] = "claude"
    assert by_in_check() == "both"
    body["judgements"][1]["judged_by"] = "claude"
    assert by_in_check() == "claude"
    assert "by Claude: 2 listings, in 1 of the queries" in _run("check").stdout

    # Nothing left to ask, where a question would meet the end of input.
    again = _run("label", "--query", "calm", "--depth", "2")
    assert again.exit_code == 0, again.output
    assert "calm: 2 judged (2 by Claude), 1 relevant" in again.stdout


def test_check_still_counts_a_query_whose_labels_it_refuses(workspace: Path) -> None:
    assert _run("label", "--query", "harbour-boat", keys="yq").exit_code == 0
    _edit(workspace, 'text = "A boat in Harbour"', 'text = "Any boat in Harbour"')
    _edit(
        workspace,
        '["Boat"] }\n\n[[query]]\nslug = "calm"',
        '["Boat", "Entire rental unit"] }\n\n[[query]]\nslug = "calm"',
    )
    result = _run("check")
    assert result.exit_code == 1
    assert "harbour-boat is tagged few_matches" in result.stderr
    assert "not counted: 1 of the queries" in result.stdout
    assert "Any boat in Harbour" in result.stderr


def test_a_missing_embedding_model_is_not_blamed_on_the_database(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(*args: object) -> None:
        raise EmbeddingError("install it with: uv sync --extra embed")

    monkeypatch.setattr(eval_cli, "load_encoder", missing)
    result = _run("label", "--query", "calm")
    assert result.exit_code == 1
    assert "the embedding model could not be used" in result.stderr
    assert "uv sync --extra embed" in result.stderr


def test_a_model_that_fails_midway_is_not_blamed_on_the_database(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken:
        def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
            raise RuntimeError("cannot allocate")

    monkeypatch.setattr(eval_cli, "load_encoder", lambda *args: Broken())
    result = _run("label", "--query", "calm")
    assert result.exit_code == 1
    assert "the embedding model could not be used" in result.stderr
    assert "cannot allocate" in result.stderr


def test_a_reload_during_a_session_ends_it(
    workspace: Path, corpus: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its ids may name other listings now, and it would file answers under the old release."""
    fetch = eval_cli.fetch_reviews
    shown: list[int] = []

    def reloaded_before_the_second(listing_id: int, *args: Any) -> Any:
        shown.append(listing_id)
        if len(shown) == 2:
            corpus.execute("UPDATE data_snapshot SET loaded_at = loaded_at + interval '1 second'")
        return fetch(listing_id, *args)

    monkeypatch.setattr(eval_cli, "fetch_reviews", reloaded_before_the_second)
    result = _run("label", "--query", "calm", keys="yyy")
    assert result.exit_code == 1
    assert "reloaded meanwhile" in result.stderr
    assert len(_judgements(workspace, "calm")) == 1


def test_labelling_without_a_terminal_says_so(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_terminal() -> str:
        raise OSError(errno.ENXIO, "No such device or address")

    monkeypatch.setattr(eval_cli.typer, "getchar", no_terminal)
    result = _run("label", "--query", "calm")
    assert result.exit_code == 1
    assert "needs a terminal" in result.stderr


def test_checking_a_label_directory_that_is_not_there_is_a_usage_error(workspace: Path) -> None:
    """Mistyped, it would read as a set nobody has judged."""
    result = _run("check", "--labels", "eval/lables")
    assert result.exit_code == 2
    assert "no such directory" in result.stderr


def test_an_unknown_slug_is_a_usage_error(workspace: Path) -> None:
    result = _run("label", "--query", "clam")
    assert result.exit_code == 2
    assert "no such query: clam" in result.stderr


def test_a_database_that_is_down_is_not_an_unscorable_set(
    workspace: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    nothing_listens = make_conninfo(settings.database_url, port=1)
    down = settings.model_copy(update={"database_url": nothing_listens})
    monkeypatch.setattr(eval_cli, "get_settings", lambda: down)
    result = _run("check")
    assert result.exit_code == 1
    assert "the database could not be used" in result.stderr
