"""The whole graph against a real database: a query in, ranked listings out.

Only the model and the encoder are stood in for. Parse talks to a scripted
`FakeBackend`, and the encoder is a deterministic function of the text rather
than a model download. Everything else is what `scout ask` and the evaluation
harness run: `open_services` reads the vocabulary from the fixture's lookup
tables, opens the pool and checks the Brindle index, and the compiled graph runs
Parse into a real filtered search through `run_query`.

The fixture is small, synthetic, and built in a schema this module owns and
drops: six neighbourhoods, two room types, an indexed amenity, and NULLs where
the source really leaves values out. Every listing is invented here; no real
listing reaches a test. Its values follow fixed formulas, so a failure
reproduces.

What is asserted is what only a real run can show:

* a run returns listings that satisfy every filter Parse produced -- checked
  against the fixture by a query of its own, not by trusting the search -- and
  ranks them by their true distance to the semantic query Parse wrote;
* a disjunction runs a branch per value and merges them without losing or
  repeating a listing;
* a query nothing matches is an ordinary run with no candidates, with no
  exception and nothing logged as a warning, because that is exactly the
  outcome the agent loop will be built to act on;
* the `--json` document of a real run has the documented shape, and every
  value in it is JSON-native; its redacted form, the one posted in public,
  leaves out the listing names, their ids and the attempt's search text, and
  nothing else;
* no connection is opened through Python's socket module, which is where the
  Anthropic SDK's HTTP client and a model download would open theirs. The
  database is reached through libpq, below that module.

What is *not* asserted is completeness. Brindle is an approximate index and can
return a few matching listings short on a selective filter, so every check here
holds whatever subset of the matches comes back. How many it misses is a
measurement, and belongs to the evaluation.
"""

from __future__ import annotations

import json
import logging
import math
import socket
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, NoReturn

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import TupleRow

from scout.config import Settings, get_settings
from scout.data.amenities import indexed_amenity_columns, indexed_amenity_names
from scout.data.index import build_indexes
from scout.data.migrate import apply_migrations
from scout.graph import build
from scout.graph.build import ScoutGraph, build_graph, open_services, run_query
from scout.graph.parse import Grounding, UngroundedValue, grounding_for
from scout.graph.state import RunResult
from scout.graph.trace import LookupNames, redact_for_posting, render_trace, run_to_json
from scout.llm.backend import Message
from scout.llm.fake_backend import FakeBackend, json_turn
from scout.retrieval.filters import Filters
from scout.retrieval.search import Candidate
from tests.unit.test_trace import documented_example, key_differences

pytestmark = pytest.mark.integration

Connection = psycopg.Connection[TupleRow]

SCHEMA = "scout_graph_end_to_end_test"
DIMS = 8
EF_SEARCH = 100
CANDIDATE_POOL = 100

NEIGHBOURHOODS = ("Northside", "Southside", "Eastside", "Westside", "Harbour", "Old Town")
#: Every neighbourhood but this one has private rooms, so "a private room in
#: Harbour" asks for two things that each match listings and together match none.
NO_PRIVATE_ROOMS = "Harbour"
ROOM_TYPES = ("Entire home/apt", "Private room")
PROPERTY_TYPES = ("Entire rental unit", "Loft")
#: Listings per neighbourhood. Each holds the same spread of values, so a filter
#: is as selective in one as in another. No smaller: `scout data index` checks
#: that the planner uses the pgvector baseline it built, and on a table of a few
#: hundred rows the planner rightly prefers to scan and sort.
PER_NEIGHBOURHOOD = 500
LISTINGS = PER_NEIGHBOURHOOD * len(NEIGHBOURHOODS)

#: An indexed amenity: it has a boolean column, so Parse may offer it and the
#: search pushes it into the index.
WORKSPACE = "Dedicated workspace"
WORKSPACE_COLUMN = "has_dedicated_workspace"
#: An amenity the snapshot lists but no column carries.
UNINDEXED_AMENITY = "Wifi"


class TextEncoder:
    """A deterministic unit vector per text, as wide as the fixture's vectors.

    Satisfies `scout.data.embed.Encoder`, so the retriever embeds the semantic
    query exactly as it would with the real model, minus the model.
    """

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        vectors = []
        for text in texts:
            seed = sum(map(ord, text)) * 0.013
            raw = [math.sin(seed + d) + 1.1 for d in range(DIMS)]
            norm = math.sqrt(sum(x * x for x in raw))
            vectors.append([x / norm for x in raw])
        return vectors


# -------------------------------------------------------------- the queries --
#
# Each is a query and the body a model would answer it with: names, never ids,
# because that is what Parse's response schema asks for.

MAIN_QUERY = "somewhere quiet to work in Northside for two, near a park, under £150, with a desk"
MAIN_BODY: dict[str, Any] = {
    "neighbourhoods": ["Northside"],
    "max_price": 150,
    "min_accommodates": 2,
    "amenities": [WORKSPACE],
    "semantic_query": "quiet place to work near a park",
    "unsupported_constraints": [
        {"constraint": "near a park", "reason": "Scout has no map of parks to filter by"}
    ],
}

DISJUNCTION_QUERY = "a flat in Northside or Harbour under £60"
DISJUNCTION_BODY: dict[str, Any] = {
    "neighbourhoods": ["Northside", "Harbour"],
    "max_price": 60,
    "semantic_query": "flat",
    "unsupported_constraints": [],
}

NOTHING_MATCHES_QUERY = "a private room in Harbour"
NOTHING_MATCHES_BODY: dict[str, Any] = {
    "neighbourhoods": [NO_PRIVATE_ROOMS],
    "room_types": ["Private room"],
    "semantic_query": "private room",
    "unsupported_constraints": [],
}

#: Shaped like the example in `docs/ARCHITECTURE.md`: a disjunction, an
#: unsupported ask, and a name the vocabulary does not hold. Every list in the
#: example is then non-empty in the real document too, so each element's keys
#: are compared as well as the top level's.
DOCUMENTED_QUERY = "an entire flat for two in Northside or Harbour under £150 with a desk and wifi"
DOCUMENTED_BODY: dict[str, Any] = {
    "neighbourhoods": ["Northside", "Harbour"],
    "room_types": ["Entire home/apt"],
    "max_price": 150,
    "min_accommodates": 2,
    "amenities": [WORKSPACE, UNINDEXED_AMENITY],
    "semantic_query": "flat with a desk",
    "unsupported_constraints": [
        {"constraint": "with wifi", "reason": "Scout has no filter for wifi"}
    ],
}


# ------------------------------------------------------------------ fixture --


def _conninfo() -> str:
    """This sandbox's database, asked of settings, with `listings` in the test schema."""
    return make_conninfo(get_settings().database_url, options=f"-c search_path={SCHEMA},public")


def _drop_schema(conn: Connection) -> None:
    conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(SCHEMA)))


@pytest.fixture(scope="module")
def corpus() -> Iterator[Connection]:
    """Scout's real migrations in a throwaway schema, the fixture rows, and the index.

    Read-only once built, so one build serves the module, and every test
    asserts on runs of its own. Dropped first as well as last, so a run that
    was killed before its teardown does not break the next one.

    The parse vocabulary is cached per database for the life of a process, so
    it is cleared on both sides too: a vocabulary cached from an earlier build
    of this schema must not ground a parse against this one.
    """
    dsn = get_settings().database_url
    try:
        conn = psycopg.connect(dsn, connect_timeout=5, autocommit=True)
    except psycopg.Error as exc:
        # The error names the host and port; the DSN would print its password.
        pytest.skip(f"database not reachable: {exc}")
    with conn:
        _drop_schema(conn)
        grounding_for.cache_clear()
        try:
            conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(SCHEMA)))
            conn.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(SCHEMA)))
            apply_migrations(conn)
            _insert_lookups(conn)
            _insert_listings(conn)
            conn.execute("ANALYZE listings")
            build_indexes(conn, dims=DIMS, ef_search=EF_SEARCH)
            yield conn
        finally:
            grounding_for.cache_clear()
            _drop_schema(conn)


def _insert_lookups(conn: Connection) -> None:
    conn.execute(
        "INSERT INTO data_snapshot (snapshot_date, city, listing_count, review_count) "
        "VALUES (%s, %s, %s, 0)",
        (date(2026, 1, 1), "Synthetic City", LISTINGS),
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
    # Every indexed amenity under its canonical name, as the amenity backfill
    # leaves the lookup: the vocabulary offers exactly these.
    for name, column in zip(indexed_amenity_names(), indexed_amenity_columns(), strict=True):
        conn.execute(
            "INSERT INTO amenities (name, indexed_column, is_canonical) VALUES (%s, %s, true)",
            (name, column),
        )
    conn.execute("INSERT INTO amenities (name) VALUES (%s)", (UNINDEXED_AMENITY,))


def _insert_listings(conn: Connection) -> None:
    """`LISTINGS` listings, each a fixed function of its position.

    `n` picks the neighbourhood and `k` is the listing's place within it, so
    every neighbourhood holds the same spread: half have a workspace, one in
    eleven has no price, one in nine no rating. Prices vary within a
    neighbourhood, so a price ceiling cuts each one roughly in half rather than
    keeping or dropping it whole. Ids are assigned in this order, from 1.

    Each vector is pseudo-random -- md5 of the listing's position and the
    dimension -- rather than a smooth function of the position. A smooth one,
    `sin(g * 0.37 + d)` say, puts every vector on a single curve through the
    space. Along that curve Brindle's filtered traversal found 5 of the 30
    listings matching "Northside, at most £60" (1% of the table) at
    `ef_search` 100, 18 at 400 and all 30 at 1000. The under-return is real,
    but it says more about a curve than about real embeddings, and it would
    leave the disjunction test merging handfuls. With these vectors the same
    filter finds all 30.
    """
    conn.execute(
        """
        INSERT INTO listings (
            source_listing_id, name, neighbourhood_id, room_type_id, property_type_id,
            latitude, longitude, price_gbp, accommodates, bedrooms, beds, bathrooms,
            minimum_nights, rating, location_score, number_of_reviews, instant_bookable,
            host_is_superhost, amenities, has_dedicated_workspace, embedding
        )
        SELECT 900000 + g, 'Listing ' || (g + 1),
               (SELECT id FROM neighbourhoods WHERE name = (%(neighbourhoods)s::text[])[1 + n]),
               (SELECT id FROM room_types WHERE name =
                    CASE WHEN (%(neighbourhoods)s::text[])[1 + n] <> %(no_private)s
                              AND k %% 3 = 0
                         THEN 'Private room' ELSE 'Entire home/apt' END),
               (SELECT id FROM property_types WHERE name =
                    CASE WHEN k %% 4 = 0 THEN 'Loft' ELSE 'Entire rental unit' END),
               51.3 + (g %% 40) * 0.01, -0.5 + (g %% 80) * 0.01,
               CASE WHEN k %% 11 = 0 THEN NULL
                    ELSE (40 + (k * 37 + n * 13) %% 300)::float4 END,
               (1 + k %% 5)::int2,
               CASE WHEN k %% 13 = 0 THEN NULL ELSE (k %% 4)::int2 END,
               (1 + k %% 3)::int2,
               (1 + k %% 2)::float4,
               1 + k %% 5,
               CASE WHEN k %% 9 = 0 THEN NULL ELSE (3.5 + (k %% 16) / 10.0)::float4 END,
               (4.0 + (k %% 11) / 10.0)::float4,
               (k * 7) %% 60,
               k %% 2 = 0,
               k %% 3 = 1,
               CASE WHEN k %% 2 = 0 THEN ARRAY[%(unindexed)s, %(workspace)s]
                    ELSE ARRAY[%(unindexed)s] END,
               k %% 2 = 0,
               (SELECT array_agg(
                           (('x' || substr(md5(g || ':' || d), 1, 8))::bit(32)::int
                            / 2147483648.0)::real ORDER BY d)
                  FROM generate_series(0, %(dims)s - 1) d)::real[]::brindle_vector
        FROM generate_series(0, %(listings)s - 1) AS g,
             LATERAL (SELECT g %% %(areas)s AS n, g / %(areas)s AS k) AS position
        ORDER BY g
        """,
        {
            "neighbourhoods": list(NEIGHBOURHOODS),
            "no_private": NO_PRIVATE_ROOMS,
            "unindexed": UNINDEXED_AMENITY,
            "workspace": WORKSPACE,
            "dims": DIMS,
            "listings": LISTINGS,
            "areas": len(NEIGHBOURHOODS),
        },
    )
    # Unit length, as the embed step guarantees of every corpus vector.
    conn.execute(
        """
        UPDATE listings SET embedding = (
            SELECT array_agg(v / norm ORDER BY o)::real[]::brindle_vector
            FROM unnest(embedding::real[]) WITH ORDINALITY AS u(v, o),
                 (SELECT sqrt(sum(x * x)) AS norm FROM unnest(embedding::real[]) x) s
        )
        """
    )


def _table(name: str) -> sql.Identifier:
    return sql.Identifier(SCHEMA, name)


def _ids(conn: Connection, table: str) -> dict[str, int]:
    query = sql.SQL("SELECT name, id FROM {}").format(_table(table))
    return {str(name): int(lookup_id) for name, lookup_id in conn.execute(query)}


def _count_where(conn: Connection, condition: sql.Composable, params: Mapping[str, Any]) -> int:
    """Listings meeting `condition`, counted by a query of the test's own."""
    row = conn.execute(
        sql.SQL("SELECT count(*) FROM {} WHERE {}").format(_table("listings"), condition),
        params,
    ).fetchone()
    assert row is not None
    return int(row[0])


def _not_matching(
    conn: Connection, ids: Sequence[int], condition: sql.Composable, params: Mapping[str, Any]
) -> list[int]:
    """Which of `ids` fail `condition`. `IS NOT TRUE`, so a NULL fails rather than vanishing."""
    rows = conn.execute(
        sql.SQL(
            "SELECT id FROM {} WHERE id = ANY(%(ids)s) AND ({}) IS NOT TRUE ORDER BY id"
        ).format(_table("listings"), condition),
        {**params, "ids": list(ids)},
    ).fetchall()
    return [int(listing_id) for (listing_id,) in rows]


def _cosine_distances(conn: Connection, ids: Sequence[int], query: str) -> dict[int, float]:
    """Each listing's cosine distance to `query`, worked out here from its stored vector."""
    (target,) = TextEncoder().encode([query])
    rows = conn.execute(
        sql.SQL("SELECT id, embedding::real[] FROM {} WHERE id = ANY(%s)").format(
            _table("listings")
        ),
        (list(ids),),
    ).fetchall()
    distances = {}
    for listing_id, vector in rows:
        dot = sum(a * b for a, b in zip(target, vector, strict=True))
        norms = math.sqrt(sum(a * a for a in target)) * math.sqrt(sum(b * b for b in vector))
        distances[int(listing_id)] = 1.0 - dot / norms
    return distances


# --------------------------------------------------------------- services --


@pytest.fixture(scope="module")
def settings(corpus: Connection) -> Settings:
    """Every value a run reads, explicit, with the database aimed at the test schema.

    `_env_file=None` skips `.env` but not the shell, so the ones this module has
    no reason to choose are pinned to the shipped defaults: an exported
    `SCOUT_MODEL_PARSE` with no published rate, or a tiny
    `SCOUT_QUERY_TIMEOUT_S`, would otherwise fail a run that is fine.
    """
    shipped = Settings.model_fields
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        database_url=_conninfo(),
        llm_backend="fake",
        model_parse=shipped["model_parse"].default,
        embedding_model=shipped["embedding_model"].default,
        embedding_batch_size=shipped["embedding_batch_size"].default,
        embedding_dims=DIMS,
        ef_search=EF_SEARCH,
        candidate_pool=CANDIDATE_POOL,
        disjunction_fanout_cap=4,
        query_timeout_s=shipped["query_timeout_s"].default,
        db_pool_size=2,
    )


@pytest.fixture(scope="module")
def graph() -> ScoutGraph:
    """Compiled once, as the evaluation harness will: it is stateless."""
    return build_graph()


@pytest.fixture(autouse=True)
def stand_in_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    """`open_services` loads this instead of the sentence-transformers model.

    The CI image installs no `embed` extra, and the real model is a download.
    Everything the encoder feeds -- the width check, the unit-length check, the
    vector the search ranks by -- runs as it would.
    """
    monkeypatch.setattr(build, "load_encoder", lambda model, batch_size: TextEncoder())


@pytest.fixture(autouse=True)
def outbound_connections(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Refuse, and remember, any connection opened through Python's socket module.

    The database is reached through libpq, which opens its own sockets in C, so
    the run itself is untouched. What this catches is everything else a run
    could reach for: the Anthropic SDK's HTTP client, or a model download from
    the Hugging Face Hub. Each attempt is recorded as well as refused, because
    the SDK wraps the refusal in an error of its own, and a caller that handled
    that error must not turn a call that was tried into a test that passes.
    """
    attempts: list[str] = []

    def refuse(address: object) -> NoReturn:
        attempts.append(repr(address))
        raise AssertionError(
            f"an end-to-end run tried to connect to {address!r}. The model is faked and the "
            f"encoder stood in for; nothing but the database may be reached"
        )

    monkeypatch.setattr(socket.socket, "connect", lambda self, address: refuse(address))
    monkeypatch.setattr(socket.socket, "connect_ex", lambda self, address: refuse(address))
    monkeypatch.setattr(socket, "create_connection", lambda address, *_, **__: refuse(address))
    yield attempts
    assert attempts == [], f"connections were attempted outside the database: {attempts}"


@dataclass(frozen=True)
class Run:
    """One query through the graph, with what it was run with."""

    result: RunResult
    backend: FakeBackend
    grounding: Grounding

    @property
    def names(self) -> LookupNames:
        return LookupNames.from_grounding(self.grounding)


def run(graph: ScoutGraph, settings: Settings, query: str, body: Mapping[str, Any]) -> Run:
    """One query on services of its own, opened and closed as `scout ask` does.

    A pool of its own makes each test independent of the others' order: its
    first search is the first on its connection, whatever ran before it.
    """
    backend = FakeBackend([json_turn(body)])
    with open_services(settings, backend) as services:
        result = run_query(graph, query, services)
    assert backend.pending == 0, "the run made fewer model calls than were scripted"
    return Run(result=result, backend=backend, grounding=services.grounding)


@pytest.fixture(scope="module")
def ids(corpus: Connection) -> dict[str, dict[str, int]]:
    """Each lookup table's ids, read from the fixture rather than from the run."""
    return {
        table: _ids(corpus, table) for table in ("neighbourhoods", "room_types", "property_types")
    }


# --------------------------------------------------------------- a run --


def test_a_query_runs_end_to_end_into_listings_that_satisfy_every_filter(
    corpus: Connection, graph: ScoutGraph, settings: Settings, ids: dict[str, dict[str, int]]
) -> None:
    northside = ids["neighbourhoods"]["Northside"]
    outcome = run(graph, settings, MAIN_QUERY, MAIN_BODY)
    result = outcome.result

    # Parse was grounded in this database: the names became this fixture's ids.
    assert result.parsed.filters == Filters(
        neighbourhood_ids=(northside,),
        max_price=150,
        min_accommodates=2,
        amenities=(WORKSPACE,),
    )
    assert result.parsed.semantic_query == "quiet place to work near a park"

    candidates = result.candidates
    condition = sql.SQL(
        "neighbourhood_id = %(hood)s AND price_gbp <= 150 AND accommodates >= 2 AND {}"
    ).format(sql.Identifier(WORKSPACE_COLUMN))
    matching = _count_where(corpus, condition, {"hood": northside})
    assert matching >= 20, "the fixture no longer gives this query enough to find"
    assert candidates, f"{matching} listings match and the run returned none"
    assert len(candidates) <= matching

    # Every candidate meets every filter, by the fixture's own reckoning...
    listing_ids = [c.id for c in candidates]
    assert _not_matching(corpus, listing_ids, condition, {"hood": northside}) == []
    # ...and by what the candidate itself carries, lookups resolved to names.
    for candidate in candidates:
        assert candidate.neighbourhood == "Northside"
        assert candidate.price_gbp is not None and candidate.price_gbp <= 150
        assert candidate.accommodates >= 2
    assert len(set(listing_ids)) == len(listing_ids)

    # Ranked by the semantic query Parse wrote -- not the user's words -- at
    # each listing's true distance from it, closest first.
    expected = _cosine_distances(corpus, listing_ids, result.parsed.semantic_query)
    for candidate in candidates:
        assert candidate.distance == pytest.approx(expected[candidate.id], abs=1e-5)
    ranked = [(c.distance, c.id) for c in candidates]
    assert ranked == sorted(ranked), "candidates are not closest first"


def test_the_attempt_records_what_was_searched_what_came_back_and_how_long_it_took(
    graph: ScoutGraph, settings: Settings
) -> None:
    result = run(graph, settings, MAIN_QUERY, MAIN_BODY).result

    (attempt,) = result.attempts
    assert attempt.filters == result.parsed.filters
    assert attempt.semantic_query == result.parsed.semantic_query
    assert (attempt.limit, attempt.ef_search) == (CANDIDATE_POOL, EF_SEARCH)
    # One neighbourhood is no disjunction: one statement, pinned to nothing.
    assert attempt.requested_branches == len(attempt.branches) == 1
    assert attempt.branches[0].branch == {}
    # The real count, three ways: what the statement returned, what the merge
    # kept, and what the run hands on.
    assert attempt.branches[0].rows == attempt.rows == len(result.candidates)
    # Everything pushed into the index; the price ceiling leaves out unpriced
    # listings, and the answer will have to say so.
    assert not attempt.fanout_capped and not attempt.post_filtered
    assert attempt.null_excluding_columns == ("price_gbp",)
    # The first search on a fresh pool's connection pays the index decode.
    assert attempt.cold

    assert attempt.branches[0].latency_ms > 0
    assert attempt.embed_ms >= 0
    assert attempt.latency_ms >= attempt.embed_ms + attempt.branches[0].latency_ms
    assert result.parse_ms >= 0
    assert result.elapsed_ms >= result.parse_ms + attempt.latency_ms

    # One parse call, priced, and nothing else billed.
    assert [(call.label, call.model) for call in result.usage.calls] == [
        ("parse", settings.model_parse)
    ]
    assert result.usage.total_cost_usd > 0
    assert result.tool_calls == ()
    assert result.stop_reason is None


def test_parse_is_asked_once_with_the_vocabulary_this_database_holds(
    graph: ScoutGraph, settings: Settings
) -> None:
    """The prompt and the response schema are built from the fixture's lookup
    tables, read by `open_services` -- not from a vocabulary built by hand."""
    backend = run(graph, settings, MAIN_QUERY, MAIN_BODY).backend

    (request,) = backend.calls
    assert request.model == settings.model_parse
    assert request.messages == (Message.user(MAIN_QUERY),)
    assert request.response_schema is not None
    properties = request.response_schema["properties"]
    assert properties["neighbourhoods"]["items"]["enum"] == sorted(NEIGHBOURHOODS)
    assert properties["room_types"]["items"]["enum"] == sorted(ROOM_TYPES)
    # Only amenities with a column are offered; the one without is not.
    assert properties["amenities"]["items"]["enum"] == sorted(indexed_amenity_names())
    assert "Synthetic City" in request.system


def test_a_name_the_database_does_not_hold_never_reaches_the_search(
    graph: ScoutGraph, settings: Settings, ids: dict[str, dict[str, int]]
) -> None:
    """A model that names a neighbourhood or an amenity Scout does not have has
    invented it. The run goes ahead on what was grounded, and says what was not."""
    body = {
        **MAIN_BODY,
        "neighbourhoods": ["Northside", "Atlantis"],
        "amenities": [WORKSPACE, UNINDEXED_AMENITY],
    }
    result = run(graph, settings, MAIN_QUERY, body).result

    assert result.parsed.ungrounded == (
        UngroundedValue("neighbourhoods", "Atlantis"),
        UngroundedValue("amenities", UNINDEXED_AMENITY),
    )
    assert {item.constraint for item in result.parsed.unsupported_constraints} >= {
        "Atlantis",
        UNINDEXED_AMENITY,
    }
    (attempt,) = result.attempts
    assert attempt.filters.neighbourhood_ids == (ids["neighbourhoods"]["Northside"],)
    assert attempt.filters.amenities == (WORKSPACE,)
    # Not a post-filter on the amenity array: the ungrounded name never got there.
    assert not attempt.post_filtered
    assert result.candidates
    assert {c.neighbourhood for c in result.candidates} == {"Northside"}


# ------------------------------------------------------------ a disjunction --


def test_a_disjunction_runs_a_branch_per_value_and_merges_without_losing_or_repeating(
    corpus: Connection, graph: ScoutGraph, settings: Settings, ids: dict[str, dict[str, int]]
) -> None:
    wanted = {name: ids["neighbourhoods"][name] for name in ("Northside", "Harbour")}
    outcome = run(graph, settings, DISJUNCTION_QUERY, DISJUNCTION_BODY)
    result = outcome.result
    (attempt,) = result.attempts

    # Brindle does not push down OR, so each neighbourhood is its own statement.
    assert attempt.requested_branches == len(attempt.branches) == 2
    assert not attempt.fanout_capped and not attempt.post_filtered
    pinned = [dict(branch.branch) for branch in attempt.branches]
    assert sorted(pinned, key=lambda b: b["neighbourhood_ids"]) == sorted(
        ({"neighbourhood_ids": hood} for hood in wanted.values()),
        key=lambda b: b["neighbourhood_ids"],
    )

    condition = sql.SQL("neighbourhood_id = ANY(%(hoods)s) AND price_gbp <= 60")
    params = {"hoods": list(wanted.values())}
    matching = _count_where(corpus, condition, params)
    # Fewer matches than the pool holds, so nothing is truncated and the merge
    # has to keep every row each branch returned.
    assert 20 <= matching < CANDIDATE_POOL, "the fixture no longer fits this query"
    listing_ids = [c.id for c in result.candidates]
    assert _not_matching(corpus, listing_ids, condition, params) == []

    # Both branches contributed, each only its own neighbourhood, and the
    # merge lost nothing: what each branch returned is exactly what the merged
    # ranking holds from that neighbourhood. That also catches a branch that
    # returned another's rows. A listing has one neighbourhood, so these
    # branches cannot overlap and the merge has nothing to deduplicate here;
    # its deduplication is unit-tested (tests/unit/test_retrieve.py). Repeats
    # are still checked, because no listing may be shown twice either way.
    assert len(listing_ids) == len(set(listing_ids)), "a listing appears twice"
    by_name = {hood: name for name, hood in wanted.items()}
    returned = {by_name[b.branch["neighbourhood_ids"]]: b.rows for b in attempt.branches}
    assert all(rows > 0 for rows in returned.values()), f"a branch found nothing: {returned}"
    assert Counter(c.neighbourhood for c in result.candidates) == returned
    assert attempt.rows == len(result.candidates) == sum(returned.values())
    ranked = [(c.distance, c.id) for c in result.candidates]
    assert ranked == sorted(ranked), "the branches were not merged into one ranking"

    # The JSON names each branch by its neighbourhood, never by its id.
    document = run_to_json(result, outcome.names)
    branches = document["attempts"][0]["branches"]
    assert sorted(b["branch"]["neighbourhood"] for b in branches) == ["Harbour", "Northside"]
    assert "neighbourhood_ids" not in json.dumps(document)


# ------------------------------------------------------------ no matches --


def test_a_query_nothing_matches_completes_with_no_candidates_and_no_error(
    corpus: Connection,
    graph: ScoutGraph,
    settings: Settings,
    ids: dict[str, dict[str, int]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The input the whole agent loop is built on: over-constrained is a result.

    Each filter on its own matches listings; together they match none. The run
    has to end the way a successful one does -- no exception, nothing logged as
    a warning -- with an attempt that says what was searched and that it came
    back empty.
    """
    hood = ids["neighbourhoods"][NO_PRIVATE_ROOMS]
    private = ids["room_types"]["Private room"]
    assert _count_where(corpus, sql.SQL("neighbourhood_id = %(hood)s"), {"hood": hood}) > 0
    assert _count_where(corpus, sql.SQL("room_type_id = %(room)s"), {"room": private}) > 0
    both = sql.SQL("neighbourhood_id = %(hood)s AND room_type_id = %(room)s")
    assert _count_where(corpus, both, {"hood": hood, "room": private}) == 0

    caplog.set_level(logging.DEBUG)
    outcome = run(graph, settings, NOTHING_MATCHES_QUERY, NOTHING_MATCHES_BODY)
    result = outcome.result

    assert result.candidates == ()
    assert result.parsed.filters == Filters(neighbourhood_ids=(hood,), room_type_ids=(private,))
    (attempt,) = result.attempts
    assert attempt.filters == result.parsed.filters
    assert attempt.rows == 0
    assert [branch.rows for branch in attempt.branches] == [0]
    assert attempt.latency_ms > 0
    # Pushed down whole, so the empty result is the index's own answer, not a
    # post-filter emptying a pool of near neighbours.
    assert not attempt.post_filtered and not attempt.fanout_capped
    assert result.stop_reason is None

    warnings = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert warnings == [], f"an empty result was logged as a problem: {warnings}"

    assert "the search returned no listings" in render_trace(result, outcome.names)
    document = run_to_json(result, outcome.names)
    assert document["candidates"] == []
    assert document["attempts"][0]["rows"] == 0


# --------------------------------------------------------- the JSON shape --


def test_the_json_of_a_real_run_has_the_documented_shape(
    graph: ScoutGraph, settings: Settings
) -> None:
    """Built from the database's own values, not from a run assembled by hand.

    A float4 column read back, a NULL, a lookup name: anything psycopg adapts
    to a type JSON cannot carry fails here, as does any key the code emits that
    `docs/ARCHITECTURE.md` does not document.
    """
    outcome = run(graph, settings, DOCUMENTED_QUERY, DOCUMENTED_BODY)
    result = outcome.result
    document = run_to_json(result, outcome.names)

    # The comparison the unit tests make against the documented example, on a
    # real run: the same keys in the same order at every level.
    assert key_differences(documented_example(), document) == []

    # JSON-native all the way down: printed as `scout ask --json` prints it,
    # it parses back to the same document. A tuple or a Decimal would not.
    # `allow_nan=False` is stricter than the command, which would print a NaN
    # as `NaN` -- not JSON, and a real run has none to print.
    printed = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False)
    assert json.loads(printed) == document

    parse = document["parse"]
    assert document["query"] == DOCUMENTED_QUERY
    assert sorted(parse["filters"]["neighbourhoods"]) == ["Harbour", "Northside"]
    assert parse["filters"]["room_types"] == ["Entire home/apt"]
    # The name with no column stays out of the filters, listed once as unsupported.
    assert parse["filters"]["amenities"] == [WORKSPACE]
    assert parse["ungrounded"] == [{"field": "amenities", "value": UNINDEXED_AMENITY}]
    assert parse["unsupported_constraints"] == DOCUMENTED_BODY["unsupported_constraints"]
    assert [response["error"] for response in parse["responses"]] == [None]

    (attempt,) = document["attempts"]
    assert attempt["filters"] == parse["filters"]
    assert sorted(b["branch"]["neighbourhood"] for b in attempt["branches"]) == [
        "Harbour",
        "Northside",
    ]
    assert attempt["null_excluding_columns"] == ["price_gbp"]

    candidates = document["candidates"]
    assert candidates, "the documented shape needs a candidate to compare"
    assert [c["id"] for c in candidates] == [c.id for c in result.candidates]
    assert len(candidates) == attempt["rows"]
    # Every field of a candidate but its coordinates, which are an area rather
    # than an address and have no place in a pasted report.
    omitted = {"latitude", "longitude"}
    assert set(candidates[0]) == set(Candidate.__dataclass_fields__) - omitted
    assert [call["label"] for call in document["usage"]["calls"]] == ["parse"]
    assert document["usage"]["cost_usd"] > 0
    assert document["redacted"] is False


def test_the_redacted_json_of_a_real_run_loses_names_ids_and_search_text_and_nothing_else(
    graph: ScoutGraph, settings: Settings
) -> None:
    """`--json --redact`: what the bug-report template asks to be pasted.

    The redaction is an allowlist that fails closed, so a real value of a type
    it did not expect -- a price psycopg handed back as a Decimal, say -- would
    be dropped as quietly as a name is. On a real run, exactly the listing
    names, both ids and the attempt's search text go, and everything else stays
    as it was.
    """
    outcome = run(graph, settings, DOCUMENTED_QUERY, DOCUMENTED_BODY)
    document = run_to_json(outcome.result, outcome.names)
    redacted = redact_for_posting(document)

    assert redacted["redacted"] is True
    assert set(redacted) == set(document)
    for key in ("query", "parse", "tool_calls", "stop_reason", "usage", "elapsed_ms"):
        assert redacted[key] == document[key], f"{key} was changed by the redaction"
    # Parse never saw a listing, so its semantic query stays; the search text an
    # attempt records goes, because in the agent loop it is written after the
    # agent has read the titles.
    (attempt,) = document["attempts"]
    assert redacted["attempts"] == [{k: v for k, v in attempt.items() if k != "semantic_query"}]

    identifying = {"id", "source_listing_id", "name"}
    assert document["candidates"], "nothing to redact"
    assert redacted["candidates"] == [
        {k: v for k, v in candidate.items() if k not in identifying}
        for candidate in document["candidates"]
    ]
    posted = json.dumps(redacted, ensure_ascii=False)
    assert not [c.name for c in outcome.result.candidates if c.name in posted]


# ------------------------------------------------------- many queries --


def test_one_graph_and_one_set_of_services_serve_query_after_query(
    graph: ScoutGraph, settings: Settings
) -> None:
    """How the evaluation harness runs: services opened once, then query after query.

    Each run keeps its own records and its own bill, the second search is served
    warm by the connection the first one decoded the index on, and the two parse
    requests share their cacheable prefix byte for byte. Anything in the system
    prompt or the response schema that varied by query -- the query itself, a
    timestamp, a set iterated in hash order -- would cost every query a cache
    miss, and the only symptom would be the bill. (Both runs share one
    vocabulary, so a vocabulary rendered unsorted is caught by the test of the
    request itself, not here.)
    """
    backend = FakeBackend([json_turn(MAIN_BODY), json_turn(NOTHING_MATCHES_BODY)])
    with open_services(settings, backend) as services:
        first = run_query(graph, MAIN_QUERY, services)
        second = run_query(graph, NOTHING_MATCHES_QUERY, services)
    assert backend.pending == 0

    assert first.candidates and second.candidates == ()
    assert len(first.attempts) == len(second.attempts) == 1
    assert first.usage is not second.usage
    assert first.usage.call_count == second.usage.call_count == 1
    assert [first.attempts[0].cold, second.attempts[0].cold] == [True, False]

    one, two = backend.calls
    assert one.system == two.system
    # As bytes, as the schema is sent: dict equality would ignore key order.
    assert json.dumps(one.response_schema) == json.dumps(two.response_schema)
    assert one.messages != two.messages


# ---------------------------------------------------------- the guard --


def test_the_guard_against_outbound_connections_bites(
    outbound_connections: list[str],
) -> None:
    """Otherwise "no network call" above would be a claim no test could fail.

    Each way in is tried: `create_connection` is what the Anthropic SDK's HTTP
    client calls, and `connect` and `connect_ex` on a socket are what a
    requests- or urllib3-based download calls.
    """
    address = ("192.0.2.1", 443)  # TEST-NET-1: routes nowhere, if it ever got that far.
    refused = "nothing but the database may be reached"
    with pytest.raises(AssertionError, match=refused):
        socket.create_connection(address, timeout=0.1)
    with socket.socket() as raw:
        # So that a guard which stopped biting fails fast instead of waiting on
        # the network for minutes.
        raw.settimeout(0.1)
        with pytest.raises(AssertionError, match=refused):
            raw.connect(address)
        with pytest.raises(AssertionError, match=refused):
            raw.connect_ex(address)
    assert outbound_connections == [repr(address)] * 3
    # Cleared, so the guard's own check passes for these deliberate attempts.
    outbound_connections.clear()
