"""The synthetic corpus the graph is run against, and what stands in around it.

Not a test module. Three of them run whole queries on a real database: the graph
end to end, the fixed path, and both modes as `scout ask` runs them. They share
this so that "a private room in Harbour" means the same listings in each.

The corpus is small, synthetic, and built in a schema of its own that is dropped
afterwards: six neighbourhoods, two room types, an indexed amenity, and NULLs where
the source really leaves values out. Every listing is invented here; no real
listing reaches a test. Its values follow fixed formulas, so a failure reproduces.

A module uses the fixtures by importing them, because pytest finds a fixture by
name: `corpus`, `stand_in_encoder` and `outbound_connections`. The last two apply
to every test of a module that imports them.
"""

from __future__ import annotations

import math
import re
import socket
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import date
from itertools import zip_longest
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
from scout.graph.parse import grounding_for
from scout.graph.prompts.answer import SYSTEM_PROMPT
from scout.llm.backend import LlmRequest, TextBlock
from scout.llm.fake_backend import FakeTurn, json_turn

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


# A request each half of which matches listings, and which together matches none.
NOTHING_MATCHES_QUERY = "a private room in Harbour"
NOTHING_MATCHES_BODY: dict[str, Any] = {
    "neighbourhoods": [NO_PRIVATE_ROOMS],
    "room_types": ["Private room"],
    "semantic_query": "private room",
    "unsupported_constraints": [],
}


# ------------------------------------------------------------------ the corpus --


#: What has Postgres answer from the index where it is searched, as it does on a table the
#: size of a city's. It reads one as small as a fixture instead, because that is quicker.
FROM_THE_INDEX = "-c enable_seqscan=off -c enable_sort=off"


def _conninfo() -> str:
    """This sandbox's database, asked of settings, with `listings` in the test schema."""
    return make_conninfo(get_settings().database_url, options=f"-c search_path={SCHEMA},public")


def from_the_index(settings: Settings) -> Settings:
    """These settings, to search with Brindle's index, however small the table is."""
    options = f"-c search_path={SCHEMA},public {FROM_THE_INDEX}"
    url = make_conninfo(settings.database_url, options=options)
    return settings.model_copy(update={"database_url": url, "search_method": "brindle_index"})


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
    eleven has no price, one in nine no rating, and of seven listings one takes a
    week at most, one a fortnight and one does not say. Prices vary within a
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
            minimum_nights, maximum_nights, rating, location_score, number_of_reviews,
            instant_bookable, host_is_superhost, amenities, has_dedicated_workspace, embedding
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
               CASE k %% 7 WHEN 0 THEN NULL WHEN 1 THEN 7 WHEN 2 THEN 14 ELSE 365 END,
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


def in_schema(name: str) -> sql.Identifier:
    return sql.Identifier(SCHEMA, name)


def lookup_ids(conn: Connection, table: str) -> dict[str, int]:
    query = sql.SQL("SELECT name, id FROM {}").format(in_schema(table))
    return {str(name): int(lookup_id) for name, lookup_id in conn.execute(query)}


def count_where(conn: Connection, condition: sql.Composable, params: Mapping[str, Any]) -> int:
    """Listings meeting `condition`, counted by a query of the test's own."""
    row = conn.execute(
        sql.SQL("SELECT count(*) FROM {} WHERE {}").format(in_schema("listings"), condition),
        params,
    ).fetchone()
    assert row is not None
    return int(row[0])


def not_matching(
    conn: Connection, ids: Sequence[int], condition: sql.Composable, params: Mapping[str, Any]
) -> list[int]:
    """Which of `ids` fail `condition`. `IS NOT TRUE`, so a NULL fails rather than vanishing."""
    rows = conn.execute(
        sql.SQL(
            "SELECT id FROM {} WHERE id = ANY(%(ids)s) AND ({}) IS NOT TRUE ORDER BY id"
        ).format(in_schema("listings"), condition),
        {**params, "ids": list(ids)},
    ).fetchall()
    return [int(listing_id) for (listing_id,) in rows]


# ------------------------------------------------------------- what stands in --


def asks_for_an_answer(request: LlmRequest) -> bool:
    """Whether this is the answer's call. Parse sends a response schema too."""
    return request.system == SYSTEM_PROMPT


def the_answer(request: LlmRequest) -> FakeTurn:
    """The answer's model recommending the first two listings it was sent.

    On the first line of each one's facts, read from the request, so the evidence is
    there to be found whatever this run came back with.
    """
    (message,) = request.messages
    (block,) = message.content
    assert isinstance(block, TextBlock)
    first_facts = re.findall(r'<document id="listing (\d) facts">\n(.*)\n', block.text)
    picked = [
        {
            "evidence": [{"document": f"listing {number} facts", "words": fact}],
            "reason": "It suits what you asked for.",
            "listing": int(number),
        }
        for number, fact in first_facts[:2]
    ]
    return json_turn(dict(zip_longest(("first", "second", "third"), picked)))


def the_model(body: Mapping[str, Any]) -> Callable[[LlmRequest], FakeTurn]:
    """A model for a fixed run: ``body`` to parse, and then an answer."""
    return lambda request: the_answer(request) if asks_for_an_answer(request) else json_turn(body)


def graph_settings(**chosen: Any) -> Settings:
    """Settings for a run on the corpus, whatever the shell exports.

    `_env_file=None` skips `.env` but not the environment, so every other value a
    run reads is pinned to the one that ships: an exported `SCOUT_MODEL_PARSE` with
    no published rate, or a tiny `SCOUT_QUERY_TIMEOUT_S`, would otherwise fail a run
    that is fine.
    """
    shipped = {
        name: Settings.model_fields[name].default
        for name in (
            "mode",
            "model_parse",
            "model_agent",
            "model_answer",
            "embedding_model",
            "embedding_batch_size",
            "search_method",
            "exact_when_short",
            "disjunction_fanout_cap",
            "max_tool_calls",
            "max_searches",
            "max_query_cost_usd",
            "query_timeout_s",
            "answer_timeout_s",
            "thin_result_threshold",
            "max_relaxations",
        )
    }
    fixed = {
        "database_url": _conninfo(),
        "llm_backend": "fake",
        "embedding_dims": DIMS,
        "ef_search": EF_SEARCH,
        "candidate_pool": CANDIDATE_POOL,
        "db_pool_size": 2,
    }
    return Settings(_env_file=None, **{**shipped, **fixed, **chosen})  # type: ignore[call-arg]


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
