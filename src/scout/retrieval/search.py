"""Filtered vector search: one filter set and one sentence in, ranked listings out.

Both modes search through `Retriever.search`, by way of the `search_listings` tool. It
lives in the retrieval layer because the tools layer may depend on retrieval but never on
the graph.

**A search reads every listing that matches, and keeps the closest.** One statement does
it, whatever the filters are, and no index may answer it. So what comes back is the true
closest, and when it is fewer than were asked for, no others match.

**Brindle's index is the other method,** for `SCOUT_SEARCH_METHOD=brindle_index`. It is
approximate, so it needs more care (`Retriever._search_index`):

1. **Compose** the statements with `filters_to_sql`: one per disjunction branch,
   or a single one past the fan-out cap.
2. **Run** the branches one after another, on one pooled connection, inside one
   transaction that first sets `brindle.ef_search`. Postgres decides how it answers
   each: from the index, or by comparing every listing that matches where it expects
   that to be quicker, or the index to come back short. What each statement was seen to
   read says which it was.
3. **Merge** by distance, keep each listing once, truncate to the limit.
4. **Check** every listing instead, if the index was used and that came to fewer than
   the limit, so that a short result is all that matches.

Either way the semantic query is embedded with the encoder the corpus was embedded with,
and checked the way every corpus vector was: a query vector that is not unit length still
ranks, wrongly and silently. And either way an `Attempt` records the search: the filters,
each statement's real row count and latency, and whether every listing was checked.

**A failure is never an empty result.** "Nothing matched" and "the database
refused the query" look identical to the agent, which would start loosening
filters to fix a dead connection. Every database error raises `RetrievalError`
carrying the attempt's context, and a branch that fails discards the branches
that already succeeded rather than returning them as if they were the answer.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import psycopg
from psycopg import sql
from psycopg.rows import DictRow, dict_row

from scout.config import Settings
from scout.data.document import plain_text
from scout.data.embed import Encoder, check_vectors
from scout.data.index import BRINDLE_INDEX, plan_nodes, stale_extensions
from scout.retrieval.filters import Filters
from scout.retrieval.pool import Connection, Pool
from scout.retrieval.query import (
    DEFAULT_SELECT_COLUMNS,
    LONGEST_STAY,
    QueryPlan,
    RetrievalQuery,
    exact_query,
    filters_to_sql,
    measure_query,
    where_clause,
)

#: How near its time limit a query has to be for something that ran out of time
#: to be the query's own clock. Not zero, because the clocks differ: Postgres
#: times a statement on the wall clock, which can jump, and a jump cancels the
#: statement early. Jumps of about 1.4 seconds were seen under WSL.
CLOCK_SLACK_S: Final = 2.0


class RetrievalError(RuntimeError):
    """A search could not be run. Never "no results": those are an empty tuple."""

    @property
    def timed_out(self) -> bool:
        """Whether the database cancelled a statement, as it does at its time limit.

        An operator can cancel one too, and the server reports both the same way.
        True only when the cancellation is this error's direct cause, which is
        how every read here and in the tools raises it.
        """
        return isinstance(self.__cause__, psycopg.errors.QueryCanceled)


# --- What a search returns ---------------------------------------------------


@dataclass(frozen=True, slots=True)
class Candidate:
    """One listing a search returned, with what ranking and an answer need.

    Enough to rank and to describe a listing without a second query per
    listing. Long text -- the description, the embedded document, the amenity
    array -- is fetched only for a listing that is actually cited. Lookups are
    resolved to names, because nothing downstream should show a model or a
    person a lookup id.

    `None` means the source did not publish the value, never zero.
    """

    id: int
    source_listing_id: int
    name: str
    #: Cosine distance to the semantic query; smaller is closer.
    distance: float
    neighbourhood: str
    room_type: str
    property_type: str
    #: Offset by up to ~150 m upstream, deliberately: an area, never an address.
    latitude: float
    longitude: float
    price_gbp: float | None
    accommodates: int
    bedrooms: int | None
    beds: int | None
    bathrooms: float | None
    minimum_nights: int
    rating: float | None
    location_score: float | None
    number_of_reviews: int
    instant_bookable: bool | None
    host_is_superhost: bool | None


@dataclass(frozen=True, slots=True)
class BranchRun:
    """One statement of an attempt: which branch it pinned, and what it did."""

    #: The disjunctive value the branch fixed, e.g. ``{"neighbourhood_ids": 7}``.
    #: Empty for a statement that pins none.
    branch: Mapping[str, int]
    #: Rows the statement actually returned, before the merge.
    rows: int
    latency_ms: float
    #: Whether Brindle's index answered it. False when every listing that matches was compared,
    #: which finds the true closest: the plan was refused if it had an index in it, or, in a
    #: search with that index, Postgres was seen to read the whole table. None when neither was
    #: seen, which proves nothing and is claimed as nothing.
    from_index: bool | None


@dataclass(frozen=True, slots=True)
class Attempt:
    """The record of one search, for the trace and for the evaluation.

    Everything that makes two searches incomparable is here. A post-filter weakens
    recall, and an exact scan has none to lose; an evaluation that could not see which
    attempts were which would be averaging two different things into one number.
    """

    filters: Filters
    semantic_query: str
    #: The most listings asked for: of the search, and of each branch.
    limit: int
    #: `brindle.ef_search` in force for every branch. None when Brindle's index was not
    #: what was to be searched.
    ef_search: int | None
    branches: tuple[BranchRun, ...]
    #: Columns tested after the ranked scan rather than inside it.
    post_filter_columns: tuple[str, ...]
    #: Nullable columns a condition was applied to, so listings missing the
    #: value were excluded. An answer has to say so.
    null_excluding_columns: tuple[str, ...]
    #: What the index found by itself: the rows of the branches it answered, after the
    #: merge, the dedupe, and the truncation. None when it was seen to answer none of them.
    index_rows: int | None
    #: Whether every searchable listing was checked, so that the candidates are the true
    #: closest. Always, unless Brindle's index was to be searched: then by Postgres, which
    #: was seen to answer every branch that way, or by the check that otherwise follows
    #: when fewer than `limit` came back. Searchable means it has an embedding: one
    #: waiting to be embedded again is in no search and no count.
    exact: bool
    #: Candidates returned.
    rows: int
    embed_ms: float
    #: The whole attempt, embedding included.
    latency_ms: float

    @property
    def weakened_by(self) -> tuple[str, ...]:
        """The `post_filter_columns` that make this result weaker than it looks.

        None in an exact one. And not the longest stay in a search that filled its limit. On
        made-up listings a stay of 90 nights cost under a point of recall on one set and 4 to 5
        on another, and a longer one costs more (`docs/ARCHITECTURE.md` § 4).
        """
        if self.exact:
            return ()
        harmless = LONGEST_STAY if self.rows >= self.limit else None
        return tuple(column for column in self.post_filter_columns if column != harmless)

    @property
    def post_filtered(self) -> bool:
        return bool(self.weakened_by)

    @property
    def found_all(self) -> bool:
        """Whether the candidates are every searchable listing that matches."""
        return self.exact and self.rows < self.limit

    @property
    def scans(self) -> int:
        """How many statements searched: the branches, and the check after them if there was one."""
        read_whole = all(branch.from_index is False for branch in self.branches)
        return len(self.branches) + (self.exact and not read_whole)


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Candidates in rank order, and the attempt that produced them."""

    candidates: tuple[Candidate, ...]
    attempt: Attempt


@dataclass(frozen=True, slots=True)
class Measurement:
    """One listing held against the request itself, whichever search found it."""

    #: Cosine distance to the request's own words.
    distance: float
    #: The filters it breaks, by the names `Filters.apart` gives them. What a request
    #: asked for that no filter expresses is not covered.
    missed: tuple[str, ...]


def merge_candidates(branches: Iterable[Iterable[Candidate]], limit: int) -> tuple[Candidate, ...]:
    """Merge the branches' results into one ranking.

    Ordered by distance, ties broken by listing id, so the same rows always
    merge into the same ranking and an evaluation run is reproducible. A
    listing returned by more than one branch is kept once, at its smallest
    distance. At most `limit` candidates.
    """
    best: dict[int, Candidate] = {}
    for rows in branches:
        for candidate in rows:
            kept = best.get(candidate.id)
            if kept is None or candidate.distance < kept.distance:
                best[candidate.id] = candidate
    ranked = sorted(best.values(), key=lambda candidate: (candidate.distance, candidate.id))
    return tuple(ranked[:limit])


# --- What a search needs to know about the database ----------------------------


@dataclass(frozen=True)
class Lookups:
    """The lookup-table facts a search needs, read once per process.

    `indexed_amenities` maps *every* amenity spelling that has a boolean column
    to that column, so a filter naming any of them is pushed into the index;
    a spelling missing from it is matched against the amenity array after the
    scan instead. The three name maps turn the ids a row carries into names.

    Read-only, like the parse vocabulary: one instance serves every search in
    the process.
    """

    indexed_amenities: Mapping[str, str]
    neighbourhoods: Mapping[int, str]
    room_types: Mapping[int, str]
    property_types: Mapping[int, str]

    def __post_init__(self) -> None:
        for field in ("indexed_amenities", "neighbourhoods", "room_types", "property_types"):
            # Frozen, so the copy has to go round the dataclass's own guard.
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))


_HAS_COLUMN: Final = (
    "SELECT 1 FROM pg_attribute "
    "WHERE attrelid = to_regclass('listings') AND attname = %s AND NOT attisdropped"
)
_AMENITY_COLUMNS: Final = (
    "SELECT name, indexed_column FROM amenities WHERE indexed_column IS NOT NULL"
)
_NEIGHBOURHOOD_NAMES: Final = "SELECT id, name FROM neighbourhoods"
_ROOM_TYPE_NAMES: Final = "SELECT id, name FROM room_types"
_PROPERTY_TYPE_NAMES: Final = "SELECT id, name FROM property_types"

_WITHOUT_AN_EMBEDDING: Final = (
    "SELECT count(*) FILTER (WHERE embedding IS NULL), count(*) FROM listings"
)

# Whether the index is valid, or no row when it is not on the table. Resolved
# through the search path, as the search's own unqualified `listings` is, so this
# checks the table a search will actually read.
_BRINDLE_INDEX_STATE: Final = (
    "SELECT i.indisvalid FROM pg_index AS i "
    "WHERE i.indexrelid = to_regclass(%s) AND i.indrelid = to_regclass('listings')"
)


# Any: a row of `_BRINDLE_INDEX_STATE`, a bool as psycopg adapts it.
def _require_brindle_index(state: tuple[Any, ...] | None) -> None:
    """Refuse to search with the Brindle index a table it is not on.

    Without it such a search does not fail: the planner scans the table and sorts by exact
    distance. Somebody who chose the index would be trying something else.

    `state` is the row `_BRINDLE_INDEX_STATE` returned.
    """
    if state is None:
        raise RetrievalError(
            f"{BRINDLE_INDEX} is not on the listings table, so nothing can be searched with it; "
            f"run `scout data index`. Only SCOUT_SEARCH_METHOD=brindle_index and the comparison "
            f"of search methods need it"
        )
    if state[0] is not True:
        raise RetrievalError(
            f"{BRINDLE_INDEX} exists but is not valid -- a build that did not finish -- "
            f"so it cannot serve a search; run `scout data index`"
        )


def _require_embeddings(conn: Connection) -> None:
    """Refuse to search listings that are not all embedded.

    No search would find the others, nor say so: "no others match" would be said of half a
    city after an interrupted `scout data embed`.
    """
    ((missing, listings),) = conn.execute(_WITHOUT_AN_EMBEDDING).fetchall()
    if missing:
        raise RetrievalError(
            f"{missing:,} of {listings:,} listings have no embedding, so no search would find "
            f"them; run `scout data embed`, which does only those"
        )


def require_searchable(conn: Connection, settings: Settings) -> None:
    """Refuse listings that the chosen method cannot search, or would search in part.

    Limits what is left of the transaction to `_STARTUP_READ_LIMIT` a statement.

    Raises:
        RetrievalError: if the index that is to be searched is missing or invalid, or, where
            every listing is read, if one has no embedding.
    """
    conn.execute(_SET_STATEMENT_TIMEOUT, (_STARTUP_READ_LIMIT,))
    if settings.search_method == "brindle_index":
        _require_brindle_index(conn.execute(_BRINDLE_INDEX_STATE, (BRINDLE_INDEX,)).fetchone())
    else:
        _require_embeddings(conn)


def _load_lookups(conn: Connection) -> Lookups:
    def names(query: str) -> dict[int, str]:
        return {int(row[0]): str(row[1]) for row in conn.execute(query)}

    return Lookups(
        indexed_amenities={
            str(name): str(column) for name, column in conn.execute(_AMENITY_COLUMNS)
        },
        neighbourhoods=names(_NEIGHBOURHOOD_NAMES),
        room_types=names(_ROOM_TYPE_NAMES),
        property_types=names(_PROPERTY_TYPE_NAMES),
    )


def lookup_name(names: Mapping[int, str], lookup_id: int, what: str, listing_id: int) -> str:
    """The name ``listing_id``'s ``what`` id resolves to, in one of `Lookups`' maps.

    Raises:
        RetrievalError: if the id is not there, which means the data was
            reloaded under a running process. Never a placeholder name: a
            listing shown under the wrong neighbourhood is worse than a failure.
    """
    try:
        return names[lookup_id]
    except KeyError as exc:
        raise RetrievalError(
            f"listing {listing_id} has {what} id {lookup_id}, which the lookups this process "
            f"loaded at startup do not contain; the data was reloaded under a running "
            f"process, so restart it"
        ) from exc


def float4_value(value: float | None) -> float | None:
    """The value a `float4` column was written with, not its widened binary.

    A rating stored as 4.7 reads back as 4.69999981. The shortest decimal that
    rounds to the same single-precision float is the one that was written.
    """
    return None if value is None else float(str(np.float32(value)))


# Any: a dict row's values are whatever psycopg adapted each column to, which
# the schema fixes -- int2/int4/int8 to int, float4/float8 to float, and so on.
def _candidate(row: Mapping[str, Any], lookups: Lookups) -> Candidate:
    listing_id: int = row["id"]
    return Candidate(
        id=listing_id,
        source_listing_id=row["source_listing_id"],
        # As the embedded document does: the snapshot writes the odd `<br />` and
        # `&amp;` into a title, and neither is part of the name.
        name=plain_text(row["name"]),
        distance=row["distance"],
        neighbourhood=lookup_name(
            lookups.neighbourhoods, row["neighbourhood_id"], "neighbourhood", listing_id
        ),
        room_type=lookup_name(lookups.room_types, row["room_type_id"], "room type", listing_id),
        property_type=lookup_name(
            lookups.property_types, row["property_type_id"], "property type", listing_id
        ),
        latitude=row["latitude"],
        longitude=row["longitude"],
        price_gbp=float4_value(row["price_gbp"]),
        accommodates=row["accommodates"],
        bedrooms=row["bedrooms"],
        beds=row["beds"],
        bathrooms=float4_value(row["bathrooms"]),
        minimum_nights=row["minimum_nights"],
        rating=float4_value(row["rating"]),
        location_score=float4_value(row["location_score"]),
        number_of_reviews=row["number_of_reviews"],
        instant_bookable=row["instant_bookable"],
        host_is_superhost=row["host_is_superhost"],
    )


# --- Running a search ------------------------------------------------------------

# Transaction-local (`is_local` true), so all three last exactly as long as the
# attempt. A session-level SET would stay on the pooled connection for whoever
# draws it next, and a session-level value someone else left behind -- an
# EXPLAIN at a lower ef_search, say -- is overridden here rather than inherited.
#
# `statement_timeout` is a backstop: no one statement may run longer than the
# query's whole wall-clock budget, so a hung branch ends as an error instead of
# blocking for ever. On its own it is not the query's clock, because a search of
# several branches can outlast whatever is *left* of the budget. A retriever
# given a deadline (`Retriever.with_deadline`) sets it to the time left, again
# before each branch.
#
# Custom plans, always. psycopg prepares a statement on the server after it has
# run five times, and Postgres may then switch to a generic plan, planned
# without the limit, for which it would never use the index. Forcing a custom plan
# makes the plan the tests check the plan that runs, however often a shape repeats.
_SET_ATTEMPT_LIMITS: Final = (
    "SELECT set_config('brindle.ef_search', %s, true), "
    "set_config('statement_timeout', %s, true), "
    "set_config('plan_cache_mode', 'force_custom_plan', true)"
)

# The un-ranked reads the agent's tools make beside a search -- a count, a
# field's distribution, one listing, its reviews -- get the same backstop, and
# are read-only: nothing a tool does may write.
_SET_READ_LIMITS: Final = (
    "SELECT set_config('statement_timeout', %s, true), "
    "set_config('transaction_read_only', 'on', true)"
)

# A deadline moves while an attempt runs, so the limit is set afresh before each statement
# that searches.
_SET_STATEMENT_TIMEOUT: Final = "SELECT set_config('statement_timeout', %s, true)"

# For what is read before any query has a clock. Counting the listings with no embedding takes
# a fraction of a second, but it waits for whoever has locked the table.
_STARTUP_READ_LIMIT: Final = "60s"

# What keeps the vector indexes out of a search that reads every listing. With one in play
# "no others match" would be a guess, and so would the reference the indexes are measured
# against. These switches only add a cost, so the scan and the sort have to be left on:
# with every plan penalised alike, an index could win again. That still leaves the cost
# settings, so the plan is read before it is trusted (`_refuse_an_index`), and planned with
# its values each time, so that the plan read is the plan run.
_DISCOURAGE_INDEXES: Final = (
    "SELECT set_config('enable_seqscan', 'on', true), "
    "set_config('enable_sort', 'on', true), "
    "set_config('enable_indexscan', 'off', true), "
    "set_config('enable_indexonlyscan', 'off', true), "
    "set_config('enable_bitmapscan', 'off', true), "
    "set_config('plan_cache_mode', 'force_custom_plan', true)"
)
_EXPLAIN: Final = sql.SQL("EXPLAIN (COSTS OFF, FORMAT JSON) {}")

# Taken before the index is checked, and held until the attempt commits. A
# reload's DROP INDEX needs an exclusive lock on the table, so from here on it
# waits for this attempt instead of landing between the check and the first
# branch. The index is checked on every attempt, not only at startup, because
# the reload that drops it can happen under a process already running.
_LOCK_LISTINGS: Final = sql.SQL("LOCK TABLE {} IN ACCESS SHARE MODE").format(
    sql.Identifier("listings")
)

# How often this connection has started to read the whole table, and to search the index.
# What it was seen to do, and not what a plan read beside the statement says it would: new
# statistics can land between the two. Neither count moves with `track_counts` off, when a
# parallel worker ran the whole statement, or when some other index served it.
_SCANS: Final = (
    "SELECT pg_stat_get_xact_numscans(to_regclass('listings')), "
    "pg_stat_get_xact_numscans(to_regclass(%s))"
)

# The least time a checkout is given, however little the query has left. An idle
# pool hands a connection over in about a millisecond, so this delays nothing;
# without it a query on its last few milliseconds would fail as though the
# database had gone, when its next statement would be cancelled as out of time.
_MIN_CHECKOUT_S: Final = 1.0

# Postgres refuses a statement_timeout above INT_MAX milliseconds, about 24.8
# days; a longer budget is the same thing as that one.
_MAX_STATEMENT_TIMEOUT_MS: Final = 2_147_483_647


@dataclass(frozen=True, slots=True)
class _BranchRows:
    query: RetrievalQuery
    rows: list[DictRow]
    latency_ms: float
    from_index: bool | None

    def record(self) -> BranchRun:
        return BranchRun(
            branch=MappingProxyType(dict(self.query.branch)),
            rows=len(self.rows),
            latency_ms=self.latency_ms,
            from_index=self.from_index,
        )


def _fetch_branch(cursor: psycopg.Cursor[DictRow], query: RetrievalQuery) -> list[DictRow]:
    cursor.execute(query.statement, query.params)
    return cursor.fetchall()


def _scans(conn: Connection) -> tuple[int, int]:
    """`_SCANS`, to be read before and after a statement."""
    ((table, index),) = conn.execute(_SCANS, (BRINDLE_INDEX,)).fetchall()
    return table, index


def _answered_by_index(before: tuple[int, int], after: tuple[int, int]) -> bool | None:
    """`BranchRun.from_index`, from what was counted around its statement."""
    table, index = after[0] - before[0], after[1] - before[1]
    return True if index else False if table else None


def _refuse_an_index(conn: Connection, query: RetrievalQuery) -> None:
    """Raise unless the server would answer ``query`` by reading every row.

    An index would return plausible listings in a plausible order, and nothing
    in the rows would say that some were missing.
    """
    used = {
        str(node["Index Name"])
        for (document,) in conn.execute(_EXPLAIN.format(query.statement), query.params)
        for node in plan_nodes(document[0]["Plan"])
        if "Index Name" in node
    }
    if used:
        raise RetrievalError(
            f"exact search would have used {', '.join(sorted(used))}, so its result would not "
            f"be exact; check the server's planner cost settings"
        )


def _elapsed_ms(since: float) -> float:
    return (time.perf_counter() - since) * 1000.0


class Retriever:
    """Runs filtered vector searches on a long-lived pool.

    Holds the pool, the encoder and the lookups; owns none of them. The process
    opens the pool and loads the encoder once and keeps both -- see
    `Retriever.from_pool`.
    """

    def __init__(
        self,
        pool: Pool,
        encoder: Encoder,
        *,
        settings: Settings,
        lookups: Lookups,
        remaining_s: Callable[[], float] | None = None,
    ) -> None:
        self._pool = pool
        self._encoder = encoder
        self._settings = settings
        self._lookups = lookups
        self._remaining_s = remaining_s

    @classmethod
    def from_pool(cls, pool: Pool, encoder: Encoder, *, settings: Settings) -> Retriever:
        """A retriever for the database behind `pool`, after checking it can serve one.

        Raises:
            RetrievalError: if the database was set up under another version of an extension
                or has not been migrated to the longest stay, or cannot be read. Also if a
                listing has no embedding or, where searches use it, the Brindle index is
                missing or invalid.
        """
        try:
            # All of it now, rather than at the first search, which comes after Parse has been
            # paid for. In the order somebody would put it right.
            with pool.connection() as conn:
                stale = stale_extensions(conn)
                if stale is not None:
                    raise RetrievalError(stale)
                if conn.execute(_HAS_COLUMN, (LONGEST_STAY,)).fetchone() is None:
                    raise RetrievalError(
                        f"listings has no {LONGEST_STAY} column; run `scout data migrate`"
                    )
                require_searchable(conn, settings)
                lookups = _load_lookups(conn)
        except psycopg.Error as exc:
            raise RetrievalError(
                f"could not read what a search needs from the database: {exc}"
            ) from exc
        return cls(pool, encoder, settings=settings, lookups=lookups)

    def with_deadline(self, remaining_s: Callable[[], float]) -> Retriever:
        """This retriever for one part of a query, held to the time that part has left.

        ``remaining_s`` is asked before waiting for a connection, as each
        transaction starts, and again before each statement that searches. A
        statement that outlasts the answer is cancelled by the database and
        raises a `RetrievalError` whose ``timed_out`` is true. (Two statements
        run in one `read_transaction` share the limit it started with, so the
        second can end that much late.) A search that found no connection in
        time raises too, with ``timed_out`` false: from here a pool that is
        merely busy looks the same as a database that has gone away, and that
        must not pass for a slow query.

        The server enforces the limit, so a connection that goes silent is not
        bounded by it. And ``timed_out`` says that a statement was cancelled,
        not by whom, so a caller asks its own clock as well before calling that
        the query's time running out.

        Each part of a query is held to its own clock. Searching stops before the
        query's time is up, and ranking what it found and reading the reviews an
        answer cites are held to the answer's. Given the search's, they would have a
        millisecond for each statement after a search that ran out of time.

        Embedding the query text is not interrupted. It takes milliseconds, and
        the statements after it get what is left. Shares the pool, the encoder
        and the lookups, so it costs nothing to make one per query.
        """
        return Retriever(
            self._pool,
            self._encoder,
            settings=self._settings,
            lookups=self._lookups,
            remaining_s=remaining_s,
        )

    @property
    def lookups(self) -> Lookups:
        """The lookup-table facts this retriever searches with, read at startup.

        Anything that filters or describes listings beside a search -- a count
        that must agree with it, a listing shown by name -- reads them here, so
        the two cannot be working from different loads.
        """
        return self._lookups

    @contextmanager
    def read_transaction(self) -> Iterator[Connection]:
        """A pooled connection in a read-only transaction, for an un-ranked read.

        The pool every search runs on, with the statement timeout a search
        sets, so a hung count ends as an error rather than blocking the query
        for ever. Read-only, so nothing run inside it can write. A database
        error raised inside propagates as `psycopg.Error`; the caller knows
        what it was reading, so the caller adds that context.
        """
        with self._connection() as conn, conn.transaction():
            conn.execute(_SET_READ_LIMITS, (self._statement_timeout_ms,))
            yield conn

    def search(
        self, filters: Filters, semantic_query: str, *, limit: int | None = None
    ) -> SearchResult:
        """The listings matching `filters` that are closest to `semantic_query`, in order.

        At most `limit` of them -- the configured candidate pool when not given. **These are
        the true closest, and a result shorter than `limit` is every searchable listing
        that matches** (`found_all`), because every one that matches is compared.

        With `search_method` at ``brindle_index`` the index is searched instead, and
        neither holds without a further look: see `_search_index`.

        Raises:
            ValueError: if `semantic_query` is blank, or `limit` is below 1.
            RetrievalError: if the query cannot be embedded, or the database fails, would
                use an index, or takes longer than the query's whole wall-clock budget (or,
                with a deadline, than what is left of it). Never an empty result.
        """
        limit = self._settings.candidate_pool if limit is None else limit
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit}")
        started = time.perf_counter()
        vector = self._embed(semantic_query)
        embed_ms = _elapsed_ms(started)
        if self._settings.search_method == "brindle_index":
            return self._search_index(filters, vector, semantic_query, limit, started, embed_ms)
        read = self._read_every_row(filters, vector, semantic_query, limit=limit)
        candidates = self._candidates(read)
        where = where_clause(filters, indexed_amenities=self._lookups.indexed_amenities)
        attempt = Attempt(
            filters=filters,
            semantic_query=semantic_query,
            limit=limit,
            ef_search=None,
            branches=(read.record(),),
            post_filter_columns=(),
            null_excluding_columns=where.null_excluding_columns,
            index_rows=None,
            exact=True,
            rows=len(candidates),
            embed_ms=embed_ms,
            latency_ms=_elapsed_ms(started),
        )
        return SearchResult(candidates=candidates, attempt=attempt)

    def _search_index(
        self,
        filters: Filters,
        vector: Sequence[float],
        semantic_query: str,
        limit: int,
        started: float,
        embed_ms: float,
    ) -> SearchResult:
        """`search`, with Brindle's index.

        **A short or empty result is every searchable listing that matches**
        (`found_all`), unless the query ran out of time before that could be checked.
        Postgres reads every row where it expects the index to be slower, or to return
        fewer than `limit` though more match. It goes by an estimate, and the index
        cannot promise more by itself. Its walk has a budget, and when a handful of
        listings in the whole table match, it often ends before it reaches them. So
        when the search fell short of `limit`, every row is read as well, unless Postgres
        was seen to have done so. A search whose index fills the limit never pays for
        that, and may not hold the very closest. The attempt keeps what the index found
        by itself, in `index_rows`.

        With `exact_when_short` off the index's answer stands, short or not, and
        only a count says how many listings match. That is for measuring the
        index, not for answering a query. Postgres may still read every row by its
        own choice, and `exact` says when it did.

        Raises:
            RetrievalError: as `search` does, for any branch or the check of every
                listing. Also if the Brindle index is no longer on the table, or listings
                vanish between the two. Nothing is returned in that case, including the
                rows of branches that had already succeeded.
        """
        ef_search = self._settings.ef_search
        plan = filters_to_sql(
            filters,
            indexed_amenities=self._lookups.indexed_amenities,
            query_embedding=vector,
            limit=limit,
            fanout_cap=self._settings.disjunction_fanout_cap,
            select_columns=DEFAULT_SELECT_COLUMNS,
        )
        branches = self._run(plan, ef_search=ef_search, semantic_query=semantic_query)
        found = [(branch.from_index, self._candidates(branch)) for branch in branches]
        candidates = merge_candidates((rows for _, rows in found), limit)
        by_index = [rows for from_index, rows in found if from_index]
        # Only what was seen: a branch nobody saw the reading of may be short of listings.
        exact = all(from_index is False for from_index, _ in found)
        if not exact and self._settings.exact_when_short and len(candidates) < limit:
            checked = self._check_every_row(candidates, filters, vector, semantic_query, limit)
            exact = checked is not None
            candidates = candidates if checked is None else checked
        attempt = Attempt(
            filters=filters,
            semantic_query=semantic_query,
            limit=limit,
            ef_search=ef_search,
            branches=tuple(branch.record() for branch in branches),
            post_filter_columns=plan.post_filter_columns,
            null_excluding_columns=plan.null_excluding_columns,
            index_rows=len(merge_candidates(by_index, limit)) if by_index else None,
            exact=exact,
            rows=len(candidates),
            embed_ms=embed_ms,
            latency_ms=_elapsed_ms(started),
        )
        return SearchResult(candidates=candidates, attempt=attempt)

    def measure(
        self, listing_ids: Sequence[int], filters: Filters, semantic_query: str
    ) -> dict[int, Measurement]:
        """How each of these listings measures up to one request, by listing id.

        A distance only compares with another to the same text, and an agent
        words each of its searches differently. This gives listings gathered by
        several searches one yardstick: the exact distance to `semantic_query`,
        and which of `filters` the listing breaks, as one found by a loosened
        search may.

        Every id comes back, or the call raises. No ids is no measurements,
        without touching the encoder or the database.

        Raises:
            ValueError: if `semantic_query` is blank.
            RetrievalError: if the query cannot be embedded, the database
                cannot answer, or a listing is no longer there to measure --
                the data was reloaded under a running process. Never a listing
                quietly missing.
        """
        wanted = sorted(set(listing_ids))
        if not wanted:
            return {}
        statement, params = measure_query(
            wanted,
            filters,
            indexed_amenities=self._lookups.indexed_amenities,
            query_embedding=self._embed(semantic_query),
        )
        try:
            with self.read_transaction() as conn:
                rows = conn.execute(statement, params).fetchall()
        except psycopg.Error as exc:
            raise RetrievalError(
                f"could not measure {len(wanted)} listing(s) against {semantic_query!r}: {exc}"
            ) from exc
        names = tuple(filters.apart())
        measured = {
            int(listing_id): Measurement(
                distance, tuple(name for name, met in zip(names, each, strict=True) if not met)
            )
            for listing_id, distance, each in rows
        }
        gone = [listing_id for listing_id in wanted if listing_id not in measured]
        if gone:
            raise RetrievalError(
                f"{len(gone)} of the listings a search returned are gone or no longer have an "
                f"embedding (first: {gone[0]}); the data was reloaded under a running process, "
                f"so run the query again"
            )
        return measured

    def _embed(self, semantic_query: str) -> list[float]:
        if not semantic_query.strip():
            raise ValueError("semantic_query is blank; there is nothing to rank by")
        try:
            vectors = self._encoder.encode([semantic_query])
            (vector,) = check_vectors(vectors, expected=1, dims=self._settings.embedding_dims)
        except (RuntimeError, ValueError, TypeError, MemoryError, OSError) as exc:
            # EmbeddingError is a RuntimeError, so a vector that fails its
            # check lands here too, with the reason the check gave.
            raise RetrievalError(
                f"could not embed the semantic query {semantic_query!r}: {exc}"
            ) from exc
        return vector

    @property
    def _budget_s(self) -> float:
        """The longest anything may still take: what is left of the query, or all of it."""
        whole = self._settings.query_timeout_s
        return whole if self._remaining_s is None else min(whole, self._remaining_s())

    @property
    def _statement_timeout_ms(self) -> str:
        # Clamped as a float, before rounding: an infinite budget is a valid
        # setting, and `ceil(inf)` raises. Rounded up, so that rounding never
        # takes time away; the server times the statement on its own clock, and
        # can still cancel it a little early. Never 0, which Postgres reads as
        # no limit at all.
        budget_ms = min(float(_MAX_STATEMENT_TIMEOUT_MS), self._budget_s * 1000)
        return str(max(1, math.ceil(budget_ms)))

    def _connection(self) -> AbstractContextManager[Connection]:
        """A pooled connection, waited for no longer than the query has left."""
        if self._remaining_s is None:
            return self._pool.connection()
        wait_s = max(_MIN_CHECKOUT_S, min(self._pool.timeout, self._budget_s))
        return self._pool.connection(timeout=wait_s)

    def _run(self, plan: QueryPlan, *, ef_search: int, semantic_query: str) -> list[_BranchRows]:
        """Every branch, in order, on one connection and in one transaction."""
        results: list[_BranchRows] = []
        ready = False
        try:
            with self._connection() as conn, conn.transaction():
                conn.execute(_SET_ATTEMPT_LIMITS, (str(ef_search), self._statement_timeout_ms))
                conn.execute(_LOCK_LISTINGS)
                _require_brindle_index(
                    conn.execute(_BRINDLE_INDEX_STATE, (BRINDLE_INDEX,)).fetchone()
                )
                ready = True
                before = _scans(conn)
                with conn.cursor(row_factory=dict_row) as cursor:
                    for query in plan.queries:
                        if self._remaining_s is not None:
                            cursor.execute(_SET_STATEMENT_TIMEOUT, (self._statement_timeout_ms,))
                        started = time.perf_counter()
                        rows = _fetch_branch(cursor, query)
                        took = _elapsed_ms(started)
                        after = _scans(conn)
                        by_index = _answered_by_index(before, after)
                        results.append(_BranchRows(query, rows, took, by_index))
                        before = after
        except psycopg.Error as exc:
            total = len(plan.queries)
            if not ready:
                where = "before the first branch"
            elif len(results) < total:
                where = f"at branch {len(results) + 1} of {total}"
            else:
                where = "after every branch had run"
            raise RetrievalError(
                f"the search for {semantic_query!r} failed {where}; nothing from this "
                f"attempt is returned: {exc}"
            ) from exc
        return results

    def search_exact(
        self, filters: Filters, semantic_query: str, *, limit: int
    ) -> tuple[Candidate, ...]:
        """The true nearest `limit` listings matching `filters`, by scanning every row.

        What `search` finds, whichever method that is set to use. The reference the indexes
        are measured against, and what a person labelling relevance is shown.

        Raises:
            ValueError: if `semantic_query` is blank, or `limit` is below 1.
            RetrievalError: if the query cannot be embedded, the server would
                use an index, or the database fails or takes longer than the
                query's wall-clock budget.
        """
        return self._candidates(
            self._read_every_row(filters, self._embed(semantic_query), semantic_query, limit=limit)
        )

    def _check_every_row(
        self,
        found: tuple[Candidate, ...],
        filters: Filters,
        vector: Sequence[float],
        semantic_query: str,
        limit: int,
    ) -> tuple[Candidate, ...] | None:
        """The true closest, after the index `found` fewer than `limit`.

        ``None`` if the query's own time ran out first. What the index found is
        still worth handing on, as long as nobody calls it complete.
        """
        try:
            checked = self._candidates(
                self._read_every_row(filters, vector, semantic_query, limit=limit)
            )
        except RetrievalError as exc:
            held = self._remaining_s
            if exc.timed_out and held is not None and held() <= CLOCK_SLACK_S:
                return None
            raise
        # Below the limit this is every match, so it has to hold all the index found.
        # By id, because as many may have come as gone.
        gone = {candidate.id for candidate in found} - {candidate.id for candidate in checked}
        if gone and len(checked) < limit:
            raise RetrievalError(
                f"{len(gone)} of the {len(found)} listings the index found for "
                f"{semantic_query!r} were gone when every listing was checked; the data was "
                f"reloaded under a running process, so run the query again"
            )
        return checked

    def _read_every_row(
        self, filters: Filters, vector: Sequence[float], semantic_query: str, *, limit: int
    ) -> _BranchRows:
        """The closest of the listings that match, each of them compared.

        One statement, which no index answers: the plan is read first, and this raises if
        one is in it.
        """
        query = exact_query(
            filters,
            indexed_amenities=self._lookups.indexed_amenities,
            query_embedding=vector,
            limit=limit,
        )
        try:
            with self.read_transaction() as conn:
                conn.execute(_DISCOURAGE_INDEXES)
                _refuse_an_index(conn, query)
                # Reading the plan waits for a lock too, and what that took is gone.
                conn.execute(_SET_STATEMENT_TIMEOUT, (self._statement_timeout_ms,))
                with conn.cursor(row_factory=dict_row) as cursor:
                    started = time.perf_counter()
                    rows = _fetch_branch(cursor, query)
                    took = _elapsed_ms(started)
        except psycopg.Error as exc:
            raise RetrievalError(
                f"the search for {semantic_query!r} failed, and nothing is returned: {exc}"
            ) from exc
        return _BranchRows(query, rows, took, from_index=False)

    def _candidates(self, read: _BranchRows) -> tuple[Candidate, ...]:
        return tuple(_candidate(row, self._lookups) for row in read.rows)
