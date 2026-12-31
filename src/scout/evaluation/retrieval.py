"""The same filtered searches, run several ways: what each finds, and what it costs.

Every method gets a query's expected filters and reference phrase, never a parse of it, so
all of them search the same rows for the same vector under the same conditions, and no
model is called. Each is asked for its ten nearest listings.

This compares the project owner's own index with its rivals. `docs/EVALUATION.md` § 3 says
what could tilt it, and what was decided. In the code that comes to this:

- **An index is credited only with a search it served.** Every plan is read. A vector index
  is measured by itself, with Postgres steered away from any other plan, and once more with
  Postgres free to choose any plan it likes, under a name that says so.
- **Methods take turns,** in an order drawn afresh for every query, so that none gets the
  quiet minutes, or always follows the scan that emptied the processor's caches.
- **Listings at the same distance are equally right.** Two extensions round differently in
  the seventh digit, and neither one's rounding decides which ten are the true ones.
- **A timed search has to return what the checked one did,** or the run stops.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from typing import Any, Final

import numpy as np
from psycopg import sql
from psycopg.rows import dict_row

from scout.data.amenities import indexed_amenity_columns
from scout.data.index import (
    BRINDLE_INDEX,
    PGVECTOR_INDEX,
    PlanNode,
    pgvector_embedding,
    plan_key_columns,
    plan_nodes,
    table_schema,
)
from scout.data.measure import (
    Connection,
    LoadWatch,
    MeasurementError,
    OwnWork,
    describe_server,
    new_backend,
    read_backend_memory,
    read_build_records,
)
from scout.evaluation.labels import QueryLabels
from scout.evaluation.queries import EvalQuery
from scout.retrieval.filters import Filters
from scout.retrieval.query import (
    DEFAULT_SELECT_COLUMNS,
    RetrievalQuery,
    exact_query,
    filters_to_sql,
    where_clause,
)

#: How many listings every method is asked for, and scored on for recall.
TOP: Final = 10
#: How many of them are scored on the relevance labels.
FIRST: Final = 5
#: How far down the exact ranking is read. Past the tenth only to see which listings are
#: level with it, so it has to outlast the most listings that share one embedding.
TRUTH_DEPTH: Final = 50
#: Distances closer than this are the same distance, at single precision.
LEVEL: Final = 1e-6

#: Search effort. pgvector's default is the first, and the most it accepts is the last.
EF_SWEEP: Final = (40, 100, 200, 400, 1_000)

#: Where pgvector's iterative scan gives up, in both versions this has to compare.
SCAN_CAP: Final = 20_000

#: The date of each commit this has to compare, for the page. The image records Brindle's
#: commit and not pgvector's, which is the one its version's tag names.
BRINDLE_DATES: Final = {
    "025b1315f40a1384695d81ff846bfc8c104c5aea": "2026-09-17",
    "bc83d275351216d86b55a592ac7d4806a51871b4": "2026-12-28",
}
PGVECTOR_RELEASES: Final = {
    "0.8.0": ("2627c5ff775ae6d7aef0c430121ccf857842d2f2", "2024-10-30"),
    "1.0.0": ("5ffa949c3f286ec8fe3b37ec4c17dd24d2522afc", "2026-12-08"),
}

_SEED: Final = 20_261_230
_EXIT_S: Final = 0.02
_LOCK_TIMEOUT: Final = "5s"


# ---------------------------------------------------------------- the methods --


@dataclass(frozen=True, slots=True)
class Method:
    """One way of answering a filtered search."""

    name: str
    #: The vector index its order comes from. None for one that compares every match, and
    #: so finds all there is to find.
    index: str | None = None
    settings: dict[str, str] = field(default_factory=dict)
    #: Whether it runs where the filter columns have ordinary indexes too
    #: (`filter_indexes`).
    ordinary: bool = False


# Costs and not bans, so the plan is read all the same.
_STEERED: Final = {"enable_seqscan": "off", "enable_sort": "off", "enable_bitmapscan": "off"}
_NO_VECTOR_INDEX: Final = {"enable_indexscan": "off", "enable_indexonlyscan": "off"}
_AFTERWARDS: Final = {"hnsw.iterative_scan": "off"}
_ITERATIVE: Final = {"hnsw.iterative_scan": "relaxed_order"}

BRINDLE: Final = Method("Brindle", BRINDLE_INDEX, _STEERED)
AFTERWARDS: Final = Method("pgvector, filtered afterwards", PGVECTOR_INDEX, _STEERED | _AFTERWARDS)
ITERATIVE: Final = Method("pgvector, iterative scan", PGVECTOR_INDEX, _STEERED | _ITERATIVE)
#: An iterative scan gives up after `SCAN_CAP` rows, or once it has used `work_mem`, unless
#: told otherwise. Raising both is pgvector's own answer to a filter that few rows pass. These
#: are the most it accepts, and the number of listings bounds what it can really use.
UNCAPPED: Final = Method(
    "pgvector, iterative, no cap",
    PGVECTOR_INDEX,
    ITERATIVE.settings
    | {"hnsw.max_scan_tuples": str(2**31 - 1), "hnsw.scan_mem_multiplier": "1000"},
)
EXACT: Final = Method("Exact scan", settings=_NO_VECTOR_INDEX | {"enable_bitmapscan": "off"})
#: pgvector's own first advice for a filtered search ("A good place to start is creating an
#: index on the filter column"), and what a PostgreSQL user would try.
FILTERS_INDEXED: Final = Method(
    "Exact scan, filters indexed", settings=_NO_VECTOR_INDEX, ordinary=True
)
#: What somebody who follows that advice gets: Postgres weighs the vector index against the
#: ordinary ones and a full scan, for each search.
BRINDLE_FREE: Final = Method("Brindle, any plan", BRINDLE_INDEX, ordinary=True)
ITERATIVE_FREE: Final = Method(
    "pgvector iterative, any plan", PGVECTOR_INDEX, _ITERATIVE, ordinary=True
)
#: What Scout sends for a search of ten when it is told to search with Brindle's index, as it
#: always did until both published runs had been made. Otherwise it sends `EXACT`.
BRINDLE_CHECKED: Final = Method("Brindle, then exact if short", BRINDLE_INDEX)

#: The ones whose search effort is `ef_search`, and nothing else.
SWEPT: Final = (BRINDLE, AFTERWARDS, ITERATIVE)
ALONE: Final = (*SWEPT, UNCAPPED)
METHODS: Final = (*ALONE, EXACT, FILTERS_INDEXED, BRINDLE_FREE, ITERATIVE_FREE, BRINDLE_CHECKED)


@dataclass(frozen=True, slots=True)
class Search:
    """One query as one method runs it."""

    method: Method
    queries: tuple[RetrievalQuery, ...]
    #: What `BRINDLE_CHECKED` runs instead when `queries` come to fewer than `TOP` listings.
    if_short: tuple[RetrievalQuery, ...] = ()


def filter_columns() -> tuple[str, ...]:
    """Every column in the Brindle index beside the vector."""
    return plan_key_columns(indexed_amenity_columns())[1:]


def pgvector_query(
    filters: Filters, vector: Sequence[float], *, indexed_amenities: Mapping[str, str]
) -> RetrievalQuery:
    """The search as somebody using pgvector would write it: one statement.

    Its conditions are the ones Scout's own statements carry. "Either of two areas" stays
    one `= ANY`. pgvector tests it on the rows it has found, whatever its shape. So filtering
    afterwards, a statement for each area would walk the same graph twice for the same rows.

    The distance it hands back is the one it orders by. Postgres works that out for every
    row a plan returns whether it is asked for or not, so any other would be extra work.
    """
    where = where_clause(filters, indexed_amenities=indexed_amenities)
    distance = sql.SQL("{} <=> %s::real[]::vector({})").format(
        pgvector_embedding(len(vector)), sql.Literal(len(vector))
    )
    statement = sql.SQL(
        "SELECT {columns}, {distance} AS distance FROM listings WHERE {where} "
        "ORDER BY {distance} LIMIT %s"
    ).format(
        columns=sql.SQL(", ").join(map(sql.Identifier, DEFAULT_SELECT_COLUMNS)),
        distance=distance,
        where=where.clause or sql.SQL("true"),
    )
    return RetrievalQuery(
        statement=statement,
        params=(list(vector), *where.params, list(vector), TOP),
        branch={},
        post_filter_columns=filter_columns(),
    )


def compose(
    filters: Filters,
    vector: Sequence[float],
    *,
    indexed_amenities: Mapping[str, str],
    fanout_cap: int,
) -> dict[str, Search]:
    """One query's search by every method, by the method's name."""
    brindle = filters_to_sql(
        filters,
        indexed_amenities=indexed_amenities,
        query_embedding=vector,
        limit=TOP,
        fanout_cap=fanout_cap,
    ).queries
    exact = exact_query(
        filters, indexed_amenities=indexed_amenities, query_embedding=vector, limit=TOP
    )
    pgvector = pgvector_query(filters, vector, indexed_amenities=indexed_amenities)
    queries = {None: (exact,), BRINDLE_INDEX: brindle, PGVECTOR_INDEX: (pgvector,)}
    searches = {method.name: Search(method, queries[method.index]) for method in METHODS}
    searches[BRINDLE_CHECKED.name] = Search(BRINDLE_CHECKED, brindle, if_short=(exact,))
    return searches


# ------------------------------------------------------------------- scoring --


@dataclass(frozen=True, slots=True)
class Found:
    """One listing in a ranking, by Airbnb's id."""

    listing: int
    distance: float


def recall(returned: Sequence[int], truth: Sequence[Found], *, k: int = TOP) -> float:
    """The share of the true `k` nearest that `returned` holds, or of all there are if fewer.

    `truth` is the exact ranking, read past the `k`-th. Listings level with the `k`-th
    share the places the closer ones leave: any of them fills one.

    Raises:
        ValueError: if nothing matches, because then there is nothing to find.
    """
    if not truth:
        raise ValueError("no listing matches, so recall means nothing")
    wanted = min(k, len(truth))
    edge = truth[wanted - 1].distance
    closer = {found.listing for found in truth if found.distance < edge - LEVEL}
    level = {found.listing for found in truth if abs(found.distance - edge) <= LEVEL}
    got = set(returned[:k])
    return (len(got & closer) + min(wanted - len(closer), len(got & level))) / wanted


def judged(returned: Sequence[int], labels: QueryLabels) -> tuple[int, int]:
    """How many of the first `FIRST` were judged good answers, and how many nobody judged."""
    first = returned[:FIRST]
    relevant = sum(listing in labels.relevant for listing in first)
    return relevant, sum(listing not in labels.judged for listing in first)


@dataclass(frozen=True, slots=True)
class Case:
    """One query of the eval set, with everything it is searched for and scored by."""

    query: EvalQuery
    filters: Filters
    vector: Sequence[float]
    #: How many listings its filters match, counted exactly.
    matches: int
    #: The exact ranking, `TRUTH_DEPTH` deep.
    truth: Sequence[Found]
    labels: QueryLabels

    def __post_init__(self) -> None:
        """Refuse a truth that ends before the listings level with the tenth do.

        One that nobody read would then count as a miss for whichever index returned it.
        """
        if len(self.truth) == TRUTH_DEPTH and (
            self.truth[-1].distance - self.truth[TOP - 1].distance <= LEVEL
        ):
            raise MeasurementError(
                f"more than {TRUTH_DEPTH - TOP} listings are as near as the tenth for "
                f"{self.query.slug}, so which ten are the true ones is not known"
            )


@dataclass(slots=True)
class Run:
    """One method on one query at one `ef_search`. Counts and times: no listing is named."""

    returned: int
    recall: float
    #: Of the first five, how many were judged good answers, and how many nobody judged.
    relevant: int
    unjudged: int
    #: How Postgres answered, if not from the index the method is named for.
    other_plan: str | None
    #: Whether Postgres answers from an index when nothing steers it: the method's own, or
    #: any for a method without one.
    chosen: bool
    #: The most processes it put on a statement beside the connection's own.
    workers: int
    warm_ms: list[float] = field(default_factory=list)
    cold_ms: list[float] = field(default_factory=list)
    #: Private memory of a connection that has run this one search.
    connection_bytes: list[int] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Scored:
    """One query, and how every method did on it, by name and then by `ef_search`."""

    slug: str
    kinds: tuple[str, ...]
    matches: int
    #: "person" or "claude".
    judged_by: str
    #: Listings judged good answers, which bounds what any method can score.
    relevant: int
    #: Whether it asks for any of several areas or kinds, which Brindle gets as several
    #: statements and pgvector as one.
    either_or: bool
    #: Whether it gives a length of stay, part of which no index holds.
    has_stay: bool
    #: Whether it filters at all. One that does not only says how each index ranks.
    filtered: bool
    runs: dict[str, dict[int, Run]]


# ------------------------------------------------------------------- running --


@contextmanager
def _set_for(conn: Connection, method: Method, ef_search: int) -> Iterator[None]:
    """The method's settings, for this block alone. Both indexes search equally hard."""
    # psycopg sends a statement in another way from its fifth repeat, which one method would
    # reach before another.
    conn.prepare_threshold = None
    settings = {
        # The plan that was read is then the plan that runs, however often it repeats.
        "plan_cache_mode": "force_custom_plan",
        # Postgres compiles a plan it thinks dear, and an index it was steered to looks
        # dear. That adds time to pgvector's side only, for plans Postgres would not choose.
        "jit": "off",
        "brindle.ef_search": str(ef_search),
        "hnsw.ef_search": str(ef_search),
        # Said for every method, because pgvector 1.0 changed the first of these defaults.
        "hnsw.iterative_scan": "off",
        "hnsw.max_scan_tuples": str(SCAN_CAP),
        "hnsw.scan_mem_multiplier": "1",
        **method.settings,
    }
    each = [
        sql.SQL("set_config({}, {}, true)").format(sql.Literal(name), sql.Literal(value))
        for name, value in settings.items()
    ]
    # Rolled back, because a setting made inside another transaction outlives a commit. It
    # would steer the next method there too.
    with conn.transaction(force_rollback=True):
        conn.execute(sql.SQL("SELECT {}").format(sql.SQL(", ").join(each)))
        yield


@dataclass(frozen=True, slots=True)
class Answer:
    """What a search returned, nearest first, and the time it took."""

    found: list[Found]
    #: From sending each statement to its last row, added up over the statements.
    ms: float
    #: Whether `Search.if_short` ran.
    fell_back: bool = False

    @property
    def listings(self) -> list[int]:
        return [found.listing for found in self.found]

    def same_as(self, other: Answer) -> bool:
        """Whether both hold as many listings, as near. Not which: an index method says
        nothing of the order of two at one distance, and a parallel scan may change it."""
        pairs = zip(self.found, other.found, strict=False)
        near = all(abs(one.distance - two.distance) <= LEVEL for one, two in pairs)
        return near and len(self.found) == len(other.found)


def run_search(conn: Connection, search: Search, *, ef_search: int) -> Answer:
    """Send the search's statements one after another, and merge what they return."""
    rows: dict[int, dict[str, Any]] = {}
    seconds = 0.0
    with _set_for(conn, search.method, ef_search), conn.cursor(row_factory=dict_row) as cursor:
        for query in search.queries:
            started = time.perf_counter()
            cursor.execute(query.statement, query.params)
            fetched = cursor.fetchall()
            seconds += time.perf_counter() - started
            rows |= {row["id"]: row for row in fetched}
    if search.if_short and len(rows) < TOP:
        exact = run_search(conn, Search(EXACT, search.if_short), ef_search=ef_search)
        return Answer(exact.found, seconds * 1000 + exact.ms, fell_back=True)
    nearest = sorted(rows.values(), key=lambda row: (row["distance"], row["id"]))[:TOP]
    return Answer([Found(r["source_listing_id"], r["distance"]) for r in nearest], seconds * 1000)


def other_plan(method: Method, plan: PlanNode) -> str | None:
    """How Postgres answered, if its order is not from where the method claims; else None.

    A vector index has to give the order itself. The exact methods may not take theirs from
    either one.
    """
    used = {str(node["Index Name"]): node for node in plan_nodes(plan) if "Index Name" in node}
    if method.index is None:
        wrong = sorted(used.keys() & {BRINDLE_INDEX, PGVECTOR_INDEX})
        return f"used {', '.join(wrong)}" if wrong else None
    if "Order By" in used.get(method.index, {}):
        return None
    return f"used {', '.join(sorted(used))}" if used else "read every listing"


def late_filters(query: RetrievalQuery, plan: PlanNode) -> list[str]:
    """The conditions Brindle's index should have tested itself, and that were tested after it."""
    after = " ".join(
        str(node.get("Filter", ""))
        for node in plan_nodes(plan)
        if node.get("Index Name") == BRINDLE_INDEX
    )
    tested = set(re.findall(r"\w+", after)) & set(filter_columns())
    return sorted(tested - set(query.post_filter_columns))


def check_search(
    conn: Connection, search: Search, case: Case, *, ef_search: int
) -> tuple[Answer, Run]:
    """Run the search once untimed, score it, and read the plan of every statement it ran.

    Raises:
        MeasurementError: if an exact method did not find the exact answer, since the others
            are measured against it, or if Brindle did not test its filter in the index,
            since that is what it is here to show.
    """
    method = search.method
    answer = run_search(conn, search, ef_search=ef_search)
    plans = _plans(conn, method, search.queries, ef_search)
    other = _first_other(method, plans)
    if method.index is None and (
        other or answer.listings != [found.listing for found in case.truth[:TOP]]
    ):
        raise MeasurementError(
            f"{method.name} {other or 'did not find what exact search ranks first'} for "
            f"{case.query.slug}, so there is nothing to measure the others against"
        )
    late = {
        column
        for query, plan in zip(search.queries, plans, strict=True)
        for column in late_filters(query, plan)
    }
    if late:
        raise MeasurementError(
            f"{method.name} tested {', '.join(sorted(late))} after the scan for "
            f"{case.query.slug}, which its index should have done. Run `scout data index`"
        )
    settings = {name: to for name, to in method.settings.items() if name not in _STEERED}
    unsteered = _plans(conn, replace(method, settings=settings), search.queries, ef_search)
    if answer.fell_back:
        plans += _plans(conn, EXACT, search.if_short, ef_search)
    nodes = [node for plan in plans for node in plan_nodes(plan)]
    relevant, unjudged = judged(answer.listings, case.labels)
    return answer, Run(
        returned=len(answer.found),
        recall=recall(answer.listings, case.truth),
        relevant=relevant,
        unjudged=unjudged,
        other_plan=other,
        chosen=(
            _first_other(method, unsteered) is None
            if method.index
            else any("Index Name" in node for node in nodes)
        ),
        workers=max(int(node.get("Workers Planned", 0)) for node in nodes),
    )


def _plans(
    conn: Connection, method: Method, queries: Sequence[RetrievalQuery], ef_search: int
) -> list[PlanNode]:
    explain = sql.SQL("EXPLAIN (COSTS OFF, FORMAT JSON) {}")
    with _set_for(conn, method, ef_search):
        return [
            document[0]["Plan"]
            for query in queries
            for (document,) in conn.execute(explain.format(query.statement), query.params)
        ]


def _first_other(method: Method, plans: Sequence[PlanNode]) -> str | None:
    return next(filter(None, map(partial(other_plan, method), plans)), None)


@contextmanager
def filter_indexes(conn: Connection) -> Iterator[int]:
    """An ordinary index on each filter column Brindle has, until this block ends.

    Yields the bytes they take together.

    They are built in a transaction that is rolled back, so no other connection ever sees
    them and they are gone afterwards. Postgres's row estimate for `listings` stays refreshed,
    which it does outside the transaction. Writers to it wait meanwhile; readers do not.
    One for each column, and the same columns, so that nobody chose them to suit the queries.
    """
    table = sql.Identifier(table_schema(conn), "listings")

    def size() -> int:
        row = conn.execute("SELECT pg_indexes_size(%s)", (table.as_string(conn),)).fetchone()
        return int(row[0]) if row else 0

    before = size()
    with conn.transaction(force_rollback=True):
        conn.execute("SET TRANSACTION READ WRITE")
        conn.execute("SELECT set_config('lock_timeout', %s, true)", (_LOCK_TIMEOUT,))
        for column in filter_columns():
            conn.execute(sql.SQL("CREATE INDEX ON {} ({})").format(table, sql.Identifier(column)))
        yield size() - before


def read_builds(conn: Connection) -> dict[str, Any]:
    """The record of each index's build, if both hold the listings that are loaded.

    Raises:
        MeasurementError: if an index is missing, or was built over other rows.
    """
    builds = read_build_records(conn)
    if PGVECTOR_INDEX not in builds:
        raise MeasurementError(f"there is no {PGVECTOR_INDEX}: run `scout data index` first")
    counted = conn.execute(
        "SELECT count(*), count(embedding), (SELECT listing_count FROM data_snapshot) FROM listings"
    ).fetchone()
    held = [builds[name].rows_indexed for name in (BRINDLE_INDEX, PGVECTOR_INDEX)]
    if counted is None or {*counted, *held} != {counted[0]}:
        raise MeasurementError(
            f"the listings, those with an embedding, and those the snapshot had number "
            f"{counted}, and the indexes were built over {held}. Run `scout data embed` and "
            "`scout data index`, so that all of them agree"
        )
    return {name: asdict(build) for name, build in builds.items()}


def read_versions(manifest: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Each extension's version, commit and date, from what the server says of itself."""
    commit, versions = manifest["brindle_commit"], manifest["extensions"]
    unknown = "not recorded"
    tagged, released = PGVECTOR_RELEASES.get(versions["vector"], (unknown, unknown))
    return {
        "Brindle": {
            "version": versions["brindle"],
            "commit": commit,
            "date": BRINDLE_DATES.get(commit, unknown),
        },
        "pgvector": {"version": versions["vector"], "commit": tagged, "date": released},
    }


def read_storage(conn: Connection) -> dict[str, Any]:
    """Where the table keeps its vectors. An exact scan reads each one it compares from
    there, and both vector indexes hold copies of their own."""
    row = conn.execute(
        "SELECT (SELECT attstorage::text FROM pg_attribute "
        "        WHERE attrelid = c.oid AND attname = 'embedding'), "
        "pg_relation_size(c.oid), pg_relation_size(nullif(c.reltoastrelid, 0)), "
        "(SELECT count(pg_column_toast_chunk_id(embedding)) FROM listings) "
        "FROM pg_class c WHERE c.oid = to_regclass('listings')"
    ).fetchone()
    if row is None:
        raise MeasurementError("there is no listings table")
    return dict(
        zip(("attstorage", "table_bytes", "outside_bytes", "outside_rows"), row, strict=True)
    )


# ----------------------------------------------------------------- the whole run --


def turns(
    rng: np.random.Generator, queries: int, points: Sequence[tuple[str, int]]
) -> Iterator[tuple[int, str, int]]:
    """Every query by every method once: the queries in a new order, and so each one's methods."""
    for at in rng.permutation(queries):
        for which in rng.permutation(len(points)):
            yield int(at), *points[which]


def measure_retrieval(
    database_url: str,
    cases: Sequence[Case],
    *,
    indexed_amenities: Mapping[str, str],
    ef_search: int,
    fanout_cap: int,
    cold_rounds: int,
    warm_rounds: int,
    max_busy_cores: float,
    on_stage: Callable[[str], None],
) -> tuple[dict[str, Any], list[Scored]]:
    """Every method on every case: the run's manifest, and what each did.

    Raises:
        MeasurementError: if the machine is busy, an index does not match the listings, an
            exact method did not find the exact answer, Postgres ignored the ordinary
            indexes, or a search changed its answer.
    """
    warm = [(method.name, ef_search) for method in METHODS]
    warm += [(m.name, effort) for m in SWEPT for effort in EF_SWEEP if effort != ef_search]
    # The ordinary indexes exist in one connection's transaction, so no new one has them.
    ordinary = {method.name for method in METHODS if method.ordinary}
    cold = [(method.name, ef_search) for method in METHODS if not method.ordinary]
    rng = np.random.default_rng(_SEED)
    searches = [
        compose(
            case.filters, case.vector, indexed_amenities=indexed_amenities, fanout_cap=fanout_cap
        )
        for case in cases
    ]
    answers: dict[tuple[int, str, int], Answer] = {}
    scored = [_unscored(case) for case in cases]

    def timed(conn: Connection, own: OwnWork, at: int, name: str, effort: int) -> tuple[Run, float]:
        run = scored[at].runs[name][effort]
        answer = run_search(conn, searches[at][name], ef_search=effort)
        if not answer.same_as(answers[at, name, effort]):
            raise MeasurementError(
                f"{name} gave another answer to {cases[at].query.slug} than when its plan was "
                "read; the data or an index changed during the run"
            )
        own.extra_core_s += run.workers * answer.ms / 1000
        return run, answer.ms

    with new_backend(database_url) as watching, new_backend(database_url) as shared:
        manifest = {
            "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
            **describe_server(watching),
            "builds": read_builds(watching),
            "vector_storage": read_storage(watching),
        }
        manifest["versions"] = read_versions(manifest)
        watch = LoadWatch(watching, limit_cores=max_busy_cores)
        # Each round is watched as well. This saves the minute of reading plans before them.
        watch.check("at the start")
        on_stage("building ordinary indexes on the filter columns, to be rolled back")
        with new_backend(database_url) as apart, filter_indexes(apart) as size:
            manifest["ordinary_indexes"] = {"number": len(filter_columns()), "size_bytes": size}

            def connection(name: str) -> Connection:
                return apart if name in ordinary else shared

            on_stage(f"reading the plans of {len(warm)} searches for each of {len(cases)} queries")
            for at, case in enumerate(cases):
                for name, effort in warm:
                    answers[at, name, effort], run = check_search(
                        connection(name), searches[at][name], case, ef_search=effort
                    )
                    scored[at].runs.setdefault(name, {})[effort] = run
            if not any(query.runs[FILTERS_INDEXED.name][ef_search].chosen for query in scored):
                raise MeasurementError(
                    "Postgres used none of the ordinary indexes on the filters for any search, so "
                    "the methods named for them would be measured without them. It ignores a new "
                    "index while older versions of the rows are still in use: run again later"
                )
            for number in range(1, cold_rounds + 1):
                on_stage(f"cold, round {number} of {cold_rounds}: a new connection each time")
                with watch.during(f"cold (round {number})") as own:
                    for turn in turns(rng, len(cases), cold):
                        with new_backend(database_url) as conn:
                            run, ms = timed(conn, own, *turn)
                            run.cold_ms.append(ms)
                            run.connection_bytes.append(read_backend_memory(conn).private)
                        # The server's process for it takes a moment to go, and beside the
                        # next one it would read as other work.
                        time.sleep(_EXIT_S)
            for number in range(1, warm_rounds + 1):
                on_stage(f"warm, round {number} of {warm_rounds}")
                with watch.during(f"warm (round {number})") as own:
                    for at, name, effort in turns(rng, len(cases), warm):
                        run, ms = timed(connection(name), own, at, name, effort)
                        run.warm_ms.append(ms)
    manifest["other_work_cores"] = {
        "between_phases": watch.idle,
        "during_at_least": watch.busy_at_least,
    }
    return manifest, scored


def _unscored(case: Case) -> Scored:
    asked = case.filters
    several = (asked.neighbourhood_ids, asked.room_type_ids, asked.property_type_ids)
    return Scored(
        slug=case.query.slug,
        kinds=case.query.kinds,
        matches=case.matches,
        judged_by="person" if case.labels.judged_by("person") else "claude",
        relevant=len(case.labels.relevant),
        either_or=any(len(ids) > 1 for ids in several),
        has_stay=asked.stay_nights is not None,
        filtered=not asked.is_empty(),
        runs={},
    )
