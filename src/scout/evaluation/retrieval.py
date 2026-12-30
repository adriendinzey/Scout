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

_SEED: Final = 20_261_230
_EXIT_S: Final = 0.02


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
#: An iterative scan gives up after 20,000 rows unless told otherwise, and raising that is
#: pgvector's own answer to a filter that few rows pass.
UNCAPPED: Final = Method(
    "pgvector, iterative, no row cap",
    PGVECTOR_INDEX,
    ITERATIVE.settings | {"hnsw.max_scan_tuples": str(2**31 - 1)},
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
AFTERWARDS_FREE: Final = Method(
    "pgvector afterwards, any plan", PGVECTOR_INDEX, _AFTERWARDS, ordinary=True
)
ITERATIVE_FREE: Final = Method(
    "pgvector iterative, any plan", PGVECTOR_INDEX, _ITERATIVE, ordinary=True
)
#: What a person using Scout gets, in the database as Scout sets it up.
SCOUT: Final = Method("Brindle, then exact if short", BRINDLE_INDEX)

ALONE: Final = (BRINDLE, AFTERWARDS, ITERATIVE)
#: The page's groups, by what it calls them.
GROUPS: Final[Mapping[str, tuple[Method, ...]]] = {
    "Each vector index by itself": ALONE,
    "No vector index": (EXACT, FILTERS_INDEXED),
    "Postgres choosing, with the filters indexed as well": (
        BRINDLE_FREE,
        AFTERWARDS_FREE,
        ITERATIVE_FREE,
    ),
    "What Scout runs": (SCOUT,),
}
METHODS: Final = tuple(method for group in GROUPS.values() for method in group)


@dataclass(frozen=True, slots=True)
class Search:
    """One query as one method runs it."""

    method: Method
    queries: tuple[RetrievalQuery, ...]
    #: What Scout runs instead when `queries` come to fewer than `TOP` listings.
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

    The distance it hands back is Brindle's, from the column as it is stored. Converting
    ten vectors to pgvector's type just to print a distance would be time added to pgvector
    alone.
    """
    where = where_clause(filters, indexed_amenities=indexed_amenities)
    statement = sql.SQL(
        "SELECT {columns}, embedding <=> %s::real[]::brindle_vector AS distance "
        "FROM listings WHERE {where} ORDER BY {embedding} <=> %s::real[]::vector({dims}) LIMIT %s"
    ).format(
        columns=sql.SQL(", ").join(map(sql.Identifier, DEFAULT_SELECT_COLUMNS)),
        where=where.clause or sql.SQL("true"),
        embedding=pgvector_embedding(len(vector)),
        dims=sql.Literal(len(vector)),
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
    searches = {
        method.name: Search(method, queries[method.index]) for method in (*METHODS, UNCAPPED)
    }
    searches[SCOUT.name] = Search(SCOUT, brindle, if_short=(exact,))
    return searches


# ------------------------------------------------------------------- scoring --


@dataclass(frozen=True, slots=True)
class Found:
    """One listing of the exact ranking."""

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
    #: The most processes it would put on a statement beside the connection's own.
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


def run_search(conn: Connection, search: Search, *, ef_search: int) -> tuple[list[int], float]:
    """The listings found, nearest first by Airbnb's id, and the milliseconds it took.

    Timed from sending each statement to its last row, added up over the statements.
    """
    found: dict[int, tuple[float, int]] = {}
    seconds = 0.0
    with _set_for(conn, search.method, ef_search), conn.cursor(row_factory=dict_row) as cursor:
        for query in search.queries:
            started = time.perf_counter()
            cursor.execute(query.statement, query.params)
            rows = cursor.fetchall()
            seconds += time.perf_counter() - started
            found |= {r["source_listing_id"]: (r["distance"], r["id"]) for r in rows}
    nearest = sorted(found, key=found.__getitem__)[:TOP]
    if search.if_short and len(nearest) < TOP:
        nearest, more_ms = run_search(conn, Search(EXACT, search.if_short), ef_search=ef_search)
        return nearest, seconds * 1000 + more_ms
    return nearest, seconds * 1000


def other_plan(method: Method, query: RetrievalQuery, plan: PlanNode) -> str | None:
    """How Postgres answered, if not in the way the method claims; None if it did.

    A vector index has to give the order itself, and Brindle's has to test every condition
    Scout expects it to. The exact methods may not take their order from either.
    """
    used = {str(node["Index Name"]): node for node in plan_nodes(plan) if "Index Name" in node}
    if method.index is None:
        wrong = sorted(used.keys() & {BRINDLE_INDEX, PGVECTOR_INDEX})
        return f"used {', '.join(wrong)}" if wrong else None
    scan = used.get(method.index)
    if scan is None or "Order By" not in scan:
        return f"used {', '.join(sorted(used))}" if used else "read every listing"
    tested_after = set(re.findall(r"\w+", str(scan.get("Filter", "")))) & set(filter_columns())
    late = sorted(tested_after - set(query.post_filter_columns))
    return f"tested {', '.join(late)} after the scan" if late else None


def check_search(
    conn: Connection, search: Search, case: Case, *, ef_search: int
) -> tuple[list[int], Run]:
    """Run the search once untimed, score it, and read the plan of every statement in it.

    Raises:
        MeasurementError: if an exact method did not find the exact answer. They are the
            yardstick as well, so they may not be off by one listing.
    """
    listings, _ = run_search(conn, search, ef_search=ef_search)
    method = search.method
    plans = _plans(conn, method, (*search.queries, *search.if_short), ef_search)
    other = _first_other(plans, search)
    if method.index is None and (other or listings != [f.listing for f in case.truth[:TOP]]):
        raise MeasurementError(
            f"{method.name} {other or 'did not find what exact search ranks first'} for "
            f"{case.query.slug}, so there is nothing to measure the others against"
        )
    nodes = [node for plan in plans for node in plan_nodes(plan)]
    settings = {name: to for name, to in method.settings.items() if name not in _STEERED}
    unsteered = _plans(conn, replace(method, settings=settings), search.queries, ef_search)
    relevant, unjudged = judged(listings, case.labels)
    return listings, Run(
        returned=len(listings),
        recall=recall(listings, case.truth),
        relevant=relevant,
        unjudged=unjudged,
        other_plan=other,
        chosen=(
            _first_other(unsteered, search) is None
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


def _first_other(plans: Sequence[PlanNode], search: Search) -> str | None:
    """The first of the search's plans that is not what its method claims."""
    others = map(partial(other_plan, search.method), search.queries, plans)
    return next(filter(None, others), None)


@contextmanager
def filter_indexes(conn: Connection) -> Iterator[int]:
    """An ordinary index on each filter column Brindle has, until this block ends.

    Yields the bytes they take together.

    They are built in a transaction that is rolled back, so no other connection ever sees
    them and they are gone afterwards. Writers to `listings` wait meanwhile; readers do not.
    One for each column, and the same columns, so that nobody chose them to suit the queries.
    """
    table = sql.Identifier(table_schema(conn), "listings")

    def size() -> int:
        row = conn.execute("SELECT pg_indexes_size(%s)", (table.as_string(conn),)).fetchone()
        return int(row[0]) if row else 0

    before = size()
    with conn.transaction(force_rollback=True):
        conn.execute("SET TRANSACTION READ WRITE")
        conn.execute("SELECT set_config('lock_timeout', '5s', true)")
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
            exact method did not find the exact answer, or a search changed its answer.
    """
    warm = [(method.name, ef_search) for method in (*METHODS, UNCAPPED)]
    warm += [(m.name, effort) for m in ALONE for effort in EF_SWEEP if effort != ef_search]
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
    answers: dict[tuple[int, str, int], list[int]] = {}
    scored = [_unscored(case) for case in cases]

    def timed(conn: Connection, own: OwnWork, at: int, name: str, effort: int) -> tuple[Run, float]:
        run = scored[at].runs[name][effort]
        listings, ms = run_search(conn, searches[at][name], ef_search=effort)
        if listings != answers[at, name, effort]:
            raise MeasurementError(
                f"{name} gave another answer to {cases[at].query.slug} than when its plan was "
                "read; the data or an index changed during the run"
            )
        own.extra_core_s += run.workers * ms / 1000
        return run, ms

    with new_backend(database_url) as watching, new_backend(database_url) as shared:
        manifest = {
            "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
            **describe_server(watching),
            "builds": read_builds(watching),
        }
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
        runs={},
    )
