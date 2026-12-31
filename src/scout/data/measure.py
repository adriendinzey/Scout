"""What the Brindle index costs to query: cold and warm latency, and memory per backend.

A Brindle scan walks a decoded copy of the whole index that belongs to one
backend. The first scan on a connection decodes it; later scans reuse it. So
there are two latencies, not one, and every connection holds its own copy. This
module measures both, and how large that copy is.

**Every sample carries proof of which kind it was.** Timing alone cannot say
whether a "cold" query was cold: a pool may have handed back a used connection.
PostgreSQL counts the index pages each statement reads, and a decode reads all
of them where a cached scan reads only the metapage. A cold sample that did not
decode, or a warm one that did, raises instead of being averaged in.

**Memory is two numbers, because they answer different questions.**

- *Private memory* is `RssAnon` plus `VmSwap` from the backend's own
  `/proc/self/status`: what one more connection costs the machine. Total RSS
  would be wrong here. It also counts the shared-buffer pages the decode read,
  which exist once for the whole server. `pg_backend_memory_contexts` would be
  wrong the other way: it sees only PostgreSQL's allocator, and Brindle's cache
  lives in Rust's heap.
- *The size Brindle counts against `brindle.cache_max_mb`* decides whether the
  copy is kept at all. It is found by lowering the setting until a second query
  has to decode again.

Everything is read from the database server, `/proc` included, so the machine
described is the one the numbers came from even if the client runs elsewhere.
Reading `/proc` takes a superuser or `pg_read_server_files`, which the Compose
database's user has. Nothing here writes: every connection is read-only.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import psycopg
from psycopg import sql
from psycopg.rows import TupleRow, dict_row

from scout.data.index import BRINDLE_INDEX, PlanNode, plan_nodes

Connection = psycopg.Connection[TupleRow]

APPLICATION_NAME: Final = "scout-measure"

#: The largest value Brindle accepts for `brindle.cache_max_mb`.
MAX_CACHE_MB: Final = 65_536

#: How long the machine is watched for other work, each time it is checked.
QUIET_WINDOW_S: Final = 2.0


class MeasurementError(RuntimeError):
    """A number could not be measured, or would not mean what it claims to."""


# ------------------------------------------------------------- pure logic --


@dataclass(frozen=True, slots=True)
class Probe:
    """One ranked search to time, under the name of its filter set."""

    filters: str
    statement: sql.Composed
    params: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class Sample:
    """One timed search, and how many index pages it read."""

    filters: str
    latency_ms: float
    index_pages: int
    #: Of those, the pages shared buffers did not hold. They came from the
    #: operating system or the disk, which is a cost of the server's state
    #: rather than of the connection's.
    unbuffered_pages: int
    rows: int


@dataclass(frozen=True, slots=True)
class Latency:
    """A set of samples, summarized. Milliseconds."""

    samples: int
    p50: float
    p95: float
    minimum: float
    maximum: float


@dataclass(frozen=True, slots=True)
class BackendMemory:
    """One backend's memory, in bytes, as `/proc/self/status` reports it."""

    #: Belongs to this backend alone, whether in memory or swapped out.
    private: int
    #: Shared-buffer pages this backend has touched. One copy serves them all.
    shared: int
    #: What `pg_backend_memory_contexts` adds up to. Kept to show what it misses.
    contexts: int


@dataclass(frozen=True, slots=True)
class MemoryRun:
    """One backend's memory before its first search, after it, and after many."""

    before: BackendMemory
    after_first: BackendMemory
    after_many: BackendMemory


@dataclass(frozen=True, slots=True)
class BuildRecord:
    """The build that made a live index, and how its time compares with earlier ones."""

    index_name: str
    access_method: str
    key_columns: int
    m: int
    ef_construction: int
    dims: int
    parallel_workers: int
    maintenance_work_mem: str
    extension_version: str
    rows_indexed: int
    size_bytes: int
    build_seconds: float
    #: Every recorded build of this index with the same parameters and row count.
    builds: int
    fastest_seconds: float
    slowest_seconds: float


@dataclass(frozen=True, slots=True)
class PoolCeiling:
    """The most pooled connections the database server has room for, and why."""

    budget_bytes: int
    by_memory: int
    by_cpu: int

    @property
    def connections(self) -> int:
        return min(self.by_memory, self.by_cpu)


def summarize(samples: Sequence[Sample]) -> Latency:
    """These samples' `latency_of`."""
    return latency_of([sample.latency_ms for sample in samples])


def latency_of(values: Sequence[float]) -> Latency:
    """The median and 95th percentile, interpolated linearly, and the extremes."""
    if not values:
        raise MeasurementError("there are no samples to summarize")
    p50, p95 = np.percentile(values, [50, 95])
    return Latency(
        samples=len(values),
        p50=float(p50),
        p95=float(p95),
        minimum=min(values),
        maximum=max(values),
    )


def decoded_index(sample: Sample, index_size_pages: int) -> bool:
    """Whether this search decoded the index rather than reusing a decoded copy.

    A decode reads every page and a cached scan reads one, so any threshold
    between them separates the two; half is far from both.
    """
    return sample.index_pages > index_size_pages / 2


def check_all_decoded(samples: Sequence[Sample], index_size_pages: int, *, what: str) -> None:
    """Refuse a cold set containing a search that did not pay for the decode."""
    warm = [sample for sample in samples if not decoded_index(sample, index_size_pages)]
    if warm:
        raise MeasurementError(
            f"{len(warm)} of {len(samples)} {what} searches did not decode the index: they read "
            f"as few as {min(s.index_pages for s in warm)} of its {index_size_pages:,} pages. "
            "Either the connection had searched before, or the plan did not use the index"
        )


def check_none_decoded(samples: Sequence[Sample], index_size_pages: int, *, what: str) -> None:
    """Refuse a warm set containing a decode, or a search that never used the index.

    A search that read *no* page of the index was planned another way -- an
    exact scan, say -- and its latency is not the index's.
    """
    decoded = [sample for sample in samples if decoded_index(sample, index_size_pages)]
    if decoded:
        raise MeasurementError(
            f"{len(decoded)} of {len(samples)} {what} searches decoded the whole index again. "
            "Either the decoded copy does not fit brindle.cache_max_mb, so nothing is ever "
            "warm, or the index was rebuilt or written to during the run"
        )
    unused = [sample for sample in samples if sample.index_pages == 0]
    if unused:
        raise MeasurementError(
            f"{len(unused)} of {len(samples)} {what} searches read no page of {BRINDLE_INDEX}, "
            f"so they were not served by it: {sorted({s.filters for s in unused})}"
        )


def pushed_condition(plan: PlanNode) -> str:
    """The filter the Brindle scan evaluated itself, or "" for an unfiltered search.

    Raises:
        MeasurementError: if the search did not use the index for its ordering,
            or applied part of its filter after the scan. Its latency would be
            that of a different kind of query.
    """
    scans = [node for node in plan_nodes(plan) if node.get("Index Name") == BRINDLE_INDEX]
    if not scans or "Order By" not in scans[0]:
        raise MeasurementError(f"a probe's ranking was not served by {BRINDLE_INDEX}")
    if "Filter" in scans[0]:
        raise MeasurementError(
            f"part of a probe's filter was applied after the scan: {scans[0]['Filter']}"
        )
    return str(scans[0].get("Index Cond", ""))


def parse_status(text: str) -> dict[str, int]:
    """The sizes in a `/proc/<pid>/status` file, in bytes, by field name."""
    sizes: dict[str, int] = {}
    for line in text.splitlines():
        name, _, value = line.partition(":")
        fields = value.split()
        if len(fields) == 2 and fields[1] == "kB":
            sizes[name] = int(fields[0]) * 1024
    return sizes


def busy_cores(before: str, after: str) -> float:
    """How many cores' worth of work ran between two readings of `/proc/stat`.

    From the aggregate `cpu` line: the share of time not spent idle or waiting
    for a disk, times the number of cores. A virtual machine sees only itself,
    so load on the host outside it does not appear here.
    """

    def totals(text: str) -> tuple[int, int, int]:
        lines = text.splitlines()
        fields = [int(value) for value in lines[0].split()[1:]]
        cores = sum(1 for line in lines if line.startswith("cpu") and line[3:4].isdigit())
        # user nice system idle iowait irq softirq steal; guest time, which
        # follows, is already inside user and nice.
        counted = fields[:8]
        return sum(counted), counted[3] + counted[4], cores

    total_before, idle_before, _ = totals(before)
    total_after, idle_after, cores = totals(after)
    elapsed = total_after - total_before
    if elapsed <= 0:
        raise MeasurementError("no CPU time passed between two readings of /proc/stat")
    return cores * (1 - (idle_after - idle_before) / elapsed)


def smallest_fitting_mb(fits: Callable[[int], bool], *, start: int) -> int:
    """The smallest whole number of megabytes at which `fits` holds.

    `fits` must be monotonic. Searches up from `start` by doubling, then
    bisects, so a copy far from the starting guess still takes few calls.
    """
    low, high = 0, max(1, start)
    while not fits(high):
        low = high
        if high >= MAX_CACHE_MB:
            raise MeasurementError(
                f"the decoded index does not fit even brindle.cache_max_mb = {MAX_CACHE_MB}"
            )
        high = min(high * 2, MAX_CACHE_MB)
    while high - low > 1:
        middle = (low + high) // 2
        if fits(middle):
            high = middle
        else:
            low = middle
    return high


def pool_ceiling(
    *, per_backend_bytes: int, memory_bytes: int, reserved_bytes: int, cpus: int
) -> PoolCeiling:
    """How many connections, each holding a decoded index, a server has room for.

    Memory: what is left of the server's once `reserved_bytes` is set aside for
    everything else that has to fit beside the connections. CPU: a search runs on
    one core, so more connections than cores only queue.
    """
    if per_backend_bytes <= 0:
        raise MeasurementError(f"per-backend memory must be positive, got {per_backend_bytes}")
    budget = max(0, memory_bytes - reserved_bytes)
    return PoolCeiling(
        budget_bytes=budget, by_memory=budget // per_backend_bytes, by_cpu=max(1, cpus)
    )


def parse_memory_limit(text: str, machine_bytes: int) -> int:
    """The bytes a cgroup's `memory.max` allows, or the machine's when it sets no limit."""
    value = text.strip()
    return machine_bytes if value == "max" else min(int(value), machine_bytes)


# --------------------------------------------------------------------- I/O --


def _value(conn: Connection, query: sql.SQL, params: Sequence[object] = ()) -> object:
    row = conn.execute(query, params).fetchone()
    if row is None:
        raise MeasurementError(f"the database returned no row for: {query.as_string(conn)}")
    return row[0]


@contextmanager
def new_backend(database_url: str) -> Iterator[Connection]:
    """A connection of its own to a server process that has never searched.

    Deliberately not from a pool. The decode is paid once per backend, so a
    cold measurement needs one that nothing has used. Read-only for the whole
    session, because this runs against the real index.
    """
    with psycopg.connect(
        database_url, connect_timeout=5, autocommit=True, application_name=APPLICATION_NAME
    ) as conn:
        conn.execute("SET default_transaction_read_only = on")
        yield conn


def read_server_file(conn: Connection, path: str) -> str:
    """A file on the database server, such as one under `/proc`."""
    try:
        return str(_value(conn, sql.SQL("SELECT pg_read_file(%s)"), (path,)))
    except psycopg.errors.InsufficientPrivilege as exc:
        raise MeasurementError(
            f"reading {path} on the database server needs a superuser or a member of "
            "pg_read_server_files"
        ) from exc
    except psycopg.errors.UndefinedFile as exc:
        raise MeasurementError(
            f"the database server has no {path}; this measurement needs a Linux server"
        ) from exc


def read_memory_limit(conn: Connection) -> int:
    """How much memory the database server may use, in bytes.

    Its container's limit where it has one: past that the kernel kills a server
    process, and PostgreSQL restarts them all, however much the machine has free.
    """
    machine = parse_status(read_server_file(conn, "/proc/meminfo"))["MemTotal"]
    # Absent outside a container, and on hosts that still use cgroup v1.
    limit = _value(
        conn, sql.SQL("SELECT pg_read_file(%s, 0, 64, true)"), ("/sys/fs/cgroup/memory.max",)
    )
    return parse_memory_limit("max" if limit is None else str(limit), machine)


#: Server settings that change what a measurement of a search means.
SERVER_SETTINGS: Final = (
    "server_version",
    "shared_buffers",
    "work_mem",
    "maintenance_work_mem",
    "max_connections",
    "max_parallel_workers_per_gather",
    "random_page_cost",
    "effective_cache_size",
    "jit",
    "brindle.cache_max_mb",
    "hnsw.max_scan_tuples",
    "hnsw.scan_mem_multiplier",
)


def describe_server(conn: Connection) -> dict[str, Any]:
    """The machine, versions, settings and snapshot that numbers measured on it belong to."""
    for extension in ("brindle", "vector"):  # so that their settings exist to be read
        conn.execute(sql.SQL("LOAD {}").format(sql.Literal(extension)))
    cpuinfo = read_server_file(conn, "/proc/cpuinfo").splitlines()
    models = [line.partition(":")[2].strip() for line in cpuinfo if line.startswith("model name")]
    snapshot = conn.execute("SELECT city, snapshot_date, listing_count FROM data_snapshot")
    city, snapshot_date, listings = snapshot.fetchone() or (None, None, None)
    if listings is None or snapshot_date is None:
        raise MeasurementError("data_snapshot is empty: run `scout data load` first")
    return {
        "machine": {
            "cpu": models[0] if models else "unknown",
            "cores": len(models),
            "memory_bytes": parse_status(read_server_file(conn, "/proc/meminfo"))["MemTotal"],
            "kernel": read_server_file(conn, "/proc/sys/kernel/osrelease").strip(),
        },
        "memory_limit_bytes": read_memory_limit(conn),
        "server": {
            # None where this version of an extension has no such setting.
            name: _value(conn, sql.SQL("SELECT current_setting(%s, true)"), (name,))
            for name in SERVER_SETTINGS
        },
        "extensions": dict(
            conn.execute(
                "SELECT extname, extversion FROM pg_extension WHERE extname IN ('brindle','vector')"
            ).fetchall()
        ),
        "brindle_commit": read_server_file(conn, "/etc/brindle-commit.txt").strip(),
        "snapshot": {
            "city": city,
            "date": snapshot_date.isoformat(),
            "listings": listings,
        },
    }


def index_size_pages(conn: Connection) -> int:
    """The Brindle index's size in pages, refusing a database without one."""
    pages = _value(
        conn,
        sql.SQL("SELECT pg_relation_size(to_regclass(%s)) / current_setting('block_size')::int8"),
        (BRINDLE_INDEX,),
    )
    if pages is None:
        raise MeasurementError(f"there is no {BRINDLE_INDEX}: run `scout data index` first")
    return int(str(pages))


# The newest record per index, beside the spread of the builds comparable to it.
_BUILD_RECORDS: Final = sql.SQL(
    "SELECT DISTINCT ON (index_name) index_name, access_method, cardinality(key_columns), m, "
    "ef_construction, dims, parallel_workers, maintenance_work_mem, extension_version, "
    "rows_indexed, size_bytes, build_seconds, count(*) OVER same, "
    "min(build_seconds) OVER same, max(build_seconds) OVER same, "
    "pg_relation_size(to_regclass(quote_ident(index_name))) "
    "FROM index_builds "
    "WINDOW same AS (PARTITION BY index_name, key_columns, m, ef_construction, dims, "
    "parallel_workers, maintenance_work_mem, extension_version, rows_indexed) "
    "ORDER BY index_name, id DESC"
)


def read_build_records(conn: Connection) -> dict[str, BuildRecord]:
    """What `scout data index` recorded about each index that is live now, by name.

    A record holds the extension's version, not the commit it was compiled from,
    so the builds counted together are of one version and perhaps not one commit.

    Raises:
        MeasurementError: if there is no record, or the newest one describes an
            index of a different size from the live one. Its build time would
            then belong to an index that is gone.
    """
    records = {}
    for row in conn.execute(_BUILD_RECORDS).fetchall():
        *fields, live_size = row
        record = BuildRecord(*fields)
        if live_size != record.size_bytes:
            raise MeasurementError(
                f"the newest record in index_builds says {record.index_name} is "
                f"{record.size_bytes:,} bytes, and the live index is "
                f"{'missing' if live_size is None else f'{live_size:,} bytes'}. "
                "Run `scout data index` so the record and the index agree"
            )
        records[record.index_name] = record
    if BRINDLE_INDEX not in records:
        raise MeasurementError(
            f"index_builds has no record of {BRINDLE_INDEX}: run `scout data index` first"
        )
    return records


def _pages_read(conn: Connection) -> tuple[int, int]:
    """Index pages this transaction has read so far, and how many missed shared buffers."""
    row = conn.execute(
        "SELECT pg_stat_get_xact_blocks_fetched(i), pg_stat_get_xact_blocks_hit(i) "
        "FROM to_regclass(%s) AS i",
        (BRINDLE_INDEX,),
    ).fetchone()
    if row is None or row[0] is None:
        raise MeasurementError(f"there is no {BRINDLE_INDEX}: run `scout data index` first")
    return row[0], row[0] - row[1]


def _apply_settings(conn: Connection, *, ef_search: int, cache_max_mb: int | None) -> None:
    """The settings a real search runs with, for this transaction only."""
    conn.execute(
        "SELECT set_config('brindle.ef_search', %s, true), "
        "set_config('plan_cache_mode', 'force_custom_plan', true)",
        (str(ef_search),),
    )
    if cache_max_mb is not None:
        conn.execute("SELECT set_config('brindle.cache_max_mb', %s, true)", (str(cache_max_mb),))


def run_probe(
    conn: Connection, probe: Probe, *, ef_search: int, cache_max_mb: int | None = None
) -> Sample:
    """Run one search and time it as Scout's search does: from sending it to the last row."""
    with conn.transaction():
        _apply_settings(conn, ef_search=ef_search, cache_max_mb=cache_max_mb)
        read_before, missed_before = _pages_read(conn)
        with conn.cursor(row_factory=dict_row) as cursor:
            started = time.perf_counter()
            cursor.execute(probe.statement, probe.params)
            rows = cursor.fetchall()
            latency_ms = (time.perf_counter() - started) * 1000
        read_after, missed_after = _pages_read(conn)
        return Sample(
            filters=probe.filters,
            latency_ms=latency_ms,
            index_pages=read_after - read_before,
            unbuffered_pages=missed_after - missed_before,
            rows=len(rows),
        )


def explain_probe(conn: Connection, probe: Probe, *, ef_search: int) -> PlanNode:
    """The plan this search gets, with its real parameters."""
    with conn.transaction():
        _apply_settings(conn, ef_search=ef_search, cache_max_mb=None)
        row = conn.execute(
            sql.SQL("EXPLAIN (COSTS OFF, FORMAT JSON) {}").format(probe.statement), probe.params
        ).fetchone()
    if row is None:
        raise MeasurementError("EXPLAIN returned no plan")
    plan: PlanNode = row[0][0]["Plan"]
    return plan


def measure_cold(
    database_url: str, probes: Sequence[Probe], *, rounds: int, ef_search: int, size_pages: int
) -> list[Sample]:
    """The first search on a new connection, `rounds` times for every probe.

    A discarded search first loads the index into shared buffers, so this is
    the cost of a new *connection*. A server that has just started also reads
    the index from disk; `Sample.unbuffered_pages` shows if any of that got in.
    """
    with new_backend(database_url) as conn:
        run_probe(conn, probes[0], ef_search=ef_search)
    taken = []
    for _ in range(rounds):
        for probe in probes:
            with new_backend(database_url) as conn:
                taken.append(run_probe(conn, probe, ef_search=ef_search))
    check_all_decoded(taken, size_pages, what="cold")
    return taken


def measure_warm(
    database_url: str, probes: Sequence[Probe], *, rounds: int, ef_search: int, size_pages: int
) -> list[Sample]:
    """`rounds` passes over every probe on one connection, after a discarded pass."""
    with new_backend(database_url) as conn:
        for probe in probes:
            run_probe(conn, probe, ef_search=ef_search)
        taken = [
            run_probe(conn, probe, ef_search=ef_search) for _ in range(rounds) for probe in probes
        ]
    check_none_decoded(taken, size_pages, what="warm")
    return taken


def measure_uncached(
    database_url: str, probes: Sequence[Probe], *, rounds: int, ef_search: int, size_pages: int
) -> list[Sample]:
    """The same passes on one used connection with the cache off, so each search decodes.

    What every search would cost if the index outgrew `brindle.cache_max_mb`.
    """
    with new_backend(database_url) as conn:
        run_probe(conn, probes[0], ef_search=ef_search)
        taken = [
            run_probe(conn, probe, ef_search=ef_search, cache_max_mb=0)
            for _ in range(rounds)
            for probe in probes
        ]
    check_all_decoded(taken, size_pages, what="uncached")
    return taken


def read_backend_memory(conn: Connection) -> BackendMemory:
    """This connection's own backend, as the kernel and PostgreSQL each see it."""
    sizes = parse_status(read_server_file(conn, "/proc/self/status"))
    try:
        private, shared = sizes["RssAnon"] + sizes["VmSwap"], sizes["RssShmem"]
    except KeyError as exc:
        raise MeasurementError(
            f"/proc/self/status on the database server has no {exc.args[0]}; "
            "this needs Linux 4.5 or later"
        ) from exc
    contexts = _value(
        conn, sql.SQL("SELECT sum(total_bytes)::int8 FROM pg_backend_memory_contexts")
    )
    return BackendMemory(private=private, shared=shared, contexts=int(str(contexts)))


def measure_memory(
    database_url: str, probes: Sequence[Probe], *, backends: int, ef_search: int
) -> list[MemoryRun]:
    """Memory of `backends` new backends: before a search, after one, and after a full pass."""
    runs = []
    for _ in range(backends):
        with new_backend(database_url) as conn:
            before = read_backend_memory(conn)
            run_probe(conn, probes[0], ef_search=ef_search)
            after_first = read_backend_memory(conn)
            for probe in probes:
                run_probe(conn, probe, ef_search=ef_search)
            runs.append(MemoryRun(before, after_first, read_backend_memory(conn)))
    return runs


def measure_cached_mb(
    database_url: str, probe: Probe, *, start: int, ef_search: int, size_pages: int
) -> int:
    """The smallest `brindle.cache_max_mb` that keeps the decoded copy, in MiB.

    Brindle decides whether to keep a copy by its own estimate of the size, so
    this asks Brindle rather than recomputing it: at each candidate setting it
    searches twice and sees whether the second search decoded again.
    """
    with new_backend(database_url) as conn:

        def fits(cache_max_mb: int) -> bool:
            run_probe(conn, probe, ef_search=ef_search, cache_max_mb=cache_max_mb)
            second = run_probe(conn, probe, ef_search=ef_search, cache_max_mb=cache_max_mb)
            return not decoded_index(second, size_pages)

        return smallest_fitting_mb(fits, start=start)


@dataclass(slots=True)
class OwnWork:
    """What a phase has used of the machine itself, past the one core it always may."""

    extra_core_s: float = 0.0


class LoadWatch:
    """Stops a run whose timings would include other work on the machine.

    Watched in two ways, because each misses something. Between phases nothing
    of ours runs, so all the load is somebody else's, but that says nothing
    about the phase. During one, the searching client and its server process
    take turns, so together they fill at most one core, and what is above that
    is somebody else's. A search that Postgres runs on several cores has to be
    added to the `OwnWork` a phase is given, or it would count as other work.
    That reading is a lower bound, with one exception: a
    cold phase closes a connection per sample, and the old server process can
    still be exiting as the next one starts, which counts a little of our own
    work as other work. It can only make the run stricter.
    """

    def __init__(
        self, conn: Connection, *, limit_cores: float, window_s: float | None = None
    ) -> None:
        self._conn = conn
        self._limit_cores = limit_cores
        self._window_s = QUIET_WINDOW_S if window_s is None else window_s
        #: Cores busy with other work while nothing of ours ran, by when.
        self.idle: dict[str, float] = {}
        #: The least that was busy with other work during each phase.
        self.busy_at_least: dict[str, float] = {}

    def _stat(self) -> str:
        return read_server_file(self._conn, "/proc/stat")

    def _refuse_over_limit(self, when: str, cores: float) -> None:
        if cores > self._limit_cores:
            raise MeasurementError(
                f"other work was using {cores:.2f} cores {when}, over the limit of "
                f"{self._limit_cores:g}, so the timings would measure that work too. "
                "Run this again when the machine is idle"
            )

    def check(self, when: str) -> None:
        """Watch the machine while this process does nothing."""
        before = self._stat()
        time.sleep(self._window_s)
        self.idle[when] = busy_cores(before, self._stat())
        self._refuse_over_limit(when, self.idle[when])

    @contextmanager
    def during(self, phase: str) -> Iterator[OwnWork]:
        """Watch the machine while `phase` runs, then once more after it."""
        own = OwnWork()
        before, started = self._stat(), time.monotonic()
        yield own
        ours = 1 + own.extra_core_s / (time.monotonic() - started)
        self.busy_at_least[phase] = max(0.0, busy_cores(before, self._stat()) - ours)
        self._refuse_over_limit(f"during the {phase} searches", self.busy_at_least[phase])
        self.check(f"after the {phase} searches")
