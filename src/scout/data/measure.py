"""What a published timing needs beside it: the machine, the versions, the builds, the load.

`scout eval retrieval` times searches, and its numbers mean something only with what they
were measured on, and only from a machine doing nothing else.

Everything is read from the database server, `/proc` included, so the machine
described is the one the numbers came from even if the client runs elsewhere.
Reading `/proc` takes a superuser or `pg_read_server_files`, which the Compose
database's user has. Nothing here writes: every connection is read-only.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import psycopg
from psycopg import sql
from psycopg.rows import TupleRow

from scout.data.index import BRINDLE_INDEX

Connection = psycopg.Connection[TupleRow]

APPLICATION_NAME: Final = "scout-measure"

#: How long the machine is watched for other work, each time it is checked.
QUIET_WINDOW_S: Final = 2.0


class MeasurementError(RuntimeError):
    """A number could not be measured, or would not mean what it claims to."""


# ------------------------------------------------------------- pure logic --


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

    #: `RssAnon` and `VmSwap`: what belongs to this backend alone, in memory or swapped out.
    #: Total RSS would also count the shared buffers it has touched, which exist once.
    private: int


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

    Deliberately not from a pool: a cold measurement needs one that nothing has used.
    Read-only for the whole session, because this runs against the real index.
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


def read_backend_memory(conn: Connection) -> BackendMemory:
    """This connection's own backend, as the kernel sees it."""
    sizes = parse_status(read_server_file(conn, "/proc/self/status"))
    try:
        return BackendMemory(private=sizes["RssAnon"] + sizes["VmSwap"])
    except KeyError as exc:
        raise MeasurementError(
            f"/proc/self/status on the database server has no {exc.args[0]}; "
            "this needs Linux 4.5 or later"
        ) from exc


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
