"""Measure what the Brindle index costs on the real data. Reads only; spends nothing.

Run it from the repository root, against the database `scout data index` built,
with nothing else running on the machine:

    uv run python scripts/measure_index.py

It needs the `embed` extra (`uv sync --extra embed`), to embed the queries it
times, and a database user that may read `/proc` on the server, which the
Compose database's user is. It takes about a minute.

It reports the recorded build time and size, cold and warm latency separately,
the memory each connection holds, whether the decoded index fits
`brindle.cache_max_mb`, and how many connections the machine has room for.
Everything goes to one JSON file under `eval/runs/` with the manifest that makes
the numbers mean something: versions, snapshot, settings and machine.

**It refuses to publish numbers from a busy machine.** Other work is measured
before, during and after each timed phase. Past `--max-busy-cores` at any of
those points the run stops and nothing is written. Every reading goes in the
manifest.

What a search is here: the statements Scout's own retrieval composes, for
`QUERIES` crossed with four filter sets from none to very selective. Each is
timed from sending the statement to its last row. Embedding the query is not
included: it costs the same whatever index is searched.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from scout.config import Settings, get_settings
from scout.data.embed import EmbeddingError, Encoder, check_vectors, load_encoder
from scout.data.index import BRINDLE_INDEX, format_bytes
from scout.data.measure import (
    Connection,
    Latency,
    LoadWatch,
    MeasurementError,
    Probe,
    Sample,
    explain_probe,
    index_size_pages,
    measure_cached_mb,
    measure_cold,
    measure_memory,
    measure_uncached,
    measure_warm,
    new_backend,
    parse_status,
    pool_ceiling,
    pushed_condition,
    read_build_records,
    read_memory_limit,
    read_server_file,
    summarize,
)
from scout.retrieval.filters import Filters
from scout.retrieval.pool import open_pool
from scout.retrieval.query import filters_to_sql, where_clause
from scout.retrieval.search import RetrievalError, Retriever

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "eval" / "runs"

#: Written for this measurement, in the voice of a real request. Fixed, so two
#: runs time the same searches.
QUERIES = (
    "quiet place near the water, good for working remotely",
    "bright modern flat close to the tube",
    "cosy room in a family home with a garden",
    "stylish loft for a weekend of restaurants and nightlife",
    "spacious house for a family with young children",
)

#: What docs/DEVELOPMENT.md predicted per listing before anything was measured:
#: Brindle's 887 bytes at 128 dimensions, with the vector scaled to 384.
PREDICTED_BYTES_PER_LISTING = 1_900

#: Server settings that change what these numbers mean.
SERVER_SETTINGS = (
    "server_version",
    "shared_buffers",
    "work_mem",
    "maintenance_work_mem",
    "max_connections",
    "jit",
    "brindle.cache_max_mb",
)


def say(line: str = "") -> None:
    """One line of the report, on stdout."""
    sys.stdout.write(line + "\n")


def note(line: str) -> None:
    """Progress, on stderr, so the report can be piped."""
    sys.stderr.write(line + "\n")


def filter_sets(conn: Connection, neighbourhoods: dict[int, str]) -> dict[str, Filters]:
    """Four filter sets, from none to very selective, by a name that describes each."""
    row = conn.execute(
        "SELECT neighbourhood_id FROM listings GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT 1"
    ).fetchone()
    if row is None:
        raise MeasurementError("there are no listings to search")
    area, name = (int(row[0]),), neighbourhoods[int(row[0])]
    return {
        "none": Filters(),
        "up to £200, sleeps 2": Filters(max_price=200, min_accommodates=2),
        f"{name}, up to £200, sleeps 2": Filters(
            neighbourhood_ids=area, max_price=200, min_accommodates=2
        ),
        f"{name}, up to £150, sleeps 4, rated 4.8+, workspace": Filters(
            neighbourhood_ids=area,
            max_price=150,
            min_accommodates=4,
            min_rating=4.8,
            amenities=("Dedicated workspace",),
        ),
    }


def build_probes(settings: Settings, encoder: Encoder) -> tuple[list[Probe], dict[str, int]]:
    """Every query under every filter set, as Scout's retrieval would send it.

    Also how many listings match each filter set, counted exactly.
    """
    vectors = check_vectors(
        encoder.encode(QUERIES), expected=len(QUERIES), dims=settings.embedding_dims
    )
    with open_pool(settings.database_url, max_size=1) as pool:
        retriever = Retriever.from_pool(pool, encoder, settings=settings)
        amenities = retriever.lookups.indexed_amenities
        with retriever.read_transaction() as conn:
            sets = filter_sets(conn, dict(retriever.lookups.neighbourhoods))
            matching = {}
            for name, filters in sets.items():
                where = where_clause(filters, indexed_amenities=amenities)
                condition = where.clause or sql.SQL("true")
                query = sql.SQL("SELECT count(*) FROM listings WHERE {}").format(condition)
                (matching[name],) = conn.execute(query, where.params).fetchone() or (0,)

    probes = []
    for vector in vectors:
        for name, filters in sets.items():
            plan = filters_to_sql(
                filters,
                indexed_amenities=amenities,
                query_embedding=vector,
                limit=settings.candidate_pool,
                fanout_cap=settings.disjunction_fanout_cap,
            )
            (statement,) = plan.queries
            probes.append(Probe(name, statement.statement, statement.params))
    return probes, matching


def describe_server(conn: Connection) -> dict[str, Any]:
    """The machine, versions, settings and snapshot the numbers belong to."""
    conn.execute("LOAD 'brindle'")  # so that its settings exist to be read
    cpuinfo = read_server_file(conn, "/proc/cpuinfo").splitlines()
    models = [line.partition(":")[2].strip() for line in cpuinfo if line.startswith("model name")]
    snapshot = conn.execute("SELECT city, snapshot_date, listing_count FROM data_snapshot")
    city, snapshot_date, listings = snapshot.fetchone() or (None, None, None)
    if listings is None:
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
            name: (conn.execute("SELECT current_setting(%s)", (name,)).fetchone() or (None,))[0]
            for name in SERVER_SETTINGS
        },
        # What has to fit in the server's memory beside its connections: the
        # shared buffers, and an index rebuild, which runs while searches go on.
        "reserved_bytes": (
            conn.execute(
                "SELECT pg_size_bytes(current_setting('shared_buffers')) "
                "+ pg_size_bytes(current_setting('maintenance_work_mem'))"
            ).fetchone()
            or (0,)
        )[0],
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


def by_filters(samples: Sequence[Sample]) -> dict[str, Latency]:
    names = dict.fromkeys(sample.filters for sample in samples)
    return {name: summarize([s for s in samples if s.filters == name]) for name in names}


def measure(settings: Settings, encoder: Encoder, args: argparse.Namespace) -> dict[str, Any]:
    """The whole run, as the document that is written to disk."""
    url, ef_search = settings.database_url, settings.ef_search
    probes, matching = build_probes(settings, encoder)
    with new_backend(url) as conn:
        size_pages = index_size_pages(conn)
        manifest = describe_server(conn)
        builds = read_build_records(conn)
        conditions = {
            probe.filters: pushed_condition(explain_probe(conn, probe, ef_search=ef_search))
            for probe in probes
        }

        # Neither of these is a timing, so other work on the machine cannot change
        # them. First, because an index over the cap has no warm latency to time.
        note(f"memory: {args.backends} new connections")
        memory = measure_memory(url, probes, backends=args.backends, ef_search=ef_search)
        note("cache: the smallest brindle.cache_max_mb that keeps the decoded index")
        cache_max_mb = int(manifest["server"]["brindle.cache_max_mb"])
        cached_mb = measure_cached_mb(
            url, probes[0], start=cache_max_mb, ef_search=ef_search, size_pages=size_pages
        )

        watch = LoadWatch(conn, limit_cores=args.max_busy_cores)
        watch.check("before the timed searches")
        started = datetime.datetime.now(datetime.UTC)
        timed: dict[str, list[Sample]] = {}
        phases: dict[str, tuple[Callable[..., list[Sample]], int]] = {
            "cold": (measure_cold, args.cold_rounds),
            "warm": (measure_warm, args.warm_rounds),
            "uncached": (measure_uncached, args.cold_rounds),
        }
        if cached_mb > cache_max_mb:
            del phases["warm"]
        for kind, (run_phase, rounds) in phases.items():
            note(f"{kind}: {rounds} passes over {len(probes)} searches")
            with watch.during(kind):
                timed[kind] = run_phase(
                    url, probes, rounds=rounds, ef_search=ef_search, size_pages=size_pages
                )

    per_backend = max(run.after_many.private for run in memory)
    ceiling = pool_ceiling(
        per_backend_bytes=per_backend,
        memory_bytes=manifest["memory_limit_bytes"],
        reserved_bytes=manifest["reserved_bytes"],
        cpus=manifest["machine"]["cores"],
    )
    return {
        "started_at": started.isoformat(timespec="seconds"),
        **manifest,
        "other_work_cores": {"between_phases": watch.idle, "during_at_least": watch.busy_at_least},
        # The database URL carries a password, and the keys are keys.
        "settings": settings.model_dump(
            mode="json", exclude={"database_url", "anthropic_api_key", "langsmith_api_key"}
        ),
        "queries": QUERIES,
        "filters": {
            name: {"matching": matching[name], "index_cond": conditions[name]} for name in matching
        },
        "builds": {name: asdict(record) for name, record in builds.items()},
        "index_pages": size_pages,
        "latency": {kind: asdict(summarize(samples)) for kind, samples in timed.items()},
        "warm_by_filters": {
            name: asdict(value) for name, value in by_filters(timed.get("warm", [])).items()
        },
        "samples": {kind: [asdict(s) for s in samples] for kind, samples in timed.items()},
        "memory": [asdict(run) for run in memory],
        "per_backend_bytes": per_backend,
        "cached_mb": cached_mb,
        "cache_max_mb": cache_max_mb,
        "pool_ceiling": {**asdict(ceiling), "connections": ceiling.connections},
    }


def latency_line(name: str, latency: dict[str, Any]) -> str:
    return (
        f"  {name:<10} p50 {latency['p50']:6.1f} ms   p95 {latency['p95']:6.1f} ms   "
        f"range {latency['minimum']:.1f}-{latency['maximum']:.1f} ms   n={latency['samples']}"
    )


def report(run: dict[str, Any]) -> None:
    """Print a run. Reads only the document, so the report and the record cannot differ."""
    machine, snapshot = run["machine"], run["snapshot"]
    listings = run["builds"][BRINDLE_INDEX]["rows_indexed"]
    say(f"{snapshot['city']} {snapshot['date']}, {listings:,} listings indexed")
    say(
        f"{machine['cpu']}, {machine['cores']} cores, {format_bytes(machine['memory_bytes'])}, "
        f"Linux {machine['kernel']}"
    )
    say(
        f"PostgreSQL {run['server']['server_version']}, Brindle {run['brindle_commit'][:8]}, "
        f"pgvector {run['extensions'].get('vector')}, "
        f"shared_buffers {run['server']['shared_buffers']}"
    )
    others = run["other_work_cores"]
    say(
        f"other work on the machine: up to {max(others['between_phases'].values()):.2f} cores "
        f"between phases, at least {max(others['during_at_least'].values()):.2f} during one"
    )

    say("\nbuild")
    for name, build in run["builds"].items():
        say(
            f"  {name}: {build['build_seconds']:.1f} s ({build['fastest_seconds']:.1f}-"
            f"{build['slowest_seconds']:.1f} s over {build['builds']} builds), "
            f"{format_bytes(build['size_bytes'])} on disk, {build['key_columns']} key column(s), "
            f"extension {build['extension_version']}"
        )

    say(f"\nlatency at ef_search {run['settings']['ef_search']}")
    for kind, latency in run["latency"].items():
        say(latency_line(kind, latency))
    for kind, samples in run["samples"].items():
        pages = sorted(sample["index_pages"] for sample in samples)
        missed = max(sample["unbuffered_pages"] for sample in samples)
        say(
            f"  {kind} searches read {pages[0]:,}-{pages[-1]:,} of {run['index_pages']:,} index "
            f"pages, at most {missed:,} of them from outside shared buffers"
        )
    for name, latency in run["warm_by_filters"].items():
        rows = [sample["rows"] for sample in run["samples"]["warm"] if sample["filters"] == name]
        say(
            f"  warm, filtered by {name}: {run['filters'][name]['matching']:,} listings match, "
            f"{min(rows)}-{max(rows)} returned"
        )
        say("  " + latency_line("", latency))

    before, first, many = (
        [memory[when] for memory in run["memory"]]
        for when in ("before", "after_first", "after_many")
    )
    say(f"\nmemory per connection, over {len(run['memory'])} connections")
    for label, readings in (("before", before), ("one search", first), ("many", many)):
        private = [reading["private"] for reading in readings]
        say(
            f"  {label:<10} {format_bytes(min(private))}-{format_bytes(max(private))} private, "
            f"{format_bytes(max(r['shared'] for r in readings))} shared, "
            f"{format_bytes(max(r['contexts'] for r in readings))} in memory contexts"
        )
    per_listing = (run["per_backend_bytes"] - min(r["private"] for r in before)) / listings
    say(
        f"  {per_listing:,.0f} bytes per listing, against a predicted "
        f"{PREDICTED_BYTES_PER_LISTING:,} ({per_listing / PREDICTED_BYTES_PER_LISTING - 1:+.0%})"
    )

    cached, cap = run["cached_mb"], run["cache_max_mb"]
    say(f"\nbrindle.cache_max_mb is {cap}; the decoded index needs {cached}")
    if cached > cap:
        say("  IT DOES NOT FIT: every search decodes the whole index again, so none is warm")
    else:
        say(
            f"  it fits, using {cached / cap:.0%} of the cap; the cap is reached at about "
            f"{int(cap * listings / cached):,} listings"
        )

    ceiling, pool = run["pool_ceiling"], run["settings"]["db_pool_size"]
    say(f"\npool of {pool}: {format_bytes(pool * run['per_backend_bytes'])} of decoded indexes")
    say(
        f"  room for {ceiling['connections']}: {ceiling['by_cpu']} by CPU, {ceiling['by_memory']} "
        f"by memory ({format_bytes(run['memory_limit_bytes'])} for the server, less "
        f"{format_bytes(run['reserved_bytes'])} for shared_buffers and an index rebuild, over "
        f"{format_bytes(run['per_backend_bytes'])} each)"
    )


def positive(text: str) -> int:
    """An argparse type: a count of at least one."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--cold-rounds",
        type=positive,
        default=2,
        help="passes over the searches, each on a new connection (2)",
    )
    parser.add_argument(
        "--warm-rounds",
        type=positive,
        default=10,
        help="passes over the searches on one connection (10)",
    )
    parser.add_argument("--backends", type=positive, default=5, help="connections to weigh (5)")
    parser.add_argument(
        "--max-busy-cores",
        type=float,
        default=0.5,
        help="write nothing if other work uses more cores than this (0.5)",
    )
    args = parser.parse_args()
    settings = get_settings()
    try:
        encoder = load_encoder(settings.embedding_model, settings.embedding_batch_size)
        run = measure(settings, encoder, args)
    except (MeasurementError, EmbeddingError, RetrievalError, psycopg.Error) as exc:
        note(f"measurement failed: {exc}")
        return 1
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"index-{run['started_at'].replace(':', '').replace('+0000', 'Z')}.json"
    path.write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report(run)
    say(f"\nwritten to {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
