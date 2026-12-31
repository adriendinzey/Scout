"""What a published timing needs beside it, and the refusal of a busy machine.

A measurement fails quietly: one made while something else ran still gives a number. So most
of what is tested here is that it is refused.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from scout.data import measure
from scout.data.measure import (
    LoadWatch,
    MeasurementError,
    busy_cores,
    latency_of,
    parse_memory_limit,
    parse_status,
    read_backend_memory,
    read_memory_limit,
)

# ---------------------------------------------------------------- latency --


def test_a_summary_reports_percentiles_extremes_and_the_sample_size() -> None:
    latency = latency_of([float(ms) for ms in range(1, 102)])
    assert (latency.samples, latency.minimum, latency.maximum) == (101, 1.0, 101.0)
    assert latency.p50 == pytest.approx(51.0)
    assert latency.p95 == pytest.approx(96.0)


def test_a_summary_of_nothing_is_refused() -> None:
    with pytest.raises(MeasurementError, match="no samples"):
        latency_of([])


# ------------------------------------------------------------------- /proc --


def test_sizes_are_read_from_a_status_file_in_bytes() -> None:
    status = "Name:\tpostgres\nVmRSS:\t  448000 kB\nRssAnon:\t  200732 kB\nThreads:\t1\n"
    assert parse_status(status) == {"VmRSS": 448_000 * 1024, "RssAnon": 200_732 * 1024}


def stat(user: int, idle: int, *, iowait: int = 0, guest: int = 0, cores: int = 8) -> str:
    aggregate = f"cpu  {user} 0 0 {idle} {iowait} 0 0 0 {guest} 0"
    return "\n".join([aggregate, *(f"cpu{n} 1 0 0 1 0 0 0 0 0 0" for n in range(cores)), "intr 5"])


def test_busy_cores_is_the_share_of_time_not_idle_times_the_cores() -> None:
    # 200 of 800 ticks were busy on 8 cores: two cores' worth.
    assert busy_cores(stat(1_000, 5_000), stat(1_200, 5_600)) == pytest.approx(2.0)


def test_waiting_for_a_disk_is_idle_and_guest_time_is_not_counted_twice() -> None:
    before, after = stat(0, 0), stat(100, 600, iowait=100, guest=100)
    assert busy_cores(before, after) == pytest.approx(1.0)


def test_two_readings_with_no_time_between_them_are_refused() -> None:
    with pytest.raises(MeasurementError, match="no CPU time"):
        busy_cores(stat(1, 1), stat(1, 1))


# --------------------------------------------------------------- load watch --


@contextmanager
def machine(monkeypatch: pytest.MonkeyPatch, *readings: str) -> Iterator[None]:
    """A server whose /proc/stat returns `readings` in turn."""
    remaining = iter(readings)
    monkeypatch.setattr(measure, "read_server_file", lambda _conn, _path: next(remaining))
    monkeypatch.setattr(measure.time, "sleep", lambda _seconds: None)
    yield


def watch(limit: float) -> LoadWatch:
    return LoadWatch(None, limit_cores=limit)  # type: ignore[arg-type]


def test_an_idle_machine_passes_and_the_reading_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    with machine(monkeypatch, stat(0, 0), stat(10, 790)):
        watched = watch(0.5)
        watched.check("before the run")
    assert watched.idle == {"before the run": pytest.approx(0.1)}


def test_a_busy_machine_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    with (
        machine(monkeypatch, stat(0, 0), stat(200, 600)),
        pytest.raises(MeasurementError, match=r"2\.00 cores before the run"),
    ):
        watch(0.5).check("before the run")


def test_load_during_a_phase_is_what_exceeds_the_one_core_the_run_uses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One core busy during the phase -- the run itself -- and none after it.
    with machine(monkeypatch, stat(0, 0), stat(100, 700), stat(100, 700), stat(100, 1_500)):
        watched = watch(0.5)
        with watched.during("warm"):
            pass
    assert watched.busy_at_least == {"warm": pytest.approx(0.0)}
    assert watched.idle == {"after the warm searches": pytest.approx(0.0)}


def test_a_burst_inside_a_phase_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """The machine is idle before and after; only watching the phase sees it."""
    with (
        machine(monkeypatch, stat(0, 0), stat(300, 500)),
        pytest.raises(MeasurementError, match=r"2\.00 cores during the warm searches"),
        watch(0.5).during("warm"),
    ):
        pass


@pytest.mark.parametrize(("declared_s", "others"), [(0.0, 2.0), (2.0, 0.0), (1.0, 1.0)])
def test_a_search_on_several_cores_is_ours_once_it_is_declared(
    monkeypatch: pytest.MonkeyPatch, declared_s: float, others: float
) -> None:
    """Three cores busy for a second: one always ours, and as many more as the phase says."""
    clock = iter([10.0, 11.0])
    monkeypatch.setattr(measure.time, "monotonic", lambda: next(clock))
    with machine(monkeypatch, stat(0, 0), stat(300, 500), stat(300, 500), stat(300, 1_300)):
        watched = watch(9.0)
        with watched.during("exact") as own:
            own.extra_core_s += declared_s
    assert watched.busy_at_least == {"exact": pytest.approx(others)}


GIB = 1024**3


def test_a_container_limit_is_what_the_server_has_and_no_limit_is_the_machine() -> None:
    assert parse_memory_limit("4294967296\n", 16 * GIB) == 4 * GIB
    assert parse_memory_limit("max\n", 16 * GIB) == 16 * GIB
    # A limit above what the machine has limits nothing.
    assert parse_memory_limit(str(64 * GIB), 16 * GIB) == 16 * GIB


# ------------------------------------------------------- read from the server --


def server(monkeypatch: pytest.MonkeyPatch, *, value: object, **files: str) -> None:
    """A server whose one-value queries return `value`, and with these `/proc` files."""
    monkeypatch.setattr(measure, "_value", lambda _conn, _query, _params=(): value)
    monkeypatch.setattr(
        measure, "read_server_file", lambda _conn, path: files[path.rpartition("/")[2]]
    )


def test_private_memory_leaves_out_the_shared_buffers_a_backend_has_touched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = "VmRSS:\t 407 kB\nRssAnon:\t 190 kB\nRssShmem:\t 209 kB\nVmSwap:\t 8 kB\n"
    server(monkeypatch, value=None, status=status)
    assert read_backend_memory(None).private == 198 * 1024  # type: ignore[arg-type]


@pytest.mark.parametrize(("limit", "expected"), [("4294967296\n", 4 * GIB), (None, 16 * GIB)])
def test_the_servers_memory_is_its_containers_limit_where_there_is_one(
    monkeypatch: pytest.MonkeyPatch, limit: str | None, expected: int
) -> None:
    server(monkeypatch, value=limit, meminfo=f"MemTotal:  {16 * 1024**2} kB\n")
    assert read_memory_limit(None) == expected  # type: ignore[arg-type]
