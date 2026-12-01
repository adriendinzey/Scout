"""Opening the pool: what it refuses, and what it waits for.

No database: `ConnectionPool.open` is replaced, so nothing connects. What a real
open does -- one connection, checked on checkout, closed on failure -- is
asserted against Postgres in `tests/integration/test_retrieve.py`.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
from psycopg_pool import ConnectionPool

from scout.retrieval.pool import open_pool


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """The timeout each open waited with, instead of opening."""
    recorded: list[float] = []

    def record(self: Any, wait: bool = False, timeout: float = 30.0) -> None:
        recorded.append(timeout)

    monkeypatch.setattr(ConnectionPool, "open", record)
    return recorded


@pytest.mark.parametrize("timeout", [0.0, -1.0, math.nan])
def test_a_timeout_that_is_not_positive_is_refused(waits: list[float], timeout: float) -> None:
    with pytest.raises(ValueError, match="connect_timeout_s must be positive"):
        open_pool("dbname=scout", max_size=1, connect_timeout_s=timeout)
    assert waits == []


def test_an_infinite_timeout_waits_a_day_rather_than_overflowing(waits: list[float]) -> None:
    """Both libpq's whole-second timeout and the pool's thread wait need a
    finite number; infinity raised OverflowError from inside the wait."""
    pool = open_pool("dbname=scout", max_size=1, connect_timeout_s=math.inf)
    try:
        assert waits == [86_400.0]
        assert pool.kwargs is not None and pool.kwargs["connect_timeout"] == 86_400
    finally:
        pool.close()


def test_the_pool_starts_with_one_connection_and_grows_to_the_limit(waits: list[float]) -> None:
    pool = open_pool("dbname=scout", max_size=4)
    try:
        assert (pool.min_size, pool.max_size) == (1, 4)
        assert waits == [5.0]
    finally:
        pool.close()


def test_a_pool_size_below_one_is_refused(waits: list[float]) -> None:
    with pytest.raises(ValueError, match="max_size must be at least 1"):
        open_pool("dbname=scout", max_size=0)
