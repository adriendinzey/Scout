"""The long-lived connection pool every search runs on.

Two Brindle facts decide its shape (see `docs/DEVELOPMENT.md` § 5):

**The first ranked scan on a connection decodes the index.** About 172 MB for
London, paid once per backend and reused by every later scan on it. A
connection per query would make every query a cold query, so a process opens one
pool and keeps it.

**Every open connection holds its own decoded copy.** Pool size multiplies
memory, not just concurrency. So the pool starts with a single connection and
grows towards `max_size` only while callers genuinely overlap. That matters more
than it looks: psycopg_pool hands connections out first-in, first-out, so a pool
opened at full size would rotate a caller that searches one query at a time
through every connection in turn -- paying a cold decode on each of them, and
holding that many copies of the index to serve one query at a time.

The same rotation applies once the pool *has* grown: after one burst of
overlapping searches, a caller back to one query at a time alternates between
the connections that burst opened, each warming its own copy. psycopg_pool has
no last-in-first-out mode; it does shrink back, closing one surplus connection
every `max_idle` (ten minutes) while at least one sat idle throughout, so the
extra copies outlive a burst by minutes. `Attempt.cold` marks each extra
decode.

psycopg_pool still replaces each connection after an hour (`max_lifetime`), and
a reconnect after the server drops one starts a new backend too. Either way the
next search on it decodes the index again. Rather than pretend that never
happens, each search records whether it ran cold (see `Attempt.cold`).

Session state is deliberately not configured here. A pooled connection keeps
whatever was `SET` on it, which would let one caller's setting leak into the
next search; the search sets `brindle.ef_search` inside its own transaction
instead (see `scout.retrieval.search`).
"""

from __future__ import annotations

from typing import Final

import psycopg
from psycopg.rows import TupleRow
from psycopg_pool import ConnectionPool

Connection = psycopg.Connection[TupleRow]
Pool = ConnectionPool[Connection]

#: How long opening the pool waits for its first connection before giving up.
CONNECT_TIMEOUT_S: Final = 5.0

#: Longer than this is "wait", and both libpq's whole-second `connect_timeout`
#: and the pool's own wait need a finite number: `round(inf)` raises, and so
#: does a thread wait of infinity.
_MAX_CONNECT_TIMEOUT_S: Final = 86_400.0

#: Shown in `pg_stat_activity`, so the backends holding a decoded index can be
#: told apart from a psql session or a running load.
APPLICATION_NAME: Final = "scout-retrieval"


def open_pool(
    database_url: str, *, max_size: int, connect_timeout_s: float = CONNECT_TIMEOUT_S
) -> Pool:
    """Open a pool and wait until its first connection is ready.

    The caller owns the pool and closes it (it is a context manager). Each
    checkout is checked with a round trip first, so a connection the server has
    dropped since it was last used -- a restart, an idle timeout -- is replaced
    rather than failing the search that drew it.

    Raises:
        ValueError: if `max_size` is below 1, or `connect_timeout_s` is not a
            positive number. An infinite one waits a day.
        psycopg_pool.PoolTimeout: a `psycopg.OperationalError`, if no
            connection could be made within `connect_timeout_s`. The pool is
            closed before this, or anything else that interrupts the wait,
            propagates, so no background worker is left retrying.
    """
    if max_size < 1:
        raise ValueError(f"max_size must be at least 1, got {max_size}")
    # `not >` rather than `<=`, so a NaN is refused too.
    if not connect_timeout_s > 0:
        raise ValueError(f"connect_timeout_s must be positive, got {connect_timeout_s}")
    timeout_s = min(connect_timeout_s, _MAX_CONNECT_TIMEOUT_S)
    pool: Pool = ConnectionPool(
        database_url,
        connection_class=psycopg.Connection[TupleRow],
        kwargs={
            "connect_timeout": max(1, round(timeout_s)),
            "application_name": APPLICATION_NAME,
        },
        min_size=1,
        max_size=max_size,
        check=ConnectionPool.check_connection,
        name=APPLICATION_NAME,
        open=False,
    )
    opened = False
    try:
        pool.open(wait=True, timeout=timeout_s)
        opened = True
    finally:
        # Whatever stopped it -- a timeout, or Ctrl-C while waiting -- a pool
        # left half-open keeps reconnecting in background threads.
        if not opened:
            pool.close()
    return pool
