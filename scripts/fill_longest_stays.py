"""Fill in each listing's longest stay, in a database loaded before Scout read it.

Run it from the repository root, after `scout data migrate`:

    uv run python scripts/fill_longest_stays.py           # says what there is to do
    uv run python scripts/fill_longest_stays.py --write   # does it
    uv run scout data index                               # then this, before any search

A database loaded since has them already, and there is then nothing to do. It reads the
listings file in the settings and spends nothing.

**Why not `scout data load` again.** That fills them in too, but it rewrites every review
and builds every document again. A document that comes out different, because the name
scrubber has been improved since, loses its embedding. This writes one column.

**Why it drops the vector indexes.** An update writes a new version of a row, and each one
needs a new entry in every index on the table, beside the old one. Tried on 5,000 of 92,633
made-up listings, that took 8 ms each, which is 12 minutes for them all, and Brindle's index
grew by 5%. Building both again is quicker and leaves nothing behind. So both go in the
transaction that fills the column in: either all of it happens or none of it does. Until
`scout data index` has built them again, a search refuses to run.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path
from typing import NamedTuple

import psycopg
from psycopg import sql
from psycopg.rows import TupleRow

from scout.config import get_settings
from scout.data.index import BRINDLE_INDEX, PGVECTOR_INDEX, table_schema
from scout.data.load import LoadError, _csv_rows, _require_snapshot_date
from scout.data.parsers import parse_longest_stay

Connection = psycopg.Connection[TupleRow]

# Rather than hold up every later reader behind a lock somebody else will not let go of.
LOCK_TIMEOUT = "5s"


class Filled(NamedTuple):
    """What there was to fill in. Written only if that was asked for."""

    listings: int
    #: How many the file gives a longest stay other than the one stored.
    to_fill: int


def fill(conn: Connection, listings_csv: Path, *, snapshot_date: date, write: bool) -> Filled:
    """Compare the stored longest stays with the file's, and with ``write`` store those.

    One transaction. With ``write``, and something to fill in, both vector indexes are gone
    when it commits.

    Raises:
        LoadError: if the file cannot be read, is not the snapshot the database was loaded
            from, or lacks a listing the database has. Nothing has changed.
        psycopg.Error: if the database refuses any of it. Nothing has changed.
    """
    with conn.transaction():
        conn.execute("SELECT set_config('lock_timeout', %s, true)", (LOCK_TIMEOUT,))
        loaded = conn.execute("SELECT snapshot_date FROM data_snapshot").fetchone()
        if loaded != (snapshot_date,):
            raise LoadError(
                f"the database holds the snapshot of {loaded[0] if loaded else 'no date'} and "
                f"SCOUT_SNAPSHOT_DATE says {snapshot_date}; listing ids differ between the two"
            )
        # The key makes a listing that is in the file twice an error, not a coin toss.
        conn.execute(
            "CREATE TEMP TABLE longest_stays (id int8 PRIMARY KEY, nights int4) ON COMMIT DROP"
        )
        rows = _csv_rows(listings_csv, frozenset({"id", "maximum_nights"}))
        with conn.cursor() as cursor, cursor.copy("COPY longest_stays FROM STDIN") as copy:
            for row in rows:
                copy.write_row((row["id"], parse_longest_stay(row["maximum_nights"])))
        conn.execute("ANALYZE longest_stays")
        listings, absent, to_fill = conn.execute(
            "SELECT count(*), count(*) FILTER (WHERE s.id IS NULL), "
            "count(*) FILTER (WHERE l.maximum_nights IS DISTINCT FROM s.nights) "
            "FROM listings l LEFT JOIN longest_stays s ON s.id = l.source_listing_id"
        ).fetchone() or (0, 0, 0)
        if absent:
            raise LoadError(
                f"{absent:,} of {listings:,} listings are not in {listings_csv}, so it is not "
                f"the file the database was loaded from"
            )
        if write and to_fill:
            # In the schema `listings` is in. The bare name would find one in another.
            schema = table_schema(conn)
            for index in (BRINDLE_INDEX, PGVECTOR_INDEX):
                name = sql.Identifier(schema, index)
                conn.execute(sql.SQL("DROP INDEX IF EXISTS {}").format(name))
            conn.execute(
                "UPDATE listings l SET maximum_nights = s.nights FROM longest_stays s "
                "WHERE s.id = l.source_listing_id AND l.maximum_nights IS DISTINCT FROM s.nights"
            )
    return Filled(int(listings), int(to_fill))


def say(line: str) -> None:
    sys.stdout.write(line + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--write", action="store_true", help="do it, rather than say what it is")
    write: bool = parser.parse_args().write
    settings = get_settings()
    started = time.monotonic()
    try:
        released = _require_snapshot_date(settings.snapshot_date)
        with psycopg.connect(settings.database_url, autocommit=True) as conn:
            found = fill(conn, settings.listings_csv, snapshot_date=released, write=write)
    except (LoadError, psycopg.Error) as exc:
        sys.stderr.write(f"nothing was changed: {exc}\n")
        return 1

    took = f"{time.monotonic() - started:.0f}s"
    if not found.to_fill:
        say(f"nothing to fill in: all {found.listings:,} listings are as the file has them")
    elif write:
        say(f"filled in {found.to_fill:,} of {found.listings:,} listings in {took}")
        say("both vector indexes are gone; build them now with: uv run scout data index")
    else:
        say(f"{found.to_fill:,} of {found.listings:,} listings to fill in (read in {took})")
        say("nothing was changed; --write drops both vector indexes and fills them in")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
