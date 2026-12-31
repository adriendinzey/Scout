"""Build Brindle's index over the listings, and the pgvector baseline it is measured against.

A search needs neither: it reads every listing that matches (`scout.retrieval.search`).
`scout eval retrieval` compares the two, and `SCOUT_SEARCH_METHOD=brindle_index` searches
with the first. Both hold the same `listings` rows:

- **Brindle**: the embedding as key column 1, then every
  filter column but `maximum_nights` as a further *key* column, so a `WHERE` on
  any of them is evaluated during graph traversal (`Index Cond`) instead of after
  it (`Filter`). `INCLUDE` columns look equivalent and are not: PostgreSQL only
  hands an index the quals on its key columns.
- **pgvector HNSW**, the baseline: the same vectors, with the same `m` and
  `ef_construction`, so a difference in the evaluation is a difference in
  *filtering strategy* rather than in build parameters. One index serves both
  pgvector baselines -- post-filter and iterative scan differ only in a
  query-time setting -- and exact search needs no index at all.

The baseline indexes an expression rather than a second vector column. A column
would have to be kept in step with `embedding` by whoever writes it -- a load
clears an embedding, a re-embed replaces it -- and a baseline that drifted would
be compared on different vectors without any error saying so. A *generated*
column would stay in step, but it has to carry a fixed dimension for HNSW to
index it, and the schema stores whatever width the embedding model produces.
The expression index is computed from `embedding` at build time, so the two
indexes are built from identical vectors by construction. Its cost is that a
query must spell the expression exactly as the index does to use it, which is
why `pgvector_embedding` is the one place that spelling lives.

**Nothing is built on a database that would produce a quietly wrong index.**
Every check runs before anything is built, under a lock that keeps writers (not readers)
out until the build commits:

- a listing with a NULL embedding is skipped by every ranked scan without an
  error, so it would be silently missing from every search with an index;
- a vector of the wrong width would be refused by the baseline's cast halfway
  through a build that has already taken minutes;
- an amenity column the code filters on but the index lacks would turn that
  filter into a post-scan `Filter` without changing a single result row;
- PostgreSQL refuses a 33rd key column, but with a message that does not say
  which columns were counted.

Builds are timed with a monotonic clock and appended to `index_builds` (see
`migrations/0004_index_builds.sql`), with the parameters they were built with
and `brindle.ef_search`, because a recall number without the ef_search it was
measured at means nothing.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import psycopg
from psycopg import sql
from psycopg.rows import TupleRow

from scout.data.amenities import (
    MAX_INDEX_KEY_COLUMNS,
    indexed_amenity_columns,
)

Connection = psycopg.Connection[TupleRow]

AccessMethod = Literal["brindle", "hnsw"]

TABLE: Final = "listings"
VECTOR_COLUMN: Final = "embedding"
BRINDLE_INDEX: Final = "listings_embedding_brindle"
PGVECTOR_INDEX: Final = "listings_embedding_hnsw"

# One pair of build parameters for both indexes. The spec's suggestion, and
# pgvector's own defaults; using them for both is what makes the comparison
# about filtering rather than about how hard each graph was built.
M: Final = 16
EF_CONSTRUCTION: Final = 64

# Both builds hold the graph in memory. pgvector warns and slows sharply once
# its graph outgrows this; 92k vectors at 384 dimensions is a few hundred MB.
MAINTENANCE_WORK_MEM: Final = "2GB"

# Both builds are held to one core, so that their times say something about the two
# indexes rather than about how many cores each found free. The comparison's page says
# that they were. Brindle builds the same index on any number of cores.
PARALLEL_WORKERS: Final = 0

# The order of the filter columns after the vector.
#
# Brindle tests a node's attributes as a conjunction that stops at the first atom
# that fails, and the scan keys reach it in index column order. So a column that
# rejects most rows belongs early: when the predicate includes it, the remaining
# atoms are rarely evaluated. Columns a query does not filter cost nothing wherever
# they sit, so the order only matters among the columns a query actually uses.
#
# Equality on a lookup id first -- one neighbourhood of ~33 keeps about 3% of
# London, a property type less. Then the asks nearly every query carries: the
# price ceiling, and the guest count, which both modes always filter on. Then
# the quality and size floors, the rarer stay constraints, and the bounding box
# last, which only a "near X" ask produces.
#
# The gain is modest and should not be oversold: an attribute comparison costs
# nanoseconds next to a 384-dimension distance. It is the right order rather
# than a measured win.
FILTER_COLUMN_ORDER: Final[tuple[str, ...]] = (
    "neighbourhood_id",
    "property_type_id",
    "room_type_id",
    "price_gbp",
    "accommodates",
    "rating",
    "bedrooms",
    "beds",
    "bathrooms",
    "minimum_nights",
    "number_of_reviews",
    "location_score",
    "host_is_superhost",
    "instant_bookable",
    "latitude",
    "longitude",
)

# A rebuild builds under this suffix and swaps the result in afterwards, so the
# exclusive lock dropping the old index takes lasts milliseconds rather than the
# whole build -- readers keep using the old index until the new one is ready.
BUILDING_SUFFIX: Final = "_building"

# The swap waits at most this long for its exclusive lock, then gives way and
# tries again. A DROP INDEX queued behind a long reader would otherwise make
# every reader that arrives after it queue too -- the outage building beside
# the old index exists to avoid. Six attempts of five seconds is half a minute
# of trying before the build reports what is holding the table.
SWAP_LOCK_TIMEOUT_MS: Final = 5_000
SWAP_ATTEMPTS: Final = 6
SWAP_RETRY_PAUSE_S: Final = 1.0

# pgvector refuses an hnsw.ef_search outside 1..1000, and Scout queries both
# indexes at one value. Checked before the builds rather than discovered after.
PGVECTOR_MAX_EF_SEARCH: Final = 1_000

# The oldest Brindle this code is right about. An older one does not count its searches,
# prices them without a thought for how many rows it can return, and before 0.4.0 tests a
# list after the scan, where the plan here says that it is tested inside.
OLDEST_BRINDLE: Final = "0.5.0"

# pgvector's HNSW refuses a `vector` wider than this. Checked before the Brindle
# build, so a model too wide for the baseline costs nothing to find out about.
PGVECTOR_MAX_HNSW_DIMS: Final = 2_000

# Held for a whole run, so two runs cannot drop each other's half-finished
# builds: the SHARE lock the builds take does not conflict with itself, and
# both runs would use the same temporary names.
# Qualified with the schema the build runs in: runs on different schemas share
# no index names, so they have no reason to wait for each other.
_RUN_LOCK_PREFIX: Final = "scout.data_index:"

# How long the build waits for its SHARE lock before reporting who holds the
# table. A queued SHARE request blocks every writer that arrives after it, so
# an idle transaction holding a write would otherwise stall the build and every
# writer behind it, with nothing printed.
BUILD_LOCK_TIMEOUT_MS: Final = 30_000

# What steers Postgres to a vector index for that check. Whether it would choose one is
# another question, which it answers for each search by its cost, and on a small table
# it reads the rows instead. Costs and not bans, so the plan is read all the same.
_STEER_TO_AN_INDEX: Final = (
    "SELECT set_config('enable_seqscan', 'off', true), set_config('enable_sort', 'off', true)"
)

# The query the build checks its own work with. The same shape the card and the
# pushdown contract tests use: a price ceiling and a guest floor, ranked by
# distance to a real listing's vector.
REPRESENTATIVE_FILTER: Final = "price_gbp < 200 AND accommodates >= 2"
REPRESENTATIVE_COLUMNS: Final = ("price_gbp", "accommodates")

# One EXPLAIN (FORMAT JSON) plan node, as psycopg decodes it.
PlanNode = Mapping[str, Any]


class IndexBuildError(RuntimeError):
    """The index could not be built, or was built and does not do its job.

    Raised with a message a person can act on. A database error is wrapped with
    the step it happened in, rather than surfacing as a bare Postgres message
    from somewhere inside a build that ran for minutes.
    """


@dataclass(frozen=True)
class Preflight:
    """What the checks found, on a database the indexes may be built on."""

    listings: int
    amenity_columns: tuple[str, ...]
    key_columns: tuple[str, ...]
    # Indexed, but no spelling in this snapshot maps to them, so they are
    # false on every listing. Worth saying; not a reason to refuse.
    unnamed_amenity_columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class IndexBuild:
    """One finished build, exactly as it is recorded in `index_builds`."""

    index_name: str
    access_method: AccessMethod
    key_columns: tuple[str, ...]
    m: int
    ef_construction: int
    ef_search: int
    dims: int
    maintenance_work_mem: str
    parallel_workers: int
    rows_indexed: int
    build_seconds: float
    size_bytes: int
    extension_version: str


@dataclass(frozen=True)
class IndexReport:
    """Both builds, and the plans that show each index is actually used."""

    builds: tuple[IndexBuild, ...]
    brindle_plan: str
    pgvector_plan: str
    unnamed_amenity_columns: tuple[str, ...] = ()


# ------------------------------------------------------------- pure logic --


def plan_key_columns(amenity_columns: Sequence[str]) -> tuple[str, ...]:
    """The Brindle index's key columns, in order, or the arithmetic that refuses them.

    PostgreSQL's own refusal of a 33rd column says only that there are too many,
    after the rows have been read. This says which ones were counted.
    """
    overlap = sorted(set(amenity_columns) & set(FILTER_COLUMN_ORDER))
    if overlap:
        raise IndexBuildError(
            f"amenity columns {overlap} are also fixed filter columns; "
            "a column can be an index key only once"
        )
    if len(set(amenity_columns)) != len(amenity_columns):
        raise IndexBuildError(f"amenity columns repeat: {list(amenity_columns)}")

    total = 1 + len(FILTER_COLUMN_ORDER) + len(amenity_columns)
    if total > MAX_INDEX_KEY_COLUMNS:
        raise IndexBuildError(
            f"the index would have {total} key columns and PostgreSQL allows "
            f"{MAX_INDEX_KEY_COLUMNS}: 1 vector + {len(FILTER_COLUMN_ORDER)} filter "
            f"columns + {len(amenity_columns)} amenity columns = {total}. "
            f"Drop {total - MAX_INDEX_KEY_COLUMNS} amenity column(s) from the "
            "indexed set; the schema, not the index build, is what has to change"
        )
    return (VECTOR_COLUMN, *FILTER_COLUMN_ORDER, *amenity_columns)


def check_amenity_columns(
    in_lookup: Sequence[str], on_listings: Sequence[str], in_code: Sequence[str]
) -> tuple[str, ...]:
    """Refuse an index whose amenity keys differ from the ones the code filters on.

    The index declares the code's columns, because the retrieval layer decides
    from the code's list which amenity filters to push into it: a column it
    pushes that the index lacks is applied as a post-scan `Filter` instead --
    correct rows, collapsed recall, no error. So every one of them has to exist
    on `listings` as a boolean column, and the lookup table may not map a
    spelling to a column the code has never heard of.

    A code column no spelling maps to is *not* refused. The lookup table holds
    only the spellings the snapshot contains, so a city where nobody lists a
    crib has no row for `has_crib` however often the backfill runs; the column
    still exists, is false everywhere, and is a valid key. It is returned, so
    the caller can say so.
    """
    not_on_listings = sorted(set(in_code) - set(on_listings))
    if not_on_listings:
        raise IndexBuildError(
            f"listings has no boolean column for {not_on_listings}, which Scout filters "
            "on as amenities. Run `scout data migrate`"
        )
    unexpected = sorted(set(in_lookup) - set(in_code))
    if unexpected:
        raise IndexBuildError(
            f"the amenities table maps spellings to {unexpected}, which the code does not "
            "filter on, so the index would leave them out. Run `scout data amenities "
            "--backfill` with the current code and build again"
        )
    return tuple(column for column in in_code if column not in set(in_lookup))


def pgvector_embedding(dims: int) -> sql.Composed:
    """The expression the pgvector baseline indexes: `embedding` as a pgvector.

    A query has to spell this exactly to be served by the index. Any other
    spelling plans a sequential scan, which returns *exact* results -- so a
    mistyped baseline would not look broken, it would look perfect. Build the
    query from this, never by hand.
    """
    return sql.SQL("(({}::real[])::vector({}))").format(
        sql.Identifier(VECTOR_COLUMN), sql.Literal(dims)
    )


def brindle_index_ddl(
    schema: str,
    key_columns: Sequence[str],
    *,
    index_name: str = BRINDLE_INDEX,
    m: int = M,
    ef_construction: int = EF_CONSTRUCTION,
) -> sql.Composed:
    """`CREATE INDEX` for the Brindle index, every name an Identifier.

    The column names come from Scout's own `amenities` table, and they are still
    composed as identifiers: a name read from a table is data, and data does not
    get concatenated into SQL.
    """
    if not key_columns or key_columns[0] != VECTOR_COLUMN:
        raise IndexBuildError(f"key column 1 must be {VECTOR_COLUMN!r}, got {list(key_columns)}")
    keys: list[sql.Composable] = [
        sql.SQL("{} brindle_vector_cosine_ops").format(sql.Identifier(VECTOR_COLUMN))
    ]
    keys += [sql.Identifier(column) for column in key_columns[1:]]
    return sql.SQL(
        "CREATE INDEX {index} ON {table} USING brindle ({keys}) "
        "WITH (m = {m}, ef_construction = {ef_construction})"
    ).format(
        index=sql.Identifier(index_name),
        table=sql.Identifier(schema, TABLE),
        keys=sql.SQL(", ").join(keys),
        m=sql.Literal(m),
        ef_construction=sql.Literal(ef_construction),
    )


def pgvector_index_ddl(
    schema: str,
    dims: int,
    *,
    index_name: str = PGVECTOR_INDEX,
    m: int = M,
    ef_construction: int = EF_CONSTRUCTION,
) -> sql.Composed:
    """`CREATE INDEX` for the pgvector HNSW baseline, with the same build parameters."""
    return sql.SQL(
        "CREATE INDEX {index} ON {table} USING hnsw ({expression} vector_cosine_ops) "
        "WITH (m = {m}, ef_construction = {ef_construction})"
    ).format(
        index=sql.Identifier(index_name),
        table=sql.Identifier(schema, TABLE),
        expression=pgvector_embedding(dims),
        m=sql.Literal(m),
        ef_construction=sql.Literal(ef_construction),
    )


def brindle_probe_query(schema: str) -> sql.Composed:
    """A filtered ranked scan the Brindle index has to serve with `Index Cond`."""
    table = sql.Identifier(schema, TABLE)
    vector = sql.Identifier(VECTOR_COLUMN)
    return sql.SQL(
        "SELECT id FROM {table} WHERE {where} "
        "ORDER BY {vector} <=> (SELECT {vector} FROM {table} ORDER BY id LIMIT 1) LIMIT 10"
    ).format(table=table, vector=vector, where=sql.SQL(REPRESENTATIVE_FILTER))


def pgvector_probe_query(schema: str, dims: int) -> sql.Composed:
    """The same filtered scan as the post-filter baseline runs it."""
    table = sql.Identifier(schema, TABLE)
    expression = pgvector_embedding(dims)
    return sql.SQL(
        "SELECT id FROM {table} WHERE {where} "
        "ORDER BY {expression} <=> (SELECT {expression} FROM {table} ORDER BY id LIMIT 1) "
        "LIMIT 10"
    ).format(table=table, expression=expression, where=sql.SQL(REPRESENTATIVE_FILTER))


def plan_nodes(plan: PlanNode) -> Iterator[PlanNode]:
    """Every node of an `EXPLAIN (FORMAT JSON)` plan, depth first."""
    yield plan
    for child in plan.get("Plans", ()):
        yield from plan_nodes(child)


def _scans_of(plan: PlanNode, index_name: str) -> list[PlanNode]:
    return [node for node in plan_nodes(plan) if node.get("Index Name") == index_name]


def check_brindle_plan(plan: PlanNode, text: str) -> None:
    """The filter went into the Brindle scan, and the ordering came from it too.

    Checked on the Brindle scan node itself, not by searching the plan text: an
    `Index Cond` on some other node -- the subquery that fetches the query
    vector, say -- would otherwise pass for pushdown. A plan that applies the
    filter afterwards returns the same kind of rows, so nothing downstream would
    notice; this is where it is caught on the real table. `text` is the same plan
    as a person reads it, quoted in the error.
    """
    scans = _scans_of(plan, BRINDLE_INDEX)
    if not scans:
        raise IndexBuildError(f"the filtered query did not use {BRINDLE_INDEX}:\n{text}")
    scan = scans[0]
    condition = str(scan.get("Index Cond", ""))
    unpushed = [column for column in REPRESENTATIVE_COLUMNS if column not in condition]
    if unpushed:
        raise IndexBuildError(f"{', '.join(unpushed)} was not pushed into {BRINDLE_INDEX}:\n{text}")
    if "Filter" in scan:
        raise IndexBuildError(
            f"part of the filter was applied after the scan rather than inside it:\n{text}"
        )
    if "Order By" not in scan:
        raise IndexBuildError(f"the distance ordering was not served by {BRINDLE_INDEX}:\n{text}")


def check_pgvector_plan(plan: PlanNode, text: str) -> None:
    """The baseline query reaches the HNSW index, and its ranking comes from it.

    The filter is applied after this scan -- that is the post-filter baseline
    -- but the distance ordering has to be the index's: an index used only to
    fetch rows that are then sorted is exact search under another name.
    """
    scans = _scans_of(plan, PGVECTOR_INDEX)
    if not scans:
        raise IndexBuildError(
            f"the pgvector baseline query did not use {PGVECTOR_INDEX}; a sequential "
            f"scan would make the baseline exact search under another name:\n{text}"
        )
    if "Order By" not in scans[0]:
        raise IndexBuildError(
            f"the pgvector baseline query used {PGVECTOR_INDEX} but not for its distance "
            f"ordering:\n{text}"
        )


_PLAN_DETAILS: Final = ("Index Cond", "Order By", "Filter", "Sort Key")


def render_plan(plan: PlanNode) -> str:
    """The checked plan as a person reads it, rendered from the same tree.

    Rendered rather than asked for twice: two EXPLAINs plan the query twice, and
    the one printed as proof could differ from the one that was checked.
    """
    lines: list[str] = []

    def walk(node: PlanNode, depth: int) -> None:
        indent = "  " * depth
        head = str(node.get("Node Type", "?"))
        if "Index Name" in node:
            head += f" using {node['Index Name']}"
        if "Relation Name" in node:
            head += f" on {node['Relation Name']}"
        relationship = node.get("Parent Relationship")
        if relationship in ("InitPlan", "SubPlan"):
            head = f"{relationship}: {head}"
        lines.append(f"{indent}{'->  ' if depth else ''}{head}")
        for key in _PLAN_DETAILS:
            if key in node:
                value = node[key]
                shown = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
                # Under the node's name, past its arrow, as psql aligns it.
                lines.append(f"{indent}{'      ' if depth else '  '}{key}: {shown}")
        for child in node.get("Plans", ()):
            walk(child, depth + 1)

    walk(plan, 0)
    return "\n".join(lines)


def format_bytes(size: int) -> str:
    """A size the way a person reads it: 171.9 MiB, not 180224000.

    Binary units, labelled as such: the divisor is 1024, and "MB" would put a
    published size about 5% under the decimal figure another tool reports.
    """
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")  # pragma: no cover


# --------------------------------------------------------------------- I/O --

Stage = Callable[[str], None]


def _ignore(_message: str) -> None:
    return None


def _one_row(row: tuple[object, ...] | None, what: str) -> tuple[object, ...]:
    """A row a query always returns -- an aggregate, a size -- or a loud failure."""
    if row is None:
        raise IndexBuildError(f"the database returned no row for {what}")
    return row


def table_schema(conn: Connection) -> str:
    """The schema `listings` resolves to on this connection's search path.

    Every name below is qualified with it. An unqualified `DROP INDEX IF EXISTS`
    walks the search path, so a build pointed at a test schema that does not
    hold the index yet would find -- and drop -- the real one in `public`.
    """
    row = conn.execute(
        "SELECT n.nspname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE c.oid = to_regclass(%s)",
        (TABLE,),
    ).fetchone()
    if row is None:
        raise IndexBuildError(f"there is no {TABLE} table: run `scout data migrate` first")
    return str(row[0])


def preflight(conn: Connection, schema: str, *, dims: int) -> Preflight:
    """Every refusal, before the build. Call with writers locked out of `listings`."""
    table = sql.Identifier(schema, TABLE)
    vector = sql.Identifier(VECTOR_COLUMN)

    # Checked here rather than discovered by the INSERT that records the build:
    # by then the new index has replaced the old one, and it would be live with
    # no record of how it was built.
    for needed in ("index_builds", "amenities"):
        found = _one_row(
            conn.execute(
                "SELECT to_regclass(%s) IS NOT NULL",
                (sql.Identifier(schema, needed).as_string(conn),),
            ).fetchone(),
            f"whether {needed} exists",
        )
        if not found[0]:
            raise IndexBuildError(
                f"there is no {needed} table in {schema}: run `scout data migrate` first"
            )

    counted = _one_row(
        conn.execute(
            sql.SQL(
                "SELECT count(*), count(*) FILTER (WHERE {vector} IS NULL) FROM {table}"
            ).format(vector=vector, table=table)
        ).fetchone(),
        "the listing count",
    )
    listings, without_embedding = int(str(counted[0])), int(str(counted[1]))
    if listings == 0:
        raise IndexBuildError("there are no listings to index: run `scout data load` first")
    if without_embedding:
        raise IndexBuildError(
            f"{without_embedding:,} of {listings:,} listings have no embedding. A ranked "
            "scan skips a NULL vector without an error, so they would be missing from "
            "every search. Run `scout data embed` and build again"
        )

    width = sql.SQL("cardinality({}::real[])").format(vector)
    wrong_width = _one_row(
        conn.execute(
            sql.SQL("SELECT count(*), min({w}), max({w}) FROM {table} WHERE {w} <> %s").format(
                w=width, table=table
            ),
            (dims,),
        ).fetchone(),
        "the embedding widths",
    )
    if int(str(wrong_width[0])):
        raise IndexBuildError(
            f"{int(str(wrong_width[0])):,} listings have an embedding that is not {dims} "
            f"dimensions wide (between {wrong_width[1]} and {wrong_width[2]}); "
            "SCOUT_EMBEDDING_DIMS and the stored vectors disagree. Re-embed, or fix the setting"
        )

    # Zero length is tested as every component equal to zero rather than as a
    # sum of squares: squaring a real underflows below ~1e-23, and the real
    # London embeddings have components that small.
    # pgvector refuses NaN and infinity in a vector, so either would fail the
    # baseline build minutes in; and its cosine index silently leaves out a
    # zero vector, so the baseline would never return that listing while the
    # record counted it as indexed. `scout data embed` writes neither, but the
    # index is built on whatever the table holds.
    unusable = _one_row(
        conn.execute(
            sql.SQL(
                "SELECT count(*) FROM {table} t WHERE EXISTS ("
                "SELECT 1 FROM unnest(t.{vector}::real[]) x "
                "WHERE x IN ('NaN'::real, 'Infinity'::real, '-Infinity'::real)"
                ") OR (SELECT bool_and(x = 0) FROM unnest(t.{vector}::real[]) x)"
            ).format(table=table, vector=vector)
        ).fetchone(),
        "the unusable vectors",
    )
    if int(str(unusable[0])):
        raise IndexBuildError(
            f"{int(str(unusable[0])):,} listings have an embedding with a NaN or infinite "
            "component, or no length at all; neither ranks by cosine distance. Clear "
            "those embeddings and run `scout data embed` to encode them again"
        )

    in_database = tuple(
        str(row[0])
        for row in conn.execute(
            sql.SQL("SELECT DISTINCT indexed_column FROM {} WHERE is_indexed ORDER BY 1").format(
                sql.Identifier(schema, "amenities")
            )
        ).fetchall()
    )
    on_listings = tuple(
        str(row[0])
        for row in conn.execute(
            "SELECT attname FROM pg_attribute "
            "WHERE attrelid = %s::regclass AND atttypid = 'bool'::regtype "
            "AND attnum > 0 AND NOT attisdropped",
            (table.as_string(conn),),
        ).fetchall()
    )
    in_code = indexed_amenity_columns()
    unnamed = check_amenity_columns(in_database, on_listings, in_code)
    # The order is the code's -- the one the unit tests pin and the schema
    # declares -- rather than the alphabetical order the query returned.
    return Preflight(
        listings=listings,
        amenity_columns=in_code,
        key_columns=plan_key_columns(in_code),
        unnamed_amenity_columns=unnamed,
    )


def _numbers(version: str) -> tuple[int, ...]:
    """A version as something that compares: 0.10.0 is later than 0.9.0."""
    return tuple(int(part) for part in re.findall(r"\d+", version))


def stale_extensions(conn: Connection) -> str | None:
    """Why this database's extensions do not suit this code, or ``None`` if they do.

    Two ways to get here, both by updating the code of a database that was set up earlier.
    The server is still the old one, whose Brindle this code would misread. Or the server is
    new and the database is not: the library changes with the image, and the database keeps
    what the old one created until it is moved across. Brindle's old index cannot be read
    then, and a new one would be recorded under the old version.
    """
    rows = conn.execute(
        "SELECT name, installed_version, default_version FROM pg_available_extensions "
        "WHERE name IN ('brindle', 'vector') AND installed_version IS NOT NULL ORDER BY name"
    ).fetchall()
    for name, _, server in rows:
        if name == "brindle" and _numbers(server) < _numbers(OLDEST_BRINDLE):
            why = f"the database server runs Brindle {server}, and Scout needs {OLDEST_BRINDLE}"
            return f"{why} or later. docs/DEVELOPMENT.md § 4 says what to do"
    apart = [f"{name} {here} (the server has {has})" for name, here, has in rows if here != has]
    if not apart:
        return None
    return (
        f"this database was set up with {' and '.join(apart)}. "
        "docs/DEVELOPMENT.md § 4 says what to do"
    )


def _extension_version(conn: Connection, extension: str) -> str:
    row = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = %s", (extension,)
    ).fetchone()
    if row is None:
        raise IndexBuildError(f"the {extension} extension is not installed in this database")
    return str(row[0])


@dataclass(frozen=True)
class _Pending:
    """A finished build under its temporary name, not yet swapped in."""

    index_name: str
    building: str
    access_method: AccessMethod
    key_columns: tuple[str, ...]
    build_seconds: float
    extension_version: str
    # The rows this build read, under its own lock. Each build counts its own:
    # writers may run between the two builds.
    rows_indexed: int
    # Read back from the server inside the build's transaction, not copied
    # from the constants that asked for them: the record states what the
    # build ran with, so a lost set_config cannot leave a claim behind.
    maintenance_work_mem: str
    parallel_workers: int


def _build_beside(
    conn: Connection,
    schema: str,
    *,
    index_name: str,
    access_method: AccessMethod,
    extension: str,
    dims: int,
    ddl: Callable[[Preflight, str], sql.Composed],
    key_columns: Callable[[Preflight], tuple[str, ...]],
    on_stage: Stage,
) -> tuple[_Pending, Preflight]:
    """Lock out writers, check everything, and build under a temporary name.

    The temporary name is free: `_build_both` dropped any leftover first.

    Commits on its own, so a finished build survives whatever fails after it.
    Readers keep using the previous index throughout: nothing here drops it.
    """
    building = index_name + BUILDING_SUFFIX
    with conn.transaction():
        # statement_timeout off for this transaction, before anything that can
        # take long -- the lock wait, the scan over every vector, the build: a
        # role or database default sized for queries would cancel them, and a
        # cancelled lock wait would hide which session was holding the table.
        conn.execute("SELECT set_config('statement_timeout', '0', true)")
        _lock_for(conn, BUILD_LOCK_TIMEOUT_MS)
        try:
            # SHARE blocks writers and not readers, and is the lock CREATE
            # INDEX takes anyway. Taken first, so nothing the checks below
            # establish can change before the build reads the rows.
            conn.execute(
                sql.SQL("LOCK TABLE {} IN SHARE MODE").format(sql.Identifier(schema, TABLE))
            )
        except psycopg.errors.LockNotAvailable as exc:
            raise IndexBuildError(
                f"another session has held a write on {TABLE} for over "
                f"{BUILD_LOCK_TIMEOUT_MS / 1000:g}s. Find it in pg_stat_activity -- often a "
                "transaction left idle -- and build again once it ends"
            ) from exc
        # The build itself may take minutes; it waits on nothing.
        _lock_for(conn, 0)
        checked = preflight(conn, schema, dims=dims)
        version = _extension_version(conn, extension)
        conn.execute(
            "SELECT set_config('maintenance_work_mem', %s, true), "
            "set_config('max_parallel_maintenance_workers', %s, true)",
            (MAINTENANCE_WORK_MEM, str(PARALLEL_WORKERS)),
        )
        applied = _one_row(
            conn.execute(
                "SELECT current_setting('maintenance_work_mem'), "
                "current_setting('max_parallel_maintenance_workers')::int4"
            ).fetchone(),
            "the build settings",
        )
        columns = key_columns(checked)
        on_stage(
            f"building {index_name} ({access_method}, {len(columns)} key column"
            f"{'' if len(columns) == 1 else 's'}) over {checked.listings:,} listings"
        )
        started = time.monotonic()
        conn.execute(ddl(checked, building))
        build_seconds = time.monotonic() - started
    pending = _Pending(
        index_name=index_name,
        building=building,
        access_method=access_method,
        key_columns=columns,
        build_seconds=build_seconds,
        extension_version=version,
        rows_indexed=checked.listings,
        maintenance_work_mem=str(applied[0]),
        parallel_workers=int(str(applied[1])),
    )
    return pending, checked


def _lock_for(conn: Connection, timeout_ms: int) -> None:
    """Bound how long the rest of this transaction waits for a lock; 0 is no bound."""
    conn.execute("SELECT set_config('lock_timeout', %s, true)", (f"{timeout_ms}ms",))


def _lock_bounded(conn: Connection) -> None:
    """The swap's and the cleanup's lock wait: bounded by lock_timeout alone.

    statement_timeout goes off first. A role default shorter than the lock
    timeout would cancel the wait as a different error, and the retry that
    waits out a busy reader would never happen.
    """
    conn.execute("SELECT set_config('statement_timeout', '0', true)")
    _lock_for(conn, SWAP_LOCK_TIMEOUT_MS)


def _drop_leftover(conn: Connection, schema: str, building: str) -> None:
    """Drop a temporary index, without queueing readers behind the lock it needs.

    DROP INDEX needs an exclusive lock on the table. Waiting for it unbounded
    behind a long reader would make every later reader wait too.
    """
    try:
        with conn.transaction():
            _lock_bounded(conn)
            conn.execute(
                sql.SQL("DROP INDEX IF EXISTS {}").format(sql.Identifier(schema, building))
            )
    except psycopg.errors.LockNotAvailable as exc:
        raise IndexBuildError(
            f"another session holds {TABLE}, so the leftover {schema}.{building} from an "
            "earlier run cannot be dropped yet. Find it in pg_stat_activity, and build "
            "again once it ends"
        ) from exc


def _abandon(conn: Connection, schema: str, pending: Sequence[_Pending]) -> str:
    """Drop finished builds that will not be swapped in; say what could not be."""
    left: list[str] = []
    for build in pending:
        if conn.broken:
            # Nothing more can be done on this connection; name what is left
            # rather than replacing the error that broke it with a new one.
            left.append(f"{schema}.{build.building}")
            continue
        try:
            exists = _one_row(
                conn.execute(
                    "SELECT to_regclass(%s) IS NOT NULL",
                    (sql.Identifier(schema, build.building).as_string(conn),),
                ).fetchone(),
                f"whether {build.building} exists",
            )
            if not exists[0]:
                # Interrupted as the swap committed: it was renamed, not lost.
                return (
                    "The run stopped as the new indexes were being swapped in, and the swap "
                    "may have committed; the newest rows in index_builds say which pair is live"
                )
            _drop_leftover(conn, schema, build.building)
        except (IndexBuildError, psycopg.Error):
            left.append(f"{schema}.{build.building}")
    if not left:
        return "The finished builds were dropped; the previous indexes are unchanged"
    return (
        f"The finished builds are left as {', '.join(left)}, live indexes that slow every "
        "write; the next `scout data index` drops them. The previous indexes are unchanged"
    )


def _swap_in(
    conn: Connection,
    schema: str,
    pending: Sequence[_Pending],
    *,
    record: Callable[[_Pending, int], IndexBuild],
) -> tuple[IndexBuild, ...]:
    """Replace every index with its finished build, and record each -- together.

    One transaction for all of them: the Brindle index and its baseline are a
    pair, and a run that replaced one and not the other would leave the
    evaluation comparing indexes built over different data. Each swap's
    `index_builds` row commits with it, so the newest record always describes
    the live index.

    Waits for the exclusive lock a bounded time per attempt, rather than
    queueing every later reader behind it. If every attempt is refused, the
    caller drops the finished builds, and the previous indexes are left as
    they were.
    """
    refused: psycopg.errors.LockNotAvailable | None = None
    for attempt in range(1, SWAP_ATTEMPTS + 1):
        try:
            with conn.transaction():
                _lock_bounded(conn)
                builds = []
                for build in pending:
                    qualified = sql.Identifier(schema, build.index_name)
                    conn.execute(sql.SQL("DROP INDEX IF EXISTS {}").format(qualified))
                    conn.execute(
                        sql.SQL("ALTER INDEX {} RENAME TO {}").format(
                            sql.Identifier(schema, build.building),
                            sql.Identifier(build.index_name),
                        )
                    )
                    size = _one_row(
                        conn.execute(
                            "SELECT pg_relation_size(%s::regclass)",
                            (qualified.as_string(conn),),
                        ).fetchone(),
                        f"the size of {build.index_name}",
                    )
                    builds.append(record(build, int(str(size[0]))))
                return tuple(builds)
        except psycopg.errors.LockNotAvailable as exc:
            refused = exc
            if attempt < SWAP_ATTEMPTS:
                time.sleep(SWAP_RETRY_PAUSE_S)

    waited = SWAP_ATTEMPTS * SWAP_LOCK_TIMEOUT_MS / 1000
    raise IndexBuildError(
        f"another session held {TABLE} for over {waited:g}s while the new indexes were "
        "being swapped in. Find it in pg_stat_activity, and build again once it ends"
    ) from refused


def _record(conn: Connection, schema: str, build: IndexBuild) -> None:
    conn.execute(
        sql.SQL(
            "INSERT INTO {} (index_name, access_method, key_columns, m, ef_construction, "
            "ef_search, dims, maintenance_work_mem, parallel_workers, rows_indexed, "
            "build_seconds, size_bytes, extension_version) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
        ).format(sql.Identifier(schema, "index_builds")),
        (
            build.index_name,
            build.access_method,
            list(build.key_columns),
            build.m,
            build.ef_construction,
            build.ef_search,
            build.dims,
            build.maintenance_work_mem,
            build.parallel_workers,
            build.rows_indexed,
            build.build_seconds,
            build.size_bytes,
            build.extension_version,
        ),
    )


def _set_ef_search(conn: Connection, ef_search: int) -> None:
    """Both indexes' query-time breadth, for the current transaction.

    Set for pgvector too: its default is 40, and a baseline queried at 40
    against Brindle at 100 would be compared on search effort, not filtering.
    `index_builds.ef_search` records the one value both are queried at.
    """
    conn.execute(
        "SELECT set_config('brindle.ef_search', %s, true), set_config('hnsw.ef_search', %s, true)",
        (str(ef_search), str(ef_search)),
    )


def explain(conn: Connection, query: sql.Composed, *, ef_search: int) -> PlanNode:
    """How a vector index would answer `query`, as a tree of plan nodes.

    At the ef_search Scout queries with, and with Postgres steered away from reading the
    whole table, so that the plan says what the index can do and not what is cheapest.
    """
    with conn.transaction():
        _set_ef_search(conn, ef_search)
        conn.execute(_STEER_TO_AN_INDEX)
        row = _one_row(
            conn.execute(sql.SQL("EXPLAIN (COSTS OFF, FORMAT JSON) {}").format(query)).fetchone(),
            "the query plan",
        )
    document = row[0]
    if not isinstance(document, list) or not document or "Plan" not in document[0]:
        raise IndexBuildError(f"EXPLAIN returned a plan in an unexpected shape: {document!r}")
    plan: PlanNode = document[0]["Plan"]
    return plan


def build_indexes(
    conn: Connection, *, dims: int, ef_search: int, on_stage: Stage = _ignore
) -> IndexReport:
    """Build both indexes on `listings`, record them, and prove each is used.

    Both are built beside the indexes they replace, then swapped in together;
    until then the previous pair stays in place and in use, and a refusal or a
    failure leaves it exactly as it was. After the swap -- ANALYZE and the plan
    checks -- the new pair is live, and every error says so. Raises `IndexBuildError`
    for every refusal and every database error, and when a finished index is
    not used the way it was built to be.

    `conn` must be autocommit. Each step commits on its own; on a connection
    with an open transaction every step would instead be a savepoint inside one
    transaction, and a failure at the end would roll back minutes of builds.
    """
    if not 1 <= ef_search <= PGVECTOR_MAX_EF_SEARCH:
        raise IndexBuildError(
            f"ef_search {ef_search} is outside 1..{PGVECTOR_MAX_EF_SEARCH}, the range pgvector "
            "accepts for hnsw.ef_search. Both indexes are queried at one value, so the "
            "baseline could not be queried at this one. Lower SCOUT_EF_SEARCH"
        )
    if dims > PGVECTOR_MAX_HNSW_DIMS:
        raise IndexBuildError(
            f"{dims}-dimension vectors are wider than the {PGVECTOR_MAX_HNSW_DIMS} pgvector's "
            "HNSW index accepts, so the baseline could not be built. Refused before the "
            "Brindle build rather than after it"
        )
    if not conn.autocommit:
        raise IndexBuildError(
            "build_indexes needs an autocommit connection, so each build commits on its "
            "own and a later failure cannot roll back a finished one"
        )
    try:
        schema = table_schema(conn)
        # Both extensions before either build: a missing pgvector found after
        # the Brindle build would cost minutes to say so.
        _extension_version(conn, "brindle")
        _extension_version(conn, "vector")
        stale = stale_extensions(conn)
        if stale is not None:
            raise IndexBuildError(stale)
        lock_key = _RUN_LOCK_PREFIX + schema
        _take_run_lock(conn, lock_key)
        try:
            report = _build_both(conn, schema, dims=dims, ef_search=ef_search, on_stage=on_stage)
        except BaseException as exc:
            _release_run_lock(conn, lock_key, in_flight=exc, on_stage=on_stage)
            raise
        _release_run_lock(conn, lock_key, in_flight=None, on_stage=on_stage)
    except psycopg.Error as exc:
        wrapped = IndexBuildError(f"the index build failed in the database: {exc}")
        for note in getattr(exc, "__notes__", ()):
            wrapped.add_note(note)
        raise wrapped from exc
    return report


def _release_run_lock(
    conn: Connection, key: str, *, in_flight: BaseException | None, on_stage: Stage
) -> None:
    """Release the run lock without letting its failure misreport the run.

    A broken connection has already released its session locks. Otherwise a
    failed unlock is attached to the error already on its way out -- which
    names the leftover indexes, if any -- rather than replacing it; and after
    a run that succeeded it is reported as what it is, not as a failed build.
    Closing the session releases the lock either way.
    """
    if conn.broken:
        return
    try:
        conn.execute("SELECT pg_advisory_unlock(hashtext(%s))", (key,))
    except psycopg.Error as exc:
        message = f"Releasing the run lock failed ({exc}); closing the connection releases it"
        if in_flight is None:
            on_stage(message)
        else:
            in_flight.add_note(message)


def _take_run_lock(conn: Connection, key: str) -> None:
    row = _one_row(
        conn.execute("SELECT pg_try_advisory_lock(hashtext(%s))", (key,)).fetchone(),
        "the run lock",
    )
    if not row[0]:
        raise IndexBuildError(
            "another `scout data index` is running against this schema; wait for it "
            "to finish rather than racing it for the same temporary indexes"
        )


def _build_both(
    conn: Connection, schema: str, *, dims: int, ef_search: int, on_stage: Stage
) -> IndexReport:
    """Both builds, the swap, ANALYZE, and the plan checks -- under the run lock."""
    finished: list[_Pending] = []
    # Both leftovers from a failed run go first: one that cannot be dropped
    # should refuse the run now, not after a Brindle build of several minutes.
    for index_name in (BRINDLE_INDEX, PGVECTOR_INDEX):
        _drop_leftover(conn, schema, index_name + BUILDING_SUFFIX)

    def record(pending: _Pending, size_bytes: int) -> IndexBuild:
        build = IndexBuild(
            index_name=pending.index_name,
            access_method=pending.access_method,
            key_columns=pending.key_columns,
            m=M,
            ef_construction=EF_CONSTRUCTION,
            ef_search=ef_search,
            dims=dims,
            maintenance_work_mem=pending.maintenance_work_mem,
            parallel_workers=pending.parallel_workers,
            rows_indexed=pending.rows_indexed,
            build_seconds=pending.build_seconds,
            size_bytes=size_bytes,
            extension_version=pending.extension_version,
        )
        _record(conn, schema, build)
        return build

    # From the first committed build until the swap commits, any way out --
    # a refusal, a database error, a dropped connection, Ctrl-C -- drops the
    # finished builds, or names the ones it cannot. A finished build left
    # behind is a live index every write maintains.
    try:
        brindle, checked = _build_beside(
            conn,
            schema,
            index_name=BRINDLE_INDEX,
            access_method="brindle",
            extension="brindle",
            dims=dims,
            ddl=lambda checked, name: brindle_index_ddl(
                schema, checked.key_columns, index_name=name
            ),
            key_columns=lambda checked: checked.key_columns,
            on_stage=on_stage,
        )
        finished.append(brindle)
        baseline, _ = _build_beside(
            conn,
            schema,
            index_name=PGVECTOR_INDEX,
            access_method="hnsw",
            extension="vector",
            dims=dims,
            ddl=lambda _checked, name: pgvector_index_ddl(schema, dims, index_name=name),
            key_columns=lambda _checked: (pgvector_embedding(dims).as_string(conn),),
            on_stage=on_stage,
        )
        finished.append(baseline)
        on_stage("swapping the new indexes in")
        builds = _swap_in(conn, schema, finished, record=record)
    except (IndexBuildError, psycopg.Error) as exc:
        if not finished:
            raise
        raise IndexBuildError(f"{exc}. {_abandon(conn, schema, finished)}") from exc
    except BaseException as exc:
        if finished:
            exc.add_note(_abandon(conn, schema, finished))
        else:
            exc.add_note("Nothing was built; the previous indexes are unchanged")
        raise

    # The new pair is live and recorded from here on. Whatever stops the run
    # now has to say so, rather than read as a rebuild that never happened.
    swapped = "The new indexes are live and recorded; only the plan check did not finish"
    checked_live = "The new indexes are live and recorded, and the plan check failed on them"
    try:
        on_stage(f"analyzing {TABLE}")
        with conn.transaction():
            conn.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(schema, TABLE)))
        brindle_tree = explain(conn, brindle_probe_query(schema), ef_search=ef_search)
        pgvector_tree = explain(conn, pgvector_probe_query(schema, dims), ef_search=ef_search)
        # Checked after the swap: the indexes are real either way, and the
        # message says what is wrong with them rather than discarding minutes
        # of build work to say it.
        brindle_plan, pgvector_plan = render_plan(brindle_tree), render_plan(pgvector_tree)
        check_brindle_plan(brindle_tree, brindle_plan)
        check_pgvector_plan(pgvector_tree, pgvector_plan)
    except (IndexBuildError, psycopg.Error) as exc:
        raise IndexBuildError(f"{exc}. {checked_live}") from exc
    except BaseException as exc:
        exc.add_note(swapped)
        raise
    return IndexReport(
        builds=builds,
        brindle_plan=brindle_plan,
        pgvector_plan=pgvector_plan,
        unnamed_amenity_columns=checked.unnamed_amenity_columns,
    )
