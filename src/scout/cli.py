"""Scout's command-line interface.

`scout ask` is the product; `scout data` builds what it searches; `scout doctor`
answers "is my environment actually working?" without needing either.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Annotated

import psycopg
import typer
from psycopg.rows import TupleRow

from scout import __version__
from scout.config import Settings, get_settings
from scout.data.amenities import (
    AmenityError,
    backfill_amenity_columns,
    read_amenity_report,
    render_report,
)
from scout.data.document import DocumentError, read_document, write_documents
from scout.data.embed import (
    EmbeddingError,
    Encoder,
    Progress,
    embed_listings,
    format_duration,
    load_encoder,
)
from scout.data.index import IndexBuildError, build_indexes, format_bytes
from scout.data.load import LoadError, load_data
from scout.data.migrate import MigrationError, run_migrations

app = typer.Typer(
    name="scout",
    help="Agentic search over short-term rental listings.",
    no_args_is_help=True,
    add_completion=False,
)
data_app = typer.Typer(name="data", help="Load, embed, and index the listing data.")
app.add_typer(data_app)


class NotImplementedYetError(typer.Exit):
    """A command whose milestone has not landed yet.

    Exits non-zero with a specific message rather than pretending to succeed —
    a stub that prints nothing and returns 0 is how a broken pipeline looks green.
    """

    def __init__(self, what: str, milestone: str) -> None:
        typer.secho(
            f"{what} is not implemented yet (lands in {milestone}).",
            fg=typer.colors.YELLOW,
            err=True,
        )
        super().__init__(code=2)


@app.command()
def version() -> None:
    """Print Scout's version."""
    print(f"scout {__version__}")


@app.command()
def doctor() -> None:
    """Check that the database, extensions, and configuration are usable."""
    settings = get_settings()
    ok = True

    print(f"scout {__version__}")
    print(f"  llm backend    : {settings.llm_backend}")
    print(f"  parse / agent  : {settings.model_parse} / {settings.model_agent}")
    print(f"  answer         : {settings.model_answer}")
    print(f"  embedding      : {settings.embedding_model} ({settings.embedding_dims}d)")
    print(f"  ef_search      : {settings.ef_search} (candidate pool {settings.candidate_pool})")
    print(f"  mode           : {settings.mode}")
    print(
        f"  agent limits   : {settings.max_tool_calls} tool calls, "
        f"{settings.max_searches} searches, ${settings.max_query_cost_usd:.2f}, "
        f"{settings.query_timeout_s:.0f}s"
    )

    if settings.llm_backend == "anthropic" and settings.anthropic_api_key is None:
        typer.secho("  ANTHROPIC_API_KEY is not set", fg=typer.colors.RED, err=True)
        ok = False

    ok = _check_database(settings) and ok

    if not ok:
        raise typer.Exit(code=1)
    typer.secho("environment looks good", fg=typer.colors.GREEN)


def _check_database(settings: Settings) -> bool:
    """Report on the database and the two extensions Scout compares."""
    try:
        with psycopg.connect(settings.database_url, connect_timeout=5) as conn:
            server = conn.execute("SHOW server_version").fetchone()
            extensions = conn.execute(
                "SELECT extname, extversion FROM pg_extension "
                "WHERE extname IN ('brindle', 'vector') ORDER BY extname"
            ).fetchall()
    except psycopg.Error as exc:
        typer.secho(f"  database unreachable: {exc}", fg=typer.colors.RED, err=True)
        typer.secho("  start it with: docker compose up -d", err=True)
        return False

    print(f"  postgres       : {server[0] if server else 'unknown'}")

    found: dict[str, str] = dict(extensions)
    ok = True
    for required in ("brindle", "vector"):
        if required in found:
            print(f"  {required:<15}: {found[required]}")
        else:
            typer.secho(f"  {required:<15}: MISSING", fg=typer.colors.RED, err=True)
            ok = False
    return ok


@app.command()
def ask(
    query: Annotated[str, typer.Argument(help="What you are looking for, in plain English.")],
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            help="agent: Claude chooses which tool to call. fixed: the hardcoded path.",
        ),
    ] = "agent",
    json_output: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
    trace: Annotated[
        bool,
        typer.Option("--trace", help="Print the step table: latency, tokens, and cost per step."),
    ] = False,
    no_relax: Annotated[
        bool,
        typer.Option(
            "--no-relax", help="Fixed mode only: search once, never relax. For comparison."
        ),
    ] = False,
) -> None:
    """Search listings with a natural-language request."""
    del query, mode, json_output, trace, no_relax
    raise NotImplementedYetError("scout ask", "M2")


@app.command()
def trace(
    run_id: Annotated[str, typer.Argument(help="The run to replay, as printed by `scout ask`.")],
    json_output: Annotated[bool, typer.Option("--json", help="Machine-readable output.")] = False,
) -> None:
    """Print a stored run: every step, its latency, tokens, and cost."""
    del run_id, json_output
    raise NotImplementedYetError("scout trace", "M3.5")


@app.command()
def runs(
    last: Annotated[int, typer.Option("--last", help="How many recent runs to list.")] = 20,
) -> None:
    """List recent runs with their query, mode, step count, latency, and cost."""
    del last
    raise NotImplementedYetError("scout runs", "M3.5")


@data_app.command("load")
def data_load(
    quiet: Annotated[
        bool, typer.Option("--quiet", help="Print the summary only, without per-stage progress.")
    ] = False,
) -> None:
    """Load the Inside Airbnb CSVs into PostgreSQL, dropping personal fields."""
    settings = get_settings()
    # Progress goes to stderr, so the summary on stdout stays pipeable.
    logging.basicConfig(
        level=logging.WARNING if quiet else logging.INFO,
        format="%(message)s",
        stream=sys.stderr,
    )
    try:
        report = load_data(settings)
    except LoadError as exc:
        typer.secho(f"load failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    print(f"loaded the {report.snapshot_date} {report.city} snapshot in {report.elapsed_s:.0f}s")
    print(f"  listings       : {report.listings_loaded:,} of {report.listings_seen:,} rows")
    if report.listings_rejected:
        reasons = ", ".join(f"{column}: {count}" for column, count in report.listing_rejections)
        print(f"  rejected       : {report.listings_rejected:,} ({reasons})")
    if report.listings_duplicated:
        print(f"  duplicates     : {report.listings_duplicated:,} repeated ids, first kept")
    if report.listings_removed:
        print(f"  removed        : {report.listings_removed:,} no longer in the snapshot")
    print(f"  reviews        : {report.reviews_kept:,} kept of {report.reviews_seen:,} rows")
    if report.reviews_without_listing:
        print(f"  orphan reviews : {report.reviews_without_listing:,} for an unknown listing")
    print(
        f"  lookups        : {report.neighbourhoods} neighbourhoods, "
        f"{report.room_types} room types, {report.property_types} property types "
        f"({report.property_types_collapsed} collapsed), {report.amenities:,} amenities"
    )
    print(f"  documents      : {report.documents_changed:,} rewritten")


@data_app.command("amenities")
def data_amenities(
    report: Annotated[
        bool,
        typer.Option(
            "--report",
            help=(
                "Rank the amenity groups by how many listings have them. "
                "The default, and printed after --backfill when both are given."
            ),
        ),
    ] = False,
    backfill: Annotated[
        bool,
        typer.Option(
            "--backfill",
            help="Recompute the indexed amenity booleans from each listing's amenity list.",
        ),
    ] = False,
) -> None:
    """Rank the amenity groups, or derive the indexed boolean columns from them.

    With neither flag, prints the report: that is the read-only answer to "what
    is in this data", and the one worth running by accident.
    """
    settings = get_settings()
    try:
        conn = psycopg.connect(settings.database_url, connect_timeout=5)
    except psycopg.Error as exc:
        typer.secho(f"database unreachable: {exc}", fg=typer.colors.RED, err=True)
        typer.secho("start it with: docker compose up -d", err=True)
        raise typer.Exit(code=1) from exc

    try:
        with conn:
            if backfill:
                # One transaction: half-derived booleans are worse than none,
                # because nothing downstream can tell which half is current.
                with conn.transaction():
                    written = backfill_amenity_columns(conn)
                print(
                    f"derived {len(written.columns)} amenity columns over "
                    f"{written.listings:,} listings "
                    f"({written.listings_changed:,} rows changed)"
                )
                for column in written.columns:
                    listings = written.per_column.get(column, 0)
                    share = listings / written.listings * 100 if written.listings else 0.0
                    print(f"  {column:<26} {listings:>8,}  {share:5.2f}%")
                print(
                    f"  {'amenities.indexed_column':<26} {written.lookup_rows_flagged:>8,} "
                    f"lookup rows ({written.lookup_rows_changed:,} changed)"
                )
                print(
                    f"  {'amenities.is_canonical':<26} {written.lookup_rows_canonical:>8,} "
                    f"names offered to the parse vocabulary"
                )
                if written.columns_without_a_name:
                    # Filterable, but no loaded spelling names it, so no prompt
                    # can offer it. Worth saying out loud rather than leaving to
                    # whoever counts the rows in the vocabulary.
                    typer.secho(
                        f"  no loaded amenity names: {', '.join(written.columns_without_a_name)}",
                        fg=typer.colors.YELLOW,
                        err=True,
                    )
            if report or not backfill:
                print(render_report(read_amenity_report(conn)))
    except AmenityError as exc:
        typer.secho(f"amenities failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except psycopg.Error as exc:
        # Everything inside already arrives as an AmenityError, so this is the
        # commit the context manager performs on the way out.
        typer.secho(f"could not commit the amenity columns: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


def _connect(settings: Settings, *, autocommit: bool = False) -> psycopg.Connection[TupleRow]:
    """Open the configured database, or exit with the reason and the fix."""
    try:
        return psycopg.connect(settings.database_url, connect_timeout=5, autocommit=autocommit)
    except psycopg.Error as exc:
        typer.secho(f"database unreachable: {exc}", fg=typer.colors.RED, err=True)
        typer.secho("start it with: docker compose up -d", err=True)
        raise typer.Exit(code=1) from exc


@data_app.command("docs")
def data_docs() -> None:
    """Rebuild every listing's document text, clearing the embedding of any that changed.

    `scout data load` already does this as its last step. This is for a database
    loaded before the template existed, or after the template changes.
    """
    settings = get_settings()
    try:
        with _connect(settings) as conn, conn.transaction():
            report = write_documents(conn)
    except DocumentError as exc:
        typer.secho(f"documents failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    except psycopg.Error as exc:
        typer.secho(f"could not commit the documents: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    print(f"built {report.listings:,} listing documents")
    print(f"  rewritten      : {report.changed:,} (their embeddings cleared)")
    print(f"  no reviews     : {report.without_reviews:,}")
    print(f"  no description : {report.without_description:,}")
    print(f"  longest        : {report.longest_words} words")


@data_app.command("show-doc")
def data_show_doc(
    listing_id: Annotated[
        # listings.id is int4: an id past its range is simply not a listing,
        # and saying so beats a database error about integer types.
        int, typer.Argument(help="Scout's listing id (listings.id).", min=1, max=2**31 - 1)
    ],
) -> None:
    """Print the document Scout embeds for one listing, and whether it is stored."""
    settings = get_settings()
    try:
        with _connect(settings) as conn:
            document = read_document(conn, listing_id)
    except DocumentError as exc:
        typer.secho(f"show-doc failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc
    if document is None:
        typer.secho(f"no listing has id {listing_id}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    print(document.built)
    # The status goes to stderr, so stdout is exactly the document and can be
    # piped into a tokenizer or a diff.
    words = len(document.built.split())
    if document.stored is None:
        status, colour = "not stored yet: run `scout data docs`", typer.colors.YELLOW
    elif document.stored == document.built:
        status, colour = "stored copy matches", typer.colors.GREEN
    else:
        status, colour = "stored copy is stale: run `scout data docs`", typer.colors.YELLOW
    reviews = len(document.reviews)
    summary = f"{words} words, {reviews} review{'' if reviews == 1 else 's'}; {status}"
    typer.secho(f"\n-- {summary}", fg=colour, err=True)


# A progress line per batch would be ~1,500 lines; one every few seconds is
# enough to see the rate settle and the ETA fall.
_PROGRESS_EVERY_S = 10.0


@data_app.command("embed")
def data_embed() -> None:
    """Embed every listing that has no embedding yet. Interrupt and re-run to resume.

    Needs the optional `embed` extra (`uv sync --extra embed`). Exits non-zero
    unless every listing ends with a vector: a listing without one is silently
    absent from every search.
    """
    settings = get_settings()
    command_start = time.monotonic()
    last_report = 0.0

    def report_progress(progress: Progress) -> None:
        nonlocal last_report
        if progress.elapsed_s - last_report >= _PROGRESS_EVERY_S:
            last_report = progress.elapsed_s
            typer.echo(f"  {progress.describe()}", err=True)

    def make_encoder() -> Encoder:
        typer.echo(f"loading {settings.embedding_model} ...", err=True)
        return load_encoder(settings.embedding_model, settings.embedding_batch_size)

    # Connect before loading the model, so a database that is down costs a
    # second rather than a torch import and, the first time, a download.
    with _connect(settings) as conn:
        try:
            report = embed_listings(
                conn,
                make_encoder,
                dims=settings.embedding_dims,
                batch_size=settings.embedding_batch_size,
                on_progress=report_progress,
            )
        except EmbeddingError as exc:
            typer.secho(f"embed failed: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from exc
        except KeyboardInterrupt as exc:
            # Every committed batch is kept; the one in flight rolls back with
            # the connection. The NULL embeddings are the resume point.
            typer.secho("interrupted; re-run `scout data embed` to resume", err=True)
            raise typer.Exit(code=130) from exc
    wall_s = time.monotonic() - command_start

    if report.listings == 0:
        typer.secho(
            "no listings to embed: run `scout data load` first", fg=typer.colors.RED, err=True
        )
    print(f"embedded {report.embedded:,} listings in {report.batches:,} batches")
    if report.embedded:
        print(f"  model load : {format_duration(report.model_load_s)}")
        print(f"  encode     : {format_duration(report.elapsed_s)} ({report.rate:.1f} listings/s)")
    print(f"  wall time  : {format_duration(wall_s)} ({wall_s:.1f}s)")
    if report.missing:
        typer.secho(
            f"{report.missing:,} of {report.listings:,} listings still have no embedding "
            "and are invisible to search",
            fg=typer.colors.RED,
            err=True,
        )
        if report.missing_document:
            typer.secho(
                f"  {report.missing_document:,} have no document: run `scout data docs` first",
                err=True,
            )
        if report.missing > report.missing_document:
            typer.secho(
                "  the rest were interrupted or locked by a running load: "
                "re-run `scout data embed`",
                err=True,
            )
    # One rule for success, tested in the pure layer: the messages above are
    # what a person reads, this is what a script or the index build trusts.
    if not report.complete:
        raise typer.Exit(code=1)
    typer.secho(f"all {report.listings:,} listings have an embedding", fg=typer.colors.GREEN)


@data_app.command("index")
def data_index() -> None:
    """Build the Brindle index and the pgvector baselines, recording build times.

    Refuses, before anything is built, when a listing has no embedding or the index would
    need more than 32 key columns. Rebuilds an existing index from scratch.
    Exits non-zero unless both indexes are built and a filtered query uses each.
    """
    settings = get_settings()

    def report_stage(message: str) -> None:
        typer.echo(f"  {message} ...", err=True)

    typer.echo(
        "building indexes: Brindle's build is single-threaded and takes minutes on the full corpus",
        err=True,
    )
    # Autocommit: each build commits as it finishes, so a failure at the end --
    # a refused plan, a dropped connection -- cannot roll back a Brindle build
    # that took minutes.
    try:
        with _connect(settings, autocommit=True) as conn:
            report = build_indexes(
                conn,
                dims=settings.embedding_dims,
                ef_search=settings.ef_search,
                on_stage=report_stage,
            )
    except IndexBuildError as exc:
        typer.secho(f"index failed: {exc}", fg=typer.colors.RED, err=True)
        for note in getattr(exc, "__notes__", ()):
            typer.secho(f"  {note}", err=True)
        raise typer.Exit(code=1) from exc
    except KeyboardInterrupt as exc:
        # The build attaches what state it left: dropped builds, leftovers it
        # could not drop, or a new pair already swapped in.
        notes = getattr(exc, "__notes__", [])
        typer.secho(f"interrupted. {' '.join(notes)}".rstrip(), err=True)
        raise typer.Exit(code=130) from exc
    except psycopg.Error as exc:
        # build_indexes wraps its own database errors, so this is the
        # connection failing as it closes; every finished build is committed.
        typer.secho(f"the database connection failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    for build in report.builds:
        print(f"{build.index_name} ({build.access_method} {build.extension_version})")
        print(f"  key columns : {len(build.key_columns)}")
        print(f"  rows        : {build.rows_indexed:,}")
        print(
            f"  build time  : {format_duration(build.build_seconds)} ({build.build_seconds:.1f}s)"
        )
        print(f"  size        : {format_bytes(build.size_bytes)} ({build.size_bytes:,} bytes)")
    if report.unnamed_amenity_columns:
        # Indexed and valid, but false on every listing: no spelling in this
        # snapshot maps to them, so no filter on them can match anything.
        typer.secho(
            "  no loaded amenity names (false on every listing): "
            f"{', '.join(report.unnamed_amenity_columns)}",
            fg=typer.colors.YELLOW,
            err=True,
        )
    first = report.builds[0]
    print(
        f"built with m = {first.m}, ef_construction = {first.ef_construction}, "
        f"maintenance_work_mem = {first.maintenance_work_mem}, "
        f"{first.parallel_workers} parallel workers; queried at ef_search = {first.ef_search}"
    )
    print("recorded in index_builds")
    print("\nfiltered query plan (Brindle):")
    print("\n".join(f"  {line}" for line in report.brindle_plan.splitlines()))
    typer.secho("the filter is pushed into the Brindle index", fg=typer.colors.GREEN)


@data_app.command("migrate")
def data_migrate() -> None:
    """Create or update Scout's schema. Safe to run again; a no-op when current."""
    settings = get_settings()
    try:
        applied = run_migrations(settings.database_url)
    except MigrationError as exc:
        typer.secho(f"migration failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    if not applied:
        print("schema is up to date; nothing to apply")
        return
    for version in applied:
        print(f"applied {version}")
    typer.secho(f"applied {len(applied)} migration(s)", fg=typer.colors.GREEN)


def main() -> int:
    app()
    return 0


if __name__ == "__main__":
    sys.exit(main())
