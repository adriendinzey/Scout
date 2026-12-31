"""Scout's command-line interface.

`scout ask` is the product; `scout data` builds what it searches; `scout doctor`
answers "is my environment actually working?" without needing either.
"""

from __future__ import annotations

import codecs
import io
import json
import logging
import os
import sys
import threading
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Annotated

import psycopg
import typer
from psycopg.rows import TupleRow
from pydantic import ValidationError

from scout import __version__
from scout.config import SearchMode, Settings, get_settings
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
from scout.data.index import IndexBuildError, build_indexes, format_bytes, stale_extensions
from scout.data.load import LoadError, load_data
from scout.data.migrate import MigrationError, run_migrations
from scout.evaluation.cli import eval_app
from scout.graph.limits import Limits, max_turns
from scout.graph.parse import MAX_ATTEMPTS, GroundingError, ParseError
from scout.graph.state import RunawayGraphError, RunResult
from scout.graph.trace import (
    LookupNames,
    describe_spend,
    dollar_limit,
    redact_for_posting,
    render_run,
    run_to_json,
)
from scout.llm import LlmError, LlmTimeoutError, UsageAccumulator, build_backend
from scout.llm.pricing import UnknownModelError, rate_for
from scout.retrieval.search import RetrievalError, require_searchable

app = typer.Typer(
    name="scout",
    help="Agentic search over short-term rental listings.",
    no_args_is_help=True,
    add_completion=False,
)
data_app = typer.Typer(name="data", help="Load, embed, and index the listing data.")
app.add_typer(data_app)
app.add_typer(eval_app)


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
    print(f"  search method  : {settings.search_method} ({_describe_method(settings)})")
    print(f"  mode           : {settings.mode}")
    print(
        f"  agent limits   : {settings.max_tool_calls} tool calls, "
        f"{settings.max_searches} searches, {dollar_limit(settings.max_query_cost_usd)}, "
        f"{settings.query_timeout_s:.0f}s, the last {settings.answer_timeout_s:.0f}s of it "
        f"kept for the answer"
    )

    if settings.llm_backend == "anthropic" and settings.anthropic_api_key is None:
        typer.secho("  ANTHROPIC_API_KEY is not set", fg=typer.colors.RED, err=True)
        ok = False

    ok = _check_database(settings) and ok

    if not ok:
        raise typer.Exit(code=1)
    typer.secho("environment looks good", fg=typer.colors.GREEN)


def _describe_method(settings: Settings) -> str:
    if settings.search_method == "brindle_index":
        return f"ef_search {settings.ef_search}, at most {settings.candidate_pool} listings"
    return "compares every listing that matches"


def _check_database(settings: Settings) -> bool:
    """Report on the database, the two extensions Scout compares, and what is to be searched.

    A database with no `listings` table passes: this is run before anything is loaded too.
    """
    problem: str | None = None
    try:
        with psycopg.connect(settings.database_url, connect_timeout=5) as conn:
            server = conn.execute("SHOW server_version").fetchone()
            extensions = conn.execute(
                "SELECT extname, extversion FROM pg_extension "
                "WHERE extname IN ('brindle', 'vector') ORDER BY extname"
            ).fetchall()
            problem = stale_extensions(conn)
            loaded = conn.execute("SELECT to_regclass('listings') IS NOT NULL").fetchone()
            if problem is None and loaded == (True,):
                require_searchable(conn, settings)
    except RetrievalError as exc:
        problem = str(exc)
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
    if problem is not None:
        typer.secho(f"  {problem}", fg=typer.colors.RED, err=True)
        ok = False
    return ok


# Exit codes for `scout ask`, so a script wrapping it can tell the cases apart.
# 0 is a run that completed -- including one that returned nothing, which is a
# result. 1 is a run that could not complete. 2 is the command asked for
# something it cannot do: a blank query, a mode that does not exist, flags or
# settings that contradict each other, or a flag whose milestone has not landed.
# 130 is an interrupt, and 141 a reader that closed the pipe before the output was
# written, as a process killed by SIGPIPE would report.
_EXIT_FAILED = 1
_EXIT_USAGE = 2
_EXIT_INTERRUPTED = 130
_EXIT_BROKEN_PIPE = 141


def _fail(message: str, *, hint: str | None = None, code: int = _EXIT_FAILED) -> typer.Exit:
    """Say what failed on stderr, and return the exit to raise.

    stdout stays empty, so `--json | jq` sees no output instead of half of one.
    """
    typer.secho(message, fg=typer.colors.RED, err=True)
    if hint:
        typer.secho(hint, err=True)
    return typer.Exit(code=code)


def _reason(what: str, exc: BaseException, *, redact: bool, detail: str | None = None) -> str:
    """What failed, with the error's own text -- or under --redact, only its type.

    An error's text can quote the query, the search text, or a value the
    database rejected, and under the agent loop the search text is the agent's,
    written after it read listing titles. --redact promises output that can be
    posted, so it withholds every error's text, not only the ones known today to
    quote something: the type and the step say what failed, and a rerun without
    the flag shows the rest locally.
    """
    if redact:
        return (
            f"{what} ({type(exc).__name__}; details withheld under --redact, "
            f"rerun without it to read them)"
        )
    return f"{what}: {exc if detail is None else detail}"


@contextmanager
def _stderr_withheld(redact: bool) -> Iterator[None]:
    """Under --redact, keep everything Python itself prints off stderr, then restore it.

    Log lines are written by every layer and can quote what a layer was handed,
    and the agent loop will log its own. Warnings bypass logging, and so do the
    tracebacks Python prints for an exception in a background thread or one it
    had to ignore. Under --redact log lines and warnings are dropped, cleanup
    warnings included, and the two kinds of traceback print only the error's
    type. That keeps the guarantee from depending on every future log call. A
    library writing to stderr directly, such as the embedding model's progress
    bar, is outside it; none of those carries a listing.
    """
    if not redact:
        yield
        return
    previous = (logging.root.manager.disable, threading.excepthook, sys.unraisablehook)
    # Every level, not only up to CRITICAL: a custom level above it would
    # otherwise still print.
    logging.disable(sys.maxsize)
    threading.excepthook = _type_only_thread_exception
    sys.unraisablehook = _type_only_unraisable
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.disable(previous[0])
        threading.excepthook = previous[1]
        sys.unraisablehook = previous[2]


def _type_only_thread_exception(args: threading.ExceptHookArgs) -> None:
    # As the default hook does: a thread ending with SystemExit is not an error.
    if issubclass(args.exc_type, SystemExit):
        return
    sys.stderr.write(
        f"{args.exc_type.__name__} in a background thread (details withheld under --redact)\n"
    )


def _type_only_unraisable(unraisable: sys.UnraisableHookArgs) -> None:
    sys.stderr.write(f"{unraisable.exc_type.__name__} ignored (details withheld under --redact)\n")


def _spent(usage: UsageAccumulator, *, unanswered: str | None = None) -> str | None:
    """What a failed run had already been billed, so a failure is not mistaken for free.

    ``unanswered`` names a call that was sent and never came back to be priced: one in
    flight at an interrupt, or one that timed out. The API may have billed it, so the
    figure is then a floor, and says so.
    """
    if unanswered is not None:
        return f"spent at least {describe_spend(usage)}; {unanswered} may also have been billed"
    if not usage.call_count:
        return None
    return f"spent before failing: {describe_spend(usage)}"


def _load_settings(*, redact: bool = False) -> Settings:
    """The settings, or a usage error naming each one that cannot be used.

    A mode that does not exist is refused here when it comes from `SCOUT_MODE`,
    as the parser refuses one from `--mode`, and names the ones that do.
    """
    try:
        return get_settings()
    except ValidationError as exc:
        problems = "; ".join(
            f"{_variable(error['loc'])}: {error['msg']}"
            for error in exc.errors(include_url=False, include_input=False)
        )
        raise _fail(
            _reason("the settings cannot be used", exc, detail=problems, redact=redact),
            code=_EXIT_USAGE,
        ) from exc


def _variable(loc: tuple[int | str, ...]) -> str:
    """The environment variable behind a setting. One with an alias is reported by it."""
    name = str(loc[0]) if loc else "settings"
    return f"SCOUT_{name.upper()}" if name in Settings.model_fields else name


def _choose_mode(settings: Settings, mode: SearchMode | None, *, no_relax: bool) -> Settings:
    """The settings the run will use: the configured ones, as the flags change them.

    Refused rather than ignored: the agent has no rules to turn off, so
    `--no-relax` on an agent run would print a run that is not the one asked for.
    """
    chosen = settings if mode is None else settings.model_copy(update={"mode": mode})
    if not no_relax:
        return chosen
    if chosen.mode == "agent":
        source = "SCOUT_MODE, whose default is agent" if mode is None else "--mode"
        raise _fail(
            f"--no-relax is for fixed mode only, and this run is in agent mode (from {source}): "
            f"the agent decides for itself whether to change a filter",
            hint="add --mode fixed for one search with nothing loosened, or drop --no-relax",
            code=_EXIT_USAGE,
        )
    # Imported here because it brings LangGraph with it: see `_ask`.
    from scout.graph.fixed import without_relaxing

    return without_relaxing(chosen)


def _most_calls(settings: Settings) -> str:
    """The most one query can call Claude in this mode, as a warning before the first."""
    parse = f"one paid call to Claude to parse it ({MAX_ATTEMPTS} if the first answer is rejected)"
    if settings.mode == "fixed":
        return f"each query makes {parse}, and one more to write the answer"
    turns = max_turns(Limits.from_settings(settings))
    return (
        f"each query makes {parse}, then up to {turns} more as the agent searches, and one to "
        f"write the answer. After parsing, none is made once the query has cost "
        f"{dollar_limit(settings.max_query_cost_usd)} (SCOUT_MAX_QUERY_COST_USD)"
    )


def _refuse_an_unusable_backend(settings: Settings) -> None:
    """Refuse, before anything loads or is billed, a run that cannot finish.

    The fake answers only what a test scripted, so a real query would fail at
    Parse after the encoder had loaded, for nothing. A model with no rate
    would be billed and then fail to be priced, on every query. The agent's is
    checked only when the agent will run.
    """
    if settings.llm_backend == "fake":
        raise _fail(
            "scout ask needs Claude to parse the query, and SCOUT_LLM_BACKEND is `fake`, "
            "which only answers calls a test has scripted",
            hint=(
                "set SCOUT_LLM_BACKEND=anthropic and ANTHROPIC_API_KEY to run a real query; "
                f"{_most_calls(settings)}"
            ),
        )
    if settings.anthropic_api_key is None:
        raise _fail(
            "ANTHROPIC_API_KEY is not set, and scout ask needs it to parse the query",
            hint="set it in the environment or in .env; it is never committed",
        )
    models = {
        "SCOUT_MODEL_PARSE": settings.model_parse,
        "SCOUT_MODEL_ANSWER": settings.model_answer,
    }
    if settings.mode == "agent":
        models["SCOUT_MODEL_AGENT"] = settings.model_agent
    for variable, model in models.items():
        try:
            rate_for(model)
        except UnknownModelError as exc:
            raise _fail(
                f"{variable}={model} has no published rate, so its calls "
                f"would be billed and then could not be priced",
                hint="use a model in RATES (src/scout/llm/pricing.py), or add its rate there",
            ) from exc


def _write_utf8() -> None:
    """Print the run as UTF-8 whatever the locale says.

    Listing names are written in every script, and the output carries "£";
    a pipe with an ASCII or cp1252 encoding would raise after the run had been
    paid for. JSON consumers expect UTF-8 anyway.
    """
    stdout = sys.stdout
    if isinstance(stdout, io.TextIOWrapper) and codecs.lookup(stdout.encoding).name != "utf-8":
        stdout.reconfigure(encoding="utf-8")


def _emit(text: str) -> None:
    """Write the run to stdout, as UTF-8, and survive a reader that stops early.

    `scout ask --json | head` closes the pipe after a run that has been paid
    for. That is the reader's choice, not a failure worth a traceback; stdout
    is pointed at /dev/null so the interpreter's own final flush stays quiet,
    as the Python documentation recommends for SIGPIPE.
    """
    _write_utf8()
    try:
        print(text)
        sys.stdout.flush()
    except BrokenPipeError as exc:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
        raise typer.Exit(code=_EXIT_BROKEN_PIPE) from exc


@app.command()
def ask(
    query: Annotated[str, typer.Argument(help="What you are looking for, in plain English.")],
    mode: Annotated[
        SearchMode | None,
        typer.Option(
            "--mode",
            help=(
                "agent: Claude chooses each step. fixed: hardcoded rules do, as the "
                "baseline the agent is compared with. Default: SCOUT_MODE, or agent."
            ),
        ),
    ] = None,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the run as JSON (documented, versioned shape).")
    ] = False,
    redact: Annotated[
        bool,
        typer.Option(
            "--redact",
            help=(
                "Leave out listing names and ids, guests' words, the reasons, and what the "
                "agent wrote after reading them, for pasting into a public issue or PR. Works "
                "with or without --json. Errors then show only the step and the error's type, "
                "and log output is withheld."
            ),
        ),
    ] = False,
    trace: Annotated[
        bool,
        typer.Option("--trace", help="Print the step table: latency, tokens, and cost per step."),
    ] = False,
    no_relax: Annotated[
        bool,
        typer.Option(
            "--no-relax", help="Fixed mode only: search once and loosen nothing, for comparison."
        ),
    ] = False,
) -> None:
    """Search listings with a natural-language request.

    Claude turns the request into filters. Then an agent searches with them:
    Claude chooses each step, and limits in the code decide how many it gets.
    Prints up to three listings to consider, each with a reason and the guest reviews
    or stored facts it rests on. Then every step, why the run stopped, what it cost,
    and the listings found. With --mode fixed, hardcoded rules choose the steps instead.

    Every query is paid for. Parsing makes one call to Claude, or two if the first
    answer is rejected. By default the agent then makes up to 11 more. One last call
    writes the reasons. After parsing, none is made once the query has cost $0.10
    (SCOUT_MAX_QUERY_COST_USD). Fixed mode makes only the first and the last.

    Exits 0 when the run completes, including when a limit ended it or nothing
    came back; 1 when it could not; 2 for a blank query, a mode that does not
    exist, --no-relax in agent mode, settings that cannot be used, or a flag that
    is not implemented yet; 130 when interrupted while the run is loading or
    running; 141 when the reader closes the pipe early.
    """
    # Under --redact the whole command is guarded, setup and output included:
    # rendering handles the most listing text, and an error raised there --
    # or a log line -- must not reach stderr any more than one from the run.
    progress = _Progress()
    with _stderr_withheld(redact):
        try:
            _ask(
                query,
                progress=progress,
                mode=mode,
                json_output=json_output,
                redact=redact,
                trace=trace,
                no_relax=no_relax,
            )
        except typer.Exit:
            raise
        except Exception as exc:
            # An error no handler expected is a bug, and its text could quote
            # anything. Without --redact it propagates untouched, traceback and
            # all, after what the run had cost: the run may have finished and been
            # paid for, and printing it is what failed. With --redact, it still ends
            # the command non-zero, but only its type and the step it happened in are
            # printed: --redact promises output that can be posted, failures nobody
            # anticipated included.
            if not redact:
                if (spent := _spent(progress.usage)) is not None:
                    typer.secho(f"failed while {progress.step}; {spent}", err=True)
                raise
            raise _fail(
                _reason(f"scout ask failed unexpectedly while {progress.step}", exc, redact=True),
                hint=_spent(progress.usage),
            ) from exc


@dataclass
class _Progress:
    """How far `scout ask` got, for the --redact guard to report a failure by.

    The guard sits outside the body, so it cannot see the body's locals: the
    step it failed in, and what it had spent before failing.
    """

    step: str = "reading the settings"
    usage: UsageAccumulator = field(default_factory=UsageAccumulator)


def _ask(
    query: str,
    *,
    progress: _Progress,
    mode: SearchMode | None,
    json_output: bool,
    redact: bool,
    trace: bool,
    no_relax: bool,
) -> None:
    """The body of `scout ask`, apart from the guard --redact puts around it."""
    # Refused before anything loads: silently ignoring a flag would print a
    # run that is not the one asked for.
    if trace:
        raise NotImplementedYetError("--trace", "M3.5")
    if not query.strip():
        raise _fail("the query is empty; say what you are looking for", code=_EXIT_USAGE)

    settings = _choose_mode(_load_settings(redact=redact), mode, no_relax=no_relax)
    progress.step = "checking the configuration"
    _refuse_an_unusable_backend(settings)
    backend = build_backend(settings)

    # Imported here rather than at the top: LangGraph costs most of a second to
    # import, and `scout doctor` or `scout version` should not pay for it.
    from scout.graph.build import open_services, run_query

    progress.step = "running the query"
    usage = progress.usage
    result: RunResult | None = None
    startup_ms: float | None = None
    started = time.perf_counter()
    try:
        with open_services(settings, backend) as services:
            startup_ms = (time.perf_counter() - started) * 1000.0
            result = run_query(query, services, usage=usage)
    except UnknownModelError as exc:
        # A KeyError, so it gets its own clause. The configured model was
        # checked before the call; this is the API naming one the table lacks.
        hint = "add the model to RATES in src/scout/llm/pricing.py"
        if (spent := _spent(usage)) is not None:
            hint += f"\n{spent}. The call that could not be priced comes on top"
        raise _fail(
            _reason(
                "a call to Claude was billed but could not be priced",
                exc,
                detail=str(exc.args[0]),
                redact=redact,
            ),
            hint=hint,
        ) from exc
    except GroundingError as exc:
        # The first connection the command makes, so a database that is down
        # surfaces here rather than at the pool.
        unreachable = isinstance(exc.__cause__, psycopg.OperationalError)
        raise _fail(
            _reason("could not read the search vocabulary", exc, redact=redact),
            hint=(
                "start the database with: docker compose up -d"
                if unreachable
                else "check with: scout doctor"
            ),
        ) from exc
    except EmbeddingError as exc:
        raise _fail(_reason("could not load the embedding model", exc, redact=redact)) from exc
    except ParseError as exc:
        raise _fail(_reason("parse failed", exc, redact=redact), hint=_spent(usage)) from exc
    except LlmError as exc:
        unanswered = "the call that timed out" if isinstance(exc, LlmTimeoutError) else None
        raise _fail(
            _reason("the call to Claude failed", exc, redact=redact),
            hint=_spent(usage, unanswered=unanswered),
        ) from exc
    except RetrievalError as exc:
        if usage.call_count == 0:
            # Raised while the services opened, before any query was parsed: nothing
            # was searched or spent.
            raise _fail(
                _reason("the search path is not ready", exc, redact=redact),
                hint=(
                    "check with: scout doctor. A search needs every listing embedded "
                    "(scout data embed), and with SCOUT_SEARCH_METHOD=brindle_index "
                    "the index (scout data index)"
                ),
            ) from exc
        raise _fail(_reason("search failed", exc, redact=redact), hint=_spent(usage)) from exc
    except RunawayGraphError as exc:
        raise _fail(
            _reason("the run did not end when it should have", exc, redact=redact),
            hint=_spent(usage),
        ) from exc
    except psycopg.Error as exc:
        # Every query inside reports its own failure and the pool's close never
        # raises, so this is the pool failing to open.
        raise _fail(
            _reason("database unreachable", exc, redact=redact),
            hint="start it with: docker compose up -d",
        ) from exc
    except KeyboardInterrupt as exc:
        if result is None:
            typer.secho("interrupted", err=True)
            if startup_ms is None:
                # Still loading: the graph had not started, so no request was sent.
                typer.secho("nothing was sent to Claude", err=True)
            else:
                floor = _spent(usage, unanswered="a call in flight when interrupted")
                typer.secho(floor or "", err=True)
            raise typer.Exit(code=_EXIT_INTERRUPTED) from exc
        # The run had finished and been paid for; only the clean-up was cut short.
        typer.secho("interrupted while closing the connection pool; the run had finished", err=True)

    progress.step = "printing the output"
    names = LookupNames.from_grounding(services.grounding)
    if json_output:
        document = run_to_json(result, names)
        if redact:
            document = redact_for_posting(document)
        _emit(json.dumps(document, indent=2, ensure_ascii=False))
    else:
        _emit(render_run(result, names, startup_ms=startup_ms, redact=redact))


@app.command()
def graph(
    mermaid: Annotated[
        bool, typer.Option("--mermaid", help="Print it as a Mermaid diagram, for a Markdown file.")
    ] = False,
    mode: Annotated[
        SearchMode, typer.Option("--mode", help="Which mode's graph to print.")
    ] = "agent",
) -> None:
    """Print the graph a query runs through, read from the compiled graph itself.

    Needs no database, no key and no model.
    """
    if not mermaid:
        raise _fail("say how to print the graph: --mermaid is the one format", code=_EXIT_USAGE)
    from scout.graph.build import mermaid as draw

    print(draw(mode))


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
    if report.longest_stays_unread:
        print(f"  longest stays  : {report.longest_stays_unread:,} not readable, kept as unknown")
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
    """Build Brindle's index and pgvector's, and record how long each took.

    A search needs neither, unless SCOUT_SEARCH_METHOD=brindle_index. `scout eval retrieval`
    needs both.

    Refuses, before anything is built, when a listing has no embedding or the index would
    need more than 32 key columns. Rebuilds an existing index from scratch.
    Exits non-zero unless both indexes are built and a filtered query uses each.
    """
    settings = get_settings()

    def report_stage(message: str) -> None:
        typer.echo(f"  {message} ...", err=True)

    typer.echo(
        "building both indexes, on one core each: minutes on the full corpus",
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
