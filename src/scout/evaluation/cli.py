"""`scout eval`: check the eval set, judge listings for it, and compare search methods on it.

No command here calls Claude, so none costs anything.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final, NoReturn

import psycopg
import typer

from scout.config import Settings, get_settings
from scout.data.embed import EmbeddingError, Encoder, check_vectors, load_encoder
from scout.data.measure import MeasurementError
from scout.evaluation.labeling import (
    DEFAULT_DEPTH,
    KEYS,
    Answer,
    judge_query,
    render_listing,
)
from scout.evaluation.labels import (
    DEFAULT_LABELS,
    Judge,
    LabelError,
    QueryLabels,
    Snapshot,
    load_labels,
    only_session,
    save_labels,
    unclaimed_labels,
)
from scout.evaluation.queries import (
    DEFAULT_QUERIES,
    EvalQuery,
    EvalSetError,
    count_kinds,
    load_eval_set,
)
from scout.evaluation.retrieval import TRUTH_DEPTH, Case, Found, measure_retrieval
from scout.evaluation.retrieval_report import report, summarize_run
from scout.graph.parse import Grounding, GroundingError, load_grounding
from scout.retrieval.filters import Filters
from scout.retrieval.pool import Connection, open_pool
from scout.retrieval.search import Candidate, RetrievalError, Retriever
from scout.retrieval.vocabulary import resolve_names
from scout.tools.counts import count_listings
from scout.tools.detail import MAX_REVIEW_LIMIT, fetch_listing, fetch_reviews

eval_app = typer.Typer(
    name="eval", help="The eval set and its relevance labels.", no_args_is_help=True
)

QueriesOption = Annotated[Path, typer.Option("--queries", help="The eval set.")]
LabelsOption = Annotated[
    Path,
    typer.Option(
        "--labels", help="Where relevance labels are kept. They hold Airbnb ids: never commit them."
    ),
]

#: Gitignored: a run is published by summarizing it, never by committing it.
RUNS: Final = Path("eval/runs")

_EXIT_USAGE: Final = 2
_EXIT_INTERRUPTED: Final = 130

_SNAPSHOT: Final = "SELECT city, snapshot_date, loaded_at FROM data_snapshot"


def _fail(message: str, exc: Exception) -> NoReturn:
    typer.secho(f"{message}: {exc}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1) from exc


class _EncoderOnFirstUse:
    """Loads the embedding model at the first query embedded.

    Checking the set embeds nothing, so it should need neither the seconds of
    torch import nor the optional extra that installs it.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._encoder: Encoder | None = None

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        if self._encoder is None:
            typer.echo(f"loading {self._settings.embedding_model} ...", err=True)
            self._encoder = load_encoder(
                self._settings.embedding_model, self._settings.embedding_batch_size
            )
        try:
            return self._encoder.encode(texts)
        except (RuntimeError, ValueError, OSError, MemoryError) as exc:
            # Named here, or the search reports it as the database's failure.
            raise EmbeddingError(f"the model failed: {exc}") from exc


@dataclass(frozen=True)
class _Corpus:
    """The loaded snapshot: its vocabulary, which release it is, and its listings."""

    grounding: Grounding
    snapshot: Snapshot
    #: When it was loaded. Every load changes it, one of the same release too.
    loaded_at: datetime
    listings: Retriever
    encoder: Encoder

    def filters_for(self, query: EvalQuery) -> Filters:
        """The query's expected filters by id.

        Raises:
            EvalSetError: if a filter names something this snapshot does not hold.
        """
        resolved = resolve_names(query.filters, self.grounding)
        if resolved.unknown:
            names = ", ".join(f"{item.field}: {item.value!r}" for item in resolved.unknown)
            raise EvalSetError(f"{query.slug} filters on names the database lacks ({names})")
        return resolved.filters

    def refuse_a_reload(self) -> None:
        """Raise if the data was loaded again since this was opened.

        A session can stay open for hours. After a reload its listing ids may
        name other listings, and its answers would be filed under the old release.
        """
        with self.listings.read_transaction() as conn:
            if _read_snapshot(conn) != (self.snapshot, self.loaded_at):
                raise RetrievalError("the data was reloaded meanwhile; start again")


def _read_snapshot(conn: Connection) -> tuple[Snapshot, datetime]:
    row = conn.execute(_SNAPSHOT).fetchone()
    if row is None:
        raise GroundingError("no snapshot is loaded (data_snapshot is empty)")
    city, released, loaded_at = row
    return Snapshot(city=str(city), released=released), loaded_at


@contextmanager
def _open_corpus(settings: Settings) -> Iterator[_Corpus]:
    """The database, or an exit that says what is wrong with it."""
    try:
        with open_pool(settings.database_url, max_size=1) as pool:
            with pool.connection() as conn:
                grounding = load_grounding(conn)
                snapshot, loaded_at = _read_snapshot(conn)
            encoder = _EncoderOnFirstUse(settings)
            yield _Corpus(
                grounding=grounding,
                snapshot=snapshot,
                loaded_at=loaded_at,
                listings=Retriever.from_pool(pool, encoder, settings=settings),
                encoder=encoder,
            )
    except (GroundingError, RetrievalError, psycopg.Error) as exc:
        # The search embeds the query itself, and reports a model that is not
        # installed as a search that failed.
        model_failed = isinstance(exc.__cause__, EmbeddingError)
        _fail(f"the {'embedding model' if model_failed else 'database'} could not be used", exc)


def _load_queries(path: Path) -> tuple[EvalQuery, ...]:
    try:
        return load_eval_set(path)
    except EvalSetError as exc:
        _fail("the eval set is not usable", exc)


def _judged_by(labels: QueryLabels) -> str:
    """Who judged a query's listings, in one word."""
    if not labels.judgements:
        return "-"
    person, claude = labels.judged_by("person"), labels.judged_by("claude")
    if person and claude:
        return "both"
    return "person" if person else "claude"


def _judges(judged: Sequence[QueryLabels], not_counted: int) -> str:
    """How much of the judging each judge did, over the whole set, and what is left out."""

    def share(judge: Judge) -> str:
        counts = [len(labels.judged_by(judge)) for labels in judged]
        return f"{sum(counts):,} listings, in {sum(map(bool, counts))} of the queries"

    left_out = f"; not counted: {not_counted} of the queries" if not_counted else ""
    return f"judged by a person: {share('person')}; by Claude: {share('claude')}{left_out}"


def _unclaimed(labels: Path, eval_set: Sequence[EvalQuery]) -> list[str]:
    return [
        f"{path} belongs to no query in the set. Give the query its slug back, or delete the file"
        for path in unclaimed_labels(labels, eval_set)
    ]


@eval_app.command("check")
def check(queries: QueriesOption = DEFAULT_QUERIES, labels: LabelsOption = DEFAULT_LABELS) -> None:
    """Check every query against the database: its names exist, and what it matches.

    Prints, for each query, how many listings its expected filters match, how
    many have been judged, and whether a person or Claude judged them. Exits
    non-zero if a filter names something the database lacks, a query tagged
    `few_matches` does not have few, or a label file belongs to another wording,
    another snapshot, or no query at all.
    """
    settings = get_settings()
    eval_set = _load_queries(queries)
    if labels != DEFAULT_LABELS and not labels.is_dir():
        # The default may not exist yet. One that was asked for and is not there
        # is a typo, and would read as nothing judged.
        typer.secho(f"no such directory: {labels}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=_EXIT_USAGE)
    few = settings.thin_result_threshold
    problems: list[str] = []
    usable: list[QueryLabels] = []
    not_counted = 0

    typer.echo(f"{'query':<36} {'matches':>8} {'judged':>7} {'relevant':>9}  {'by':<6}  kinds")
    with _open_corpus(settings) as corpus:
        for query in eval_set:
            try:
                matches = count_listings(corpus.filters_for(query), corpus.listings).count
            except EvalSetError as exc:
                problems.append(str(exc))
                not_counted += 1
                continue
            try:
                found = load_labels(labels, query, corpus.snapshot)
                judged, relevant = str(len(found.judged)), str(len(found.relevant))
                by = _judged_by(found)
                usable.append(found)
            except LabelError as exc:
                problems.append(str(exc))
                judged = relevant = "refused"
                by = "-"
                not_counted += 1
            typer.echo(
                f"{query.slug:<36} {matches:>8,} {judged:>7} {relevant:>9}  {by:<6}  "
                f"{', '.join(query.kinds)}"
            )
            if "few_matches" in query.kinds and not 0 < matches < few:
                problems.append(
                    f"{query.slug} is tagged few_matches, and {matches:,} listings match "
                    f"(expected 1 to {few - 1})"
                )

    problems += _unclaimed(labels, eval_set)
    kinds = ", ".join(f"{kind} {count}" for kind, count in count_kinds(eval_set).items())
    typer.echo(f"\n{len(eval_set)} queries: {kinds}")
    typer.echo(_judges(usable, not_counted))
    for problem in problems:
        typer.secho(problem, fg=typer.colors.RED, err=True)
    if problems:
        raise typer.Exit(code=1)
    typer.secho("every query can be scored on this snapshot", fg=typer.colors.GREEN)


def _ask(allowed: tuple[Answer, ...]) -> Answer:
    """One key, no Enter: there are hundreds of these to answer."""
    keys = {key: choice for key, choice in KEYS.items() if choice[0] in allowed}
    menu = "  ".join(f"[{key}] {meaning}" for key, (_, meaning) in keys.items())
    typer.secho(f"\n{menu}", fg=typer.colors.CYAN)
    while True:
        # `getchar` turns Ctrl-C and Ctrl-D into KeyboardInterrupt and EOFError,
        # but input that has simply ended comes back empty, for ever.
        try:
            key = typer.getchar()
        except OSError as exc:
            raise LabelError("labelling needs a terminal to read keys from") from exc
        if not key:
            raise EOFError
        choice = keys.get(key.lower())
        if choice is not None:
            typer.echo(f"-> {choice[1]}\n")
            return choice[0]


def _label_one(
    query: EvalQuery, corpus: _Corpus, *, directory: Path, depth: int
) -> tuple[QueryLabels, bool]:
    """Judge one query's nearest listings; the labels, and whether to go on."""
    labels = load_labels(directory, query, corpus.snapshot)
    candidates = corpus.listings.search_exact(
        corpus.filters_for(query), query.semantic_query, limit=depth
    )
    if not candidates:
        typer.echo(f"{query.slug}: no listing matches its filters, so there is nothing to judge")
        return labels, True

    def show(candidate: Candidate, position: int, total: int) -> None:
        detail = fetch_listing(candidate.id, corpus.listings)
        reviews = fetch_reviews(candidate.id, MAX_REVIEW_LIMIT, corpus.listings)
        corpus.refuse_a_reload()
        if detail is None or reviews is None:
            raise RetrievalError(
                "a listing exact search returned is gone; the data was reloaded meanwhile"
            )
        typer.echo("─" * 88)
        typer.secho(f"{query.slug}, listing {position} of {total}", dim=True)
        typer.secho(query.text, bold=True)
        typer.echo(f"\n{render_listing(detail, reviews)}")
        typer.secho(f"Full document: scout data show-doc {candidate.id}", dim=True)

    return judge_query(
        query,
        labels,
        candidates,
        show=show,
        ask=_ask,
        save=lambda updated: save_labels(directory, updated),
        now=lambda: datetime.now(UTC),
    )


def _judge_all(
    eval_set: Sequence[EvalQuery], corpus: _Corpus, *, directory: Path, depth: int
) -> None:
    for query in eval_set:
        judged, go_on = _label_one(query, corpus, directory=directory, depth=depth)
        if not go_on:
            typer.echo("stopped; every answer given is saved")
            return
        by_claude = len(judged.judged_by("claude"))
        typer.echo(
            f"{query.slug}: {len(judged.judged)} judged"
            f"{f' ({by_claude} by Claude)' if by_claude else ''}, {len(judged.relevant)} relevant"
        )
    typer.secho("reached the end; run it again for any listing you skipped", fg=typer.colors.GREEN)


@eval_app.command("label")
def label(
    only: Annotated[
        list[str] | None,
        typer.Option("--query", help="Judge only this query, by slug. Repeatable."),
    ] = None,
    depth: Annotated[
        int, typer.Option("--depth", min=1, max=100, help="Listings to judge per query.")
    ] = DEFAULT_DEPTH,
    queries: QueriesOption = DEFAULT_QUERIES,
    labels: LabelsOption = DEFAULT_LABELS,
) -> None:
    """Judge which listings are good answers to each query, one key at a time.

    Shows the listings exact search ranks nearest among those matching the
    query's expected filters, in an order unrelated to rank. Every answer is
    saved as it is given, so quit whenever you like and run it again to carry
    on. A listing Claude has judged is not asked about. To judge a query again
    from the start, delete its file.
    """
    settings = get_settings()
    eval_set = _load_queries(queries)
    unclaimed = _unclaimed(labels, eval_set)
    if unclaimed:
        # A renamed query would be asked about all over again, into a second file.
        typer.secho("\n".join(unclaimed), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    if only:
        unknown = sorted(set(only) - {query.slug for query in eval_set})
        if unknown:
            typer.secho(f"no such query: {', '.join(unknown)}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=_EXIT_USAGE)
        eval_set = tuple(query for query in eval_set if query.slug in only)

    with _open_corpus(settings) as corpus:
        try:
            with only_session(labels):
                _judge_all(eval_set, corpus, directory=labels, depth=depth)
        except (EvalSetError, LabelError) as exc:
            _fail("labelling stopped", exc)
        except (KeyboardInterrupt, EOFError) as exc:
            typer.secho("\ninterrupted; the answers saved so far are kept", err=True)
            raise typer.Exit(code=_EXIT_INTERRUPTED) from exc


def _cases(
    eval_set: Sequence[EvalQuery], corpus: _Corpus, *, directory: Path, dims: int
) -> list[Case]:
    """Every query that matches a listing, with its exact answer and its labels.

    Raises:
        LabelError: if one of them was never judged, or labels do not belong to the set.
    """
    unclaimed = _unclaimed(directory, eval_set)
    if unclaimed:
        raise LabelError("; ".join(unclaimed))
    cases = []
    for query in eval_set:
        filters = corpus.filters_for(query)
        matches = count_listings(filters, corpus.listings).count
        if not matches:
            continue
        labels = load_labels(directory, query, corpus.snapshot)
        if not labels.judged:
            raise LabelError(f"{query.slug} matches listings, and {directory} has none judged")
        ranked = corpus.listings.search_exact(filters, query.semantic_query, limit=TRUTH_DEPTH)
        (vector,) = check_vectors(
            corpus.encoder.encode([query.semantic_query]), expected=1, dims=dims
        )
        truth = [Found(listing.source_listing_id, listing.distance) for listing in ranked]
        cases.append(Case(query, filters, vector, matches, truth, labels))
    return cases


def _scout_commit() -> str:
    """The commit this code is at, so that two runs can be shown to have used the same."""

    def git(*arguments: str) -> str:
        command = ["git", "-C", str(Path(__file__).parent), *arguments]
        # Fixed words, and nothing a user typed.
        done = subprocess.run(command, capture_output=True, text=True, check=True)  # noqa: S603
        return done.stdout.strip()

    try:
        changed = git("status", "--porcelain", "--untracked-files=no")
        return git("rev-parse", "HEAD") if not changed else "not committed"
    except (OSError, subprocess.CalledProcessError):
        return "not recorded"


@eval_app.command("retrieval")
def retrieval(
    cold_rounds: Annotated[
        int, typer.Option("--cold-rounds", min=1, help="Searches timed on a new connection each.")
    ] = 2,
    warm_rounds: Annotated[
        int, typer.Option("--warm-rounds", min=1, help="Searches timed on a used connection.")
    ] = 5,
    max_busy_cores: Annotated[
        float, typer.Option("--max-busy-cores", help="Stop if other work uses more than this.")
    ] = 0.5,
    queries: QueriesOption = DEFAULT_QUERIES,
    labels: LabelsOption = DEFAULT_LABELS,
) -> None:
    """Compare Brindle, pgvector and exact search on the same filtered searches.

    What each finds of the true ten nearest listings, how many of its first five were judged
    good answers, and how long it takes, cold and warm. Prints a page, and writes the whole
    run to one file under eval/runs. Leaves no data or index changed. It needs the machine to
    itself, and stops when other work is running.
    """
    # By name: what this measures needs the index, whatever searches are set to use.
    settings = get_settings().model_copy(update={"search_method": "brindle_index"})
    eval_set = _load_queries(queries)
    with _open_corpus(settings) as corpus:
        try:
            # Now, and not after minutes of measuring.
            RUNS.mkdir(exist_ok=True)
            cases = _cases(eval_set, corpus, directory=labels, dims=settings.embedding_dims)
            manifest, scored = measure_retrieval(
                settings.database_url,
                cases,
                indexed_amenities=corpus.listings.lookups.indexed_amenities,
                ef_search=settings.ef_search,
                fanout_cap=settings.disjunction_fanout_cap,
                cold_rounds=cold_rounds,
                warm_rounds=warm_rounds,
                max_busy_cores=max_busy_cores,
                on_stage=lambda stage: typer.echo(stage, err=True),
            )
            corpus.refuse_a_reload()
            run = {
                **manifest,
                "scout_commit": _scout_commit(),
                "ef_search": settings.ef_search,
                "fanout_cap": settings.disjunction_fanout_cap,
                "rounds": {"cold": cold_rounds, "warm": warm_rounds},
                # The database URL carries a password, and the keys are keys.
                "settings": settings.model_dump(
                    mode="json", exclude={"database_url", "anthropic_api_key", "langsmith_api_key"}
                ),
                "nothing_matches": len(eval_set) - len(cases),
                "summary": summarize_run(scored, ef_search=settings.ef_search),
                "queries": [asdict(query) for query in scored],
            }
            stamp = manifest["started_at"].replace(":", "").replace("+0000", "Z")
            path = RUNS / f"retrieval-{stamp}.json"
            path.write_text(json.dumps(run, indent=1) + "\n", encoding="utf-8")
        except (EvalSetError, LabelError, MeasurementError, EmbeddingError, OSError) as exc:
            _fail("nothing was measured", exc)
    for line in report(run):
        typer.echo(line)
    typer.echo(f"\nwritten to {path}")
