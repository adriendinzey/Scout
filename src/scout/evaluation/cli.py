"""`scout eval`: check the eval set against the database, and judge listings for it.

Neither command calls Claude, so neither costs anything.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final, NoReturn

import psycopg
import typer

from scout.config import Settings, get_settings
from scout.data.embed import EmbeddingError, Encoder, load_encoder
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
            yield _Corpus(
                grounding=grounding,
                snapshot=snapshot,
                loaded_at=loaded_at,
                listings=Retriever.from_pool(pool, _EncoderOnFirstUse(settings), settings=settings),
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
