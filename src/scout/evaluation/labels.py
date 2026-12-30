"""Relevance labels: which listings were judged a good answer to a query, and by whom.

One JSON file per query under ``eval/labels/``, which is gitignored: a label
names a listing by its Airbnb id, which is neither portable between snapshots
nor Scout's to publish (``docs/DATA.md``).

A file records what was judged *not* relevant as well as what was. That is what
lets a metric tell a bad result from one nobody has looked at: the agent can
return a listing the labeller was never shown, and counting it as a miss would
score the labelling, not the agent. **A listing absent from the file is
unjudged, never irrelevant.**

Every judgement says who made it, a person or Claude. Claude is also what the
evaluation measures, so a figure that rests on its judgements has to be able to
say so. There is no default: a judgement that does not say is refused, because
read as a person's it would claim more than is known.

A label is a judgement about one query's words and one snapshot's listing, so
:func:`load_labels` refuses a file written for any other. A corrected filter or
reference phrase does not invalidate one: it only brings up other listings.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Final, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError
from pydantic_core import ErrorDetails

from scout.evaluation.queries import EvalQuery

DEFAULT_LABELS: Final = Path("eval/labels")

#: Who made a judgement.
Judge = Literal["person", "claude"]

#: The ``.gitignore`` of a label directory, itself included.
_IGNORE_EVERYTHING: Final = "*\n"


class LabelError(RuntimeError):
    """A label file cannot be used or written. Never "nothing judged yet"."""


@dataclass(frozen=True, slots=True)
class Snapshot:
    """The data release the listing ids belong to."""

    city: str
    released: date


class Judgement(BaseModel):
    """One listing, judged for one query."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_listing_id: int
    relevant: bool
    judged_by: Judge
    judged_at: AwareDatetime


class QueryLabels(BaseModel):
    """Every judgement made for one query."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[2] = 2
    slug: str
    text: str
    city: str
    snapshot_date: date
    judgements: tuple[Judgement, ...] = ()

    @property
    def judged(self) -> frozenset[int]:
        return frozenset(judgement.source_listing_id for judgement in self.judgements)

    @property
    def relevant(self) -> frozenset[int]:
        return frozenset(
            judgement.source_listing_id for judgement in self.judgements if judgement.relevant
        )

    def judged_by(self, judge: Judge) -> frozenset[int]:
        """The listings whose judgement ``judge`` made."""
        return frozenset(j.source_listing_id for j in self.judgements if j.judged_by == judge)

    def without(self, source_listing_id: int) -> QueryLabels:
        """These labels with one listing unjudged again."""
        kept = tuple(j for j in self.judgements if j.source_listing_id != source_listing_id)
        return self.model_copy(update={"judgements": kept})

    def judge(
        self, source_listing_id: int, *, relevant: bool, by: Judge, at: datetime
    ) -> QueryLabels:
        """These labels with one listing judged, replacing any earlier judgement of it.

        Raises:
            LabelError: if it would put Claude's judgement in place of a person's.
        """
        if by == "claude" and source_listing_id in self.judged_by("person"):
            raise LabelError(
                f"a person has judged a listing for {self.slug}; Claude's would hide it"
            )
        judgement = Judgement(
            source_listing_id=source_listing_id, relevant=relevant, judged_by=by, judged_at=at
        )
        kept = self.without(source_listing_id).judgements
        return self.model_copy(update={"judgements": (*kept, judgement)})


def _damage(error: ErrorDetails) -> str:
    """One problem with a label file: where it is and what, never what it holds.

    The value, and the name of a key that does not belong, are left out: either
    can be an Airbnb id, and this is printed.
    """
    known = {*QueryLabels.model_fields, *Judgement.model_fields}
    where = ".".join(str(part) for part in error["loc"] if isinstance(part, int) or part in known)
    return f"{where}: {error['msg']}" if where else error["msg"]


@contextmanager
def only_session(directory: Path) -> Iterator[None]:
    """Hold the label directory for one labelling session.

    A session keeps a query's judgements in memory and rewrites its file whole,
    so a second one on the same query would undo the first's answers unnoticed.
    The lock belongs to the process and goes with it, however it ends.

    The directory is made to ignore itself, because a label file names listings
    by their Airbnb id and ``--labels`` can point anywhere in the repository. So it
    has to be the labels' own: one that holds anything else is refused, untouched.

    Raises:
        LabelError: if another session holds it, or the directory holds other
            files, or cannot be created or locked. Its parent is not created: a
            missing ``eval/`` means the command was run outside the repository,
            where nothing ignores the files.
    """
    # Not on Windows, and only labelling needs it, so not at the top of a module
    # that every `scout` command imports.
    import fcntl

    try:
        directory.mkdir(exist_ok=True)
        ignore = directory / ".gitignore"
        if not any(directory.iterdir()):
            ignore.write_text(_IGNORE_EVERYTHING, encoding="utf-8")
        ours = ignore.is_file() and ignore.read_text(encoding="utf-8") == _IGNORE_EVERYTHING
        if not ours:
            raise LabelError(f"{directory} holds other files; labels need a directory of their own")
        lock = (directory / ".lock").open("w", encoding="utf-8")
    except OSError as exc:
        raise LabelError(
            f"could not open {directory}: {exc}. Run from the repository root"
        ) from exc
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LabelError(f"another labelling session is open on {directory}") from exc
        except OSError as exc:
            # Some network and shared mounts cannot lock at all.
            raise LabelError(f"could not lock {directory}: {exc}") from exc
        yield


def label_path(directory: Path, slug: str) -> Path:
    return directory / f"{slug}.json"


def unclaimed_labels(directory: Path, queries: Iterable[EvalQuery]) -> tuple[Path, ...]:
    """Label files no query owns: what renaming or removing a judged query leaves."""
    slugs = {query.slug for query in queries}
    return tuple(path for path in sorted(directory.glob("*.json")) if path.stem not in slugs)


def load_labels(directory: Path, query: EvalQuery, snapshot: Snapshot) -> QueryLabels:
    """The judgements made for ``query`` on ``snapshot``; none if there is no file.

    Raises:
        LabelError: if the file cannot be read, or was written for other words
            or another snapshot.
    """
    path = label_path(directory, query.slug)
    try:
        body = path.read_bytes()
    except FileNotFoundError:
        return QueryLabels(
            slug=query.slug,
            text=query.text,
            city=snapshot.city,
            snapshot_date=snapshot.released,
        )
    except OSError as exc:
        raise LabelError(f"could not read the labels at {path}: {exc}") from exc
    try:
        labels = QueryLabels.model_validate_json(body)
    except ValidationError as exc:
        problems = exc.errors(include_input=False, include_url=False)
        # `from None`: the original error quotes the file in any traceback.
        if problems[0]["loc"] == ("version",):
            raise LabelError(
                f"{path} is a label file in another format. Version 1 did not say who judged: "
                f"keep its answers, give each a judged_by, and set version to 2"
            ) from None
        raise LabelError(f"{path} is not a label file ({_damage(problems[0])})") from None

    if (labels.slug, labels.text) != (query.slug, query.text):
        raise LabelError(
            f"{path} was judged for the query {labels.text!r}, which now reads "
            f"{query.text!r}. Restore the query, or delete the file to judge it again"
        )
    if (labels.city, labels.snapshot_date) != (snapshot.city, snapshot.released):
        raise LabelError(
            f"{path} was judged on the {labels.snapshot_date} {labels.city} snapshot, and the "
            f"database holds {snapshot.released} {snapshot.city}. Listing ids do not carry "
            f"over, so load that snapshot, or judge this one with "
            f"--labels {directory / snapshot.released.isoformat()}"
        )
    if len(labels.judged) != len(labels.judgements):
        raise LabelError(f"{path} judges a listing twice")
    return labels


def save_labels(directory: Path, labels: QueryLabels) -> None:
    """Write the file whole, so an interrupt leaves the old one or the new one.

    Raises:
        LabelError: if it cannot be written.
    """
    path = label_path(directory, labels.slug)
    staged = path.with_suffix(".tmp")
    try:
        staged.write_text(labels.model_dump_json(indent=2) + "\n", encoding="utf-8")
        staged.replace(path)
    except OSError as exc:
        raise LabelError(f"could not write the labels to {path}: {exc}") from exc
