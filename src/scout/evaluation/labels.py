"""Relevance labels: which listings a person judged a good answer to a query.

One JSON file per query under ``eval/labels/``, which is gitignored: a label
names a listing by its Airbnb id, which is neither portable between snapshots
nor Scout's to publish (``docs/DATA.md``).

A file records what was judged *not* relevant as well as what was. That is what
lets a metric tell a bad result from one nobody has looked at: the agent can
return a listing the labeller was never shown, and counting it as a miss would
score the labelling, not the agent. **A listing absent from the file is
unjudged, never irrelevant.**

A label is a judgement about one query's words and one snapshot's listing, so
:func:`load_labels` refuses a file written for any other. A corrected filter or
reference phrase does not invalidate one: it only brings up other listings.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Final, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, ValidationError

from scout.evaluation.queries import EvalQuery

DEFAULT_LABELS: Final = Path("eval/labels")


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
    judged_at: AwareDatetime


class QueryLabels(BaseModel):
    """Every judgement made for one query."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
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

    def without(self, source_listing_id: int) -> QueryLabels:
        """These labels with one listing unjudged again."""
        kept = tuple(j for j in self.judgements if j.source_listing_id != source_listing_id)
        return self.model_copy(update={"judgements": kept})

    def judge(self, source_listing_id: int, *, relevant: bool, at: datetime) -> QueryLabels:
        """These labels with one listing judged, replacing any earlier judgement of it."""
        judgement = Judgement(source_listing_id=source_listing_id, relevant=relevant, judged_at=at)
        kept = self.without(source_listing_id).judgements
        return self.model_copy(update={"judgements": (*kept, judgement)})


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
        raise LabelError(f"{path} is not a label file: {exc}") from exc

    if (labels.slug, labels.text) != (query.slug, query.text):
        raise LabelError(
            f"{path} was judged for the query {labels.text!r}, which now reads "
            f"{query.text!r}. Restore the query, or delete the file to judge it again"
        )
    if (labels.city, labels.snapshot_date) != (snapshot.city, snapshot.released):
        raise LabelError(
            f"{path} was judged on the {labels.snapshot_date} {labels.city} snapshot, and the "
            f"database holds {snapshot.released} {snapshot.city}. Listing ids do not carry "
            f"over, so load that snapshot or judge again in another directory"
        )
    if len(labels.judged) != len(labels.judgements):
        raise LabelError(f"{path} judges a listing twice")
    return labels


def save_labels(directory: Path, labels: QueryLabels) -> None:
    """Write the file whole, so an interrupt leaves the old one or the new one.

    Raises:
        LabelError: if it cannot be written. The directory is created, its
            parent is not: a missing ``eval/`` means the command was run
            outside the repository, where nothing ignores the file.
    """
    path = label_path(directory, labels.slug)
    staged = path.with_suffix(".tmp")
    try:
        directory.mkdir(exist_ok=True)
        staged.write_text(labels.model_dump_json(indent=2) + "\n", encoding="utf-8")
        staged.replace(path)
    except OSError as exc:
        raise LabelError(
            f"could not write the labels to {path}: {exc}. Run from the repository root"
        ) from exc
