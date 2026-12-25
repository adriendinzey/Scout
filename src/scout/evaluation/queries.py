"""The eval set: each query, and what a correct parse of it looks like.

The set lives in ``eval/queries/queries.toml``; ``docs/EVALUATION.md`` § 2 says
who wrote it, and when. This module reads it and refuses one that could not be
scored: a filter outside its bounds, an unsupported ask the query never makes, a
repeated query. Nothing here touches a database, so whether a name exists in the
loaded snapshot is ``scout eval check``'s to say.
"""

from __future__ import annotations

import tomllib
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Final, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from scout.retrieval.filters import Filters
from scout.retrieval.vocabulary import PASSTHROUGH_FIELDS, NamedFilters

DEFAULT_QUERIES: Final = Path("eval/queries/queries.toml")

#: What a query is in the set to exercise. A query may have several.
#: ``docs/EVALUATION.md`` § 2 says why the less obvious ones are there.
QueryKind = Literal[
    "conjunction",
    "disjunction",
    "unsupported",
    "negation",
    "contradiction",
    "few_matches",
    "sparse_data",
    "character",
    "character_with_filters",
    "amenities",
    "stay_or_currency",
    "informal",
]
QUERY_KINDS: Final[tuple[QueryKind, ...]] = get_args(QueryKind)


class EvalSetError(ValueError):
    """The eval set cannot be read, or cannot be scored as written."""


class EvalQuery(BaseModel):
    """One query, and the parse it is scored against."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Names the query in reports, and its label file. The pattern keeps it a
    #: plain file name.
    slug: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    text: str
    kinds: tuple[QueryKind, ...] = Field(min_length=1)
    #: The filters a correct parse sets, by name. One left out must be unset.
    filters: NamedFilters = NamedFilters()
    #: Reference text to rank by. Retrieval methods are compared on this and
    #: ``filters``, so that comparison does not depend on Parse. Parse's own
    #: wording is not scored against it.
    semantic_query: str
    #: Asks no filter expresses, in the query's own words. Each must be reported.
    unsupported: tuple[str, ...] = ()
    #: Asks a parse may report or not: either reading of the query is defensible.
    may_be_unsupported: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _is_scorable(self) -> Self:
        # `NamedFilters` has no bounds of its own; `Filters` is where they live.
        Filters.model_validate(self.filters.model_dump(include=set(PASSTHROUGH_FIELDS)))
        if not self.text.strip() or not self.semantic_query.strip():
            raise ValueError("text and semantic_query must not be blank")
        said = self.text.casefold()
        for ask in (*self.unsupported, *self.may_be_unsupported):
            if not ask.strip() or ask.casefold() not in said:
                raise ValueError(f"unsupported ask {ask!r} is not in the query's own words")
        return self


class _QueryFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query: tuple[EvalQuery, ...] = Field(min_length=1)


def load_eval_set(path: Path = DEFAULT_QUERIES) -> tuple[EvalQuery, ...]:
    """Every query, in file order.

    Raises:
        EvalSetError: if the file cannot be read, is not valid TOML, holds a
            query that could not be scored, or repeats a slug or a query.
    """
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise EvalSetError(f"could not read the eval set at {path}: {exc}") from exc
    try:
        queries = _QueryFile.model_validate(raw).query
    except ValidationError as exc:
        raise EvalSetError(f"{path} is not a valid eval set: {exc}") from exc
    for what, values in (
        ("slug", [query.slug for query in queries]),
        ("query", [" ".join(query.text.casefold().split()) for query in queries]),
    ):
        repeated = [value for value, count in Counter(values).items() if count > 1]
        if repeated:
            raise EvalSetError(f"{path} repeats a {what}: {', '.join(repeated)}")
    return queries


def count_kinds(queries: Iterable[EvalQuery]) -> dict[QueryKind, int]:
    """How many queries exercise each kind, every kind listed."""
    counts = Counter(kind for query in queries for kind in query.kinds)
    return {kind: counts[kind] for kind in QUERY_KINDS}
