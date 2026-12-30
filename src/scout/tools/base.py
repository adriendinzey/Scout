"""The tool boundary: what a tool is, what it returns, and how it refuses.

A tool is a plain function behind a Pydantic input model. The agent's loop
offers each one to the model with a JSON schema generated from that model, and
hands back whatever the model sends; the fixed baseline calls the same tools
the same way. Nothing in this package talks to a model.

Two kinds of failure, kept apart because they mean opposite things:

* **The model's mistake** -- an argument the schema refuses, a neighbourhood
  the database does not hold, a stats field off the allowlist, a group-size
  floor lowered, a listing id that does not exist. The tool returns a
  :class:`ToolError`: a result like any other, which goes back to the model so
  it can correct itself, and which counts against its budget.
* **The system's failure** -- the database refusing or timing out. The tool
  raises (`scout.retrieval.search.RetrievalError`) and the run ends. Returned as
  an empty result, it would read as "nothing matched", and the agent would
  start loosening filters to fix a broken connection.

Tool arguments are flat: the filter fields of
:class:`~scout.retrieval.vocabulary.NamedFilters` at the top level, beside the
tool's own (``semantic_query``, ``limit``, ``field``, ``listing_id``). That is
the shape Parse returns, so the agent copies a filter set rather than
translating it, and it is the shape the trace's redaction allowlist expects.
Every call carries its whole filter set: tools are stateless, and a filter left
out is unconstrained.
"""

from __future__ import annotations

import difflib
import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol, get_args

from pydantic import BaseModel, ConfigDict, ValidationError, ValidationInfo, field_validator

from scout.config import Settings
from scout.retrieval.filters import Filters
from scout.retrieval.pool import Connection
from scout.retrieval.search import Lookups, Measurement, SearchResult
from scout.retrieval.vocabulary import (
    LOOKUP_FIELDS,
    NAME_FIELDS,
    PASSTHROUGH_FIELDS,
    NamedFilters,
    UnknownName,
    Vocabulary,
    resolve_names,
    restrict_to_vocabulary,
    vocabulary_names,
)

# --- Errors ----------------------------------------------------------------

#: Why a call was refused. Closed, so the evaluation counts invalid calls by
#: kind instead of grepping prose:
#:
#: - ``invalid_argument``: the arguments do not fit the schema, or break a
#:   bound a filter enforces.
#: - ``unknown_name``: a neighbourhood, room type, property type or amenity the
#:   database does not hold.
#: - ``unknown_field``: a ``field_stats`` field off its allowlist.
#: - ``guest_floor``: a filter set that fits fewer guests than the request.
#: - ``not_found``: a listing id that does not exist.
#: - ``unknown_tool``: a tool name that is not offered.
ToolErrorCode = Literal[
    "invalid_argument", "unknown_name", "unknown_field", "guest_floor", "not_found", "unknown_tool"
]


@dataclass(frozen=True, slots=True)
class ToolError:
    """A call the tool refused, as the model reads it.

    ``message`` is written for the model and may quote what it sent -- a
    misspelled neighbourhood, a listing name pasted into a filter. Anything
    stored or posted should keep ``code`` and ``fields`` and leave the message
    out (`docs/DATA.md` § 4).
    """

    code: ToolErrorCode
    message: str
    #: Every argument at fault, each once, by name (``max_price``). Only names
    #: the tool defines: an argument it does not take is
    #: :data:`UNEXPECTED_ARGUMENT`, because the key is the model's own text.
    #: Empty when the fault is the call as a whole, such as an unknown tool.
    fields: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "fields": list(self.fields), "message": self.message}}


def _location(loc: Iterable[int | str]) -> str:
    return ".".join(str(part) for part in loc)


#: The most mistakes one refusal spells out. A call with thousands of bad list
#: items would otherwise come back as a refusal larger than any result, paid for
#: on every later turn.
MAX_REPORTED_PROBLEMS: Final = 10
_MAX_QUOTED_CHARS: Final = 80


def quoted(text: str) -> str:
    """The model's own text, for a message to it: escaped, and cut if long."""
    # Cut after escaping as well: one odd character can escape to ten.
    shown = repr(text[: _MAX_QUOTED_CHARS + 1])
    return shown if len(shown) <= _MAX_QUOTED_CHARS + 2 else shown[:_MAX_QUOTED_CHARS] + "…"


def _and_more(total: int) -> str:
    left_out = total - MAX_REPORTED_PROBLEMS
    return f"; and {left_out} more" if left_out > 0 else ""


#: Stands in, in :attr:`ToolError.fields`, for an argument the tool does not
#: define. The key a model invents can be any text -- a listing's title, say --
#: and ``fields`` is what a record of the call keeps; the message names it.
UNEXPECTED_ARGUMENT: Final = "<unexpected argument>"

#: What :attr:`ToolOutcome.tool` holds for a tool that is not offered, for the
#: same reason: the name the model sent is in the message only.
UNKNOWN_TOOL: Final = "<unknown tool>"

# `Filters` checks one rule across fields rather than on a field: a price floor
# above its ceiling. Pydantic reports it with no location, so when `Filters`
# raises it is attributed to the two fields it compares. A test fails if
# `Filters` gains another model-level rule this would misattribute.
_PRICE_WINDOW: Final = ("min_price", "max_price")


def invalid_arguments(
    exc: ValidationError, *, known: Collection[str], unlocated: tuple[str, ...] = ()
) -> ToolError:
    """A validation failure as a refusal naming every argument at fault.

    ``known`` is the argument names the validated model defines; a location
    outside them is reported as :data:`UNEXPECTED_ARGUMENT`. An error with no
    location at all is attributed to ``unlocated``, or to the call as a whole.
    The values sent are not echoed back (except the two prices of an empty
    price window): the model has its own call in the conversation already. A
    stats field off the allowlist is ``unknown_field``, so the evaluation can
    count invented columns apart from malformed calls. The message spells out
    at most :data:`MAX_REPORTED_PROBLEMS`; ``fields`` leaves no argument out.
    """
    errors = exc.errors(include_url=False, include_input=False)
    problems: list[str] = []
    # A dict for its order: each argument once, however many of its items failed.
    fields: dict[str, None] = {}
    unknown_field = False
    for number, error in enumerate(errors):
        loc = error["loc"]
        unknown_field |= loc == ("field",) and error["type"] == "literal_error"
        if not loc:
            at_fault, where = unlocated, " and ".join(unlocated) or "arguments"
        elif str(loc[0]) in known:
            at_fault, where = (str(loc[0]),), _location(loc)
        else:
            at_fault, where = (UNEXPECTED_ARGUMENT,), quoted(str(loc[0]))
        fields.update(dict.fromkeys(at_fault))
        if number < MAX_REPORTED_PROBLEMS:
            problems.append(f"{where}: {error['msg']}")
    return ToolError(
        code="unknown_field" if unknown_field else "invalid_argument",
        message="; ".join(problems) + _and_more(len(errors)),
        fields=tuple(fields),
    )


def unknown_names(unknown: Iterable[UnknownName], vocabulary: Vocabulary) -> ToolError:
    """Names the vocabulary does not hold, with the closest ones it does.

    A suggestion turns a typo ("Islingtn") into a one-step correction; the
    schema enumerates every valid name in any case.
    """
    known = vocabulary_names(vocabulary)
    items = tuple(unknown)
    problems: list[str] = []
    for item in items[:MAX_REPORTED_PROBLEMS]:
        close = difflib.get_close_matches(item.value[:_MAX_QUOTED_CHARS], known[item.field], n=3)
        hint = f" (closest: {', '.join(repr(name) for name in close)})" if close else ""
        problems.append(f"{item.field}: {quoted(item.value)} is not a name Scout knows{hint}")
    return ToolError(
        code="unknown_name",
        message=(
            "; ".join(problems)
            + _and_more(len(items))
            + ". Valid names are listed in the tool's schema."
        ),
        # The argument, never the item: a handful of names at most.
        fields=tuple(dict.fromkeys(item.field for item in items)),
    )


def check_guest_floor(filters: Filters, floor: int | None) -> ToolError | None:
    """Refuse a filter set that fits fewer guests than the request asked for.

    ``floor`` is the group size Parse read from the request. A place that
    cannot fit the group is no answer however well it scores, so loosening
    ``min_accommodates`` -- lowering it, or leaving it out -- is the one
    relaxation no caller may make. Raising it is fine. With no floor (the
    request named no group size) anything goes.

    Enforced here, at the tool boundary, so every call through a tool meets
    it, whichever mode made it.
    """
    if floor is None:
        return None
    requested = filters.min_accommodates
    if requested is not None and requested >= floor:
        return None
    was = "left out" if requested is None else f"set to {requested}"
    return ToolError(
        code="guest_floor",
        message=(
            f"min_accommodates was {was}, but the request is for {floor} guests: it must be "
            f"at least {floor}. Loosen a different filter."
        ),
        fields=("min_accommodates",),
    )


# Which of the model's own arguments a condition on each column comes from, so
# a caveat about a condition names something the model can change. A test ties
# this to the filter-to-SQL mapping.
_COLUMN_ARGUMENTS: Final[Mapping[str, tuple[str, ...]]] = {
    "neighbourhood_id": ("neighbourhoods",),
    "room_type_id": ("room_types",),
    "property_type_id": ("property_types",),
    "price_gbp": ("min_price", "max_price"),
    "accommodates": ("min_accommodates",),
    "bedrooms": ("min_bedrooms",),
    "beds": ("min_beds",),
    "bathrooms": ("min_bathrooms",),
    "minimum_nights": ("max_minimum_nights",),
    "rating": ("min_rating",),
    "location_score": ("min_location_score",),
    "number_of_reviews": ("min_reviews",),
    "instant_bookable": ("instant_bookable",),
    "host_is_superhost": ("host_is_superhost",),
    "amenities": ("amenities",),
}

_NAMED_TO_FILTERS: Final[Mapping[str, str]] = {
    field: LOOKUP_FIELDS.get(field, field) for field in NamedFilters.model_fields
}


def filter_arguments(columns: Iterable[str], filters: Filters) -> list[str]:
    """The arguments, as the model writes them, behind conditions on ``columns``.

    Only those ``filters`` actually sets, in argument order. Every indexed
    amenity column is ``amenities``. A column with no known argument is kept as
    it is, after the rest, so a caveat is never lost to a gap in the map.
    """
    behind: set[str] = set()
    unmapped: set[str] = set()
    for column in columns:
        arguments = _COLUMN_ARGUMENTS.get("amenities" if column.startswith("has_") else column)
        if arguments is None:
            unmapped.add(column)
        else:
            behind.update(arguments)
    named = [
        argument
        for argument in NamedFilters.model_fields
        if argument in behind and getattr(filters, _NAMED_TO_FILTERS[argument]) not in (None, ())
    ]
    return named + sorted(unmapped)


# --- Results ---------------------------------------------------------------


#: What a record of a call keeps of its result: counts and measurements by name.
#: Numbers only, so a listing's name or a review's text has nowhere to go. An id
#: is a number too, and must never be put here (`docs/DATA.md` § 4).
ResultSummary = Mapping[str, int | float | None]


class ToolResult(Protocol):
    """What a tool returns when it runs: typed for code, compact JSON for the model."""

    def to_json(self) -> dict[str, Any]:
        """The result as the model reads it. Short keys, no prose beyond a note."""
        ...

    def summary(self) -> ResultSummary:
        """The result as the run's record keeps it: numbers only, and never an id."""
        ...


@dataclass(frozen=True)
class ToolOutcome:
    """One call: what ran, what it returned or why it was refused, and how long it took.

    Exactly one of ``result`` and ``error`` is set.
    """

    tool: str
    #: The arguments as validated and grounded, in canonical form, or ``None``
    #: when the call was refused. Never the arguments as sent: a refused call
    #: may carry a value no record should keep, and two calls that mean the
    #: same search should look the same.
    arguments: Mapping[str, Any] | None
    result: ToolResult | None
    error: ToolError | None
    latency_ms: float

    def __post_init__(self) -> None:
        if (self.result is None) == (self.error is None):
            raise ValueError("a tool outcome has exactly one of a result and an error")

    @property
    def is_error(self) -> bool:
        return self.error is not None

    def content(self, extra: Mapping[str, Any] | None = None) -> str:
        """The JSON text that goes back to the model as the tool result.

        ``extra`` is what the caller knows about the call and the tool does not,
        such as how it compares with the request.
        """
        body = self.error.to_json() if self.error is not None else _result(self).to_json()
        return json.dumps(body | dict(extra or {}), ensure_ascii=False, separators=(",", ":"))


def _result(outcome: ToolOutcome) -> ToolResult:
    if outcome.result is None:  # pragma: no cover - __post_init__ rules it out
        raise AssertionError("an outcome without an error has a result")
    return outcome.result


def canonical_arguments(arguments: BaseModel) -> dict[str, Any]:
    """Validated arguments in one form per meaning: unset filters out, names sorted.

    Two calls that differ only in the order a list was written, a repeated name,
    or a filter spelled out as ``null`` are the same call, and canonical form is
    what lets a caller see that. A bound of zero is kept: it is not the same as
    no bound.
    """
    canonical: dict[str, Any] = {}
    for field, value in arguments.model_dump(mode="json").items():
        if value is None or value == []:
            continue
        canonical[field] = sorted(set(value)) if field in NAME_FIELDS else value
    return canonical


# --- What tools run on -------------------------------------------------------


class ListingSource(Protocol):
    """The database side of the tools and the answer: a search, the lookups, a read.

    `scout.retrieval.search.Retriever` is the real one. Every database error
    surfaces from it as `RetrievalError` (a search) or `psycopg.Error` (a read
    transaction), never as an empty result.
    """

    @property
    def lookups(self) -> Lookups: ...

    def search(
        self, filters: Filters, semantic_query: str, *, limit: int | None = None
    ) -> SearchResult: ...

    def read_transaction(self) -> AbstractContextManager[Connection]: ...

    def measure(
        self, listing_ids: Sequence[int], filters: Filters, semantic_query: str
    ) -> Mapping[int, Measurement]:
        """How each of these listings holds up against one request, by listing id.

        Not a search: no tool offers it. It is how what a run found is ranked.
        """
        ...

    def with_deadline(self, remaining_s: Callable[[], float]) -> ListingSource:
        """This source for one part of a query, its statements held to the time that has left.

        Bound to the source rather than passed to each tool, so no tool can
        forget it.
        """
        ...


@dataclass(frozen=True)
class ToolServices:
    """What the tools run on, built once per process and shared by every run."""

    listings: ListingSource
    #: The names a filter may use: the same vocabulary Parse grounds in.
    vocabulary: Vocabulary
    settings: Settings


@dataclass(frozen=True)
class ToolContext:
    """One run's view of the tools: the shared services, and this request's floor."""

    services: ToolServices
    #: The group size Parse read from the request (its ``min_accommodates``):
    #: no filter set may fit fewer. ``None`` when the request named none.
    guest_floor: int | None
    #: How many nights Parse read from the request (its ``max_minimum_nights``). Every
    #: call leaves out the listings that do not take a stay that long, whatever it does
    #: with the filter on the shortest stay. ``None`` when the request named none.
    stay_nights: int | None


def ground_filters(named: NamedFilters, context: ToolContext) -> Filters | ToolError:
    """A call's filter arguments as ``Filters``, or why they cannot be used.

    Names are resolved against the vocabulary Parse uses, so a neighbourhood
    the agent invents is refused here exactly as Parse would have caught it --
    except that Parse records it and carries on, while a tool refuses the call,
    because searching without it would quietly widen the search. Then the
    bounds ``Filters`` enforces, then the guest-count floor.
    """
    try:
        resolved = resolve_names(
            named, context.services.vocabulary, stay_nights=context.stay_nights
        )
    except ValidationError as exc:
        return invalid_arguments(exc, known=Filters.model_fields, unlocated=_PRICE_WINDOW)
    if resolved.unknown:
        return unknown_names(resolved.unknown, context.services.vocabulary)
    refused = check_guest_floor(resolved.filters, context.guest_floor)
    return refused if refused is not None else resolved.filters


# --- The tool itself ----------------------------------------------------------


class ToolArguments(BaseModel):
    """What every tool's input model has in common.

    Stricter than plain Pydantic in the two places its leniency would run a
    different call from the one the model meant: ``true`` is not the number 1
    (``max_price: true`` would search for a pound a night), and infinity is not
    a bound (it is also not JSON, so a record of the call could not be stored).
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    @field_validator("*", mode="before")
    @classmethod
    def _true_is_not_a_number(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, bool) and info.field_name is not None:
            annotation = cls.model_fields[info.field_name].annotation
            if annotation is not bool and bool not in get_args(annotation):
                raise ValueError("must not be true or false")
        return value


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """A tool as it is offered to a model: name, description, input schema."""

    name: str
    description: str
    input_schema: Mapping[str, Any]


class Tool[InputT: BaseModel](ABC):
    """One action the agent can take.

    A subclass names itself, describes itself to the model, and declares the
    Pydantic model its arguments must validate against. :meth:`call` is the
    whole interface a caller needs: validate, run, and report.
    """

    name: str
    #: Read by the model on every turn, so it says *when* to call the tool, and
    #: it is a constant: the tool definitions sit in the cached prefix.
    description: str
    input_model: type[InputT]

    def normalize(self, arguments: InputT, context: ToolContext) -> InputT:
        """The arguments as they will run, when the configuration changes them.

        Called before :meth:`run`, and what is recorded is what it returns, so
        two calls that run identically record identically.
        """
        return arguments

    @abstractmethod
    def run(self, arguments: InputT, context: ToolContext) -> ToolResult | ToolError:
        """Run on validated arguments.

        Returns a :class:`ToolError` for anything the model can correct, and
        raises for a database failure.
        """

    def input_schema(self, vocabulary: Vocabulary) -> dict[str, Any]:
        """The JSON schema for this tool's arguments, generated from its input model.

        Hand-written, a schema drifts from the validator it describes, and the
        model is then refused for obeying it. So every constraint comes from a
        model that enforces it: types and the tool's own bounds from the input
        model, a filter's bounds from ``Filters`` (which the arguments are
        validated into), and the names a name field accepts from the
        vocabulary, sorted so the schema is byte-stable in the cached prefix.
        Titles are Python names and descriptions on the models are written for
        maintainers, so neither is sent.
        """
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        schema.pop("description", None)
        properties: dict[str, Any] = schema["properties"]
        for property_schema in properties.values():
            property_schema.pop("title", None)
        bounded = Filters.model_json_schema()["properties"]
        for field in sorted(PASSTHROUGH_FIELDS & properties.keys()):
            properties[field] = {
                key: value for key, value in bounded[field].items() if key != "title"
            }
        if issubclass(self.input_model, NamedFilters):
            restrict_to_vocabulary(properties, vocabulary)
        return schema

    def spec(self, vocabulary: Vocabulary) -> ToolSpec:
        """This tool as it is offered to a model."""
        return ToolSpec(
            name=self.name, description=self.description, input_schema=self.input_schema(vocabulary)
        )

    def canonical(
        self, arguments: Mapping[str, Any], context: ToolContext
    ) -> dict[str, Any] | None:
        """The arguments :meth:`call` would record for this call, without running it.

        What lets a caller recognise a repeat, or a call its budget does not
        cover, before paying for it. ``None`` for a call that will be refused
        without reaching the database: arguments that do not fit the input
        model, a name the vocabulary does not hold, a group size lowered.
        :meth:`call` refuses those, and says why.
        """
        try:
            validated = self.input_model.model_validate(arguments)
        except ValidationError:
            return None
        if isinstance(validated, NamedFilters) and isinstance(
            ground_filters(validated, context), ToolError
        ):
            return None
        return canonical_arguments(self.normalize(validated, context))

    def call(self, arguments: Mapping[str, Any], context: ToolContext) -> ToolOutcome:
        """Validate ``arguments``, run, and report the outcome.

        Raises:
            RetrievalError: if the database could not answer. Never returned as
                an empty result or as a :class:`ToolError`.
        """
        started = time.perf_counter()
        try:
            validated = self.input_model.model_validate(arguments)
        except ValidationError as exc:
            refusal = invalid_arguments(exc, known=self.input_model.model_fields)
            return refused(self.name, refusal, started)
        normalized = self.normalize(validated, context)
        outcome = self.run(normalized, context)
        if isinstance(outcome, ToolError):
            return refused(self.name, outcome, started)
        return ToolOutcome(
            tool=self.name,
            arguments=canonical_arguments(normalized),
            result=outcome,
            error=None,
            latency_ms=elapsed_ms(started),
        )


def refused(tool: str, error: ToolError, started: float) -> ToolOutcome:
    """The outcome of a call the tool would not run."""
    return ToolOutcome(
        tool=tool, arguments=None, result=None, error=error, latency_ms=elapsed_ms(started)
    )


def elapsed_ms(since: float) -> float:
    return (time.perf_counter() - since) * 1000.0
