"""The Parse node: one request in, a validated and grounded filter set out.

Parse is deliberately not agentic. It makes one schema-constrained call, and
nothing it returns goes anywhere until it has passed three checks:

1. **Validation.** The body is validated into :class:`ParseOutput` and then into
   :class:`~scout.retrieval.filters.Filters` itself, so a rating of 7 or a price
   floor above its ceiling is caught while the model can still fix it. An
   invalid response is retried once with the problem fed back; a second failure
   raises :class:`ParseError`. It never falls back to ``Filters()``, which would
   search the whole corpus and present whatever came back as an answer.
2. **Grounding.** Every name the model emitted is looked up in the vocabulary
   the database actually holds. A neighbourhood or amenity that is not there is
   a hallucination: it is moved to ``unsupported_constraints``, recorded in
   ``ungrounded``, and never reaches SQL.
3. **Sorting asks from suggestions.** The prompt says a quality ("cosy", "near
   the water") is never an unmet ask, and that a purpose ("with a newborn")
   never becomes an amenity filter. Told only in words, the model still did
   both, so it also has to say which is which in the answer, and the code acts on
   that: an ask it labels a quality is not reported as unmet when the semantic
   query covers it, and an amenity it lists as implied filters nothing. A flat or
   a house is an entire place in the same way: the model labels the kind of home,
   and the code sets the room type if the model did not.

The model works in names, never lookup ids. Ids are an artefact of load order;
names are what "wifi" or "Hackney" can be mapped onto, and the schema enumerates
them, so the API's constrained decoding cannot produce one outside the list.

Parse never emits ``near``. Scout has no gazetteer, so any coordinates the model
offered for "near the British Museum" would be its own recollection, and a
radius drawn around a guess would quietly exclude real matches. A named place is
an unsupported constraint, and its words stay in the semantic query.
"""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Final, Literal

import psycopg
from psycopg.rows import TupleRow
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from pydantic.config import JsonDict

from scout.config import Settings
from scout.data.parsers import OTHER_PROPERTY_TYPE
from scout.graph.prompts.parse import render_vocabulary, retry_feedback, system_prompt
from scout.llm.backend import (
    Effort,
    LlmBackend,
    LlmRequest,
    LlmResponseError,
    LlmSchemaError,
    Message,
    takes_effort,
)
from scout.llm.usage import UsageAccumulator
from scout.retrieval.filters import Filters
from scout.retrieval.vocabulary import (
    LOOKUP_FIELDS,
    NamedFilters,
    resolve_names,
    restrict_to_vocabulary,
    vocabulary_names,
)

logger = logging.getLogger(__name__)

Connection = psycopg.Connection[TupleRow]

#: The first call and exactly one retry with the problem fed back. A third try
#: mostly buys a second identical mistake, at the price of another call.
MAX_ATTEMPTS: Final = 2

#: The label this node's calls are priced under.
USAGE_LABEL: Final = "parse"

#: How much the parse model thinks. Parse is extraction into a schema, the case
#: `low` is for, and Haiku 5.5 can skip thinking at it altogether. A constant
#: rather than a setting, because the output budget below is reasoned for this
#: level and no other: a higher one would be free to spend the budget thinking
#: and fail every query at `max_tokens`. One level for every parse also keeps
#: the cached prefix still, since the API renders the level into the prompt.
#: Sent only to a model that takes it (see :func:`build_request`).
PARSE_EFFORT: Final[Effort] = "low"

#: The ceiling on one parse call's output, thinking included. The answer is one
#: small JSON object with every filter written out, most of them null: a large
#: realistic parse of a London request is about 1,700 characters, and one setting
#: every filter, naming every neighbourhood, room type, property type and amenity,
#: and listing a dozen unsupported asks is about 4,500. Even at a pessimistic two
#: characters a token that is under half the budget, so more than 2,000 tokens
#: are left for thinking at `low` effort, where the model often skips it.
#: Measured on the 21 recorded parses: 202 to 714 output tokens, thinking
#: included, and six of the 21 thought at all. A call that runs out stops with
#: `max_tokens`, which raises, is priced, and is not retried, so too small a
#: budget fails loudly rather than truncating.
PARSE_MAX_TOKENS: Final = 4608

_CONNECT_TIMEOUT_S: Final = 5


# --- Errors ----------------------------------------------------------------


class GroundingError(RuntimeError):
    """The vocabulary could not be read, or the database holds none to read."""


@dataclass(frozen=True, slots=True)
class ParseAttempt:
    """One call: what the model said, and why it was rejected if it was."""

    raw_output: str
    error: str | None = None


class ParseError(Exception):
    """Two responses in a row failed validation.

    Carries every attempt's raw output, because when a parse goes wrong the
    first question is always what the model actually said.
    """

    def __init__(self, message: str, *, query: str, attempts: tuple[ParseAttempt, ...]) -> None:
        super().__init__(message)
        self.query = query
        self.attempts = attempts


# --- The vocabulary --------------------------------------------------------


#: The sorts of ask the model can call unsupported, in the prompt's order. "quality"
#: changes what Parse reports, and the others what an answer says it could not check.
UnsupportedKind = Literal["dates", "named_place", "amenity", "currency", "quality", "other"]

#: The same, and what code can tell besides: that an ask is a kind of place no filter has,
#: such as a castle. Not in the schema, so a model never picks it.
AskKind = UnsupportedKind | Literal["kind_of_place"]

#: What a name the vocabulary does not contain is reported as, by the response field it was
#: written into. Which fields hold names, and how they become ids, is
#: `scout.retrieval.vocabulary`'s: the agent's tools resolve names the same way.
_UNGROUNDED: Final[Mapping[str, tuple[AskKind, str]]] = {
    "neighbourhoods": ("named_place", "not a neighbourhood Scout knows"),
    "room_types": ("kind_of_place", "not a room type Scout knows"),
    "property_types": ("kind_of_place", "not a property type Scout knows"),
    "amenities": ("amenity", "Scout has no filter for this amenity"),
}


@dataclass(frozen=True)
class Grounding:
    """Every name a filter may use, as the database holds it.

    Lookup names map to their ids. ``amenities`` holds only the amenities with
    an indexed boolean column: the full list runs to thousands of names, far too
    many to ground a prompt in, and an amenity without a column cannot be pushed
    into the index anyway.

    Read-only all the way down. One instance is shared by every parse in the
    process (see :func:`grounding_for`), so a caller editing a mapping in place
    would change the vocabulary, and the cached prefix, under everyone else.
    """

    city: str
    neighbourhoods: Mapping[str, int]
    room_types: Mapping[str, int]
    property_types: Mapping[str, int]
    amenities: frozenset[str]

    def __post_init__(self) -> None:
        for field in LOOKUP_FIELDS:
            # Frozen, so the copy has to go round the dataclass's own guard.
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))
        object.__setattr__(self, "amenities", frozenset(self.amenities))

    def lookup(self, field: str) -> Mapping[str, int]:
        """The name -> id map behind one of the response's lookup fields."""
        vocabulary: Mapping[str, int] = getattr(self, field)
        return vocabulary

    def vocabularies(self) -> dict[str, list[str]]:
        """Each name list, sorted, keyed by the response field that draws from it."""
        return vocabulary_names(self)

    def render(self) -> str:
        """The grounding block for the system prompt."""
        return render_vocabulary(city=self.city, **self.vocabularies())


_SNAPSHOT_CITY: Final = "SELECT city FROM data_snapshot"
_NEIGHBOURHOODS: Final = "SELECT name, id FROM neighbourhoods"
_ROOM_TYPES: Final = "SELECT name, id FROM room_types"
# The bucket rare property types are collapsed into is a load artefact, not a
# kind of place. Offered to the model it would become the answer to "a
# penthouse", and match everything that happened to be rare.
_PROPERTY_TYPES: Final = "SELECT name, id FROM property_types WHERE name <> %s"
# One name per indexed amenity, not every spelling that maps to one. `is_indexed`
# is true for all 141 of the snapshot's indexed spellings, so selecting on it
# would offer the model "Free driveway parking on premises - 20 spaces" and
# "Exercise equipment: elliptical, free weights, treadmill" -- and put them in a
# prompt prefix this project keeps byte-identical so it can be cached.
_INDEXED_AMENITIES: Final = "SELECT name FROM amenities WHERE is_canonical"


def load_grounding(conn: Connection) -> Grounding:
    """Read the vocabulary from the lookup tables.

    Raises:
        GroundingError: if a query fails, or if no snapshot has been loaded. An
            empty vocabulary is refused rather than rendered: every request
            would then come back "unsupported", which reads like a parse result
            instead of the missing data it is.
    """
    try:
        snapshot = conn.execute(_SNAPSHOT_CITY).fetchone()
        neighbourhoods = _names_to_ids(conn.execute(_NEIGHBOURHOODS).fetchall())
        room_types = _names_to_ids(conn.execute(_ROOM_TYPES).fetchall())
        property_types = _names_to_ids(
            conn.execute(_PROPERTY_TYPES, (OTHER_PROPERTY_TYPE,)).fetchall()
        )
        amenities = frozenset(str(name) for (name,) in conn.execute(_INDEXED_AMENITIES))
    except psycopg.Error as exc:
        raise GroundingError(f"could not read the parse vocabulary: {exc}") from exc

    if snapshot is None:
        raise GroundingError(
            "no snapshot is loaded (data_snapshot is empty), so there is no vocabulary "
            "to ground a parse in; run `scout data load` first"
        )
    if not neighbourhoods:
        raise GroundingError("the neighbourhoods table is empty; the snapshot load is incomplete")
    return Grounding(
        city=str(snapshot[0]),
        neighbourhoods=neighbourhoods,
        room_types=room_types,
        property_types=property_types,
        amenities=amenities,
    )


def _names_to_ids(rows: Iterable[tuple[Any, ...]]) -> dict[str, int]:
    return {str(name): int(lookup_id) for name, lookup_id in rows}


@functools.cache
def grounding_for(database_url: str) -> Grounding:
    """The vocabulary for one database, loaded once per process.

    It renders into the cached prefix of every parse, so it must not move under
    a running process: reloading per query would cost four queries and buy
    nothing, and a reload in the middle of an evaluation would split one run
    across two prompts. Anything that reloads the data in-process calls
    ``grounding_for.cache_clear()``.

    Raises:
        GroundingError: if the database cannot be reached or read.
    """
    try:
        conn = psycopg.connect(database_url, connect_timeout=_CONNECT_TIMEOUT_S)
    except psycopg.Error as exc:
        raise GroundingError(f"could not connect to read the parse vocabulary: {exc}") from exc
    with conn:
        return load_grounding(conn)


# --- The response schema ---------------------------------------------------


def _schema_without_description(schema: JsonDict) -> None:
    # The docstring is written for whoever maintains this file. The model is
    # instructed by the system prompt, and editing a docstring must not move the
    # prefix every parse is cached on.
    schema.pop("description", None)


class UnsupportedConstraint(BaseModel):
    """Something the user asked for that no filter can express."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    constraint: str
    reason: str
    kind: AskKind = "other"


class ReportedConstraint(BaseModel):
    """An unsupported ask as the model writes it, labelled with the sort it is.

    ``kind`` comes before ``reason`` because the model writes the fields in this
    order: the label is chosen from the user's words, not to suit a reason
    already given. An answer without one is kept and reported, never dropped.
    """

    model_config = ConfigDict(
        extra="forbid", frozen=True, json_schema_extra=_schema_without_description
    )

    constraint: str
    kind: UnsupportedKind = "other"
    reason: str


#: What kind of home a request names, as the model labels it.
KindOfHome = Literal["flat_or_house", "room_in_one", "other", "not_named"]

#: The room type a kind of home asks for: a flat, an apartment or a house is an
#: entire place, and a room in one is a private room. Decided by the project's
#: owner. The names are the source data's own, spelled as the lookup table holds them.
ROOM_TYPE_OF_HOME: Final[Mapping[KindOfHome, str]] = MappingProxyType(
    {"flat_or_house": "Entire home/apt", "room_in_one": "Private room"}
)


class ParseOutput(NamedFilters):
    """The response schema: what the model is asked to return.

    The filter fields are :class:`~scout.retrieval.vocabulary.NamedFilters`,
    the shape the agent's tools take too: :class:`Filters` field for field,
    except that the lookup fields carry names rather than ids and there is no
    ``near`` (see the module docstring). Bounds live on ``Filters`` alone and
    are applied when the output is converted into one, so the two models cannot
    disagree about them. As in ``Filters``, an absent filter is unconstrained.
    """

    model_config = ConfigDict(
        extra="forbid", frozen=True, json_schema_extra=_schema_without_description
    )

    # Required here, unlike the filters, which read as unconstrained when they
    # are missing: an empty semantic query leaves nothing to rank by, and an
    # omitted list of unsupported asks is indistinguishable from the model
    # having forgotten to say.
    semantic_query: str
    unsupported_constraints: tuple[ReportedConstraint, ...]

    #: Amenities the request suggests but does not ask for: "a newborn, so a crib".
    #: They never filter by themselves. The agent is told of them, as something it
    #: may look for. A name in both was asked for, and filters.
    implied_amenities: tuple[str, ...] = ()

    #: Told in words that a flat is an entire place, the model kept the word and
    #: set no room type. So it labels the home, and :func:`with_room_type` acts.
    kind_of_home: KindOfHome = "not_named"

    @field_validator("semantic_query")
    @classmethod
    def _semantic_query_is_not_blank(cls, text: str) -> str:
        stripped = text.strip()
        if not stripped:
            raise ValueError("must not be empty; describe the place wanted in a few words")
        return stripped


def response_schema(grounding: Grounding) -> dict[str, Any]:
    """The JSON schema the response must follow, with every name list enumerated.

    Generated from :class:`ParseOutput`, so the fields the model is offered and
    the ones its answer is validated against cannot drift. It asks for more than
    validation insists on: every field, where validation also reads a missing
    filter as unconstrained. Each name field's items are
    restricted to that vocabulary, sorted so the schema is byte-stable: changing
    the response format invalidates the prompt cache just as editing the system
    prompt does. A vocabulary that is empty drops its field altogether, because
    an empty enum is a schema no value can satisfy.

    The model writes the fields in the order they are listed here, so
    ``implied_amenities`` is moved to just before ``amenities``: what a purpose
    suggests is written down before the model says what was asked for. For the
    same reason ``kind_of_home`` comes just before ``room_types``.
    """
    schema = ParseOutput.model_json_schema()
    for definition in (schema, *schema.get("$defs", {}).values()):
        # A title is a Python name: renaming a class must no more move the
        # cached prefix than editing its docstring does.
        definition.pop("title", None)
        for field_schema in definition["properties"].values():
            # A `default` would be folded into the field's description by the
            # SDK, as Python syntax. The prompt already says how an
            # unconstrained filter is written.
            field_schema.pop("title", None)
            field_schema.pop("default", None)

    properties = schema["properties"]
    restrict_to_vocabulary(properties, grounding)
    implied = properties.pop("implied_amenities")
    if "amenities" in properties:
        names = properties["amenities"]["items"]
        schema["properties"] = _with_field_before(
            properties, "amenities", "implied_amenities", {**implied, "items": names}
        )
    properties = schema["properties"]
    kind = properties.pop("kind_of_home")
    if "room_types" in properties:
        schema["properties"] = _with_field_before(properties, "room_types", "kind_of_home", kind)
    # Every field is required, and an unconstrained filter is written as null.
    # The API compiles the schema into a grammar whose size roughly doubles with
    # each field that may be left out, and it refused the sixteen filters as
    # optional ("Schema is too complex"). Required, it accepts them at once.
    # `ParseOutput` itself still reads a missing filter as unconstrained.
    for definition in (schema, *schema.get("$defs", {}).values()):
        definition["required"] = list(definition["properties"])
    return schema


def _with_field_before(
    properties: Mapping[str, Any], before: str, name: str, field: Any
) -> dict[str, Any]:
    """``properties`` with one more field, placed just ahead of ``before``."""
    ordered: dict[str, Any] = {}
    for existing, existing_field in properties.items():
        if existing == before:
            ordered[name] = field
        ordered[existing] = existing_field
    return ordered


def build_request(query: str, grounding: Grounding, *, model: str) -> LlmRequest:
    """The first parse call for ``query``.

    Everything but the one user message is a function of the grounding and the
    model alone, so two queries against the same database share their
    cacheable prefix byte for byte.

    :data:`PARSE_EFFORT` goes only to a model that takes an effort level. Any
    other is sent none: Haiku 4.5, a valid override, rejects the field with a
    400, and does not think unless asked, so the budget holds for it as well.
    """
    return LlmRequest(
        model=model,
        system=system_prompt(grounding.render()),
        messages=(Message.user(query),),
        response_schema=response_schema(grounding),
        max_tokens=PARSE_MAX_TOKENS,
        effort=PARSE_EFFORT if takes_effort(model) else None,
    )


def with_feedback(request: LlmRequest, *, raw_output: str, problem: str) -> LlmRequest:
    """``request`` with one more user turn: the rejected answer, and what was wrong.

    The rejected answer is quoted in that user turn, never replayed as an
    assistant turn. A model that thinks returns its reasoning as thinking
    blocks, which stay valid only beside the exact turn they came with; replaying
    the text without them hands the model an answer it cannot see its own
    reasoning for, and replaying them ties the retry to the rules that keep a
    thinking block valid. A user turn needs neither. It also works the same for
    a body that was not JSON at all, where only the raw text survives.

    System prompt, schema and effort are untouched, so the retry reuses the
    first call's cached prefix.
    """
    feedback = Message.user(retry_feedback(problem, rejected=raw_output))
    return replace(request, messages=(*request.messages, feedback))


def describe_validation_error(exc: ValidationError) -> str:
    """A validation failure as the model should read it: each field and its problem.

    No documentation links and no echoed input -- the model has its own answer
    in the conversation already.
    """
    problems = []
    for error in exc.errors(include_url=False):
        location = ".".join(str(part) for part in error["loc"]) or "response"
        problems.append(f"{location}: {error['msg']}")
    return "; ".join(problems)


# --- The result ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class UngroundedValue:
    """A name the model emitted that the vocabulary does not contain.

    Kept apart from ``unsupported_constraints`` -- where each one is also
    listed, so the answer states it -- because inventing a neighbourhood is a
    worse failure than a constraint Scout honestly cannot express, and the
    evaluation counts the two separately.
    """

    field: str
    value: str


@dataclass(frozen=True)
class ParseResult:
    """What Parse hands the rest of the graph."""

    filters: Filters
    semantic_query: str
    #: The model's own unsupported asks, without the qualities the semantic query
    #: covers, then any name grounding rejected.
    unsupported_constraints: tuple[UnsupportedConstraint, ...]
    ungrounded: tuple[UngroundedValue, ...]
    #: Amenities the request suggests without asking for them, each with a filter.
    #: Not a filter, and nothing is unmet if a listing lacks one.
    suggested_amenities: tuple[str, ...] = ()
    #: Every call in order, the accepted one last, each with its raw output.
    attempts: tuple[ParseAttempt, ...] = ()


def ground(body: Mapping[str, Any], grounding: Grounding) -> ParseResult:
    """Validate a response body and convert it into ``Filters``.

    Names the vocabulary lacks are dropped from the filters and reported, never
    passed on. A quality the semantic query covers is not reported as unsupported
    (see :func:`unmet_asks`), and a flat or a house becomes a room type (see
    :func:`with_room_type`). Pure: no I/O, so every path is unit-testable.
    The result carries no attempts; :func:`parse_query` adds them.

    Raises:
        ValidationError: if the body does not match :class:`ParseOutput`, or
            its values break a bound :class:`Filters` enforces.
    """
    output = with_room_type(ParseOutput.model_validate(body), grounding)
    # Each (field, name) once, in the order written, so a name the model repeats
    # is one hallucination rather than two in the evaluation's count.
    resolved = resolve_names(output, grounding)
    ungrounded = tuple(UngroundedValue(item.field, item.value) for item in resolved.unknown)
    # Before the rejected names are added, so that a name mentioned only in a
    # quality that is no longer reported still gets reported itself.
    reported = unmet_asks(output, resolved.filters)

    moved = tuple(
        UnsupportedConstraint(constraint=item.value, kind=kind, reason=reason)
        for item in ungrounded
        for kind, reason in (_UNGROUNDED[item.field],)
        if not _already_reported(item.value, reported)
    )
    if ungrounded:
        logger.warning(
            "parse named %d value(s) outside the vocabulary, kept out of the filters (%s); "
            "%d added to unsupported, the rest already reported by the model",
            len(ungrounded),
            ", ".join(f"{item.field}={item.value!r}" for item in ungrounded),
            len(moved),
        )
    return ParseResult(
        filters=resolved.filters,
        semantic_query=output.semantic_query,
        unsupported_constraints=(*reported, *moved),
        ungrounded=ungrounded,
        # Only names a filter can use, and not one that already filters.
        suggested_amenities=tuple(
            sorted(set(output.implied_amenities) & grounding.amenities - set(output.amenities))
        ),
    )


def with_room_type(output: ParseOutput, grounding: Grounding) -> ParseOutput:
    """``output`` with the room type its kind of home asks for, if it set no type.

    Only a gap is filled. A room type the model set is what the user asked for,
    "a flat or a private room" say, and a property type is narrower than a room
    type already. A room type this database does not hold is not filled in
    either: it would be reported as a name the model invented.

    One label cannot hold two kinds. "A flat or a boat" that sets only the
    property type stays boats only, because nothing here tells it apart from a
    cottage labelled a house.
    """
    room_type = ROOM_TYPE_OF_HOME.get(output.kind_of_home)
    if (
        room_type is None
        or room_type not in grounding.room_types
        or output.room_types
        or output.property_types
    ):
        return output
    # The raw answer in the trace shows no room type, so say where it came from.
    logger.info("parse labelled the home %s: room type set to %r", output.kind_of_home, room_type)
    return output.model_copy(update={"room_types": (room_type,)})


#: Words that say nothing about the place, so their absence from the semantic
#: query does not mean a quality is missing from it.
_FILLER: Final = frozenset(
    {"a", "an", "and", "at", "for", "in", "is", "of", "on", "or"}
    | {"place", "somewhere", "that", "the", "to", "with"}
)


def unmet_asks(output: ParseOutput, filters: Filters) -> tuple[UnsupportedConstraint, ...]:
    """The model's unsupported asks, without the qualities Scout does search on.

    A quality has no filter, but it is not unmet: the semantic query ranks by it,
    and reporting it would tell the user that Scout ignored something it used.
    The label can be wrong, and leaving out a real ask would hide it, so two
    checks have to agree with it. The semantic query must say all of it, which
    keeps "cosy and free in June" in the report. And it must not look like a name,
    which keeps "near the Thames": a named place is in the semantic query as well,
    so the first check cannot tell. Neither catches a missing amenity labelled a
    quality, or a place whose name is one word or typed in lower case.
    """
    said = _content_words(output.semantic_query)
    # The home was called by a word no filter has. Which ask that is the model does not say,
    # so any it had no label for may be it.
    unknown_home = output.kind_of_home == "other" and not filters.property_type_ids
    unmet: list[UnsupportedConstraint] = []
    for item in output.unsupported_constraints:
        covered = _content_words(item.constraint) <= said
        if item.kind == "quality" and covered and not _holds_a_name(item.constraint):
            logger.info("parse reported a quality the search covers: %r", item.constraint)
            continue
        kind = "kind_of_place" if unknown_home and item.kind == "other" else item.kind
        unmet.append(
            UnsupportedConstraint(constraint=item.constraint, reason=item.reason, kind=kind)
        )
    return tuple(unmet)


def _content_words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold())) - _FILLER


def _holds_a_name(text: str) -> bool:
    """Whether any word after the first is capitalised, as the name of a place is."""
    return any(word[0].isupper() for word in re.findall(r"\w+", text)[1:])


def _already_reported(name: str, reported: Iterable[UnsupportedConstraint]) -> bool:
    """Whether the model already listed this name among its own unsupported asks.

    The name has to appear as a whole word, not merely as an equal string,
    because the model records the user's own words: "in Atlantis" covers the
    rejected name "Atlantis", and listing both would report one ask twice. Not
    as a bare substring either -- "AC" is inside "a parking space", and treating
    that as covered would drop the user's ask from the answer altogether.
    Lookarounds rather than ``\\b``, which never matches beside a name that
    begins or ends with punctuation, as "TV (cable)" does.
    """
    whole_word = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
    return any(whole_word.search(item.constraint) for item in reported)


# --- The node --------------------------------------------------------------


def parse_query(
    query: str,
    *,
    backend: LlmBackend,
    grounding: Grounding,
    settings: Settings,
    usage: UsageAccumulator,
    remaining_s: Callable[[], float] | None = None,
) -> ParseResult:
    """Parse one natural-language request into grounded, validated filters.

    Makes at most :data:`MAX_ATTEMPTS` calls, each priced into ``usage`` --
    including the rejected ones, which are billed like any other. The model
    comes from ``settings.model_parse``. With ``remaining_s``, each call is held
    to the time the query has left when it is made.

    Raises:
        ValueError: if ``query`` is blank. There is nothing to parse, and
            sending it would pay for a guess.
        ParseError: if both attempts produced a response that failed
            validation.
        LlmApiError: if the call itself failed, or ran out of time. The client
            has already applied its own retry policy, so this one is not retried
            again here.
        LlmResponseError: if the model refused, or stopped before finishing
            -- out of tokens mid-answer or mid-thought, say. Each would recur
            on an identical retry, so neither is retried. A finished turn with
            no body, whether it held thinking or nothing at all, is the model's
            mistake and gets the one retry.
    """
    if not query.strip():
        raise ValueError("the query is empty; there is nothing to parse")

    first_request = build_request(query, grounding, model=settings.model_parse)
    request = first_request
    attempts: list[ParseAttempt] = []
    while len(attempts) < MAX_ATTEMPTS:
        if attempts:
            rejected = attempts[-1]
            problem = rejected.error or "the response could not be used"
            logger.warning(
                "parse attempt %d of %d rejected, retrying: %s",
                len(attempts),
                MAX_ATTEMPTS,
                problem,
            )
            request = with_feedback(first_request, raw_output=rejected.raw_output, problem=problem)
        timeout_s = None if remaining_s is None else remaining_s()
        try:
            response = backend.complete(replace(request, timeout_s=timeout_s))
        except LlmSchemaError as exc:
            usage.record_failure(USAGE_LABEL, exc)
            attempts.append(ParseAttempt(raw_output=exc.raw_output, error=str(exc)))
            continue
        except LlmResponseError as exc:
            usage.record_failure(USAGE_LABEL, exc)
            raise
        usage.record(USAGE_LABEL, response)

        if response.json_output is None:
            # Both backends decode the body whenever a schema was sent, so this
            # is a backend bug rather than the model's mistake, and feeding it
            # back as one would spend the retry on nothing. Usage is already
            # recorded, so the error carries none to be counted twice.
            raise LlmResponseError(
                "the backend returned no structured output for a schema-constrained request"
            )
        try:
            grounded = ground(response.json_output, grounding)
        except ValidationError as exc:
            attempts.append(
                ParseAttempt(raw_output=response.text, error=describe_validation_error(exc))
            )
            continue

        attempts.append(ParseAttempt(raw_output=response.text))
        return replace(grounded, attempts=tuple(attempts))

    raise ParseError(
        f"could not parse {query!r} into valid filters in {MAX_ATTEMPTS} attempts; "
        f"the last response was rejected because {attempts[-1].error}",
        query=query,
        attempts=tuple(attempts),
    )
