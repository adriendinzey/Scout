"""What a run carries from node to node, and what it runs with.

Two things are kept apart on purpose:

- **The state** (:class:`ScoutState`) is data: the query, what Parse understood,
  every search attempt and its candidates. It is what the trace renders and what
  the evaluation measures, so nothing goes on it that is not a record of the run.
- **The context** (:class:`RunContext`) is what the nodes *use*: the model
  backend, the parse vocabulary, the search path, the settings, and the
  accumulator this run's calls are priced into. LangGraph passes it to each node
  alongside the state. A connection pool is not a fact about a run, and keeping
  it off the state is what lets the state be printed, compared and stored.

Whichever mode ran, the state ends with the same record: every search, every tool
call, why the run stopped, and which of the request's filters its listings may
not meet. The fixed path adds the filters it loosened. :class:`RunResult` is that
record once the run is over.
"""

from __future__ import annotations

import operator
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property
from typing import Annotated, Any, Literal, Required, Self, TypedDict

from scout.config import SearchMode, Settings
from scout.graph.limits import answer_deadline_s
from scout.graph.parse import Grounding, ParseResult
from scout.graph.relaxation import AppliedRelaxation
from scout.llm.backend import LlmBackend, ToolDefinition
from scout.llm.usage import UsageAccumulator
from scout.retrieval.filters import Filters
from scout.retrieval.ranking import RankedListing
from scout.retrieval.search import Attempt, Candidate, SearchResult
from scout.retrieval.vocabulary import LOOKUP_FIELDS, NamedFilters
from scout.tools import ListingSource, ResultSummary, ToolErrorCode, ToolOutcome, tool_specs

#: Why a run's loop ended. Anything but ``finished`` is a limit or a failure,
#: and the answer has to say so. Named apart from :data:`scout.llm.StopReason`,
#: which is why one *model turn* ended.
RunStopReason = Literal[
    "finished", "tool_budget", "search_budget", "cost_ceiling", "timeout", "error"
]


@dataclass(frozen=True, slots=True)
class ToolRefusal:
    """Why a tool refused a call: the kind of mistake, and the arguments at fault.

    The tool's own message is left out on purpose. It is written for the model
    and quotes what the model sent, which can be a listing's title.
    """

    code: ToolErrorCode
    #: Names of arguments the tool defines, never a value. See `ToolError.fields`.
    fields: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ToolCall:
    """The record of one tool call, the same whichever mode made it.

    Built by :meth:`from_outcome` and nowhere else, so the agent and the fixed
    baseline cannot record a call differently and then be compared. It holds
    nothing a tool returned but numbers, and nothing the caller sent but
    arguments the tool validated and grounded: an agent writes its arguments
    after reading listing titles, and a record of the run may be posted
    (`docs/DATA.md` § 4).
    """

    #: The tool, or `scout.tools.UNKNOWN_TOOL` for one that is not offered.
    name: str
    #: As they ran, in canonical form. ``None`` when the call was refused.
    arguments: Mapping[str, Any] | None
    #: What came back, in counts and measurements. ``None`` when refused.
    result: ResultSummary | None
    #: Why the call was refused. ``None`` when it ran.
    error: ToolRefusal | None
    #: Zero for a repeated call, which ran nothing.
    latency_ms: float
    #: Whether an identical earlier call answered this one, so nothing ran.
    repeated: bool
    #: Which of the agent's model turns asked for the call, from 1, so its tokens
    #: can be found among the run's calls. ``None`` when no model asked for it.
    turn: int | None

    @classmethod
    def from_outcome(
        cls, outcome: ToolOutcome, *, repeated: bool = False, turn: int | None = None
    ) -> Self:
        """``outcome`` as the run records it."""
        error = outcome.error
        return cls(
            name=outcome.tool,
            arguments=outcome.arguments,
            result=None if outcome.result is None else outcome.result.summary(),
            error=None if error is None else ToolRefusal(code=error.code, fields=error.fields),
            latency_ms=0.0 if repeated else outcome.latency_ms,
            repeated=repeated,
            turn=turn,
        )


def gather_candidates(searches: Sequence[SearchResult]) -> tuple[Candidate, ...]:
    """Every distinct listing ``searches``, in the order they ran, returned. Nothing is cut.

    A listing found more than once is kept as the later search returned it.

    The order is deterministic and claims no more than it knows. A candidate's
    distance is to the text of the search that found it, so distances compare
    only when every search used the same text; then the closest come first, with
    ties broken on listing id. Otherwise the latest search's listings come first,
    in the order it ranked them, then those only an earlier search found, the
    most recent first. Ranking what was gathered is a later step's.
    """
    gathered: dict[int, Candidate] = {}
    for search in reversed(searches):
        for candidate in search.candidates:
            gathered.setdefault(candidate.id, candidate)
    if searched_one_text(search.attempt for search in searches):
        return tuple(sorted(gathered.values(), key=lambda found: (found.distance, found.id)))
    return tuple(gathered.values())


def searched_one_text(attempts: Iterable[Attempt]) -> bool:
    """Whether every search ranked by the same text, so their distances compare."""
    return len({attempt.semantic_query for attempt in attempts}) <= 1


def is_thin(attempt: Attempt, threshold: int) -> bool:
    """Whether a search returned too few listings to stop at.

    Its own rows, not everything the run has gathered. A search that filled its
    limit is never thin, even with a threshold above it: the limit cut it
    short, not the filters, and loosening them could not return more.
    """
    return attempt.rows < min(threshold, attempt.limit)


def unmet_filters(asked: Filters, searches: Sequence[SearchResult]) -> tuple[str, ...]:
    """The filters the request asked for that some candidate may not meet, by name.

    A filter is met only if every search that found a listing applied it at
    least as strictly as the request did. So this errs towards saying too much:
    it is what an answer must not claim, not a list of what every listing
    breaks. With no candidates nothing was met, and it is every filter asked
    for. What no filter can express is on the parse, not here.
    """
    applied = [search.attempt.filters for search in searches if search.candidates]
    if not applied:
        return tuple(name for name in NamedFilters.model_fields if _is_set(asked, name))
    loosened = {name for used in applied for name in loosened_filters(asked, used)}
    return tuple(name for name in NamedFilters.model_fields if name in loosened)


def loosened_filters(asked: Filters, used: Filters) -> tuple[str, ...]:
    """The filters ``asked`` for that ``used`` did not hold to, by name.

    A filter made stricter is not loosened, and neither is one added.
    """
    return tuple(
        name
        for name in NamedFilters.model_fields
        if _is_set(asked, name) and not _at_least_as_strict(name, used, asked)
    )


def _is_set(filters: Filters, name: str) -> bool:
    return _value(filters, name) not in (None, ())


def _value(filters: Filters, name: str) -> Any:
    return getattr(filters, LOOKUP_FIELDS.get(name, name))


def _at_least_as_strict(name: str, used: Filters, asked: Filters) -> bool:
    """Whether every listing ``used`` lets through also meets ``asked``'s filter ``name``."""
    if not _is_set(used, name):
        return False
    applied, wanted = _value(used, name), _value(asked, name)
    if name == "amenities":
        return set(wanted) <= set(applied)  # all of them
    if name in LOOKUP_FIELDS:
        return set(applied) <= set(wanted)  # any of them
    if name.startswith("min_"):
        return bool(applied >= wanted)
    if name.startswith("max_"):
        return bool(applied <= wanted)
    return bool(applied == wanted)


#: Why a piece of the model's evidence was thrown away: it names a document that was not
#: sent, or one about another listing, its words are not in that document, a guest's are
#: too few to mean anything, a stored fact's are only part of it, the passage holds a link,
#: an address or a phone number, or it is one piece more than a listing may have.
EvidenceDropped = Literal[
    "no_such_document",
    "another_listing",
    "not_found",
    "too_short",
    "part_of_a_fact",
    "contact",
    "too_many",
]

#: Why a reason was thrown away: it says nothing, it runs on, none of its evidence was
#: good, it puts words that were not sent in quotation marks, it speaks of more guests than
#: there are reviews behind it, it names a price, it holds a link, an address or a phone
#: number, or it is about a listing nobody sent.
ReasonDropped = Literal[
    "blank",
    "too_long",
    "no_evidence",
    "misquoted",
    "miscounted",
    "price",
    "contact",
    "unknown_listing",
]

#: Why an answer has none of the model's reasons. ``cost_ceiling`` and ``no_time`` are
#: calls that were not made. The rest are calls that gave nothing that could be used.
NoReasons = Literal[
    "cost_ceiling", "no_time", "timed_out", "refused", "cut_short", "unreadable", "call_failed"
]


@dataclass(frozen=True, slots=True)
class GuestQuote:
    """What one guest wrote: passages of one review, exactly as the scrubbed review has them.

    Kept together, because two passages of one review printed apart read as two guests.
    """

    passages: tuple[str, ...]
    written: date


@dataclass(frozen=True, slots=True)
class Recommendation:
    """One listing the answer puts forward, and why."""

    listing: RankedListing
    #: What the guest gives up by taking it, as the start of a sentence: "If you could go
    #: £12 over your £90 a night". Written by code. ``None`` for a main pick.
    trade: str | None
    #: What it costs, in the terms the guest asked in. Written by code.
    price: str
    #: What the listing lists of the amenities the request asked for or hinted at, by our
    #: name for what is there, and those it has nothing of. Said by code, because a reason
    #: can forget to.
    listed: tuple[str, ...]
    not_listed: tuple[str, ...]
    #: The model's words, checked. ``None`` when it wrote none, or none that could stay.
    reason: str | None
    #: What the reason rests on: guests' words, and stored facts as they were sent.
    quotes: tuple[GuestQuote, ...]
    facts: tuple[str, ...]
    #: Why there is no reason, when the model wrote one.
    dropped: ReasonDropped | None
    #: Whether there was any review to quote. False is worth saying.
    has_reviews: bool


@dataclass(frozen=True, slots=True)
class Answer:
    """What a run tells the guest. Code writes all of it but the reasons.

    Not safe to post: titles, guests' words and the model's are all in it
    (`docs/DATA.md` § 4).
    """

    #: At most three sentences from the record, each only when it could change what the
    #: guest books: how the budget was read, that nothing meets the request or the search
    #: was cut short, what could not be checked. Empty when there is nothing to add.
    opening: tuple[str, ...]
    #: Main picks and then backups, each best first. Empty when nothing was found.
    recommendations: tuple[Recommendation, ...]
    #: Set when code wrote the whole answer although there were listings.
    no_reasons: NoReasons | None = None
    #: Every reason that failed a check, those for listings not recommended included. A
    #: second one for a listing that has a good one is passed over and not counted.
    dropped: tuple[ReasonDropped, ...] = ()
    #: Every piece of evidence thrown away, those behind a reason that was kept included.
    evidence_dropped: tuple[EvidenceDropped, ...] = ()
    #: The model ran out of room, and places after what is here were lost. When it had
    #: finished nothing worth showing, ``no_reasons`` is ``cut_short`` instead.
    cut_short: bool = False


@dataclass(frozen=True, slots=True)
class AnswerTimes:
    """How long each part of the answer took, in milliseconds.

    What its time limits have to be set from, once enough runs have been measured. The
    first two include the wait for a connection.
    """

    #: Measuring and ordering what was found.
    rank_ms: float
    #: Reading the reviews and the amenities of the few considered.
    reviews_ms: float
    #: The model call. ``None`` when none was made.
    write_ms: float | None

    @property
    def total_ms(self) -> float:
        return self.rank_ms + self.reviews_ms + (self.write_ms or 0.0)


class ScoutState(TypedDict, total=False):
    """One run of the graph. Only ``query`` is supplied; the nodes write the rest.

    ``attempts`` and ``tool_calls`` accumulate: a node returns the new entries
    and LangGraph appends them, so a node that searches again adds an attempt
    instead of replacing the history the evaluation reads.
    """

    query: Required[str]
    #: Parse's output: filters, semantic query, unsupported asks, raw responses.
    parsed: ParseResult
    #: Wall-clock time Parse took, retries included.
    parse_ms: float
    #: Every distinct listing the run's searches returned, not only the latest
    #: search's: a loosened search returns the closest few of a larger set, so a
    #: listing that met the request as asked can drop out of it. See
    #: :func:`gather_candidates` for the order. A listing the agent only opened
    #: is not one. Empty is a result, not a failure.
    candidates: tuple[Candidate, ...]
    #: Every search, in order, with its real per-branch counts and latencies.
    attempts: Annotated[list[Attempt], operator.add]
    tool_calls: Annotated[list[ToolCall], operator.add]
    #: ``None``, or not there yet, until the run ends. Then always a reason.
    stop_reason: RunStopReason | None
    #: The agent's own closing words: why it searched as it did, and what the
    #: numbers showed. Not a record of what it changed, which it has got wrong: that
    #: is ``attempts`` and ``unmet_filters``. ``None`` when a limit or an error ended the run
    #: before it gave any. Written after reading listing titles, so it is not
    #: safe to post (`docs/DATA.md` § 4). The fixed path's is written by code, and
    #: is there however the run ended.
    explanation: str | None
    #: The request's filters that some candidate may not meet: see
    #: :func:`unmet_filters`. Worked out by code, so it is there however the run
    #: ended and whatever the agent said.
    unmet_filters: tuple[str, ...]
    #: What the guest is told, written by the last node of either graph.
    answer: Answer
    answer_times: AnswerTimes


@dataclass(frozen=True)
class Services:
    """What every run in a process shares: built once, used by every query.

    The retriever holds a connection pool whose connections each decode the
    index once, and the encoder takes seconds to load, so neither may be built
    per query. ``retriever`` is what the tools run on, in both modes; the real
    one is :class:`scout.retrieval.search.Retriever`.

    ``settings`` decide how a query runs, its mode included. To run the same
    services in another mode, replace them: ``dataclasses.replace(services,
    settings=...)`` shares the pool, the encoder and the vocabulary. The retriever
    keeps the settings it was opened with, so what decides how a search runs cannot be
    changed that way: :func:`scout.graph.build.run_query` lists which can.
    """

    settings: Settings
    backend: LlmBackend
    grounding: Grounding
    retriever: ListingSource

    @cached_property
    def tool_definitions(self) -> tuple[ToolDefinition, ...]:
        """The tools as a model is offered them, built once for the process.

        They open the cached prefix of every agent request, so every query has
        to send the same bytes.
        """
        return tuple(
            ToolDefinition(
                name=spec.name, description=spec.description, input_schema=spec.input_schema
            )
            for spec in tool_specs(self.grounding)
        )


@dataclass(frozen=True)
class RunContext:
    """One run's context: the shared services, and this run's own meter and clock.

    The accumulator is per run because a run's cost is reported per query, and
    the per-query cost ceiling reads it. One shared across queries would charge
    every query for all the ones before it.
    """

    services: Services
    usage: UsageAccumulator
    #: When the run began, on `time.perf_counter`'s clock. Both the time to search in
    #: and the whole query's run from here, so Parse's share of them counts.
    started: float = field(default_factory=time.perf_counter)

    def elapsed_s(self) -> float:
        """How long the query has been running, Parse included."""
        return time.perf_counter() - self.started

    def search_remaining_s(self) -> float:
        """What is left for Parse and the searching. Negative once it has passed.

        Never the clock for work on the answer: it is the one that has run out when
        a search was stopped for time. See :meth:`answer_clock`.
        """
        return self.services.settings.search_timeout_s - self.elapsed_s()

    def answer_clock(self) -> Callable[[], float]:
        """A clock for an answer that starts now: what it has left, whenever it is asked."""
        deadline_s = answer_deadline_s(self.elapsed_s(), self.services.settings)
        return lambda: deadline_s - self.elapsed_s()


class RunawayGraphError(RuntimeError):
    """The graph took more steps than its mode and settings can call for.

    A bug in the wiring, never something a query can cause: every way a run may
    end comes well before this. It is raised, because the alternative is a run cut
    short that reads like a complete one.
    """


@dataclass(frozen=True)
class RunResult:
    """A completed run: the final state's records, what it cost, how long it took.

    What the trace renders and ``--json`` serializes. Built from the final state
    by :func:`scout.graph.build.run_query`, so it only exists for a run that
    ended normally, a limit reached included; a run that failed raised instead.
    """

    query: str
    mode: SearchMode
    parsed: ParseResult
    candidates: tuple[Candidate, ...]
    attempts: tuple[Attempt, ...]
    tool_calls: tuple[ToolCall, ...]
    #: What the fixed path chose to loosen, in order. Always empty for the agent,
    #: whose changes are in the calls it made. Not all of them need have been
    #: searched with: see :attr:`relaxations_searched`.
    relaxations: tuple[AppliedRelaxation, ...]
    stop_reason: RunStopReason
    #: See :attr:`ScoutState.explanation`. Not safe to post.
    explanation: str | None
    unmet_filters: tuple[str, ...]
    #: Not safe to post as it is. See :class:`Answer`.
    answer: Answer
    answer_times: AnswerTimes
    #: How few listings counted as thin, as the run was configured. What tells a
    #: fixed run that ``finished`` with enough from one that had to stop short.
    thin_threshold: int
    usage: UsageAccumulator
    parse_ms: float
    elapsed_ms: float

    @property
    def relaxations_searched(self) -> int:
        """How many of ``relaxations`` a search went on to use, from the first.

        Each one is chosen after a search and used by the next, so the last was
        never used if the run ended before that search. Counted from
        ``attempts``, which is the record of what was searched.
        """
        return min(len(self.relaxations), max(len(self.attempts) - 1, 0))
