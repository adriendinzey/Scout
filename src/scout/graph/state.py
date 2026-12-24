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

The state already carries ``tool_calls`` and ``stop_reason`` although the
two-node graph never sets them. The agent loop and the fixed path slot in by
writing to them, rather than by reshaping a state every consumer reads.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Required, Self, TypedDict

from scout.config import Settings
from scout.graph.parse import Grounding, ParseResult
from scout.llm.backend import LlmBackend
from scout.llm.usage import UsageAccumulator
from scout.retrieval.search import Attempt, Candidate
from scout.tools import ListingSource, ResultSummary, ToolErrorCode, ToolOutcome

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
    #: The latest search's candidates, ranked. Empty is a result, not a failure.
    candidates: tuple[Candidate, ...]
    #: Every search, in order, with its real per-branch counts and latencies.
    attempts: Annotated[list[Attempt], operator.add]
    tool_calls: Annotated[list[ToolCall], operator.add]
    #: ``None`` until a loop ends; the two-node graph has no loop to end.
    stop_reason: RunStopReason | None


@dataclass(frozen=True)
class Services:
    """What every run in a process shares: built once, used by every query.

    The retriever holds a connection pool whose connections each decode the
    index once, and the encoder takes seconds to load, so neither may be built
    per query. ``retriever`` is what the tools run on as well as what the
    Retrieve node searches with; the real one is
    :class:`scout.retrieval.search.Retriever`.
    """

    settings: Settings
    backend: LlmBackend
    grounding: Grounding
    retriever: ListingSource


@dataclass(frozen=True)
class RunContext:
    """One run's context: the shared services, and this run's own accumulator.

    The accumulator is per run because a run's cost is reported per query, and
    the per-query cost ceiling the agent loop will enforce reads it. One shared
    across queries would charge every query for all the ones before it.
    """

    services: Services
    usage: UsageAccumulator


@dataclass(frozen=True)
class RunResult:
    """A completed run: the final state's records, what it cost, how long it took.

    What the trace renders and ``--json`` serializes. Built from the final state
    by :func:`scout.graph.build.run_query`, so it only exists for a run that
    finished; a run that failed raised instead.
    """

    query: str
    parsed: ParseResult
    candidates: tuple[Candidate, ...]
    attempts: tuple[Attempt, ...]
    tool_calls: tuple[ToolCall, ...]
    stop_reason: RunStopReason | None
    usage: UsageAccumulator
    parse_ms: float
    elapsed_ms: float
