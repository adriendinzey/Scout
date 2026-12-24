"""The hardcoded path the agent is measured against: search, check, loosen, search again.

No model decides anything here. If a search comes back thin, the rules in
`scout.graph.relaxation` loosen one filter and the search runs again::

    retrieve -> check --relax--> retrieve
                      --answer-> (the run is over)

:func:`search_node` is ``retrieve``, :func:`check_node` is ``check``, and
:func:`next_step` picks the edge. Everything a step needs is on the state, so
the loop is the graph's edges and nothing hides inside a node.

**The comparison is only worth making if little else differs.** So every search
and every count goes through `scout.tools.call_tool`, as the agent's do: the
same cap on a search, the same refusal to fit fewer guests, the same record of
each call. What is meant to differ is who decides, and what deciding costs. The
agent spends tokens; this spends database time, on one count per filter it could
loosen. :func:`database_queries` reads that cost off the record.

The two are not otherwise equal. This path has one advantage:

* **It has no tool-call budget.** The agent stops at 10 calls. This path stops
  at `max_relaxations`, and may count as many moves as there are before each:
  on thin requests over London its counts alone had a median of 10.

And two handicaps:

* **It loosens one filter at a time, by a fixed step, and never the same one
  twice running.** Being hardcoded means this. When two filters block together,
  each single count says "no gain", and the path loosens them in a fixed order
  and hopes. A request with one filter to loosen gets one step, and then ends
  with relaxations unused.
* **It reacts to how few listings came back, not to why.** A search can also be
  thin because conditions were checked after the ranked scan. The agent is told
  so and can search again differently. This path loosens a filter either way.

``--no-relax``, the "does a loop help at all" control, is a run on
:func:`without_relaxing` settings: exactly one search, and no counts.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langgraph.runtime import Runtime

from scout.config import Settings
from scout.graph.parse import Grounding
from scout.graph.relaxation import (
    Option,
    Relaxation,
    apply,
    choose,
    describe_change,
    may_relax,
    moves,
)
from scout.graph.state import RunContext, RunStopReason, ScoutState, ToolCall
from scout.graph.trace import LookupNames, filters_to_json
from scout.retrieval.filters import Filters
from scout.retrieval.search import Attempt, Candidate, RetrievalError, merge_candidates
from scout.tools import (
    CountResult,
    SearchListingsResult,
    ToolContext,
    ToolServices,
    call_tool,
)
from scout.tools.search import MAX_SEARCH_LIMIT


@dataclass(frozen=True, slots=True)
class AppliedRelaxation:
    """One filter loosened, what it opened up, and the sentence that says so."""

    relaxation: Relaxation
    #: The whole filter set afterwards, which is what the next search runs on.
    filters: Filters
    #: Exact counts, before and after. Not what a search returned.
    matches_before: int
    matches_after: int
    reason: str


class FixedState(ScoutState, total=False):
    """The run's state, plus what only this path writes."""

    relaxations: Annotated[list[AppliedRelaxation], operator.add]
    #: What the path did and what it could not satisfy, once it has stopped.
    explanation: str


class _SearchUpdate(TypedDict):
    candidates: tuple[Candidate, ...]
    attempts: list[Attempt]
    tool_calls: list[ToolCall]


class _CheckUpdate(TypedDict, total=False):
    relaxations: list[AppliedRelaxation]
    tool_calls: list[ToolCall]
    stop_reason: RunStopReason
    explanation: str


def without_relaxing(settings: Settings) -> Settings:
    """``settings`` for ``--no-relax``: one search, and nothing is ever loosened."""
    return settings.model_copy(update={"max_relaxations": 0})


def is_thin(attempt: Attempt, threshold: int) -> bool:
    """Whether a search returned too few listings to stop at.

    Its own rows, not everything the run has gathered. A search that filled its
    limit is never thin, even with a threshold above it: the limit cut it
    short, not the filters, and loosening them could not return more.
    """
    return attempt.rows < min(threshold, attempt.limit)


def out_of_time(spent_ms: float, timeout_s: float) -> bool:
    """Whether the query's wall clock is used up. Checked between calls: a call
    already running is not interrupted, and has a statement timeout of its own."""
    return spent_ms >= timeout_s * 1000


# --- The nodes -------------------------------------------------------------------


def search_node(state: FixedState, runtime: Runtime[RunContext]) -> _SearchUpdate:
    """Search on the filters as they now stand: Parse's, or the last relaxation's.

    ``candidates`` keeps what earlier searches found. A looser search returns
    the closest few of a larger set, so the listings that met the request as
    asked can drop out of it. The distances compare, because every search here
    ranks by the same semantic query.

    Raises:
        RetrievalError: if the search could not run. Never no candidates.
    """
    arguments = {
        **tool_arguments(_current_filters(state), runtime.context.services.grounding),
        "semantic_query": state["parsed"].semantic_query,
        "limit": MAX_SEARCH_LIMIT,
    }
    result, call = _call(
        "search_listings", arguments, _tool_context(state, runtime), SearchListingsResult
    )
    found = (state.get("candidates", ()), result.search.candidates)
    return {
        "candidates": merge_candidates(found, limit=sum(map(len, found))),
        "attempts": [result.search.attempt],
        "tool_calls": [call],
    }


def check_node(state: FixedState, runtime: Runtime[RunContext]) -> _CheckUpdate:
    """Stop, or loosen the filter that opens up the most listings.

    Stops with ``finished`` when the latest search returned enough, or when the
    rules leave nothing to loosen, budget or no budget; ``search_budget`` when
    there was something to loosen and `max_relaxations` did not allow it;
    ``timeout`` when the query's time is spent, part-way through counting
    included. Each leaves an ``explanation`` of what was not satisfied.

    Raises:
        RetrievalError: if a count could not run. Never a count of 0, which
            would send the path loosening filters to fix a broken database.
    """
    settings = runtime.context.services.settings
    grounding = runtime.context.services.grounding
    filters = _current_filters(state)
    applied = state.get("relaxations", [])
    history = [step.relaxation for step in applied]

    if not is_thin(state["attempts"][-1], settings.thin_result_threshold):
        return _stop("finished", None, state, grounding)
    permitted = moves(filters, history)
    if not permitted:
        return _stop("finished", "there is nothing else it may loosen", state, grounding)
    if not may_relax(history, settings.max_relaxations):
        used = len(history)
        why = f"it had used every relaxation allowed ({used})" if used else "relaxing is turned off"
        return _stop("search_budget", why, state, grounding)

    looser = [apply(move, filters) for move in permitted]
    counts, calls = _count_each(looser if applied else [filters, *looser], state, runtime)
    if counts is None:
        stopped = _stop("timeout", "the time allowed for a query ran out", state, grounding)
        return {**stopped, "tool_calls": calls}
    # After the first relaxation, the count that chose it is what matches now.
    matches = applied[-1].matches_after if applied else counts.pop(0)
    options = [
        Option(relaxation=move, filters=after, matches=count)
        for move, after, count in zip(permitted, looser, counts, strict=True)
    ]
    chosen = choose(options, matches)
    change = describe_change(
        tool_arguments(filters, grounding), tool_arguments(chosen.filters, grounding)
    )
    return {
        "relaxations": [
            AppliedRelaxation(
                relaxation=chosen.relaxation,
                filters=chosen.filters,
                matches_before=matches,
                matches_after=chosen.matches,
                reason=(
                    f"{change} (matching listings: {matches:,} before, {chosen.matches:,} after)"
                ),
            )
        ],
        "tool_calls": calls,
    }


def next_step(state: FixedState) -> Literal["relax", "answer"]:
    """The edge out of ``check``: search again, or the run is over."""
    return "relax" if state.get("stop_reason") is None else "answer"


# --- What a run cost ----------------------------------------------------------------


def database_queries(attempts: Sequence[Attempt], tool_calls: Sequence[ToolCall]) -> int:
    """How many queries this path ran: one per ranked scan, one per count.

    A search that fans out over a disjunction is one scan per branch. The
    session settings and the index check around each are not counted. Read from
    the run's own records, so it can be worked out for a stored run too.
    """
    scans = sum(len(attempt.branches) for attempt in attempts)
    return scans + sum(call.name == "count_matches" for call in tool_calls)


# --- Helpers ----------------------------------------------------------------------------


def tool_arguments(filters: Filters, grounding: Grounding) -> dict[str, Any]:
    """``filters`` as a tool takes them: flat, by name, unconstrained ones left out.

    Raises:
        ValueError: if ``near`` is set. No tool takes one, and leaving it out
            would search a wider area than the request without saying so.
    """
    if filters.near is not None:
        raise ValueError("no tool takes a `near` filter, so this request cannot be searched")
    named = filters_to_json(filters, LookupNames.from_grounding(grounding))
    return {field: value for field, value in named.items() if value is not None and value != []}


def _call[ResultT](
    tool: str, arguments: Mapping[str, Any], context: ToolContext, expected: type[ResultT]
) -> tuple[ResultT, ToolCall]:
    """Run one tool, returning its result and the record of the call.

    A refusal is raised. It goes back to the agent, which can correct itself;
    here nothing would, and carrying on would search for something else.
    """
    outcome = call_tool(tool, arguments, context)
    if outcome.error is not None:
        at_fault = ", ".join(outcome.error.fields) or "the call"
        raise RetrievalError(
            f"{tool} refused the fixed path's own call: {outcome.error.code} ({at_fault})"
        )
    if not isinstance(outcome.result, expected):  # pragma: no cover - the registry's contract
        raise TypeError(f"{tool} returned {type(outcome.result).__name__}")
    return outcome.result, ToolCall.from_outcome(outcome)


def _count_each(
    filter_sets: Sequence[Filters], state: FixedState, runtime: Runtime[RunContext]
) -> tuple[list[int] | None, list[ToolCall]]:
    """How many listings match each filter set, and the record of every count made.

    ``None`` for the counts if the query's time ran out before there was time
    left to act on them.
    """
    services = runtime.context.services
    context = _tool_context(state, runtime)
    counts: list[int] = []
    calls: list[ToolCall] = []
    spent_ms = _time_spent_ms(state)
    for filters in filter_sets:
        if out_of_time(spent_ms, services.settings.query_timeout_s):
            return None, calls
        arguments = tool_arguments(filters, services.grounding)
        result, call = _call("count_matches", arguments, context, CountResult)
        counts.append(result.count)
        calls.append(call)
        spent_ms += call.latency_ms
    if out_of_time(spent_ms, services.settings.query_timeout_s):
        return None, calls
    return counts, calls


def _tool_context(state: FixedState, runtime: Runtime[RunContext]) -> ToolContext:
    services = runtime.context.services
    return ToolContext(
        services=ToolServices(
            listings=services.retriever,
            vocabulary=services.grounding,
            settings=services.settings,
        ),
        guest_floor=state["parsed"].filters.min_accommodates,
    )


def _current_filters(state: FixedState) -> Filters:
    applied = state.get("relaxations", [])
    return applied[-1].filters if applied else state["parsed"].filters


def _time_spent_ms(state: FixedState) -> float:
    """Parse and every tool call: all of a run but the moments between them."""
    return state["parse_ms"] + sum(call.latency_ms for call in state["tool_calls"])


def _stop(
    reason: RunStopReason, unmet: str | None, state: FixedState, grounding: Grounding
) -> _CheckUpdate:
    """The run's end, explained. ``unmet`` is why a thin search had to do."""
    asked, searched = (
        tool_arguments(filters, grounding)
        for filters in (state["parsed"].filters, _current_filters(state))
    )
    searches, found = len(state["attempts"]), len(state["candidates"])
    sentences = [
        f"Found {found} {'listing' if found == 1 else 'listings'} in "
        f"{searches} {'search' if searches == 1 else 'searches'}."
    ]
    if asked != searched:
        sentences.append(f"To find more, it {describe_change(asked, searched)}.")
    else:
        sentences.append("Every filter was held as asked.")
    if unmet is not None:
        rows = state["attempts"][-1].rows
        sentences.append(f"The last search returned only {rows}, and {unmet}.")
    return {"stop_reason": reason, "explanation": " ".join(sentences)}
