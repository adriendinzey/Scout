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
each call, the same clock and the same rule for when it has run out. What is
meant to differ is who decides, and what deciding costs. The agent spends tokens;
this spends database time, on one count per filter it could loosen.
:func:`database_queries` reads that cost off the record.

The two are not otherwise equal. This path has one advantage:

* **The agent's budgets do not bind it.** The agent stops at 10 tool calls, at 4
  searches, and at the cost ceiling. This path stops at `max_relaxations`, and may
  count as many moves as there are before each: on thin requests over London its
  counts alone had a median of 10. It gets as many searches as the agent only
  while `max_searches` is one more than `max_relaxations`, as the defaults are.

And two handicaps:

* **It loosens one filter at a time, by a fixed step, and never the same one
  twice running.** Being hardcoded means this. When two filters block together,
  each single count says "no gain", and the path loosens them in a fixed order
  and hopes. A request with one filter to loosen gets one step, and then ends
  with relaxations unused.
* **It reacts to how few listings came back, not to why.** A search can also be
  thin because conditions were checked after the ranked scan. The agent is told
  so and can search again differently. This path loosens a filter either way.

**However it ends, it ends normally**, with every listing found, why it stopped,
and which of the request's filters those listings may not meet. A failure of the
database raises. The exception is a statement cancelled with the query's time
about used up, which ends the run as ``timeout``.

``--no-relax``, the "does a loop help at all" control, is a run on
:func:`without_relaxing` settings: exactly one search, and no counts.
"""

from __future__ import annotations

import logging
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Final, Literal, TypedDict

from langgraph.runtime import Runtime

from scout.config import Settings
from scout.graph.limits import out_of_time, ran_out_the_clock
from scout.graph.relaxation import (
    Option,
    Relaxation,
    apply,
    choose,
    describe_change,
    may_relax,
    moves,
)
from scout.graph.state import (
    RunContext,
    RunStopReason,
    ScoutState,
    ToolCall,
    gather_candidates,
    unmet_filters,
)
from scout.graph.trace import LookupNames, tool_arguments
from scout.retrieval.filters import Filters
from scout.retrieval.search import Attempt, Candidate, RetrievalError, SearchResult
from scout.tools import (
    CountResult,
    SearchListingsResult,
    ToolContext,
    ToolServices,
    call_tool,
)
from scout.tools.search import MAX_SEARCH_LIMIT

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AppliedRelaxation:
    """One filter the rules chose to loosen, what that opens up, and why.

    Chosen, not necessarily searched with: if time ran out before the next
    search, the last one was never used, although ``reason`` still reads as done.
    """

    relaxation: Relaxation
    #: The whole filter set afterwards, which the next search runs on if there
    #: is time for one.
    filters: Filters
    #: Exact counts, before and after. Not what a search returned.
    matches_before: int
    matches_after: int
    reason: str


class FixedState(ScoutState, total=False):
    """The run's state, plus what only this path writes."""

    #: Every search with what it returned. ``candidates`` and ``unmet_filters``
    #: are worked out from them all, by the functions the agent uses.
    searches: Annotated[list[SearchResult], operator.add]
    #: In order. If time ran out before the next search, the last one was chosen
    #: and never searched with, so ``attempts`` is what says what was.
    relaxations: Annotated[list[AppliedRelaxation], operator.add]


class _Update(TypedDict, total=False):
    """What a node adds to the state. Only the keys it has something for."""

    searches: list[SearchResult]
    candidates: tuple[Candidate, ...]
    attempts: list[Attempt]
    tool_calls: list[ToolCall]
    relaxations: list[AppliedRelaxation]
    stop_reason: RunStopReason
    explanation: str
    unmet_filters: tuple[str, ...]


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


# --- The nodes -------------------------------------------------------------------

_TIME_RAN_OUT: Final = "the time allowed for a query ran out"


def search_node(state: FixedState, runtime: Runtime[RunContext]) -> _Update:
    """Search on the filters as they now stand: Parse's, or the last relaxation's.

    ``candidates`` keeps what earlier searches found. If the query's time runs
    out, the run ends here with those.

    Raises:
        RetrievalError: if the search could not run. Never no candidates.
    """
    arguments = {
        **tool_arguments(_current_filters(state), _names(runtime)),
        "semantic_query": state["parsed"].semantic_query,
        "limit": MAX_SEARCH_LIMIT,
    }
    answer = _call("search_listings", arguments, SearchListingsResult, state, runtime)
    earlier = state.get("searches", [])
    if answer is None:
        ended = _ended("timeout", state, runtime, why=_TIME_RAN_OUT)
        return {"candidates": gather_candidates(earlier), **ended}
    result, call = answer
    return {
        "searches": [result.search],
        "candidates": gather_candidates([*earlier, result.search]),
        "attempts": [result.search.attempt],
        "tool_calls": [call],
    }


def check_node(state: FixedState, runtime: Runtime[RunContext]) -> _Update:
    """Stop, or loosen the filter that opens up the most listings.

    Stops with ``finished`` when the latest search returned enough, or when the
    rules leave nothing to loosen, budget or no budget; ``search_budget`` when
    there was something to loosen and `max_relaxations` did not allow it;
    ``timeout`` when the query's time ran out, part-way through counting
    included.

    Raises:
        RetrievalError: if a count could not run. Never a count of 0, which
            would send the path loosening filters to fix a broken database.
    """
    if state.get("stop_reason") is not None:
        return {}  # The search before this ran out of time, and ended the run.

    settings = runtime.context.services.settings
    filters = _current_filters(state)
    applied = state.get("relaxations", [])
    history = [step.relaxation for step in applied]

    if not is_thin(state["attempts"][-1], settings.thin_result_threshold):
        return _ended("finished", state, runtime)
    permitted = moves(filters, history)
    if not permitted:
        return _ended("finished", state, runtime, why="there is nothing else it may loosen")
    if not may_relax(history, settings.max_relaxations):
        used = len(history)
        why = f"it had used every relaxation allowed ({used})" if used else "relaxing is turned off"
        return _ended("search_budget", state, runtime, why=why)

    looser = [apply(move, filters) for move in permitted]
    counts, calls = _count_each(looser if applied else [filters, *looser], state, runtime)
    if counts is None:
        return {"tool_calls": calls, **_ended("timeout", state, runtime, why=_TIME_RAN_OUT)}
    # After the first relaxation, the count that chose it is what matches now.
    matches = applied[-1].matches_after if applied else counts.pop(0)
    options = [
        Option(relaxation=move, filters=after, matches=count)
        for move, after, count in zip(permitted, looser, counts, strict=True)
    ]
    chosen = choose(options, matches)
    names = _names(runtime)
    change = describe_change(tool_arguments(filters, names), tool_arguments(chosen.filters, names))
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
    session settings and the index check around each are not counted, nor is a
    call the clock cut off, which leaves no record. Read from the run's own
    records, so it can be worked out for a stored run too.
    """
    scans = sum(len(attempt.branches) for attempt in attempts)
    return scans + sum(call.name == "count_matches" for call in tool_calls)


# --- Helpers ----------------------------------------------------------------------------


def _count_each(
    filter_sets: Sequence[Filters], state: FixedState, runtime: Runtime[RunContext]
) -> tuple[list[int] | None, list[ToolCall]]:
    """How many listings match each filter set, and the record of every count made.

    ``None`` for the counts if the query's time ran out before the last of them.
    """
    names = _names(runtime)
    counts: list[int] = []
    calls: list[ToolCall] = []
    for filters in filter_sets:
        arguments = tool_arguments(filters, names)
        answer = _call("count_matches", arguments, CountResult, state, runtime)
        if answer is None:
            return None, calls
        result, call = answer
        counts.append(result.count)
        calls.append(call)
    return counts, calls


def _call[ResultT](
    tool: str,
    arguments: Mapping[str, Any],
    expected: type[ResultT],
    state: FixedState,
    runtime: Runtime[RunContext],
) -> tuple[ResultT, ToolCall] | None:
    """Run one tool, returning its result and the record of the call.

    ``None`` if the query's time was up before it could start, or ran out while
    it ran. Every call this path makes comes through here, so none can be made
    without asking the clock.

    Raises:
        RetrievalError: if the database could not answer, or if the tool refused
            the call. A refusal goes back to the agent, which can correct itself.
            Here nothing would, and carrying on would search for something else.
    """
    context = runtime.context
    if out_of_time(context.remaining_s()):
        return None
    tools = ToolContext(
        services=ToolServices(
            listings=context.services.retriever.with_deadline(context.remaining_s),
            vocabulary=context.services.grounding,
            settings=context.services.settings,
        ),
        guest_floor=state["parsed"].filters.min_accommodates,
    )
    try:
        outcome = call_tool(tool, arguments, tools)
    except RetrievalError as exc:
        if not ran_out_the_clock(exc, context.remaining_s()):
            raise
        # Never the error's text: it quotes the search or the filters.
        logger.warning("the query ran out of time during %s (%s)", tool, type(exc).__name__)
        return None
    if outcome.error is not None:
        at_fault = ", ".join(outcome.error.fields) or "the call"
        raise RetrievalError(
            f"{tool} refused the fixed path's own call: {outcome.error.code} ({at_fault})"
        )
    if not isinstance(outcome.result, expected):  # pragma: no cover - the registry's contract
        raise TypeError(f"{tool} returned {type(outcome.result).__name__}")
    return outcome.result, ToolCall.from_outcome(outcome)


def _names(runtime: Runtime[RunContext]) -> LookupNames:
    return LookupNames.from_grounding(runtime.context.services.grounding)


def _current_filters(state: FixedState) -> Filters:
    applied = state.get("relaxations", [])
    return applied[-1].filters if applied else state["parsed"].filters


def _ended(
    reason: RunStopReason,
    state: FixedState,
    runtime: Runtime[RunContext],
    *,
    why: str | None = None,
) -> _Update:
    """The run's end: why, what it did, and what its listings may not meet.

    ``why`` is why the run stopped with a thin search, or with none.
    """
    searches = state.get("searches", [])
    asked = state["parsed"].filters
    return {
        "stop_reason": reason,
        "explanation": _explanation(asked, searches, _names(runtime), why),
        "unmet_filters": unmet_filters(asked, searches),
    }


def _explanation(
    asked: Filters, searches: Sequence[SearchResult], names: LookupNames, why: str | None
) -> str:
    """What was searched, what was changed, and why a thin search had to do.

    Written from the searches that ran, so a relaxation there was no time to
    search with is not claimed.
    """
    if not searches:
        return f"Nothing was searched: {why}."
    found, last = len(gather_candidates(searches)), searches[-1].attempt
    sentences = [
        f"Found {found} {'listing' if found == 1 else 'listings'} in "
        f"{len(searches)} {'search' if len(searches) == 1 else 'searches'}."
    ]
    before, after = (tool_arguments(filters, names) for filters in (asked, last.filters))
    if before != after:
        sentences.append(f"To find more, it {describe_change(before, after)}.")
    else:
        sentences.append("Every filter was held as asked.")
    if why is not None:
        sentences.append(f"The last search returned only {last.rows}, and {why}.")
    return " ".join(sentences)
