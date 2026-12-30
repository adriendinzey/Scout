"""The Agent node: the model chooses the next tool, and this loop runs it.

The loop is written out. Each turn sends the conversation to the model. If the
model asks for tools, they are run and their results appended, and it is asked
again. If it answers without asking for one, it has finished. Nothing else
decides what happens next, and no prebuilt agent helper is involved.

What the model may do is not left to the model. :mod:`scout.graph.limits` is
asked before every turn and before every tool call, and the loop itself is a
``for`` over the most turns the call budget allows, so it ends whatever the model
does.

**However it ends, it ends normally.** A limit reached is an outcome, not a
failure: the node returns the listings found so far, what was called, why it
stopped, and which of the request's filters those listings may not meet. The
same holds when the model's own turn cannot be used -- it refused, said nothing,
or was cut short -- which ends the run with the reason ``error``. A failure of
the database or of the API raises, because "the search is broken" must never
read as "nothing suited you". The exception is one that ran out of time when the
query had too, which ends the run as ``timeout``.

**One turn may ask for several tools.** That is allowed, because it saves the
round trips the time limit is made of, and every call in the turn counts against
the budget. They run one after another in the order asked, and the first one
that would pass a limit ends the run.

**An identical call is never run twice.** It gets the first one's answer, is
recorded as a repeat, and still uses up a call. That covers a call that was
refused, so a model stuck on one mistake runs out of calls, not patience.

**The conversation only grows.** The system prompt, the tools and every earlier
message stay byte for byte as they were sent, and the model's turns go back as
`LlmResponse.as_message` gives them, thinking included. That keeps the prefix
cached, and a model that thinks accepts its earlier thinking only in the exact
conversation that produced it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any, Final, TypedDict

from langgraph.runtime import Runtime

from scout.graph.limits import (
    CallKey,
    Limits,
    Spent,
    call_key,
    max_turns,
    ran_out_the_clock,
    stop_before_call,
    stop_before_turn,
    time_is_about_up,
)
from scout.graph.parse import ParseResult
from scout.graph.prompts.agent import opening_message, system_prompt
from scout.graph.state import (
    RunContext,
    RunStopReason,
    ScoutState,
    Services,
    ToolCall,
    gather_candidates,
    loosened_filters,
    unmet_filters,
)
from scout.graph.trace import LookupNames, tool_arguments
from scout.llm.backend import (
    Effort,
    LlmRefusalError,
    LlmRequest,
    LlmResponse,
    LlmResponseError,
    LlmTimeoutError,
    Message,
    ToolResultBlock,
    ToolUseBlock,
    takes_effort,
)
from scout.llm.pricing import rate_for
from scout.llm.usage import UsageAccumulator
from scout.retrieval.filters import Filters
from scout.retrieval.search import Attempt, Candidate, RetrievalError, SearchResult
from scout.tools import (
    CountResult,
    FieldStatsResult,
    SearchListingsResult,
    ToolContext,
    ToolOutcome,
    ToolServices,
    call_tool,
    canonical_call,
)
from scout.tools.search import SearchListings

logger = logging.getLogger(__name__)

#: The label this node's calls are priced under.
USAGE_LABEL: Final = "agent"

#: How much the agent's model thinks before each turn. Choosing what to loosen
#: from a few counts is the reasoning this node exists for, and `low` is the
#: level at which Haiku 5.5 is documented as more likely to skip a search or stop
#: early. Above `medium`, each turn's thinking eats into a time limit shared by
#: up to eleven turns. A constant, not a setting, because the output budget below
#: is reasoned for it, and because the API renders the level into the prompt, so
#: one that moved would cost the cache. The evaluation is what can say whether
#: another level is worth its price.
AGENT_EFFORT: Final[Effort] = "medium"

#: The ceiling on one turn's output, thinking included. What a turn has to write
#: is small: a few tool calls of a hundred or so tokens each, or three closing
#: sentences. The rest is room to think. A turn that runs out ends the run with
#: ``error``, so too little is expensive, while too much costs nothing unless it
#: is used, and then at most $0.004 a turn at Haiku 5.5's price. A turn that did
#: use it all might not fit in the 30 seconds the client gives one try. The nine
#: turns of the first two real runs wrote 195 to 548 tokens.
AGENT_MAX_TOKENS: Final = 8192


class AgentUpdate(TypedDict):
    """What the node writes to the state, on every path that does not raise."""

    candidates: tuple[Candidate, ...]
    attempts: list[Attempt]
    tool_calls: list[ToolCall]
    stop_reason: RunStopReason
    explanation: str | None
    unmet_filters: tuple[str, ...]


def agent_node(state: ScoutState, runtime: Runtime[RunContext]) -> AgentUpdate:
    """Let the model search for what Parse understood, within the query's limits.

    Raises:
        RetrievalError: if the database could not answer, unless a statement
            was cancelled with the time to search about used up.
        LlmApiError: if a call to the model failed, unless it timed out with the
            time to search about used up.
        UnknownModelError: if ``settings.model_agent`` has no published rate.
            Raised before the agent spends anything. Parse has been paid for.
    """
    context = runtime.context
    return run_agent(
        state["query"],
        state["parsed"],
        services=context.services,
        usage=context.usage,
        elapsed_s=context.elapsed_s,
    )


def run_agent(
    query: str,
    parsed: ParseResult,
    *,
    services: Services,
    usage: UsageAccumulator,
    elapsed_s: Callable[[], float],
) -> AgentUpdate:
    """The tool-use conversation for one query, from its first turn to its last.

    ``usage`` holds what the query has already spent and ``elapsed_s`` counts
    from when it began, so Parse's share of both comes out of the same limits.
    Raises as :func:`agent_node` does.
    """
    # A ceiling cannot be held on a model whose calls cannot be priced.
    rate_for(services.settings.model_agent)
    run = _Run(parsed.filters, services=services, usage=usage, elapsed_s=elapsed_s)
    request = build_request(query, parsed, services=services)

    for turn in range(1, max_turns(run.limits) + 1):
        stopped = stop_before_turn(run.spent(), run.limits)
        if stopped is not None:
            return run.ended(stopped)

        response = run.ask_model(request, turn)
        if not isinstance(response, LlmResponse):
            return run.ended(response)
        if response.finished:
            return run.ended("finished", explanation=response.text)
        if not (response.wants_tools and response.tool_uses):
            logger.warning(
                "the agent's turn %d stopped with %r, short of an answer or a tool call",
                turn,
                response.stop_reason,
            )
            return run.ended("error")

        answers = run.answer_calls(response.tool_uses, turn)
        if not isinstance(answers, tuple):
            return run.ended(answers)
        request = replace(
            request,
            messages=(*request.messages, response.as_message(), Message.tool_results(*answers)),
        )

    # Not reached while `stop_before_call` holds the budget: every turn above
    # used at least one call. If it ever did not, the run still ends here.
    return run.ended("tool_budget")


def build_request(query: str, parsed: ParseResult, *, services: Services) -> LlmRequest:
    """The agent's first request for ``query``.

    Everything but the one user message is a function of the process's settings
    and vocabulary, so every query shares its cached prefix byte for byte.
    """
    settings = services.settings
    names = LookupNames.from_grounding(services.grounding)
    return LlmRequest(
        model=settings.model_agent,
        system=system_prompt(
            city=services.grounding.city,
            tool_calls=settings.max_tool_calls,
            searches=settings.max_searches,
            enough=settings.thin_result_threshold,
        ),
        messages=(
            Message.user(
                opening_message(
                    query,
                    filters=tool_arguments(parsed.filters, names),
                    semantic_query=parsed.semantic_query,
                    unsupported=[
                        (item.constraint, item.reason) for item in parsed.unsupported_constraints
                    ],
                    suggested_amenities=parsed.suggested_amenities,
                )
            ),
        ),
        tools=services.tool_definitions,
        max_tokens=AGENT_MAX_TOKENS,
        effort=AGENT_EFFORT if takes_effort(settings.model_agent) else None,
    )


class _Run:
    """One run's tally: what it has spent, found and recorded, and how it ends."""

    def __init__(
        self,
        asked: Filters,
        *,
        services: Services,
        usage: UsageAccumulator,
        elapsed_s: Callable[[], float],
    ) -> None:
        self.limits = Limits.from_settings(services.settings)
        self._asked = asked
        self._backend = services.backend
        self._usage = usage
        self._elapsed_s = elapsed_s
        self._tools = ToolContext(
            services=ToolServices(
                listings=services.retriever.with_deadline(self._remaining_s),
                vocabulary=services.grounding,
                settings=services.settings,
            ),
            guest_floor=asked.min_accommodates,
            stay_nights=asked.stay_nights,
        )
        self._calls: list[ToolCall] = []
        self._searches: list[SearchResult] = []
        self._answered: dict[CallKey, ToolOutcome] = {}

    def spent(self) -> Spent:
        return Spent(
            tool_calls=len(self._calls),
            searches=len(self._searches),
            cost_usd=self._usage.total_cost_usd,
            elapsed_s=self._elapsed_s(),
        )

    def _remaining_s(self) -> float:
        return self.limits.elapsed_s - self._elapsed_s()

    def ask_model(self, request: LlmRequest, turn: int) -> LlmResponse | RunStopReason:
        """The model's next turn, priced, or why the run ends without one.

        A turn that came back unusable is billed like any other, so it is
        priced too. One that never came back may have been billed without
        Scout knowing, so a run stopped that way reports a floor.
        """
        try:
            response = self._backend.complete(replace(request, timeout_s=self._remaining_s()))
        except LlmTimeoutError:
            if not time_is_about_up(self._remaining_s()):
                raise  # There was time left to search, so this is the API failing.
            logger.warning("the search ran out of time during the agent's turn %d", turn)
            return "timeout"
        except LlmResponseError as exc:
            self._usage.record_failure(USAGE_LABEL, exc)
            # A refusal's text is the API's account of the conversation, which
            # quotes listings. The other messages name only how the turn stopped.
            why = f"refused ({exc.category})" if isinstance(exc, LlmRefusalError) else str(exc)
            logger.warning("the agent's turn %d could not be used: %s", turn, why)
            return "error"
        self._usage.record(USAGE_LABEL, response)
        return response

    def answer_calls(
        self, asked_for: Iterable[ToolUseBlock], turn: int
    ) -> tuple[ToolResultBlock, ...] | RunStopReason:
        """Each call's result, in the order asked, or the limit that ended the run."""
        answers: list[ToolResultBlock] = []
        for block in asked_for:
            canonical = canonical_call(block.name, block.arguments, self._tools)
            # A call that will be refused has no canonical form. It is known by
            # what was sent, which is compared here and never recorded.
            key = call_key(block.name, block.arguments if canonical is None else canonical)
            earlier = self._answered.get(key)
            stopped = stop_before_call(
                self.spent(),
                self.limits,
                is_search=(
                    earlier is None and canonical is not None and block.name == SearchListings.name
                ),
            )
            if stopped is not None:
                return stopped
            outcome = earlier
            if outcome is None:
                try:
                    outcome = call_tool(block.name, block.arguments, self._tools)
                except RetrievalError as exc:
                    if not ran_out_the_clock(exc, self._remaining_s()):
                        raise
                    # Never the error's text: it quotes the agent's search or an id.
                    logger.warning(
                        "the search ran out of time during %s (%s)", block.name, type(exc).__name__
                    )
                    return "timeout"
                self._answered[key] = outcome
                if isinstance(outcome.result, SearchListingsResult):
                    self._searches.append(outcome.result.search)
            self._calls.append(
                ToolCall.from_outcome(outcome, repeated=earlier is not None, turn=turn)
            )
            answers.append(
                ToolResultBlock(
                    tool_use_id=block.id,
                    content=outcome.content(self._compared_with_the_request(outcome)),
                    is_error=outcome.is_error,
                )
            )
        return tuple(answers)

    def _compared_with_the_request(self, outcome: ToolOutcome) -> dict[str, Any]:
        """Which of the request's filters a search let go, and the stay a result was held to.

        The first is worked out here because the model gets it wrong: on its first real run
        it searched without the rating and then said that it had not loosened it. The second
        because it cannot know: no argument of its own says who was left out.
        """
        told: dict[str, Any] = {}
        if isinstance(outcome.result, SearchListingsResult):
            used = outcome.result.search.attempt.filters
            told["loosened_from_request"] = list(loosened_filters(self._asked, used))
        elif isinstance(outcome.result, CountResult | FieldStatsResult):
            used = outcome.result.filters
        else:
            return told
        if used.stay_nights is not None:
            told["left_out"] = f"places known to take fewer than {used.stay_nights} nights at most"
        return told

    def ended(self, reason: RunStopReason, *, explanation: str = "") -> AgentUpdate:
        """What the run leaves on the state, whichever way it stopped."""
        return AgentUpdate(
            candidates=gather_candidates(self._searches),
            attempts=[search.attempt for search in self._searches],
            tool_calls=self._calls,
            stop_reason=reason,
            explanation=explanation.strip() or None,
            unmet_filters=unmet_filters(self._asked, self._searches),
        )
