"""What the agent is allowed to do, decided by pure functions.

The model chooses which tool to call; nothing here depends on what it chose, or
on what the prompt asked of it. The loop in :mod:`scout.graph.agent` asks
:func:`stop_before_turn` before every call to the model and
:func:`stop_before_call` before every tool, and ends the run on any answer but
``None``. A sentence in a prompt can be ignored. These cannot, and each has a
test that fails if it is removed.

What is counted:

- **Tool calls**: every call the model asked for and got an answer to, one per
  ``tool_use`` block rather than one per turn, because one turn may ask for
  several. A refused call and a repeated one count too, so no kind of mistake is
  free to make for ever.
- **Searches**: searches that ran. A refused search never reached the database,
  and a repeated one was answered from the first, so neither spends what this
  budget is there to protect.
- **Cost**: the whole query's, Parse included, from the token counts the API
  returned, never an estimate. It is checked before each turn and each call, so
  what the agent is priced at can pass the ceiling by one model turn. Parse's
  second attempt is not checked first, and a try that timed out may have been
  billed without coming back to be priced.
- **Time**: the whole query's, from before Parse, less what is kept for the answer.
  A check cannot interrupt what is already running, so the loop also hands the time
  that is left to the model call and to the database. Neither is a hard stop: one
  try of a model call has a ceiling of its own, and a database connection that goes
  silent has none.

**The answer has a clock of its own**, so that a search that ran out of time still
ends in one. Searching stops `answer_timeout_s` before the query's time is up. The
answer then has that long from when it starts, or what is left of the query if that
is less: :func:`answer_deadline_s`. Its one model call is given what its reads leave of
that, or is not made if that is too short to be worth it: :func:`answer_call_s`. The reads
themselves always get :data:`ANSWER_READS_S`, so after a search that ended late the query
can pass its limit by that much, and what was found is not lost. The numbers are guesses
until the evaluation has measured many real answers.

The fixed baseline has no call budget and no model to pay for, but it runs on
the same clock. So what counts as out of time is decided here for both modes, by
:func:`out_of_time` and :func:`ran_out_the_clock`.

No I/O here, and no clock: the caller measures, these decide.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal

from scout.config import Settings
from scout.llm.backend import WORTH_TRYING_S
from scout.retrieval.search import CLOCK_SLACK_S, RetrievalError

#: A limit that ended a run, as the run records it. The other ways a run ends,
#: finishing and failing, are not limits.
LimitReached = Literal["tool_budget", "search_budget", "cost_ceiling", "timeout"]


#: The most that ranking what was found and reading its reviews may take together.
#: Their medians were 15 and 11 ms. The margin is for a cold first search, seen at
#: 0.46 s, and for clock jumps of 1.4 s seen under WSL, which cancel a statement early.
ANSWER_READS_S: Final = 3.0

#: Kept back from the answer's model call, for checking the reply and printing it.
ANSWER_CHECKS_S: Final = 0.5


@dataclass(frozen=True, slots=True)
class Limits:
    """The most the searching for one query may use of each thing that is limited."""

    tool_calls: int
    searches: int
    cost_usd: float
    #: From before Parse until searching has to stop. The answer comes after it.
    elapsed_s: float

    @classmethod
    def from_settings(cls, settings: Settings) -> Limits:
        return cls(
            tool_calls=settings.max_tool_calls,
            searches=settings.max_searches,
            cost_usd=settings.max_query_cost_usd,
            elapsed_s=settings.search_timeout_s,
        )


@dataclass(frozen=True, slots=True)
class Spent:
    """What a query has used so far. Counted as the module docstring says."""

    tool_calls: int
    searches: int
    cost_usd: float
    elapsed_s: float


def out_of_time(remaining_s: float) -> bool:
    """Whether the search may not start anything more."""
    return remaining_s <= 0


def answer_deadline_s(elapsed_s: float, settings: Settings) -> float:
    """When an answer that starts ``elapsed_s`` into the query has to be done, from its start."""
    return min(elapsed_s + settings.answer_timeout_s, settings.query_timeout_s)


def answer_call_s(remaining_s: float) -> float | None:
    """How long the answer's model call may take, or ``None`` to not make it.

    ``remaining_s`` is what the whole answer has left.
    """
    allowed = remaining_s - ANSWER_CHECKS_S
    return allowed if allowed >= WORTH_TRYING_S else None


def time_is_about_up(remaining_s: float) -> bool:
    """Whether something that ran out of time did so because the search had."""
    return remaining_s <= CLOCK_SLACK_S


def ran_out_the_clock(failure: RetrievalError, remaining_s: float) -> bool:
    """Whether a tool failed because the search ran out of time, not the database.

    Only a cancelled statement can be that, and only with the search's time about
    used up. A statement can be cancelled for other reasons, by an operator for
    one, and with time to spare that is the database failing.
    """
    return failure.timed_out and time_is_about_up(remaining_s)


def stop_before_turn(spent: Spent, limits: Limits) -> LimitReached | None:
    """Why the model may not be called again, or ``None`` if it may.

    The call budgets are not looked at. A model that has used its last call still
    gets the turn in which it reads the result and says what it found.
    """
    if spent.cost_usd >= limits.cost_usd:
        return "cost_ceiling"
    if out_of_time(limits.elapsed_s - spent.elapsed_s):
        return "timeout"
    return None


def stop_before_call(spent: Spent, limits: Limits, *, is_search: bool) -> LimitReached | None:
    """Why the next tool call may not run, or ``None`` if it may.

    ``is_search`` is whether running it would spend a search: false for every
    other tool, for a search an earlier identical one will answer, and for one
    that will be refused before it reaches the database. The
    money and the time are checked again, because the turn that asked for the
    call may have spent the last of either.
    """
    stopped = stop_before_turn(spent, limits)
    if stopped is not None:
        return stopped
    if spent.tool_calls >= limits.tool_calls:
        return "tool_budget"
    if is_search and spent.searches >= limits.searches:
        return "search_budget"
    return None


def max_turns(limits: Limits) -> int:
    """The most model turns a run can take, which is what bounds the loop.

    Every turn that does not end the run has at least one call answered, so the
    calls run out after ``limits.tool_calls`` turns. One more lets the model
    close.
    """
    return limits.tool_calls + 1


#: What makes two calls the same call.
CallKey = tuple[str, str]


def call_key(tool: str, arguments: Mapping[str, Any]) -> CallKey:
    """The identity of a call: its tool, and its arguments with their keys sorted.

    Pass a call's canonical arguments, in which two ways of writing one filter
    set are already the same (`scout.tools.canonical_call`); this adds only that
    key order does not matter.
    """
    return tool, json.dumps(arguments, sort_keys=True, separators=(",", ":"))
