"""The two graphs, each wired explicitly. Parse runs first in both and Answer last.

::

    agent:  START -> parse -> agent -> answer -> END

    fixed:  START -> parse -> retrieve -> check --answer-> answer -> END
                                 ^          |
                                 +--relax---+

Every node and edge is named here and nowhere else. No prebuilt agent helper is
used, and none may be: the control flow is the part of this project worth
reading, and a prebuilt agent hides exactly that. The diagrams in
`docs/ARCHITECTURE.md` are printed from the compiled graphs by :func:`mermaid`,
and a test fails when they go stale, so this file and the pictures cannot disagree.

The agent graph draws no loop because its loop is not made of edges. The whole
tool-use conversation is one node, :func:`scout.graph.agent.agent_node`, written
out there as a ``for``. The fixed path's loop is the ``relax`` edge.

Construction is kept apart from presentation. :func:`run_query` is the whole
interface a caller needs -- the CLI and the evaluation harness both drive the
graph through it, and neither goes through argument parsing to do so.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from functools import cache
from typing import Any, Final, TypedDict

import psycopg
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context

from scout.config import SearchMode, Settings
from scout.data.embed import load_encoder
from scout.graph.agent import agent_node
from scout.graph.answer import answer_node
from scout.graph.fixed import FixedState, check_node, next_step, search_node
from scout.graph.parse import ParseResult, grounding_for, parse_query
from scout.graph.state import RunawayGraphError, RunContext, RunResult, ScoutState, Services
from scout.llm.backend import LlmBackend
from scout.llm.usage import UsageAccumulator
from scout.retrieval.pool import open_pool
from scout.retrieval.search import Retriever

logger = logging.getLogger(__name__)

#: Node names. They appear in the diagram and the run store, so they are spelled once.
PARSE: Final = "parse"
AGENT: Final = "agent"
RETRIEVE: Final = "retrieve"
CHECK: Final = "check"
ANSWER: Final = "answer"

# Any: the two modes carry different state, `ScoutState` and `FixedState`.
ScoutGraph = CompiledStateGraph[Any, RunContext, Any, Any]


class _ParseUpdate(TypedDict):
    parsed: ParseResult
    parse_ms: float


def parse_node(state: ScoutState, runtime: Runtime[RunContext]) -> _ParseUpdate:
    """Turn the query into grounded filters and a semantic query.

    Every failure propagates out of the graph unchanged -- a parse that cannot
    be validated never becomes an empty filter set searched across the corpus.
    """
    services = runtime.context.services
    started = time.perf_counter()
    parsed = parse_query(
        state["query"],
        backend=services.backend,
        grounding=services.grounding,
        settings=services.settings,
        usage=runtime.context.usage,
        remaining_s=runtime.context.search_remaining_s,
    )
    return {"parsed": parsed, "parse_ms": _elapsed_ms(started)}


def build_graph(mode: SearchMode) -> ScoutGraph:
    """The compiled graph for ``mode``. Stateless: one serves any number of runs."""
    return _agent_graph() if mode == "agent" else _fixed_graph()


def _agent_graph() -> ScoutGraph:
    """The model decides. Its loop, and every limit on it, is inside ``agent``."""
    graph = StateGraph(ScoutState, context_schema=RunContext)
    graph.add_node(PARSE, parse_node)
    graph.add_node(AGENT, agent_node)
    graph.add_node(ANSWER, answer_node)
    graph.add_edge(START, PARSE)
    graph.add_edge(PARSE, AGENT)
    graph.add_edge(AGENT, ANSWER)
    graph.add_edge(ANSWER, END)
    return graph.compile()


def _fixed_graph() -> ScoutGraph:
    """Rules decide. ``check`` hands on what was found, or loosens a filter to search again."""
    graph = StateGraph(FixedState, context_schema=RunContext)
    graph.add_node(PARSE, parse_node)
    graph.add_node(RETRIEVE, search_node)
    graph.add_node(CHECK, check_node)
    graph.add_node(ANSWER, answer_node)
    graph.add_edge(START, PARSE)
    graph.add_edge(PARSE, RETRIEVE)
    graph.add_edge(RETRIEVE, CHECK)
    graph.add_conditional_edges(CHECK, next_step, {"relax": RETRIEVE, "answer": ANSWER})
    graph.add_edge(ANSWER, END)
    return graph.compile()


_compiled = cache(build_graph)


def recursion_limit(settings: Settings) -> int:
    """The most steps a run on ``settings`` can take, as LangGraph counts them.

    One for each node a run visits, and one more, which LangGraph wants in hand to
    see that the run is over. Exactly that and no slack, so a loop that runs on by
    a single step is an error. LangGraph's own default is 10,007, which would let a
    fixed path that never ended run thousands of searches before anyone heard.

    The agent's tool calls are not steps, since they all happen inside one node.
    `scout.graph.limits` is what bounds those.
    """
    if settings.mode == "agent":
        visited = 3  # parse, agent, answer
    else:
        searches = settings.max_relaxations + 1
        visited = 2 + 2 * searches  # parse, retrieve and check for each search, answer
    return visited + 1


def mermaid(mode: SearchMode) -> str:
    """The compiled graph for ``mode`` as a Mermaid diagram.

    Read off the graph itself, so it needs no database, no key and no model.
    LangGraph's own colours are left out. They are light boxes with no colour set
    for the text, which GitHub's dark theme draws light on light.
    """
    return build_graph(mode).get_graph().draw_mermaid(with_styles=False).strip()


#: Asks LangChain for a tracer it no longer has. With tracing off, it refuses to run
#: anything while either is set.
_RETIRED_TRACING_VARIABLES: Final = ("LANGCHAIN_TRACING", "LANGCHAIN_HANDLER")


@contextmanager
def _nothing_uploaded() -> Iterator[None]:
    """Run a graph with LangGraph's own tracing off, whatever the environment says.

    With ``LANGSMITH_TRACING=true`` and a key set, LangGraph sends the whole state to
    LangSmith by itself: listing titles, ids, coordinates and the agent's words, none of
    it scrubbed. Somebody who exported those for another project has not decided to
    publish listings from this one (`docs/DATA.md` § 5).

    TODO: an exporter that sends the scrubbed step summaries once they are stored.
    """
    for variable in _RETIRED_TRACING_VARIABLES:
        # Removed for good, not put back: another thread may be starting a run. It may
        # also be removing this one, and `os.environ.pop` looks before it deletes.
        with suppress(KeyError):
            del os.environ[variable]
    with tracing_context(enabled=False):
        yield


def run_query(
    query: str, services: Services, *, usage: UsageAccumulator | None = None
) -> RunResult:
    """Run one query as ``services.settings`` say to, priced into its own accumulator.

    ``settings.mode`` picks the graph, so a run cannot be recorded as the other mode,
    and `scout.graph.fixed.without_relaxing` settings are the ``--no-relax`` control.

    **Not every setting can be changed by replacing ``services.settings``.** These take
    effect for the next run: ``mode``, ``model_parse``, ``model_agent``, ``model_answer``,
    ``max_tool_calls``, ``max_searches``, ``max_query_cost_usd``, ``max_relaxations``,
    ``thin_result_threshold``, ``candidate_pool``, ``answer_timeout_s``, and a shorter
    ``query_timeout_s``, which has to stay above it: ``model_copy`` does not check, and
    there would be no time to search. The retriever keeps the others as it was opened
    with them: ``search_method`` and the settings of Brindle's index, the
    embedding model and the database, and it still holds each statement to the opened
    ``query_timeout_s`` when a longer one is set. Changed here, those would be recorded
    and not used, so open new services for them.

    LangGraph's own tracing is off for the run whatever the environment says, and
    ``LANGCHAIN_TRACING`` and ``LANGCHAIN_HANDLER`` are deleted from ``os.environ``.

    Pass ``usage`` to keep hold of what a run spent even when it fails -- a
    parse rejected twice has still been billed twice. It must be fresh: one
    shared between runs would charge each query for every one before it.

    Raises whatever a node raised, unchanged: ``ValueError`` for a blank query,
    ``ParseError``, an ``LlmError``, ``UnknownModelError`` for a model with no
    rate, or ``RetrievalError``. None of them is turned into a result with no
    candidates. A limit that ends the search is not a failure: it is the result's
    ``stop_reason``.

    Raises:
        RunawayGraphError: if the graph did not end when it should have.
    """
    if usage is None:
        usage = UsageAccumulator()
    elif usage.call_count:
        raise ValueError("a run needs a fresh usage accumulator; this one has calls recorded")
    mode = services.settings.mode
    graph = _compiled(mode)
    steps = recursion_limit(services.settings)
    started = time.perf_counter()
    context = RunContext(services=services, usage=usage, started=started)
    try:
        with _nothing_uploaded():
            final = graph.invoke(
                {"query": query}, context=context, config={"recursion_limit": steps}
            )
    except GraphRecursionError as exc:
        raise RunawayGraphError(
            f"the {mode} graph was still going after {steps - 1} steps, the most these settings "
            f"can need, so it was stopped. This is a bug in Scout, and there is no result"
        ) from exc
    return RunResult(
        query=query,
        mode=mode,
        parsed=final["parsed"],
        candidates=final["candidates"],
        attempts=tuple(final["attempts"]),
        tool_calls=tuple(final["tool_calls"]),
        relaxations=tuple(final.get("relaxations", ())),
        stop_reason=final["stop_reason"],
        explanation=final["explanation"],
        unmet_filters=final["unmet_filters"],
        answer=final["answer"],
        answer_times=final["answer_times"],
        thin_threshold=services.settings.thin_result_threshold,
        usage=usage,
        parse_ms=final["parse_ms"],
        elapsed_ms=_elapsed_ms(started),
    )


@contextmanager
def open_services(settings: Settings, backend: LlmBackend) -> Iterator[Services]:
    """Build what every query in this process shares, and close it afterwards.

    The vocabulary first: one connection, so an unreachable or empty database
    is refused before anything heavy loads. Then the pool, the encoder -- seconds
    of torch import, and a download the first time -- and last the check that the
    listings can be searched, which comes with the retriever and that needs the encoder.
    Listings not embedded yet therefore cost the model load, but nothing at the API:
    everything is ready before the first query is parsed.

    A failure to close the pool is logged, never raised. By then the queries
    have finished or failed on their own account, and a close error raised
    from here would replace a run's real failure -- or its finished result --
    with a connection error that says nothing about either.

    Raises:
        GroundingError: if the vocabulary cannot be read, or no snapshot is loaded.
        psycopg.OperationalError: if the pool cannot connect (``PoolTimeout``).
        EmbeddingError: if the embedding model cannot be loaded.
        RetrievalError: if the listings cannot be searched as the settings say
            (`Retriever.from_pool`).
    """
    grounding = grounding_for(settings.database_url)
    pool = open_pool(settings.database_url, max_size=settings.db_pool_size)
    try:
        encoder = load_encoder(settings.embedding_model, settings.embedding_batch_size)
        retriever = Retriever.from_pool(pool, encoder, settings=settings)
        yield Services(settings=settings, backend=backend, grounding=grounding, retriever=retriever)
    finally:
        try:
            pool.close()
        except psycopg.Error as exc:
            logger.warning("closing the connection pool failed: %s", exc)


def _elapsed_ms(since: float) -> float:
    return (time.perf_counter() - since) * 1000.0
