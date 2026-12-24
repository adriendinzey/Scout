"""The graph, wired by hand: ``START -> parse -> retrieve -> END``.

Every node and edge is named here and nowhere else. No prebuilt agent helper is
used, and none may be: the control flow is the part of this project worth
reading, and a prebuilt agent hides exactly that. The compiled graph is what a
diagram is generated from, so this file and the picture cannot disagree.

``retrieve -> END`` is the seam. The agent loop and the fixed baseline replace
that one edge with their own shapes; Parse runs first in both.

Construction is kept apart from presentation. :func:`run_query` is the whole
interface a caller needs -- the CLI and the evaluation harness both drive the
graph through it, and neither goes through argument parsing to do so.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final, TypedDict

import psycopg
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from scout.config import Settings
from scout.data.embed import load_encoder
from scout.graph.parse import ParseResult, grounding_for, parse_query
from scout.graph.retrieve import retrieve
from scout.graph.state import RunContext, RunResult, ScoutState, Services
from scout.llm.backend import LlmBackend
from scout.llm.usage import UsageAccumulator
from scout.retrieval.pool import open_pool
from scout.retrieval.search import Attempt, Candidate, Retriever

logger = logging.getLogger(__name__)

#: Node names. They appear in the trace, the diagram and the run store, so they
#: are spelled once.
PARSE: Final = "parse"
RETRIEVE: Final = "retrieve"

ScoutGraph = CompiledStateGraph[ScoutState, RunContext, ScoutState, ScoutState]


class _ParseUpdate(TypedDict):
    parsed: ParseResult
    parse_ms: float


class _RetrieveUpdate(TypedDict):
    candidates: tuple[Candidate, ...]
    attempts: list[Attempt]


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
        remaining_s=runtime.context.remaining_s,
    )
    return {"parsed": parsed, "parse_ms": _elapsed_ms(started)}


def retrieve_node(state: ScoutState, runtime: Runtime[RunContext]) -> _RetrieveUpdate:
    """One filtered search for what Parse understood, recorded as an attempt.

    Zero candidates is an ordinary outcome and returns normally; a search that
    could not run raises.
    """
    result = retrieve(state["parsed"], retriever=runtime.context.services.retriever)
    return {"candidates": result.candidates, "attempts": [result.attempt]}


def build_graph() -> ScoutGraph:
    """The compiled two-node graph. Stateless: build it once and run it many times."""
    graph = StateGraph(ScoutState, context_schema=RunContext)
    graph.add_node(PARSE, parse_node)
    graph.add_node(RETRIEVE, retrieve_node)
    graph.add_edge(START, PARSE)
    graph.add_edge(PARSE, RETRIEVE)
    # TODO: replace this edge with the agent loop and the fixed path, chosen by mode.
    graph.add_edge(RETRIEVE, END)
    return graph.compile()


def run_query(
    graph: ScoutGraph,
    query: str,
    services: Services,
    *,
    usage: UsageAccumulator | None = None,
) -> RunResult:
    """Run one query through ``graph``, priced into its own usage accumulator.

    Pass ``usage`` to keep hold of what a run spent even when it fails -- a
    parse rejected twice has still been billed twice. It must be fresh: one
    shared between runs would charge each query for every one before it.

    Raises whatever a node raised, unchanged: ``ValueError`` for a blank query,
    ``ParseError``, an ``LlmError``, ``UnknownModelError`` for a model with no
    rate, or ``RetrievalError``. None of them is turned into a result with no
    candidates.
    """
    if usage is None:
        usage = UsageAccumulator()
    elif usage.call_count:
        raise ValueError("a run needs a fresh usage accumulator; this one has calls recorded")
    started = time.perf_counter()
    context = RunContext(services=services, usage=usage, started=started)
    final = graph.invoke({"query": query}, context=context)
    return RunResult(
        query=query,
        parsed=final["parsed"],
        candidates=final["candidates"],
        attempts=tuple(final["attempts"]),
        tool_calls=tuple(final["tool_calls"]),
        stop_reason=final.get("stop_reason"),
        usage=usage,
        parse_ms=final["parse_ms"],
        elapsed_ms=_elapsed_ms(started),
    )


@contextmanager
def open_services(settings: Settings, backend: LlmBackend) -> Iterator[Services]:
    """Build what every query in this process shares, and close it afterwards.

    The vocabulary first: one connection, so an unreachable or empty database
    is refused before anything heavy loads. Then the pool, the encoder -- seconds
    of torch import, and a download the first time -- and last the check that
    the Brindle index is there, which needs the encoder to build the retriever.
    A missing index therefore costs the model load, but nothing at the API:
    everything is ready before the first query is parsed.

    A failure to close the pool is logged, never raised. By then the queries
    have finished or failed on their own account, and a close error raised
    from here would replace a run's real failure -- or its finished result --
    with a connection error that says nothing about either.

    Raises:
        GroundingError: if the vocabulary cannot be read, or no snapshot is loaded.
        psycopg.OperationalError: if the pool cannot connect (``PoolTimeout``).
        EmbeddingError: if the embedding model cannot be loaded.
        RetrievalError: if the Brindle index is missing or invalid.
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
