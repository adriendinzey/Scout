"""The graph's wiring, run end to end with both nodes' dependencies faked.

Parse talks to a scripted `FakeBackend` and Retrieve to a stand-in searcher that
returns a canned result, so the whole compiled graph runs with no network and
no database. What is under test is the wiring: that the nodes are the ones
named, in the order drawn; that what Parse produced is exactly what Retrieve
searched; that every failure leaves the graph as itself rather than as a run
with no candidates; and that one compiled graph serves many runs without one
run's records leaking into the next.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import MappingProxyType
from typing import Any

import psycopg
import pytest

from scout.config import Settings
from scout.data.embed import EmbeddingError
from scout.graph import build
from scout.graph.build import PARSE, RETRIEVE, build_graph, open_services, run_query
from scout.graph.parse import MAX_ATTEMPTS, Grounding, GroundingError, ParseError
from scout.graph.state import RunResult, Services
from scout.llm.backend import LlmApiError, LlmRefusalError
from scout.llm.fake_backend import FakeBackend, error_turn, json_turn, refusal_turn
from scout.llm.pricing import Usage
from scout.llm.usage import UsageAccumulator
from scout.retrieval.filters import Filters
from scout.retrieval.search import (
    Attempt,
    BranchRun,
    Candidate,
    RetrievalError,
    SearchResult,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
#: Every directory of Python the repository ships or runs: the package, its
#: tests, and the operator scripts and evaluation harness as they grow.
SCANNED = ("src", "tests", "scripts", "eval")

HACKNEY, ISLINGTON = 7, 9
ENTIRE_HOME = 1
GROUNDING = Grounding(
    city="London",
    neighbourhoods={"Hackney": HACKNEY, "Islington": ISLINGTON},
    room_types={"Entire home/apt": ENTIRE_HOME},
    property_types={"Entire rental unit": 4},
    amenities=frozenset({"Dedicated workspace"}),
)
SETTINGS = Settings(_env_file=None, model_parse="claude-haiku-5-5")  # type: ignore[call-arg]

QUERY = "quiet flat for two in Hackney or Islington under 150 a night"
PARSE_BODY = {
    "neighbourhoods": ["Islington", "Hackney"],
    "max_price": 150,
    "min_accommodates": 2,
    "semantic_query": "quiet flat",
    "unsupported_constraints": [],
}
PARSED_FILTERS = Filters(neighbourhood_ids=(HACKNEY, ISLINGTON), max_price=150, min_accommodates=2)


def candidate(listing_id: int, distance: float) -> Candidate:
    return Candidate(
        id=listing_id,
        source_listing_id=10_000 + listing_id,
        name=f"Listing {listing_id}",
        distance=distance,
        neighbourhood="Hackney",
        room_type="Entire home/apt",
        property_type="Entire rental unit",
        latitude=51.5,
        longitude=-0.1,
        price_gbp=120.0,
        accommodates=2,
        bedrooms=1,
        beds=1,
        bathrooms=1.0,
        minimum_nights=1,
        rating=4.8,
        location_score=4.9,
        number_of_reviews=12,
        instant_bookable=None,
        host_is_superhost=False,
    )


def search_result(filters: Filters, semantic_query: str, rows: int) -> SearchResult:
    candidates = tuple(candidate(i, 0.1 * i) for i in range(1, rows + 1))
    attempt = Attempt(
        filters=filters,
        semantic_query=semantic_query,
        limit=100,
        ef_search=100,
        branches=(
            BranchRun(
                branch=MappingProxyType({"neighbourhood_ids": HACKNEY}), rows=rows, latency_ms=5.0
            ),
            BranchRun(
                branch=MappingProxyType({"neighbourhood_ids": ISLINGTON}), rows=0, latency_ms=4.0
            ),
        ),
        requested_branches=2,
        fanout_capped=False,
        post_filter_columns=(),
        null_excluding_columns=("price_gbp",),
        rows=rows,
        cold=False,
        embed_ms=3.0,
        latency_ms=12.0,
    )
    return SearchResult(candidates=candidates, attempt=attempt)


class StubSearcher:
    """Returns a canned result for whatever it is asked, and remembers what that was."""

    def __init__(self, rows: int = 3, error: Exception | None = None) -> None:
        self.rows = rows
        self.error = error
        self.calls: list[tuple[Filters, str]] = []

    def search(self, filters: Filters, semantic_query: str) -> SearchResult:
        self.calls.append((filters, semantic_query))
        if self.error is not None:
            raise self.error
        return search_result(filters, semantic_query, self.rows)


def services(backend: FakeBackend, searcher: StubSearcher) -> Services:
    return Services(settings=SETTINGS, backend=backend, grounding=GROUNDING, retriever=searcher)


def run(backend: FakeBackend, searcher: StubSearcher, query: str = QUERY) -> RunResult:
    return run_query(build_graph(), query, services(backend, searcher))


# --- The shape ----------------------------------------------------------------


def test_the_graph_is_parse_then_retrieve_and_nothing_else() -> None:
    drawn = build_graph().get_graph()

    assert set(drawn.nodes) == {"__start__", PARSE, RETRIEVE, "__end__"}
    assert {(edge.source, edge.target) for edge in drawn.edges} == {
        ("__start__", PARSE),
        (PARSE, RETRIEVE),
        (RETRIEVE, "__end__"),
    }
    # Plain edges: nothing routes conditionally until the modes land.
    assert not any(edge.conditional for edge in drawn.edges)


def test_node_names_are_the_ones_the_trace_and_store_will_use() -> None:
    assert (PARSE, RETRIEVE) == ("parse", "retrieve")


# --- A run ---------------------------------------------------------------------


def test_retrieve_searches_exactly_what_parse_produced() -> None:
    backend = FakeBackend([json_turn(PARSE_BODY)])
    searcher = StubSearcher()

    result = run(backend, searcher)

    assert searcher.calls == [(PARSED_FILTERS, "quiet flat")]
    assert result.parsed.filters == PARSED_FILTERS
    assert result.parsed.semantic_query == "quiet flat"
    assert backend.pending == 0


def test_a_run_records_the_candidates_the_attempt_and_what_it_cost() -> None:
    backend = FakeBackend([json_turn(PARSE_BODY, usage=Usage(input_tokens=900, output_tokens=60))])

    result = run(backend, StubSearcher(rows=3))

    assert result.query == QUERY
    assert [c.id for c in result.candidates] == [1, 2, 3]
    assert len(result.attempts) == 1
    assert result.attempts[0].filters == PARSED_FILTERS
    assert result.attempts[0].rows == 3
    assert [call.label for call in result.usage.calls] == ["parse"]
    assert result.usage.total_usage == Usage(input_tokens=900, output_tokens=60)
    assert result.usage.total_cost_usd > 0
    assert 0 <= result.parse_ms <= result.elapsed_ms


def test_the_loop_fields_exist_and_are_empty_until_a_loop_writes_them() -> None:
    result = run(FakeBackend([json_turn(PARSE_BODY)]), StubSearcher())

    assert result.tool_calls == ()
    assert result.stop_reason is None


def test_no_candidates_is_a_completed_run_not_an_error() -> None:
    result = run(FakeBackend([json_turn(PARSE_BODY)]), StubSearcher(rows=0))

    assert result.candidates == ()
    assert len(result.attempts) == 1
    assert result.attempts[0].rows == 0


def test_a_retried_parse_reaches_retrieve_with_the_corrected_filters() -> None:
    backend = FakeBackend(
        [json_turn({**PARSE_BODY, "min_rating": 7}), json_turn({**PARSE_BODY, "min_rating": 4.5})]
    )
    searcher = StubSearcher()

    result = run(backend, searcher)

    assert searcher.calls[0][0].min_rating == 4.5
    assert len(result.parsed.attempts) == 2
    assert [call.label for call in result.usage.calls] == ["parse", "parse"]


def test_one_compiled_graph_serves_many_runs_without_sharing_their_records() -> None:
    graph = build_graph()
    backend = FakeBackend([json_turn(PARSE_BODY), json_turn(PARSE_BODY)])
    shared = services(backend, StubSearcher())

    first = run_query(graph, QUERY, shared)
    second = run_query(graph, "another query", shared)

    # `attempts` accumulates within a run; it must not carry over between them.
    assert len(first.attempts) == len(second.attempts) == 1
    # Each run is priced into its own accumulator: a shared one would report,
    # and later hold to the per-query ceiling, every query before it as well.
    assert first.usage is not second.usage
    assert first.usage.call_count == second.usage.call_count == 1
    assert second.query == "another query"


def test_a_caller_may_hold_the_accumulator_but_only_a_fresh_one() -> None:
    usage = UsageAccumulator()
    backend = FakeBackend([json_turn(PARSE_BODY)])

    result = run_query(build_graph(), QUERY, services(backend, StubSearcher()), usage=usage)

    assert result.usage is usage
    with pytest.raises(ValueError, match="fresh usage accumulator"):
        run_query(build_graph(), QUERY, services(FakeBackend(), StubSearcher()), usage=usage)


# --- Failures leave the graph as themselves ------------------------------------


def test_a_parse_that_never_validates_raises_and_nothing_is_searched() -> None:
    invalid = {**PARSE_BODY, "min_rating": 7}
    backend = FakeBackend([json_turn(invalid) for _ in range(MAX_ATTEMPTS)])
    searcher = StubSearcher()

    with pytest.raises(ParseError):
        run(backend, searcher)
    assert searcher.calls == []


@pytest.mark.parametrize(
    "turn",
    [
        error_turn(LlmApiError("overloaded", retryable=True, status_code=529)),
        refusal_turn(),
    ],
    ids=["api-error", "refusal"],
)
def test_a_failed_model_call_raises_and_nothing_is_searched(turn: Any) -> None:
    searcher = StubSearcher()

    with pytest.raises((LlmApiError, LlmRefusalError)):
        run(FakeBackend([turn]), searcher)
    assert searcher.calls == []


def test_a_search_that_cannot_run_raises_rather_than_returning_no_candidates() -> None:
    searcher = StubSearcher(error=RetrievalError("the search failed before the first branch"))

    with pytest.raises(RetrievalError, match="before the first branch"):
        run(FakeBackend([json_turn(PARSE_BODY)]), searcher)


def test_a_blank_query_is_refused_before_any_call() -> None:
    backend = FakeBackend()

    with pytest.raises(ValueError, match="empty"):
        run(backend, StubSearcher(), query="   ")
    assert backend.calls == []


# --- Building the services -----------------------------------------------------


class Recorder:
    """Stands in for each step `open_services` takes, in the order it takes them."""

    def __init__(self, fail_at: str | None = None) -> None:
        self.fail_at = fail_at
        self.close_error: Exception | None = None
        self.steps: list[str] = []
        self.searcher = StubSearcher()

    def step(self, name: str, error: Exception) -> None:
        self.steps.append(name)
        if self.fail_at == name:
            raise error

    def grounding_for(self, database_url: str) -> Grounding:
        self.step("grounding", GroundingError("no snapshot is loaded"))
        return GROUNDING

    def open_pool(self, database_url: str, *, max_size: int) -> Recorder:
        self.step("pool", psycopg.OperationalError("couldn't get a connection"))
        return self

    def close(self) -> None:
        self.steps.append("pool closed")
        if self.close_error is not None:
            raise self.close_error

    def load_encoder(self, model: str, batch_size: int) -> object:
        self.step("encoder", EmbeddingError("the embed extra is not installed"))
        return object()

    def from_pool(self, pool: object, encoder: object, *, settings: Settings) -> StubSearcher:
        self.step("index", RetrievalError("the Brindle index is missing"))
        return self.searcher


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(build, "grounding_for", recorder.grounding_for)
    monkeypatch.setattr(build, "open_pool", recorder.open_pool)
    monkeypatch.setattr(build, "load_encoder", recorder.load_encoder)
    monkeypatch.setattr(build.Retriever, "from_pool", recorder.from_pool)
    return recorder


def test_services_open_in_order_and_the_pool_closes_after(recorder: Recorder) -> None:
    backend = FakeBackend()

    with open_services(SETTINGS, backend) as opened:
        assert opened.grounding is GROUNDING
        assert opened.retriever is recorder.searcher
        assert opened.backend is backend
        assert recorder.steps == ["grounding", "pool", "encoder", "index"]
    assert recorder.steps[-1] == "pool closed"


@pytest.mark.parametrize(
    ("fail_at", "error", "reached"),
    [
        ("grounding", GroundingError, ["grounding"]),
        ("pool", psycopg.OperationalError, ["grounding", "pool"]),
        ("encoder", EmbeddingError, ["grounding", "pool", "encoder", "pool closed"]),
        ("index", RetrievalError, ["grounding", "pool", "encoder", "index", "pool closed"]),
    ],
)
def test_a_service_that_cannot_open_stops_everything_after_it(
    recorder: Recorder, fail_at: str, error: type[Exception], reached: list[str]
) -> None:
    recorder.fail_at = fail_at

    with pytest.raises(error), open_services(SETTINGS, FakeBackend()):
        pytest.fail("the services opened despite a failure")
    assert recorder.steps == reached


def test_a_pool_that_fails_to_close_does_not_replace_a_finished_run(
    recorder: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    recorder.close_error = psycopg.OperationalError("server closed the connection")
    backend = FakeBackend([json_turn(PARSE_BODY)])

    with open_services(SETTINGS, backend) as opened:
        result = run_query(build_graph(), QUERY, opened)

    assert len(result.candidates) == 3
    assert "closing the connection pool failed: server closed the connection" in caplog.text


def test_a_pool_that_fails_to_close_does_not_replace_the_runs_own_failure(
    recorder: Recorder,
) -> None:
    recorder.close_error = psycopg.OperationalError("server closed the connection")
    invalid = json_turn({**PARSE_BODY, "min_rating": 7})
    backend = FakeBackend([invalid for _ in range(MAX_ATTEMPTS)])

    with pytest.raises(ParseError), open_services(SETTINGS, backend) as opened:
        run_query(build_graph(), QUERY, opened)
    assert recorder.steps[-1] == "pool closed"


# --- No prebuilt agent helper, anywhere -----------------------------------------

#: What a prebuilt agent looks like on import. The loop is written out by hand.
PREBUILT_MODULE = "langgraph.prebuilt"
PREBUILT_NAMES = frozenset({"create_react_agent", "ToolNode", "tools_condition"})


def prebuilt_uses(source: str) -> list[str]:
    """Every import of a prebuilt agent helper in ``source``, by line."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            module = node.module
            if module.startswith(PREBUILT_MODULE):
                found.append(f"{node.lineno}: from {module}")
            found += [
                f"{node.lineno}: {alias.name}"
                for alias in node.names
                if alias.name in PREBUILT_NAMES
            ]
        elif isinstance(node, ast.Import):
            found += [
                f"{node.lineno}: import {alias.name}"
                for alias in node.names
                if alias.name.startswith(PREBUILT_MODULE)
            ]
        elif isinstance(node, ast.Attribute) and node.attr in PREBUILT_NAMES:
            found.append(f"{node.lineno}: .{node.attr}")
    return found


@pytest.mark.parametrize(
    "planted",
    [
        "from langgraph.prebuilt import create_react_agent",
        "from langgraph.prebuilt.tool_node import ToolNode",
        "import langgraph.prebuilt",
        "import langgraph\nagent = langgraph.prebuilt.create_react_agent(model, tools)",
    ],
)
def test_the_scan_finds_a_planted_prebuilt_agent(planted: str) -> None:
    assert prebuilt_uses(planted)


def python_files() -> list[Path]:
    return sorted(path for directory in SCANNED for path in (REPO_ROOT / directory).rglob("*.py"))


def test_the_scan_reaches_every_part_of_the_codebase() -> None:
    # A scan that silently found no files would pass forever.
    scanned = {path.relative_to(REPO_ROOT).parts[0] for path in python_files()}
    assert {"src", "tests"} <= scanned
    assert REPO_ROOT / "src" / "scout" / "graph" / "build.py" in python_files()


def test_nothing_in_the_codebase_uses_a_prebuilt_agent_helper() -> None:
    offenders = {
        str(path.relative_to(REPO_ROOT)): uses
        for path in python_files()
        if (uses := prebuilt_uses(path.read_text(encoding="utf-8")))
    }

    assert offenders == {}, "the agent loop is written out by hand; no prebuilt helper"
