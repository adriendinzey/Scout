"""Both graphs' wiring, run end to end with every node's dependencies faked.

Parse and the agent talk to a scripted `FakeBackend`, and the tools to a stand-in
that answers from canned rows, so each compiled graph runs whole with no network
and no database. What is under test is the wiring: that the nodes are the ones
named, joined as drawn; that what Parse produced is exactly what gets searched;
that every failure leaves the graph as itself rather than as a run with no
candidates; that a graph which does not end is an error; and that the pictures in
`docs/ARCHITECTURE.md` are the graphs that run.

What each mode does with a request is `test_agent_loop.py`'s and
`test_fixed_mode.py`'s.
"""

from __future__ import annotations

import ast
import dataclasses
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_args

import psycopg
import pytest

from scout.config import SearchMode, Settings
from scout.data.embed import EmbeddingError
from scout.graph import build
from scout.graph.build import (
    AGENT,
    ANSWER,
    CHECK,
    PARSE,
    RETRIEVE,
    build_graph,
    mermaid,
    open_services,
    recursion_limit,
    run_query,
)
from scout.graph.fixed import without_relaxing
from scout.graph.parse import MAX_ATTEMPTS, Grounding, GroundingError, ParseError
from scout.graph.state import RunawayGraphError, RunResult, Services
from scout.graph.trace import LookupNames, render_trace
from scout.llm.backend import LlmApiError, LlmRefusalError
from scout.llm.fake_backend import (
    FakeBackend,
    FakeTurn,
    error_turn,
    json_turn,
    refusal_turn,
    text_turn,
    tool_use_turn,
)
from scout.llm.pricing import Usage
from scout.llm.usage import UsageAccumulator
from scout.retrieval.filters import Filters
from scout.retrieval.search import Candidate, RetrievalError, SearchResult
from scout.tools import TOOLS
from tests.unit.tool_fakes import VOCABULARY, FakeListings, answer_turn, candidate

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"
ARCHITECTURE = REPO_ROOT / "docs" / "ARCHITECTURE.md"
#: Every directory of Python the repository ships or runs: the package, its
#: tests, and the operator scripts and evaluation harness as they grow.
SCANNED = ("src", "tests", "scripts", "eval")

MODES: tuple[SearchMode, ...] = get_args(SearchMode)
GROUNDING = VOCABULARY
SETTINGS = Settings(  # type: ignore[call-arg]
    _env_file=None,
    **{name: field.default for name, field in Settings.model_fields.items() if name.islower()}
    | {"model_parse": "claude-haiku-5-5", "model_agent": "claude-haiku-5-5"},
)

QUERY = "quiet flat for two in Hackney or Islington under 150 a night"
PARSE_BODY = {
    "neighbourhoods": ["Islington", "Hackney"],
    "max_price": 150,
    "min_accommodates": 2,
    "semantic_query": "quiet flat",
    "unsupported_constraints": [],
}
PARSED_FILTERS = Filters(neighbourhood_ids=(1, 2), max_price=150, min_accommodates=2)
#: Those filters as the agent passes them on.
ASKED = {"neighbourhoods": ["Hackney", "Islington"], "max_price": 150, "min_accommodates": 2}
CLOSING = "I searched for a quiet flat and changed nothing."


class InTurn(FakeListings):
    """Answers each search with the next canned list, and keeps to the last one after that."""

    def __init__(self, *found: Sequence[Candidate], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.found = found

    def search(self, *args: Any, **kwargs: Any) -> SearchResult:
        self.search_candidates = tuple(self.found[min(len(self.searches), len(self.found) - 1)])
        return super().search(*args, **kwargs)


def rows(number: int, start: int = 1) -> list[Candidate]:
    return [candidate(i, 0.1 * i) for i in range(start, start + number)]


def parse_turn() -> FakeTurn:
    return json_turn(PARSE_BODY, usage=Usage(input_tokens=900, output_tokens=60))


def agent_turns() -> tuple[FakeTurn, ...]:
    """The shortest agent run that finds anything: one search, and a closing word."""
    return (
        tool_use_turn("search_listings", {**ASKED, "semantic_query": "quiet flat"}),
        text_turn(CLOSING),
    )


def turns_for(mode: SearchMode) -> tuple[FakeTurn, ...]:
    """Every model turn a run in ``mode`` takes on a request that finds enough at once."""
    return (parse_turn(), *(agent_turns() if mode == "agent" else ()), answer_turn())


def services(
    backend: FakeBackend, listings: FakeListings, mode: SearchMode = "agent", **settings: Any
) -> Services:
    return Services(
        settings=SETTINGS.model_copy(update={"mode": mode, **settings}),
        backend=backend,
        grounding=GROUNDING,
        retriever=listings,
    )


def run(
    mode: SearchMode,
    backend: FakeBackend | None = None,
    listings: FakeListings | None = None,
    query: str = QUERY,
    **settings: Any,
) -> RunResult:
    backend = backend if backend is not None else FakeBackend(turns_for(mode))
    listings = listings if listings is not None else FakeListings(search_candidates=rows(5))
    return run_query(query, services(backend, listings, mode, **settings))


# --- The shapes ---------------------------------------------------------------


def edges(mode: SearchMode) -> set[tuple[str, str, str | None]]:
    """Each edge of a mode's graph, with the choice that takes it if it is one.

    LangGraph leaves a choice unnamed when it is named after the node it leads to.
    """
    drawn = build_graph(mode).get_graph()
    return {(e.source, e.target, str(e.data) if e.conditional else None) for e in drawn.edges}


def test_the_agent_graph_is_parse_then_the_agent_then_the_answer() -> None:
    assert edges("agent") == {
        ("__start__", PARSE, None),
        (PARSE, AGENT, None),
        (AGENT, ANSWER, None),
        (ANSWER, "__end__", None),
    }


def test_the_fixed_graph_searches_checks_and_goes_round_again_or_ends() -> None:
    assert edges("fixed") == {
        ("__start__", PARSE, None),
        (PARSE, RETRIEVE, None),
        (RETRIEVE, CHECK, None),
        (CHECK, RETRIEVE, "relax"),
        (CHECK, ANSWER, "None"),
        (ANSWER, "__end__", None),
    }


def test_node_names_are_the_ones_the_diagram_and_the_store_will_use() -> None:
    assert (PARSE, AGENT, RETRIEVE, CHECK) == ("parse", "agent", "retrieve", "check")
    assert ANSWER == "answer"


# --- The pictures of them ------------------------------------------------------


def documented_diagram(mode: SearchMode) -> str:
    """The diagram under the marker naming the command that prints it."""
    marker = f"<!-- Printed by `scout graph --mermaid --mode {mode}`. Do not edit by hand. -->"
    block = re.search(
        rf"{re.escape(marker)}\n+```mermaid\n(.*?)\n```", ARCHITECTURE.read_text("utf-8"), re.DOTALL
    )
    assert block, f"docs/ARCHITECTURE.md has no diagram under: {marker}"
    return block.group(1)


@pytest.mark.parametrize("mode", MODES)
def test_the_documented_diagram_is_the_graph_that_runs(mode: SearchMode) -> None:
    assert documented_diagram(mode) == mermaid(mode), (
        f"the graph has changed: paste the output of `scout graph --mermaid --mode {mode}` "
        f"into docs/ARCHITECTURE.md"
    )


@pytest.mark.parametrize("mode", MODES)
def test_a_diagram_names_every_node_of_its_graph(mode: SearchMode) -> None:
    drawn = mermaid(mode)

    assert drawn.startswith("graph TD;")
    for node in build_graph(mode).get_graph().nodes:
        assert node in drawn


def test_the_sketch_of_the_agent_s_loop_names_every_tool() -> None:
    """It is drawn by hand, because the loop is code inside one node and not edges."""
    sketch = README.read_text("utf-8").split("flowchart LR", 1)[1].split("```", 1)[0]

    for tool in TOOLS:
        assert tool.name in sketch


# --- A run ---------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_the_first_search_is_for_exactly_what_parse_produced(mode: SearchMode) -> None:
    backend = FakeBackend(turns_for(mode))
    listings = FakeListings(search_candidates=rows(5))

    result = run(mode, backend, listings)

    ((filters, semantic_query, _),) = listings.searches
    assert (filters, semantic_query) == (PARSED_FILTERS, "quiet flat")
    assert result.parsed.filters == PARSED_FILTERS
    assert result.parsed.semantic_query == "quiet flat"
    assert backend.pending == 0


def test_an_agent_run_is_recorded_whole() -> None:
    result = run("agent")

    assert (result.query, result.mode, result.stop_reason) == (QUERY, "agent", "finished")
    assert [c.id for c in result.candidates] == [1, 2, 3, 4, 5]
    assert [attempt.rows for attempt in result.attempts] == [5]
    assert [call.name for call in result.tool_calls] == ["search_listings"]
    assert result.explanation == CLOSING
    assert result.unmet_filters == result.relaxations == ()
    assert [call.label for call in result.usage.calls] == ["parse", "agent", "agent", "answer"]
    assert [item.listing.candidate.id for item in result.answer.recommendations] == [1]
    assert result.answer_times.write_ms is not None
    assert result.usage.calls[0].usage == Usage(input_tokens=900, output_tokens=60)
    assert result.usage.total_cost_usd > 0
    assert 0 <= result.parse_ms <= result.elapsed_ms


def test_a_fixed_run_is_recorded_whole_and_calls_the_model_only_to_parse_and_answer() -> None:
    # Two listings, then five once the first filter in line has been loosened.
    listings = InTurn(rows(2), rows(5, start=3), reads=[[(2,)], [(5,)], [(3,)]])

    result = run("fixed", FakeBackend(turns_for("fixed")), listings)

    assert (result.query, result.mode, result.stop_reason) == (QUERY, "fixed", "finished")
    assert [c.id for c in result.candidates] == [1, 2, 3, 4, 5, 6, 7]
    assert [attempt.rows for attempt in result.attempts] == [2, 5]
    assert [call.name for call in result.tool_calls] == [
        "search_listings",
        "count_matches",
        "count_matches",
        "count_matches",
        "search_listings",
    ]
    (step,) = result.relaxations
    assert result.attempts[1].filters == step.filters
    assert result.relaxations_searched == 1
    assert result.unmet_filters == ("max_price",)
    assert result.explanation is not None and "raised max_price" in result.explanation
    assert [call.label for call in result.usage.calls] == ["parse", "answer"]


@pytest.mark.parametrize(("threshold", "searches"), [(2, 1), (3, 2)])
def test_what_counts_as_enough_is_the_setting_the_run_was_given(
    threshold: int, searches: int
) -> None:
    """Two listings are enough or thin by the setting, and the run says which it was."""
    counts: list[Any] = [[(2,)], [(5,)], [(3,)]] if searches > 1 else []
    listings = InTurn(rows(2), rows(5, start=3), reads=counts)

    result = run(
        "fixed", FakeBackend(turns_for("fixed")), listings, thin_result_threshold=threshold
    )

    assert len(result.attempts) == searches
    assert result.thin_threshold == threshold
    names = LookupNames.from_grounding(GROUNDING)
    assert f"found enough, meaning {threshold} or more (finished)" in render_trace(result, names)


def test_no_relax_is_one_search_and_nothing_loosened() -> None:
    """The control: what `scout ask` did before either mode existed."""
    shared = services(FakeBackend([parse_turn()]), FakeListings(), "fixed")
    control = dataclasses.replace(shared, settings=without_relaxing(shared.settings))

    result = run_query(QUERY, control)

    assert [call.name for call in result.tool_calls] == ["search_listings"]
    assert result.relaxations == ()
    assert result.stop_reason == "search_budget"


@pytest.mark.parametrize("mode", MODES)
def test_every_search_among_the_tool_calls_has_its_attempt(mode: SearchMode) -> None:
    """The trace shows each search's record beside its call, pairing them in order."""
    searching = [
        tool_use_turn("search_listings", {"semantic_query": "a", "neighbourhoods": ["Oz"]}),
        tool_use_turn("search_listings", {**ASKED, "semantic_query": "a"}),
        tool_use_turn("search_listings", {**ASKED, "semantic_query": "a"}),
        tool_use_turn("search_listings", {**ASKED, "semantic_query": "b"}),
        text_turn(CLOSING),
    ]
    backend = FakeBackend([parse_turn(), *(searching if mode == "agent" else []), answer_turn()])

    result = run(mode, backend, FakeListings(search_candidates=rows(1), count=1))

    ran = [
        call
        for call in result.tool_calls
        if call.name == "search_listings" and call.error is None and not call.repeated
    ]
    assert [call.result and call.result["returned"] for call in ran] == [
        attempt.rows for attempt in result.attempts
    ]
    assert [call.arguments and call.arguments["semantic_query"] for call in ran] == [
        attempt.semantic_query for attempt in result.attempts
    ]
    assert len(ran) > 1


@pytest.mark.parametrize("mode", MODES)
def test_no_candidates_is_a_completed_run_not_an_error(mode: SearchMode) -> None:
    counts: list[Any] = [[(0,)] for _ in range(20)]

    result = run(mode, listings=FakeListings(reads=counts))

    assert result.candidates == ()
    assert result.attempts and all(attempt.rows == 0 for attempt in result.attempts)
    assert result.unmet_filters[:2] == ("neighbourhoods", "max_price")


def test_a_retried_parse_is_searched_with_the_corrected_filters() -> None:
    backend = FakeBackend(
        [
            json_turn({**PARSE_BODY, "min_rating": 7}),
            json_turn({**PARSE_BODY, "min_rating": 4.5}),
            answer_turn(),
        ]
    )
    listings = FakeListings(search_candidates=rows(5))

    result = run("fixed", backend, listings)

    assert listings.searches[0][0].min_rating == 4.5
    assert len(result.parsed.attempts) == 2
    assert [call.label for call in result.usage.calls] == ["parse", "parse", "answer"]


def test_one_set_of_services_serves_every_mode_without_runs_sharing_their_records() -> None:
    """How the evaluation harness runs: each query in both modes, on one pool."""
    backend = FakeBackend([*turns_for("agent"), *turns_for("fixed"), *turns_for("agent")])
    shared = services(backend, FakeListings(search_candidates=rows(5)))
    fixed = dataclasses.replace(
        shared, settings=shared.settings.model_copy(update={"mode": "fixed"})
    )

    first = run_query(QUERY, shared)
    second = run_query("another query", fixed)
    third = run_query(QUERY, shared)

    assert [result.mode for result in (first, second, third)] == ["agent", "fixed", "agent"]
    assert second.query == "another query"
    assert backend.pending == 0
    # Lists accumulate within a run, and must not carry over between runs.
    for result in (first, second, third):
        assert len(result.attempts) == len(result.tool_calls) == 1
    # Each run is priced into its own accumulator: a shared one would report,
    # and hold to the per-query ceiling, every query before it as well.
    assert [result.usage.call_count for result in (first, second, third)] == [4, 2, 4]


def test_a_caller_may_hold_the_accumulator_but_only_a_fresh_one() -> None:
    usage = UsageAccumulator()
    listings = FakeListings(search_candidates=rows(5))

    backend = FakeBackend(turns_for("fixed"))

    result = run_query(QUERY, services(backend, listings, "fixed"), usage=usage)

    assert result.usage is usage
    with pytest.raises(ValueError, match="fresh usage accumulator"):
        run_query(QUERY, services(FakeBackend(), listings), usage=usage)


# --- A run that does not end ------------------------------------------------------


@pytest.mark.parametrize("relaxations", [0, 1, 3, 40])
def test_the_step_limit_is_exactly_what_the_longest_fixed_run_needs(
    monkeypatch: pytest.MonkeyPatch, relaxations: int
) -> None:
    """Price and minimum nights take turns rising, so only the setting ends this run."""
    endless = {"max_price": 40, "max_minimum_nights": 1}
    body = {"semantic_query": "a flat", "unsupported_constraints": [], **endless}

    def longest_run() -> RunResult:
        counts: list[Any] = [[(0,)] for _ in range(3 * relaxations + 3)]
        return run(
            "fixed",
            FakeBackend([json_turn(body)]),
            FakeListings(reads=counts),
            max_relaxations=relaxations,
        )

    result = longest_run()
    assert len(result.attempts) == relaxations + 1
    assert result.stop_reason == "search_budget"

    exact = recursion_limit(
        SETTINGS.model_copy(update={"mode": "fixed", "max_relaxations": relaxations})
    )
    monkeypatch.setattr(build, "recursion_limit", lambda settings: exact - 1)
    with pytest.raises(RunawayGraphError):
        longest_run()


def test_the_step_limit_is_exactly_what_an_agent_run_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The agent's calls are inside one node, so however many it makes, the steps are the same."""
    assert run("agent").stop_reason == "finished"

    exact = recursion_limit(SETTINGS)
    assert recursion_limit(SETTINGS.model_copy(update={"max_tool_calls": 500})) == exact
    monkeypatch.setattr(build, "recursion_limit", lambda settings: exact - 1)
    with pytest.raises(RunawayGraphError):
        run("agent")


def test_a_graph_that_never_ends_is_an_error_and_not_a_short_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As it would be if an edge were wired wrongly: round again, whatever `check` decided."""
    monkeypatch.setattr(build, "next_step", lambda state: "relax")
    monkeypatch.setattr(build, "_compiled", build_graph)
    listings = FakeListings(search_candidates=rows(5))

    with pytest.raises(RunawayGraphError, match="the fixed graph was still going after 10 steps"):
        run("fixed", FakeBackend([parse_turn()]), listings)
    # One search past what its settings allow, not the thousands LangGraph would by default.
    assert len(listings.searches) == SETTINGS.max_relaxations + 2


# --- Failures leave the graph as themselves ------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_a_parse_that_never_validates_raises_and_nothing_is_searched(mode: SearchMode) -> None:
    invalid = {**PARSE_BODY, "min_rating": 7}
    backend = FakeBackend([json_turn(invalid) for _ in range(MAX_ATTEMPTS)])
    listings = FakeListings()

    with pytest.raises(ParseError):
        run(mode, backend, listings)
    assert not listings.touched


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "turn",
    [
        error_turn(LlmApiError("overloaded", retryable=True, status_code=529)),
        refusal_turn(),
    ],
    ids=["api-error", "refusal"],
)
def test_a_failed_parse_call_raises_and_nothing_is_searched(
    turn: FakeTurn, mode: SearchMode
) -> None:
    listings = FakeListings()

    with pytest.raises((LlmApiError, LlmRefusalError)):
        run(mode, FakeBackend([turn]), listings)
    assert not listings.touched


def test_a_failed_agent_call_raises_with_what_was_spent_still_on_the_meter() -> None:
    usage = UsageAccumulator()
    backend = FakeBackend([parse_turn(), error_turn(LlmApiError("overloaded", retryable=True))])

    with pytest.raises(LlmApiError, match="overloaded"):
        run_query(QUERY, services(backend, FakeListings()), usage=usage)
    assert [call.label for call in usage.calls] == ["parse"]


@pytest.mark.parametrize("mode", MODES)
def test_a_search_that_cannot_run_raises_rather_than_returning_no_candidates(
    mode: SearchMode,
) -> None:
    listings = FakeListings(
        search_error=RetrievalError("the search failed before the first branch")
    )

    with pytest.raises(RetrievalError, match="before the first branch"):
        run(mode, listings=listings)


@pytest.mark.parametrize("mode", MODES)
def test_a_blank_query_is_refused_before_any_call(mode: SearchMode) -> None:
    backend = FakeBackend()

    with pytest.raises(ValueError, match="empty"):
        run(mode, backend, query="   ")
    assert backend.calls == []


# --- Building the services -----------------------------------------------------


class Recorder:
    """Stands in for each step `open_services` takes, in the order it takes them."""

    def __init__(self, fail_at: str | None = None) -> None:
        self.fail_at = fail_at
        self.close_error: Exception | None = None
        self.steps: list[str] = []
        self.searcher = FakeListings(search_candidates=rows(5))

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

    def from_pool(self, pool: object, encoder: object, *, settings: Settings) -> FakeListings:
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
    backend = FakeBackend(turns_for("agent"))

    with open_services(SETTINGS, backend) as opened:
        result = run_query(QUERY, opened)

    assert len(result.candidates) == 5
    assert "closing the connection pool failed: server closed the connection" in caplog.text


def test_a_pool_that_fails_to_close_does_not_replace_the_runs_own_failure(
    recorder: Recorder,
) -> None:
    recorder.close_error = psycopg.OperationalError("server closed the connection")
    invalid = json_turn({**PARSE_BODY, "min_rating": 7})
    backend = FakeBackend([invalid for _ in range(MAX_ATTEMPTS)])

    with pytest.raises(ParseError), open_services(SETTINGS, backend) as opened:
        run_query(QUERY, opened)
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
