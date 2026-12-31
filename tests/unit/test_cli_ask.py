"""`scout ask` from the outside: what it prints, and what it exits with.

A CLI that prints an error and exits 0 breaks every script that wraps it, so
each way a run can fail is asserted to exit non-zero with its reason on stderr
and nothing on stdout -- `--json | jq` must see no output rather than half of
one. The services are replaced by stand-ins (a scripted backend, canned
listings), so the command runs end to end, in either mode, with no database, no
encoder and no network.
"""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import os
import re
import subprocess
import sys
import threading
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Literal, NoReturn

import psycopg
import pytest
import typer
from psycopg_pool import PoolTimeout
from typer.testing import CliRunner, Result

from scout import cli
from scout.config import Settings
from scout.data.embed import EmbeddingError
from scout.graph import build
from scout.graph.parse import MAX_ATTEMPTS, GroundingError
from scout.graph.state import Services
from scout.graph.trace import REDACTED_EXPLANATION, SCHEMA_VERSION
from scout.llm import build_backend as real_build_backend
from scout.llm.backend import (
    LlmApiError,
    LlmBackend,
    LlmRequest,
    LlmResponse,
    LlmTimeoutError,
)
from scout.llm.fake_backend import (
    FakeBackend,
    FakeTurn,
    error_turn,
    json_turn,
    text_turn,
    tool_use_turn,
)
from scout.retrieval.search import RetrievalError, SearchResult
from tests.unit.tool_fakes import VOCABULARY, FakeListings, answer_turn, candidate

REAL_BACKEND = Settings(  # type: ignore[call-arg]
    _env_file=None, llm_backend="anthropic", anthropic_api_key="sk-test-not-a-real-key"
)
QUERY = "quiet flat in Hackney under 150"
PARSE_BODY = {
    "neighbourhoods": ["Hackney"],
    "max_price": 150,
    "semantic_query": "quiet flat",
    "unsupported_constraints": [],
}

CLOSING = "I searched Hackney up to £150 and changed nothing."

#: Parse, one search, the agent's closing words and the answer: the shortest whole agent run.
AGENT_RUN: tuple[FakeTurn, ...] = (
    json_turn(PARSE_BODY),
    tool_use_turn(
        "search_listings",
        {"neighbourhoods": ["Hackney"], "max_price": 150, "semantic_query": "quiet flat"},
    ),
    text_turn(CLOSING),
    answer_turn(),
)
#: And in fixed mode, which asks the model for nothing in between.
FIXED_RUN: tuple[FakeTurn, ...] = (json_turn(PARSE_BODY), answer_turn())

TIMED_OUT = error_turn(LlmTimeoutError("no answer in 30 s"))

runner = CliRunner()


def listings(
    rows: int = 2, error: Exception | None = None, counts: int | None = None
) -> FakeListings:
    """What every search returns, or raises, and what every count comes to."""
    return FakeListings(
        search_candidates=[candidate(i) for i in range(1, rows + 1)],
        search_error=error,
        count=counts,
    )


class Stage:
    """What the patched command did: whether the services opened, and with what."""

    def __init__(self) -> None:
        self.opened = False
        self.closed = False


def install(
    monkeypatch: pytest.MonkeyPatch,
    *,
    settings: Settings = REAL_BACKEND,
    turns: tuple[FakeTurn, ...] = AGENT_RUN,
    searcher: FakeListings | None = None,
    open_error: Exception | None = None,
    backend: LlmBackend | None = None,
) -> Stage:
    """Point `scout ask` at stand-ins for the settings, the backend and the services."""
    stage = Stage()
    chosen: LlmBackend = backend if backend is not None else FakeBackend(turns)

    @contextmanager
    def open_services(settings: Settings, backend: LlmBackend) -> Iterator[Services]:
        stage.opened = True
        if open_error is not None:
            raise open_error
        try:
            yield Services(
                settings=settings,
                backend=backend,
                grounding=VOCABULARY,
                retriever=searcher or listings(),
            )
        finally:
            stage.closed = True

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "build_backend", lambda _settings: chosen)
    monkeypatch.setattr(build, "open_services", open_services)
    return stage


def ask(*args: str) -> Result:
    return runner.invoke(cli.app, ["ask", *args])


def configured(**settings: Any) -> Settings:
    """The settings a real run needs, with ``settings`` on top."""
    return REAL_BACKEND.model_copy(update=settings)


# --- A run that completes ---------------------------------------------------------


def test_a_completed_run_prints_the_trace_and_exits_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = install(monkeypatch)

    result = ask(QUERY)

    assert result.exit_code == 0, result.output
    assert "Parsed:      neighbourhoods=[Hackney], max_price=£150" in result.stdout
    assert " 1  search_listings  as asked" in result.stdout
    assert "Listing 1" in result.stdout
    assert "Startup:" in result.stdout.splitlines()[-1]
    assert result.stderr == ""
    assert stage.closed


# --- Which mode runs ----------------------------------------------------------------


def test_by_default_the_agent_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings.model_fields["mode"].default == "agent"
    install(monkeypatch)

    result = ask(QUERY)

    assert "Mode:        agent" in result.stdout
    assert f"Agent says:  {CLOSING}" in result.stdout
    assert "2 by the agent" in result.stdout


def test_mode_fixed_runs_the_baseline_and_calls_the_model_only_to_parse_and_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch, turns=FIXED_RUN, searcher=listings(counts=9))

    result = ask(QUERY, "--mode", "fixed")

    assert result.exit_code == 0, result.output
    assert "Mode:        fixed" in result.stdout
    assert "count_matches" in result.stdout
    assert "for 2 model calls: 1 to parse ($0.00002), 1 for the answer" in result.stdout


@pytest.mark.parametrize(
    ("configured_mode", "flags", "ran"),
    [
        ("fixed", (), "fixed"),
        ("fixed", ("--mode", "agent"), "agent"),
        ("agent", ("--mode", "fixed"), "fixed"),
    ],
)
def test_the_setting_chooses_the_mode_and_the_flag_overrides_it(
    monkeypatch: pytest.MonkeyPatch,
    configured_mode: Literal["agent", "fixed"],
    flags: tuple[str, ...],
    ran: str,
) -> None:
    install(
        monkeypatch,
        settings=configured(mode=configured_mode),
        turns=AGENT_RUN if ran == "agent" else FIXED_RUN,
        searcher=listings(rows=5),
    )

    result = ask(QUERY, "--json", *flags)

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["mode"] == ran


@pytest.mark.parametrize("flags", [("--mode", "fixed"), ()], ids=["flag", "setting"])
def test_no_relax_searches_once_and_loosens_nothing(
    monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...]
) -> None:
    found = listings()
    install(
        monkeypatch,
        settings=configured(mode="agent" if flags else "fixed"),
        turns=FIXED_RUN,
        searcher=found,
    )

    result = ask(QUERY, "--no-relax", *flags)

    assert result.exit_code == 0, result.output
    assert len(found.searches) == 1
    assert "count_matches" not in result.stdout
    assert "loosening filters was turned off (search_budget)" in result.stdout


def test_json_prints_exactly_one_document_on_stdout(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)

    result = ask(QUERY, "--json")

    assert result.exit_code == 0, result.output
    document = json.loads(result.stdout)
    assert document["schema_version"] == SCHEMA_VERSION
    assert document["query"] == QUERY
    assert document["parse"]["filters"]["neighbourhoods"] == ["Hackney"]
    assert [c["id"] for c in document["candidates"]] == [1, 2]


def test_json_keeps_the_pound_sign_and_accents_readable(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)

    result = ask("café near the canal under £150", "--json")

    assert "café near the canal under £150" in result.stdout


def test_redact_leaves_listing_names_and_ids_out_of_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch)

    result = ask(QUERY, "--json", "--redact")

    assert result.exit_code == 0, result.output
    document = json.loads(result.stdout)
    assert document["redacted"] is True
    assert "Listing " not in result.stdout
    for found in document["candidates"]:
        assert not {"name", "id", "source_listing_id"} & set(found)
        assert found["price_gbp"] == 120.0


def test_redact_leaves_listing_names_out_of_the_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)

    result = ask(QUERY, "--redact")

    assert result.exit_code == 0, result.output
    assert "Listing " not in result.stdout
    assert result.stdout.count("(name removed)") == 3, "one recommended, and both found"
    assert "Parsed:" in result.stdout


@pytest.mark.parametrize("flags", [(), ("--json",)], ids=["trace", "json"])
@pytest.mark.parametrize("mode", ["agent", "fixed"])
def test_redact_leaves_the_closing_explanation_out_in_both_modes(
    monkeypatch: pytest.MonkeyPatch, mode: str, flags: tuple[str, ...]
) -> None:
    """The agent has read listing titles by then. The fixed path's goes too, for one rule."""
    quoting = text_turn("Sarah's cosy flat is the best of them.")
    turns = (*AGENT_RUN[:-2], quoting, answer_turn()) if mode == "agent" else FIXED_RUN
    install(monkeypatch, turns=turns, searcher=listings(rows=5))

    result = ask(QUERY, "--mode", mode, "--redact", *flags)

    assert result.exit_code == 0, result.output
    assert "Sarah" not in result.stdout
    assert "Found 5 listings" not in result.stdout
    if flags:
        assert "explanation" not in json.loads(result.stdout)
    else:
        assert REDACTED_EXPLANATION in result.stdout


def test_without_redact_the_json_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)

    result = ask(QUERY, "--json")

    assert json.loads(result.stdout)["redacted"] is False


def test_no_match_is_a_completed_run(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, searcher=listings(rows=0))

    result = ask(QUERY)

    assert result.exit_code == 0, result.output
    assert "none: every searchable listing was checked, and none matches" in result.stdout


# --- Refused before anything loads ------------------------------------------------


def test_a_flag_whose_milestone_has_not_landed_exits_two(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = install(monkeypatch)

    result = ask(QUERY, "--trace")

    assert result.exit_code == 2
    assert "lands in M3.5" in result.stderr
    assert result.stdout == ""
    assert not stage.opened


@pytest.mark.parametrize(
    ("configured_mode", "flags", "source"),
    [
        ("agent", ("--no-relax",), "(from SCOUT_MODE, whose default is agent)"),
        ("agent", ("--no-relax", "--mode", "agent"), "(from --mode)"),
        ("fixed", ("--no-relax", "--mode", "agent"), "(from --mode)"),
    ],
)
def test_no_relax_is_refused_in_agent_mode_before_anything_loads(
    monkeypatch: pytest.MonkeyPatch,
    configured_mode: Literal["agent", "fixed"],
    flags: tuple[str, ...],
    source: str,
) -> None:
    """The agent has no rules to turn off. Ignoring the flag would run something else."""
    backend = FakeBackend(AGENT_RUN)
    stage = install(monkeypatch, settings=configured(mode=configured_mode), backend=backend)

    result = ask(QUERY, *flags)

    assert result.exit_code == 2
    assert f"--no-relax is for fixed mode only, and this run is in agent mode {source}" in (
        result.stderr
    )
    assert "add --mode fixed" in result.stderr
    assert result.stdout == ""
    assert not stage.opened
    assert backend.calls == []


def test_a_mode_that_does_not_exist_is_refused_with_the_ones_that_do(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = install(monkeypatch)

    result = ask(QUERY, "--mode", "clever")

    assert result.exit_code == 2
    assert "'agent'" in result.stderr and "'fixed'" in result.stderr
    assert not stage.opened


def test_so_is_one_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = install(monkeypatch)
    monkeypatch.setenv("SCOUT_MODE", "clever")
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))  # type: ignore[call-arg]

    result = ask(QUERY)

    assert result.exit_code == 2
    assert "SCOUT_MODE: Input should be 'agent' or 'fixed'" in result.stderr
    assert not stage.opened


def test_a_blank_query_exits_two(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = install(monkeypatch)

    result = ask("   ")

    assert result.exit_code == 2
    assert "the query is empty" in result.stderr
    assert not stage.opened


def test_the_fake_backend_is_refused_before_the_encoder_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = install(monkeypatch, settings=Settings(_env_file=None, llm_backend="fake"))  # type: ignore[call-arg]

    result = ask(QUERY)

    assert result.exit_code == 1
    assert "SCOUT_LLM_BACKEND is `fake`" in result.stderr
    assert "SCOUT_LLM_BACKEND=anthropic" in result.stderr
    assert result.stdout == ""
    assert not stage.opened


@pytest.mark.parametrize(
    ("flags", "said", "unsaid"),
    [
        (
            (),
            "up to 11 more as the agent searches, and one to write the answer. After parsing, none",
            "",
        ),
        (
            ("--mode", "fixed"),
            "first answer is rejected), and one more to write the answer",
            "agent",
        ),
    ],
)
def test_whoever_turns_the_real_backend_on_is_told_what_a_query_can_cost(
    monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...], said: str, unsaid: str
) -> None:
    install(monkeypatch, settings=Settings(_env_file=None, llm_backend="fake"))  # type: ignore[call-arg]

    told = ask(QUERY, *flags).stderr

    assert said in told
    assert ("$0.10 (SCOUT_MAX_QUERY_COST_USD)" in told) is (not flags)
    assert not unsaid or unsaid not in told.splitlines()[-1]


def test_a_limit_under_a_cent_is_not_shown_as_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = Settings(_env_file=None, llm_backend="fake", max_query_cost_usd=0.004)  # type: ignore[call-arg]
    install(monkeypatch, settings=fake)

    assert "once the query has cost $0.004 (SCOUT_MAX_QUERY_COST_USD)" in ask(QUERY).stderr

    monkeypatch.setattr(cli, "_check_database", lambda settings: True)
    assert (
        "4 searches, $0.004, 60s, the last 20s of it kept"
        in runner.invoke(cli.app, ["doctor"]).stdout
    )


@pytest.mark.parametrize(
    ("chosen", "says"),
    [
        ({}, "every_listing (compares each that matches, returns at most 100)"),
        ({"search_method": "brindle_index"}, "brindle_index (ef_search 100, at most 100 listings)"),
    ],
)
def test_doctor_names_the_search_method_and_an_index_only_if_it_is_searched(
    monkeypatch: pytest.MonkeyPatch, chosen: dict[str, Any], says: str
) -> None:
    install(monkeypatch, settings=Settings(_env_file=None, **chosen))
    monkeypatch.setattr(cli, "_check_database", lambda settings: True)

    told = runner.invoke(cli.app, ["doctor"]).stdout

    assert f"search method  : {says}" in told
    assert ("ef_search" in told) is bool(chosen)


def test_the_help_states_the_limits_the_settings_default_to() -> None:
    """The help is written by hand, so nothing but this ties its numbers to the code."""
    # In CI it comes in colour, with the codes between its lines.
    told = " ".join(re.sub(r"\x1b\[[\d;]*m", "", ask("--help").stdout).split())
    default = {name: field.default for name, field in Settings.model_fields.items()}

    assert f"makes up to {default['max_tool_calls'] + 1} more" in told
    assert f"has cost ${default['max_query_cost_usd']:.2f} (SCOUT_MAX_QUERY_COST_USD)" in told


def test_a_missing_api_key_is_refused_before_the_encoder_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage = install(monkeypatch)
    no_key = Settings(_env_file=None, llm_backend="anthropic", anthropic_api_key=None)  # type: ignore[call-arg]
    monkeypatch.setattr(cli, "get_settings", lambda: no_key)
    # The real builder, so the refusal is the one a user would actually see.
    monkeypatch.setattr(cli, "build_backend", real_build_backend)

    result = ask(QUERY)

    assert result.exit_code == 1
    assert "ANTHROPIC_API_KEY is not set" in result.stderr
    assert not stage.opened


# --- A run that cannot complete ---------------------------------------------------

OPEN_FAILURES: list[tuple[str, Exception, str]] = [
    ("grounding", GroundingError("no snapshot is loaded"), "could not read the search vocabulary"),
    ("pool", PoolTimeout("couldn't get a connection after 5.00 sec"), "database unreachable"),
    (
        "operational",
        psycopg.OperationalError("connection refused"),
        "database unreachable",
    ),
    ("encoder", EmbeddingError("needs the optional `embed` extra"), "could not load the embedding"),
    (
        "listings",
        RetrievalError("9 of 10 listings have no embedding; run `scout data embed`"),
        "the search path is not ready",
    ),
]


@pytest.mark.parametrize(
    ("error", "message"),
    [(error, message) for _, error, message in OPEN_FAILURES],
    ids=[name for name, _, _ in OPEN_FAILURES],
)
def test_a_service_that_cannot_open_exits_one_with_the_reason(
    monkeypatch: pytest.MonkeyPatch, error: Exception, message: str
) -> None:
    install(monkeypatch, open_error=error)

    result = ask(QUERY, "--json")

    assert result.exit_code == 1
    assert message in result.stderr
    assert str(error) in result.stderr

    # What to do is in the hint too, because --redact withholds the error's own words.
    withheld = ask(QUERY, "--json", "--redact").stderr
    assert str(error) not in withheld
    assert ("scout data embed" in withheld) is isinstance(error, RetrievalError)
    assert result.stdout == ""


RUN_FAILURES: list[tuple[str, Callable[[], dict[str, Any]], str]] = [
    (
        "parse-invalid-twice",
        lambda: {
            "turns": tuple(json_turn({**PARSE_BODY, "min_rating": 9}) for _ in range(MAX_ATTEMPTS))
        },
        "parse failed",
    ),
    (
        "api-error",
        lambda: {
            "turns": (error_turn(LlmApiError("overloaded", retryable=True, status_code=529)),)
        },
        "the call to Claude failed: overloaded",
    ),
    (
        "search",
        lambda: {"searcher": listings(error=RetrievalError("failed at branch 2 of 3"))},
        "search failed: failed at branch 2 of 3",
    ),
]


@pytest.mark.parametrize(
    ("setup", "message"),
    [(setup, message) for _, setup, message in RUN_FAILURES],
    ids=[name for name, _, _ in RUN_FAILURES],
)
def test_a_run_that_fails_exits_one_and_prints_no_result(
    monkeypatch: pytest.MonkeyPatch, setup: Callable[[], dict[str, Any]], message: str
) -> None:
    stage = install(monkeypatch, **setup())

    result = ask(QUERY, "--json")

    assert result.exit_code == 1
    assert message in result.stderr
    assert result.stdout == ""
    assert stage.closed, "the services must be closed on the way out of a failed run"


# --- What a failed run cost ---------------------------------------------------------


def test_a_parse_rejected_twice_reports_both_billed_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    invalid = tuple(json_turn({**PARSE_BODY, "min_rating": 9}) for _ in range(MAX_ATTEMPTS))
    install(monkeypatch, turns=invalid)

    result = ask(QUERY)

    assert result.exit_code == 1
    assert re.search(r"spent before failing: \$0\.\d{5} for 2 model calls, to parse", result.stderr)


def test_a_search_failure_reports_what_parse_and_the_agent_had_spent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch, searcher=listings(error=RetrievalError("statement timeout")))

    result = ask(QUERY)

    assert result.exit_code == 1
    assert re.search(
        r"spent before failing: \$0\.\d{5} for 2 model calls: "
        r"1 to parse \(\$0\.\d{5}\), 1 by the agent \(\$0\.\d{5}\)",
        result.stderr,
    )


@pytest.mark.parametrize(
    ("turns", "spent"),
    [
        ((TIMED_OUT,), "spent at least $0.00000 for 0 model calls"),
        ((AGENT_RUN[0], TIMED_OUT), "spent at least $0.00002 for 1 model call, to parse"),
    ],
    ids=["in Parse", "in the agent"],
)
def test_a_call_that_timed_out_makes_the_spend_a_floor(
    monkeypatch: pytest.MonkeyPatch, turns: tuple[FakeTurn, ...], spent: str
) -> None:
    """The API may have answered, and billed, after Scout stopped listening."""
    install(monkeypatch, turns=turns)

    result = ask(QUERY)

    assert result.exit_code == 1
    assert f"{spent}; the call that timed out may also have been billed" in result.stderr


def test_a_call_that_was_never_billed_reports_no_spend(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, turns=(error_turn(LlmApiError("connection reset", retryable=True)),))

    result = ask(QUERY)

    assert result.exit_code == 1
    assert "spent" not in result.stderr


@pytest.mark.parametrize("setting", ["model_parse", "model_agent", "model_answer"])
def test_a_model_with_no_rate_is_refused_before_any_call(
    monkeypatch: pytest.MonkeyPatch, setting: str
) -> None:
    """The agent would refuse one of its own accord, but only once Parse had been paid for."""
    stage = install(monkeypatch, settings=configured(**{setting: "claude-unpriced-model"}))

    result = ask(QUERY, "--json")

    assert result.exit_code == 1
    assert f"SCOUT_{setting.upper()}=claude-unpriced-model has no published rate" in result.stderr
    assert result.stdout == ""
    assert not stage.opened


def test_fixed_mode_does_not_care_what_the_agent_s_model_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(
        monkeypatch,
        settings=configured(model_agent="claude-unpriced-model"),
        searcher=listings(rows=5),
    )

    assert ask(QUERY, "--mode", "fixed").exit_code == 0


class RenamingBackend:
    """Answers as the fake does, but names a different model as the one that served it."""

    def __init__(self, served_by: str, *, from_call: int = 1) -> None:
        self.inner = FakeBackend(AGENT_RUN)
        self.served_by = served_by
        self.from_call = from_call

    def complete(self, request: LlmRequest) -> LlmResponse:
        response = self.inner.complete(request)
        if len(self.inner.calls) < self.from_call:
            return response
        return dataclasses.replace(response, model=self.served_by)


def test_a_dated_snapshot_in_the_response_is_priced(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, backend=RenamingBackend("claude-haiku-4-5-20251001"))

    result = ask(QUERY, "--json")

    assert result.exit_code == 0, result.output
    calls = json.loads(result.stdout)["usage"]["calls"]
    assert [call["label"] for call in calls] == ["parse", "agent", "agent", "answer"]
    for call in calls:
        assert call["model"] == "claude-haiku-4-5-20251001"
        assert call["cost_usd"] > 0


def test_a_served_model_with_no_rate_fails_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, backend=RenamingBackend("claude-mystery-9"))

    result = ask(QUERY, "--json")

    assert result.exit_code == 1
    assert "a call to Claude was billed but could not be priced" in result.stderr
    assert "claude-mystery-9" in result.stderr
    assert result.stdout == ""


def test_one_that_appears_mid_run_still_says_what_had_been_spent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch, backend=RenamingBackend("claude-mystery-9", from_call=2))

    result = ask(QUERY)

    assert result.exit_code == 1
    assert "for 1 model call, to parse. The call that could not be priced comes on top" in (
        result.stderr
    )


def test_an_interrupt_while_loading_says_nothing_was_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, open_error=KeyboardInterrupt())

    result = ask(QUERY)

    assert result.exit_code == 130
    assert "nothing was sent to Claude" in result.stderr
    assert "spent" not in result.stderr


def test_a_database_that_is_down_says_how_to_start_it(monkeypatch: pytest.MonkeyPatch) -> None:
    down = GroundingError("could not connect to read the parse vocabulary: connection refused")
    down.__cause__ = psycopg.OperationalError("connection refused")
    install(monkeypatch, open_error=down)

    result = ask(QUERY)

    assert result.exit_code == 1
    assert "start the database with: docker compose up -d" in result.stderr


def test_an_interrupt_mid_run_says_what_was_spent(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, searcher=listings(error=KeyboardInterrupt()))

    result = ask(QUERY)

    assert result.exit_code == 130
    assert "interrupted" in result.stderr
    assert re.search(r"spent at least \$0\.\d{5} for 2 model calls: 1 to parse", result.stderr)
    assert "a call in flight when interrupted may also have been billed" in result.stderr


def test_an_interrupt_while_the_pool_closes_still_prints_the_finished_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch)
    real_open_services = build.open_services

    @contextmanager
    def interrupted_on_close(settings: Settings, backend: LlmBackend) -> Iterator[Services]:
        with real_open_services(settings, backend) as services:
            yield services
        raise KeyboardInterrupt

    monkeypatch.setattr(build, "open_services", interrupted_on_close)

    result = ask(QUERY, "--json")

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["query"] == QUERY
    assert "interrupted while closing the connection pool; the run had finished" in result.stderr


def test_a_reader_that_stops_early_ends_the_command_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read_end, write_end = os.pipe()
    os.close(read_end)
    closed_pipe = io.TextIOWrapper(io.FileIO(write_end, mode="w"), encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", closed_pipe)

    with pytest.raises(typer.Exit) as exited:
        cli._emit("x" * 100_000)

    assert exited.value.exit_code == 141
    closed_pipe.write("the interpreter's last flush must not raise either")
    closed_pipe.flush()


def test_output_is_utf8_whatever_the_locale(monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = io.BytesIO()
    ascii_stdout = io.TextIOWrapper(buffer, encoding="ascii")
    monkeypatch.setattr(sys, "stdout", ascii_stdout)

    cli._write_utf8()
    print("£147/night · Café")
    ascii_stdout.flush()

    assert buffer.getvalue().decode("utf-8") == "£147/night · Café\n"


# --- What --redact withholds when a run fails ----------------------------------------

#: Planted in every error below, as a title or agent-written search text would be.
PLANTED_TITLE = "Sarah's cosy flat"

REDACTED_FAILURES: list[tuple[str, Callable[[], dict[str, Any]], str]] = [
    (
        "grounding",
        lambda: {"open_error": GroundingError(f"no snapshot near {PLANTED_TITLE}")},
        "could not read the search vocabulary (GroundingError",
    ),
    (
        "pool",
        lambda: {"open_error": psycopg.OperationalError(f"rejected {PLANTED_TITLE}")},
        "database unreachable (OperationalError",
    ),
    (
        "encoder",
        lambda: {"open_error": EmbeddingError(f"could not embed {PLANTED_TITLE}")},
        "could not load the embedding model (EmbeddingError",
    ),
    (
        "index",
        lambda: {"open_error": RetrievalError(f"index missing for {PLANTED_TITLE}")},
        "the search path is not ready (RetrievalError",
    ),
    (
        "parse",
        lambda: {"turns": tuple(json_turn({**PARSE_BODY, "min_rating": 9}) for _ in range(2))},
        "parse failed (ParseError",
    ),
    (
        "api",
        lambda: {
            "turns": (error_turn(LlmApiError(f"bad request: {PLANTED_TITLE}", retryable=False)),)
        },
        "the call to Claude failed (LlmApiError",
    ),
    (
        "search",
        lambda: {"searcher": listings(error=RetrievalError(f"the search for {PLANTED_TITLE!r}"))},
        "search failed (RetrievalError",
    ),
    (
        "unexpected",
        lambda: {"searcher": listings(error=ValueError(f"cannot rank {PLANTED_TITLE}"))},
        "scout ask failed unexpectedly while running the query (ValueError",
    ),
]


@pytest.mark.parametrize(
    ("setup", "message"),
    [(setup, message) for _, setup, message in REDACTED_FAILURES],
    ids=[name for name, _, _ in REDACTED_FAILURES],
)
def test_redact_withholds_every_errors_text(
    monkeypatch: pytest.MonkeyPatch, setup: Callable[[], dict[str, Any]], message: str
) -> None:
    install(monkeypatch, **setup())

    # The query carries the name too: ParseError quotes it.
    result = ask(f"somewhere like {PLANTED_TITLE}", "--json", "--redact")

    assert result.exit_code == 1
    assert message in result.stderr
    assert "details withheld under --redact, rerun without it to read them" in result.stderr
    assert "Sarah" not in result.stderr
    assert result.stdout == ""


def test_redact_withholds_the_model_a_response_named(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, backend=RenamingBackend("claude-mystery-9"))

    result = ask(QUERY, "--redact")

    assert result.exit_code == 1
    assert "could not be priced (UnknownModelError" in result.stderr
    assert "claude-mystery-9" not in result.stderr


def test_redact_still_reports_what_was_spent(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, searcher=listings(error=RetrievalError(PLANTED_TITLE)))

    result = ask(QUERY, "--redact")

    assert result.exit_code == 1
    assert "spent before failing: $0." in result.stderr


def test_without_redact_an_unexpected_error_propagates_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch, searcher=listings(error=ValueError(f"cannot rank {PLANTED_TITLE}")))

    result = ask(QUERY)

    assert result.exit_code == 1
    assert isinstance(result.exception, ValueError)
    assert PLANTED_TITLE in str(result.exception)


class LoggingListings(FakeListings):
    """Logs what it was handed, as a layer of the agent loop might."""

    def search(self, *args: Any, **kwargs: Any) -> SearchResult:
        logging.getLogger("scout.retrieval").warning("searching near %s", PLANTED_TITLE)
        return super().search(*args, **kwargs)


def test_redact_withholds_log_output_and_restores_logging_afterwards(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    install(
        monkeypatch,
        searcher=LoggingListings(search_candidates=[candidate(1)]),
        turns=AGENT_RUN * 2,
    )
    before = logging.root.manager.disable

    redacted = ask(QUERY, "--redact")
    logged_under_redact = caplog.text
    caplog.clear()
    plain = ask(QUERY)

    assert redacted.exit_code == plain.exit_code == 0
    assert PLANTED_TITLE not in logged_under_redact
    assert PLANTED_TITLE not in redacted.stderr
    assert PLANTED_TITLE in caplog.text, "without --redact the warning is logged as before"
    assert logging.root.manager.disable == before


def _raise_planted(*args: object, **kwargs: object) -> NoReturn:
    raise ValueError(f"cannot format {PLANTED_TITLE}")


@pytest.mark.parametrize(
    ("target", "flags", "step"),
    [
        ("get_settings", (), "reading the settings"),
        ("build_backend", (), "checking the configuration"),
        ("render_run", (), "printing the output"),
        ("run_to_json", ("--json",), "printing the output"),
        ("redact_for_posting", ("--json",), "printing the output"),
    ],
    ids=["settings", "backend", "trace-rendering", "json-building", "redaction-itself"],
)
def test_redact_withholds_errors_before_and_after_the_run(
    monkeypatch: pytest.MonkeyPatch, target: str, flags: tuple[str, ...], step: str
) -> None:
    install(monkeypatch)
    monkeypatch.setattr(cli, target, _raise_planted)

    result = ask(QUERY, *flags, "--redact")

    assert result.exit_code == 1
    assert f"scout ask failed unexpectedly while {step} (ValueError" in result.stderr
    assert "Sarah" not in result.stderr
    assert result.stdout == ""


def test_redact_withholds_logs_and_warnings_from_the_output_phase(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    install(monkeypatch)
    real_render = cli.render_run

    def noisy_render(*args: Any, **kwargs: Any) -> str:
        logging.getLogger("scout.graph.trace").warning("rendering %s", PLANTED_TITLE)
        warnings.warn(f"odd title {PLANTED_TITLE}", stacklevel=1)
        return real_render(*args, **kwargs)

    monkeypatch.setattr(cli, "render_run", noisy_render)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = ask(QUERY, "--redact")

    assert result.exit_code == 0, result.output
    assert PLANTED_TITLE not in caplog.text
    assert not [w for w in caught if PLANTED_TITLE in str(w.message)]
    assert "Sarah" not in result.stderr


def test_a_failure_after_a_paid_run_still_says_what_it_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch)
    monkeypatch.setattr(cli, "render_run", _raise_planted)

    result = ask(QUERY, "--redact")

    assert result.exit_code == 1
    assert "spent before failing: $0." in result.stderr


@pytest.mark.parametrize("flags", [(), ("--json",)], ids=["trace", "json"])
def test_a_paid_run_that_cannot_be_printed_says_what_it_cost_and_still_shows_the_error(
    monkeypatch: pytest.MonkeyPatch, flags: tuple[str, ...]
) -> None:
    install(monkeypatch)
    monkeypatch.setattr(cli, "run_to_json" if flags else "render_run", _raise_planted)

    result = ask(QUERY, *flags)

    assert result.exit_code == 1
    assert isinstance(result.exception, ValueError)
    assert "failed while printing the output; spent before failing: $0." in result.stderr
    assert "for 4 model calls" in result.stderr


class _Haunted:
    """Raises from `__del__`, which Python reports through `sys.unraisablehook`."""

    def __del__(self) -> None:
        raise ValueError(f"cleanup of {PLANTED_TITLE}")


def test_redact_withholds_background_and_ignored_exception_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch)
    real_render = cli.render_run

    def render_with_side_failures(*args: Any, **kwargs: Any) -> str:
        worker = threading.Thread(target=_raise_planted)
        worker.start()
        worker.join()
        quitter = threading.Thread(target=sys.exit, args=(f"quit {PLANTED_TITLE}",))
        quitter.start()
        quitter.join()
        haunted = _Haunted()
        del haunted
        return real_render(*args, **kwargs)

    monkeypatch.setattr(cli, "render_run", render_with_side_failures)
    # Sentinels, not whatever is installed now: pytest installs its own hooks
    # for the session, and comparing against those could not tell a hook this
    # command failed to restore from one an earlier test left behind.
    thread_hook, unraisable_hook = _sentinel_hook(), _sentinel_hook()
    monkeypatch.setattr(threading, "excepthook", thread_hook)
    monkeypatch.setattr(sys, "unraisablehook", unraisable_hook)

    result = ask(QUERY, "--redact")

    assert result.exit_code == 0, result.output
    assert "ValueError in a background thread (details withheld under --redact)" in result.stderr
    assert "ValueError ignored (details withheld under --redact)" in result.stderr
    # A thread ending with SystemExit is not an error, as Python's own hook agrees.
    assert "SystemExit" not in result.stderr
    assert "Sarah" not in result.stderr
    assert threading.excepthook is thread_hook
    assert sys.unraisablehook is unraisable_hook


def _sentinel_hook() -> Callable[[Any], None]:
    def hook(args: Any) -> None:
        raise AssertionError("the command's own hook should have been in place")

    return hook


def test_redact_restores_the_warnings_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)
    before = list(warnings.filters)

    result = ask(QUERY, "--redact")

    assert result.exit_code == 0, result.output
    assert warnings.filters == before


def test_redact_withholds_a_log_level_above_critical(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    install(monkeypatch)
    real_render = cli.render_run

    def shouting_render(*args: Any, **kwargs: Any) -> str:
        logging.getLogger("scout.graph.trace").log(logging.CRITICAL + 10, "%s", PLANTED_TITLE)
        return real_render(*args, **kwargs)

    monkeypatch.setattr(cli, "render_run", shouting_render)

    result = ask(QUERY, "--redact")

    assert result.exit_code == 0, result.output
    assert PLANTED_TITLE not in caplog.text


def test_redact_lets_a_deliberate_exit_through_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)

    result = ask(QUERY, "--trace", "--redact")

    assert result.exit_code == 2
    assert result.stderr.strip() == "--trace is not implemented yet (lands in M3.5)."


def test_redact_reports_a_handled_failure_once(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, searcher=listings(error=RetrievalError(PLANTED_TITLE)))

    result = ask(QUERY, "--redact")

    assert result.exit_code == 1
    assert result.stderr.count("details withheld under --redact") == 1
    assert "unexpectedly" not in result.stderr


def test_redact_does_not_turn_an_interrupt_into_a_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch)

    def interrupted(*args: Any, **kwargs: Any) -> NoReturn:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "render_run", interrupted)

    result = ask(QUERY, "--redact")

    assert result.exit_code == 130
    assert result.stderr == ""


# --- A run that does not end --------------------------------------------------------


@pytest.mark.parametrize("redact", [(), ("--redact",)], ids=["plain", "redacted"])
def test_a_graph_that_does_not_end_fails_the_command_and_prints_no_result(
    monkeypatch: pytest.MonkeyPatch, redact: tuple[str, ...]
) -> None:
    install(monkeypatch)
    monkeypatch.setattr(build, "recursion_limit", lambda settings: 1)

    result = ask(QUERY, "--json", *redact)

    assert result.exit_code == 1
    assert "the run did not end when it should have" in result.stderr
    assert ("This is a bug in Scout" in result.stderr) is (not redact)
    assert "spent before failing: $0." in result.stderr
    assert result.stdout == ""


# --- The other commands ----------------------------------------------------------------


@pytest.mark.parametrize("mode", ["agent", "fixed"])
def test_scout_graph_prints_the_compiled_graph_and_needs_nothing(
    monkeypatch: pytest.MonkeyPatch, mode: Literal["agent", "fixed"]
) -> None:
    def refuse(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("the diagram needs no settings, no database and no model")

    for needed in ("get_settings", "build_backend"):
        monkeypatch.setattr(cli, needed, refuse)
    monkeypatch.setattr(build, "open_services", refuse)

    result = runner.invoke(cli.app, ["graph", "--mermaid", "--mode", mode])

    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == build.mermaid(mode)


def test_scout_graph_without_a_format_says_which_there_is() -> None:
    result = runner.invoke(cli.app, ["graph"])

    assert result.exit_code == 2
    assert "--mermaid" in result.stderr
    assert result.stdout == ""


def test_the_other_commands_do_not_pay_for_langgraph() -> None:
    """It takes most of a second to import, and `scout version` has no use for it."""
    loaded = subprocess.run(
        [sys.executable, "-c", "import scout.cli, sys; print('langgraph' in sys.modules)"],
        capture_output=True,
        text=True,
        check=True,
    )

    assert loaded.stdout.strip() == "False"
