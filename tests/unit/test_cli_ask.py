"""`scout ask` from the outside: what it prints, and what it exits with.

A CLI that prints an error and exits 0 breaks every script that wraps it, so
each way a run can fail is asserted to exit non-zero with its reason on stderr
and nothing on stdout -- `--json | jq` must see no output rather than half of
one. The services are replaced by stand-ins (a scripted backend, a canned
searcher), so the command runs end to end with no database, no encoder and no
network.
"""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import os
import re
import sys
import threading
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, NoReturn

import psycopg
import pytest
import typer
from psycopg_pool import PoolTimeout
from typer.testing import CliRunner, Result

from scout import cli
from scout.config import Settings
from scout.data.embed import EmbeddingError
from scout.graph import build
from scout.graph.parse import MAX_ATTEMPTS, Grounding, GroundingError
from scout.graph.state import Services
from scout.graph.trace import SCHEMA_VERSION
from scout.llm import build_backend as real_build_backend
from scout.llm.backend import LlmApiError, LlmBackend, LlmRequest, LlmResponse
from scout.llm.fake_backend import FakeBackend, FakeTurn, error_turn, json_turn
from scout.retrieval.filters import Filters
from scout.retrieval.search import Attempt, Candidate, RetrievalError, SearchResult

GROUNDING = Grounding(
    city="London",
    neighbourhoods={"Hackney": 7},
    room_types={"Entire home/apt": 1},
    property_types={"Entire rental unit": 4},
    amenities=frozenset(),
)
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

runner = CliRunner()


def candidate(listing_id: int) -> Candidate:
    return Candidate(
        id=listing_id,
        source_listing_id=listing_id,
        name=f"Listing {listing_id}",
        distance=0.5,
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


class StubSearcher:
    def __init__(self, rows: int = 2, error: Exception | None = None) -> None:
        self.rows = rows
        self.error = error

    def search(self, filters: Filters, semantic_query: str) -> SearchResult:
        if self.error is not None:
            raise self.error
        candidates = tuple(candidate(i) for i in range(1, self.rows + 1))
        attempt = Attempt(
            filters=filters,
            semantic_query=semantic_query,
            limit=100,
            ef_search=100,
            branches=(),
            requested_branches=1,
            fanout_capped=False,
            post_filter_columns=(),
            null_excluding_columns=(),
            rows=len(candidates),
            cold=False,
            embed_ms=1.0,
            latency_ms=5.0,
        )
        return SearchResult(candidates=candidates, attempt=attempt)


class Stage:
    """What the patched command did: whether the services opened, and with what."""

    def __init__(self) -> None:
        self.opened = False
        self.closed = False


def install(
    monkeypatch: pytest.MonkeyPatch,
    *,
    settings: Settings = REAL_BACKEND,
    turns: tuple[FakeTurn, ...] = (json_turn(PARSE_BODY),),
    searcher: StubSearcher | None = None,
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
                grounding=GROUNDING,
                retriever=searcher or StubSearcher(),
            )
        finally:
            stage.closed = True

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "build_backend", lambda _settings: chosen)
    monkeypatch.setattr(build, "open_services", open_services)
    return stage


def ask(*args: str) -> Result:
    return runner.invoke(cli.app, ["ask", *args])


# --- A run that completes ---------------------------------------------------------


def test_a_completed_run_prints_the_trace_and_exits_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    stage = install(monkeypatch)

    result = ask(QUERY)

    assert result.exit_code == 0, result.output
    assert "Parsed:      neighbourhoods=[Hackney], max_price=£150" in result.stdout
    assert "Attempt 1:" in result.stdout
    assert "Listing 1" in result.stdout
    assert "Startup " in result.stdout.splitlines()[-1]
    assert result.stderr == ""
    assert stage.closed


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
    for candidate in document["candidates"]:
        assert not {"name", "id", "source_listing_id"} & set(candidate)
        assert candidate["price_gbp"] == 120.0


def test_redact_leaves_listing_names_out_of_the_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)

    result = ask(QUERY, "--redact")

    assert result.exit_code == 0, result.output
    assert "Listing " not in result.stdout
    assert result.stdout.count("(name removed)") == 2
    assert "Parsed:" in result.stdout


def test_without_redact_the_json_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)

    result = ask(QUERY, "--json")

    assert json.loads(result.stdout)["redacted"] is False


def test_no_match_is_a_completed_run(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, searcher=StubSearcher(rows=0))

    result = ask(QUERY)

    assert result.exit_code == 0, result.output
    assert "the search returned no listings" in result.stdout


# --- Refused before anything loads ------------------------------------------------


@pytest.mark.parametrize(
    ("flag", "milestone"),
    [
        (["--mode", "agent"], "M3"),
        (["--mode", "fixed"], "M3"),
        (["--no-relax"], "M3"),
        (["--trace"], "M3.5"),
    ],
)
def test_a_flag_whose_milestone_has_not_landed_exits_two(
    monkeypatch: pytest.MonkeyPatch, flag: list[str], milestone: str
) -> None:
    stage = install(monkeypatch)

    result = ask(QUERY, *flag)

    assert result.exit_code == 2
    assert f"lands in {milestone}" in result.stderr
    assert result.stdout == ""
    assert not stage.opened


def test_a_configured_mode_that_has_not_landed_exits_two(monkeypatch: pytest.MonkeyPatch) -> None:
    fixed = REAL_BACKEND.model_copy(update={"mode": "fixed"})
    stage = install(monkeypatch, settings=fixed)

    result = ask(QUERY)

    assert result.exit_code == 2
    assert "SCOUT_MODE=fixed is not implemented yet (lands in M3)" in result.stderr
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
        "index",
        RetrievalError("the Brindle index is not on the listings table"),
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
        lambda: {"searcher": StubSearcher(error=RetrievalError("failed at branch 2 of 3"))},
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
    assert re.search(r"spent \$0\.\d{4} on 2 calls to Claude before failing", result.stderr)


def test_a_search_failure_after_parse_reports_the_parse_spend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch, searcher=StubSearcher(error=RetrievalError("statement timeout")))

    result = ask(QUERY)

    assert result.exit_code == 1
    assert "on 1 call to Claude before failing" in result.stderr


def test_a_call_that_was_never_billed_reports_no_spend(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, turns=(error_turn(LlmApiError("connection reset", retryable=True)),))

    result = ask(QUERY)

    assert result.exit_code == 1
    assert "spent" not in result.stderr


def test_a_parse_model_with_no_rate_is_refused_before_any_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unpriced = REAL_BACKEND.model_copy(update={"model_parse": "claude-unpriced-model"})
    stage = install(monkeypatch, settings=unpriced)

    result = ask(QUERY, "--json")

    assert result.exit_code == 1
    assert "SCOUT_MODEL_PARSE=claude-unpriced-model has no published rate" in result.stderr
    assert result.stdout == ""
    assert not stage.opened


class RenamingBackend:
    """Answers as the fake does, but names a different model as the one that served it."""

    def __init__(self, served_by: str) -> None:
        self.inner = FakeBackend([json_turn(PARSE_BODY)])
        self.served_by = served_by

    def complete(self, request: LlmRequest) -> LlmResponse:
        return dataclasses.replace(self.inner.complete(request), model=self.served_by)


def test_a_dated_snapshot_in_the_response_is_priced(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, backend=RenamingBackend("claude-haiku-4-5-20251001"))

    result = ask(QUERY, "--json")

    assert result.exit_code == 0, result.output
    (call,) = json.loads(result.stdout)["usage"]["calls"]
    assert call["model"] == "claude-haiku-4-5-20251001"
    assert call["cost_usd"] > 0


def test_a_served_model_with_no_rate_fails_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, backend=RenamingBackend("claude-mystery-9"))

    result = ask(QUERY, "--json")

    assert result.exit_code == 1
    assert "a call to Claude was billed but could not be priced" in result.stderr
    assert "claude-mystery-9" in result.stderr
    assert result.stdout == ""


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


def test_an_interrupt_after_parse_says_what_was_spent(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, searcher=StubSearcher(error=KeyboardInterrupt()))

    result = ask(QUERY)

    assert result.exit_code == 130
    assert "interrupted" in result.stderr
    assert re.search(r"spent at least \$0\.\d{4} on 1 call to Claude", result.stderr)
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
        lambda: {
            "searcher": StubSearcher(error=RetrievalError(f"the search for {PLANTED_TITLE!r}"))
        },
        "search failed (RetrievalError",
    ),
    (
        "unexpected",
        lambda: {"searcher": StubSearcher(error=ValueError(f"cannot rank {PLANTED_TITLE}"))},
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
    install(monkeypatch, searcher=StubSearcher(error=RetrievalError(PLANTED_TITLE)))

    result = ask(QUERY, "--redact")

    assert result.exit_code == 1
    assert "on 1 call to Claude before failing" in result.stderr


def test_without_redact_an_unexpected_error_propagates_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch, searcher=StubSearcher(error=ValueError(f"cannot rank {PLANTED_TITLE}")))

    result = ask(QUERY)

    assert result.exit_code == 1
    assert isinstance(result.exception, ValueError)
    assert PLANTED_TITLE in str(result.exception)


class LoggingSearcher(StubSearcher):
    """Logs what it was handed, as a layer of the agent loop might."""

    def search(self, filters: Filters, semantic_query: str) -> SearchResult:
        logging.getLogger("scout.retrieval").warning("searching near %s", PLANTED_TITLE)
        return super().search(filters, semantic_query)


def test_redact_withholds_log_output_and_restores_logging_afterwards(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    install(
        monkeypatch,
        searcher=LoggingSearcher(),
        turns=(json_turn(PARSE_BODY), json_turn(PARSE_BODY)),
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
        ("render_trace", (), "printing the output"),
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
    real_render = cli.render_trace

    def noisy_render(*args: Any, **kwargs: Any) -> str:
        logging.getLogger("scout.graph.trace").warning("rendering %s", PLANTED_TITLE)
        warnings.warn(f"odd title {PLANTED_TITLE}", stacklevel=1)
        return real_render(*args, **kwargs)

    monkeypatch.setattr(cli, "render_trace", noisy_render)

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
    monkeypatch.setattr(cli, "render_trace", _raise_planted)

    result = ask(QUERY, "--redact")

    assert result.exit_code == 1
    assert "on 1 call to Claude before failing" in result.stderr


class _Haunted:
    """Raises from `__del__`, which Python reports through `sys.unraisablehook`."""

    def __del__(self) -> None:
        raise ValueError(f"cleanup of {PLANTED_TITLE}")


def test_redact_withholds_background_and_ignored_exception_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(monkeypatch)
    real_render = cli.render_trace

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

    monkeypatch.setattr(cli, "render_trace", render_with_side_failures)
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
    real_render = cli.render_trace

    def shouting_render(*args: Any, **kwargs: Any) -> str:
        logging.getLogger("scout.graph.trace").log(logging.CRITICAL + 10, "%s", PLANTED_TITLE)
        return real_render(*args, **kwargs)

    monkeypatch.setattr(cli, "render_trace", shouting_render)

    result = ask(QUERY, "--redact")

    assert result.exit_code == 0, result.output
    assert PLANTED_TITLE not in caplog.text


def test_redact_lets_a_deliberate_exit_through_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch)

    result = ask(QUERY, "--trace", "--redact")

    assert result.exit_code == 2
    assert result.stderr.strip() == "--trace is not implemented yet (lands in M3.5)."


def test_redact_reports_a_handled_failure_once(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, searcher=StubSearcher(error=RetrievalError(PLANTED_TITLE)))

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

    monkeypatch.setattr(cli, "render_trace", interrupted)

    result = ask(QUERY, "--redact")

    assert result.exit_code == 130
    assert result.stderr == ""
