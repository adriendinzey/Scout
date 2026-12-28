"""The paid batch's limits, what it counts, and that it keeps each run. No model is called."""

from __future__ import annotations

import json
import logging
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from scripts import whole_runs
from scripts.answer_check import ROOT, CheckError, Purse
from scripts.whole_runs import (
    REQUESTS,
    Batch,
    ask_each,
    backend_for,
    main,
    most_a_call_could_cost,
    most_a_run_could_cost,
    requests_in,
    settings_for,
    stand_in,
)

from scout.config import Settings
from scout.graph.state import Services
from scout.llm.anthropic_backend import AnthropicBackend
from scout.llm.backend import LlmApiError, LlmBackend, LlmRequest, LlmTimeoutError, TextBlock
from scout.llm.fake_backend import FakeBackend, FakeTurn, error_turn, json_turn
from scout.llm.pricing import UnknownModelError
from scout.retrieval.search import RetrievalError
from tests.unit.tool_fakes import SETTINGS, VOCABULARY, FakeListings, candidate

QUERIES = ["somewhere quiet", "somewhere loud", "somewhere warm"]
SEND = SETTINGS.model_copy(update={"llm_backend": "anthropic", "max_query_cost_usd": 0.015})
WORST_CALL = most_a_call_could_cost(SEND)

Router = Callable[[LlmRequest], FakeTurn]


@pytest.fixture(autouse=True)
def listings(monkeypatch: pytest.MonkeyPatch) -> FakeListings:
    """Services over one listing, opened afresh for each run."""
    found = FakeListings(search_candidates=[candidate(41, name="Sarah's loft")])

    @contextmanager
    def opened(settings: Settings, backend: LlmBackend) -> Iterator[Services]:
        yield Services(settings=settings, backend=backend, grounding=VOCABULARY, retriever=found)

    monkeypatch.setattr(whole_runs, "open_services", opened)
    return found


def batch(out: Path, router: Router = stand_in, *, runs: int = 10, usd: float = 1.0) -> Batch:
    """A paid batch, whose model is a stand-in."""
    return Batch(SEND, FakeBackend(router=router), Purse(runs, usd), out, paid=True)


def cost_of(folder: Path, number: int = 1) -> float:
    saved: dict[str, Any] = json.loads((folder / f"{number:02}.json").read_text())
    return float(saved["usage"]["cost_usd"])


def failing(on: str, failure: Exception) -> Router:
    """The stand-in, failing on the call for one part of a run."""

    def router(request: LlmRequest) -> FakeTurn:
        if request.system == whole_runs.ANSWER_PROMPT:
            part = "answer"
        else:
            part = "agent" if request.response_schema is None else "parse"
        return error_turn(failure) if part == on else stand_in(request)

    return router


def searched_then(failure: Exception) -> Router:
    """The stand-in for as long as the agent has nothing to answer from, then a failure."""

    def router(request: LlmRequest) -> FakeTurn:
        parsing = request.response_schema is not None and request.system != (
            whole_runs.ANSWER_PROMPT
        )
        searching = request.response_schema is None and len(request.messages) == 1
        return stand_in(request) if parsing or searching else error_turn(failure)

    return router


# --- What it keeps and prints -----------------------------------------------------------


def test_each_request_is_run_once_and_kept_in_all_four_forms(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asked = batch(tmp_path)

    assert ask_each(asked, QUERIES)

    kinds = (".json", ".redacted.json", ".redacted.txt", ".txt")
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        f"{number:02}{kind}" for number in (1, 2, 3) for kind in kinds
    ]
    for number, query in enumerate(QUERIES, start=1):
        assert json.loads((tmp_path / f"{number:02}.json").read_text())["query"] == query
    assert asked.purse.calls == 3
    assert asked.purse.spent_usd == pytest.approx(3 * cost_of(tmp_path)) != 0

    page = (tmp_path / "01.txt").read_text()
    assert page.startswith("Answer:")
    assert "How it was found" in page
    assert "Sarah" in page
    printed = capsys.readouterr().out
    assert "1 finished: 1 tool calls, 1 listings found, 1 recommended, 1 with a reason" in printed
    for safe in (
        printed,
        (tmp_path / "01.redacted.txt").read_text(),
        (tmp_path / "01.redacted.json").read_text(),
    ):
        assert "Sarah" not in safe
        assert "stand-in for the model wrote" not in safe


def test_a_reply_cut_short_is_told_apart_from_a_whole_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def out_of_room(request: LlmRequest) -> FakeTurn:
        turn = stand_in(request)
        if request.system != whole_runs.ANSWER_PROMPT:
            return turn
        (block,) = turn.content
        assert isinstance(block, TextBlock)
        cut = block.text[: block.text.index('"second"')]
        return replace(json_turn(cut), stop_reason="max_tokens")

    assert ask_each(batch(tmp_path, out_of_room), QUERIES[:1])
    assert "1 recommended, 1 with a reason (reply cut short), thrown" in capsys.readouterr().out


def test_a_batch_can_carry_on_from_where_another_stopped(tmp_path: Path) -> None:
    assert ask_each(batch(tmp_path), QUERIES, first=3)
    assert {path.name[:2] for path in tmp_path.iterdir()} == {"03"}


# --- Its limits ---------------------------------------------------------------------------


def test_no_more_runs_are_made_than_allowed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asked = batch(tmp_path, runs=2)
    assert not ask_each(asked, QUERIES)
    assert asked.purse.calls == 2
    assert "stopped before 3: the 2 allowed have been made" in capsys.readouterr().out


def test_a_run_is_not_made_if_it_could_pass_the_money_allowed(tmp_path: Path) -> None:
    """What is spent and the most the next could cost, not what it will probably cost."""
    (tmp_path / "one").mkdir()
    ask_each(batch(tmp_path / "one", runs=1), QUERIES)
    allowed = cost_of(tmp_path / "one") + most_a_run_could_cost(SEND)

    for usd, runs in ((allowed + 1e-9, 2), (allowed - 1e-9, 1)):
        out = tmp_path / str(runs)
        out.mkdir()
        asked = batch(out, usd=usd)
        assert not ask_each(asked, QUERIES)
        assert asked.purse.calls == runs


def test_what_is_held_back_for_a_run_covers_one_that_lost_both_its_last_calls() -> None:
    assert most_a_run_could_cost(SEND) == pytest.approx(0.015 + 2 * WORST_CALL)


def test_the_limits_it_starts_with_leave_room_for_ten_likely_runs() -> None:
    before_the_last = 9 * whole_runs.LIKELY_RUN_USD
    assert before_the_last + most_a_run_could_cost(settings_for(0.015)) < 0.08


def test_a_run_has_the_agent_and_a_lower_ceiling_and_is_otherwise_scout_ask_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixed = SETTINGS.model_copy(update={"mode": "fixed"})
    monkeypatch.setattr(whole_runs, "get_settings", lambda: fixed)
    changed = {"mode": "agent", "max_query_cost_usd": 0.015}
    assert settings_for(0.015) == fixed.model_copy(update=changed)

    unpriced = SETTINGS.model_copy(update={"model_answer": "claude-mystery-9"})
    monkeypatch.setattr(whole_runs, "get_settings", lambda: unpriced)
    with pytest.raises(UnknownModelError):
        settings_for(0.015)


# --- What it counts, and when it stops -------------------------------------------------------


@pytest.mark.parametrize(
    ("on", "failure"),
    [
        ("agent", LlmTimeoutError("no answer")),  # With the search's time up, as it would be.
        ("answer", LlmTimeoutError("no answer")),
        ("answer", LlmApiError("overloaded", retryable=True)),
    ],
    ids=["the agent's timed out", "the answer's timed out", "the answer's failed"],
)
def test_a_call_that_never_came_back_is_counted_as_the_most_it_could_cost(
    on: str, failure: Exception, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run itself still ended, so the next one is asked."""
    asked = batch(tmp_path, failing(on, failure))
    if on == "agent":
        asked = replace(asked, settings=SEND.model_copy(update={"query_timeout_s": 20.5}))
    assert ask_each(asked, QUERIES[:2])
    assert asked.purse.spent_usd == pytest.approx(2 * (cost_of(tmp_path) + WORST_CALL))
    assert " at most" in capsys.readouterr().out


def test_a_run_that_lost_the_agent_s_call_and_the_answer_s_counts_both(tmp_path: Path) -> None:
    lost = LlmTimeoutError("no answer")

    asked = replace(
        batch(tmp_path, searched_then(lost)),
        settings=SEND.model_copy(update={"query_timeout_s": 20.5}),
    )
    assert ask_each(asked, QUERIES[:1])
    assert asked.purse.spent_usd == pytest.approx(cost_of(tmp_path) + 2 * WORST_CALL)


def test_the_most_a_call_could_cost_is_the_dearest_model_s() -> None:
    for setting in ("model_parse", "model_agent", "model_answer"):
        dearer = SEND.model_copy(update={setting: "claude-sonnet-5"})
        assert most_a_call_could_cost(dearer) == pytest.approx(20 * WORST_CALL)


def test_a_call_made_again_is_counted_as_if_both_were_billed(tmp_path: Path) -> None:
    def tried_twice(request: LlmRequest) -> FakeTurn:
        if request.system == whole_runs.ANSWER_PROMPT:
            logging.getLogger("scout.llm.anthropic_backend").warning("retrying")
        return stand_in(request)

    asked = batch(tmp_path, tried_twice)
    ask_each(asked, QUERIES[:2])
    assert asked.purse.spent_usd == pytest.approx(2 * (cost_of(tmp_path) + WORST_CALL))


def test_a_request_that_could_not_be_parsed_is_paid_for_and_the_next_is_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def unreadable(request: LlmRequest) -> FakeTurn:
        return json_turn({"nonsense": True})

    asked = batch(tmp_path, unreadable)

    assert ask_each(asked, QUERIES[:2])

    assert asked.purse.calls == 2
    assert 0 < asked.purse.spent_usd < WORST_CALL
    kept = (tmp_path / "01.error.txt").read_text()
    assert kept.startswith("Request: somewhere quiet\nCounted as $")
    assert "ParseError" in kept
    assert "1 FAILED: ParseError" in capsys.readouterr().out


@pytest.mark.parametrize(
    "failure",
    [LlmApiError("no credit left", retryable=False), ZeroDivisionError("a bug")],
    ids=["the API", "a bug"],
)
def test_a_failure_the_next_run_would_meet_too_ends_the_batch(
    failure: Exception, tmp_path: Path
) -> None:
    """Any of them may have left a call that was billed, so one is counted."""
    asked = batch(tmp_path, failing("parse", failure))
    with pytest.raises(CheckError, match="run 1 failed"):
        ask_each(asked, QUERIES)
    assert asked.purse.calls == 1
    assert asked.purse.spent_usd == pytest.approx(WORST_CALL)
    assert str(failure) in (tmp_path / "01.error.txt").read_text()


def test_what_was_spent_before_the_database_failed_is_counted(
    tmp_path: Path, listings: FakeListings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone(*_: object) -> None:
        raise RetrievalError("the server went away")

    monkeypatch.setattr(listings, "measure", gone)
    asked = batch(tmp_path)
    with pytest.raises(CheckError):
        ask_each(asked, QUERIES)
    assert WORST_CALL < asked.purse.spent_usd < 2 * WORST_CALL


def test_ctrl_c_ends_it_with_what_was_spent_counted(tmp_path: Path) -> None:
    def interrupted(request: LlmRequest) -> FakeTurn:
        raise KeyboardInterrupt

    asked = batch(tmp_path, interrupted)
    with pytest.raises(KeyboardInterrupt):
        ask_each(asked, QUERIES)
    assert asked.purse.spent_usd == pytest.approx(WORST_CALL)


# --- The command ------------------------------------------------------------------------------


def test_without_send_the_paid_api_is_never_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whatever the environment says. Every request goes through, and nothing is spent."""
    monkeypatch.setattr(whole_runs, "get_settings", lambda: SEND)
    monkeypatch.setattr(whole_runs, "build_backend", lambda _: pytest.fail("a paid backend"))

    assert main(["--out", str(tmp_path / "dry")]) == 0

    assert len(list((tmp_path / "dry").glob("*.redacted.json"))) == 10
    printed = capsys.readouterr().out
    assert "a dry run, with no model" in printed
    assert "10 runs, $0.00000" in printed


def test_a_batch_that_stopped_says_so_in_its_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(whole_runs, "get_settings", lambda: SETTINGS)
    assert main(["--out", str(tmp_path / "a"), "--max-runs", "1"]) == 1
    assert main(["--out", str(ROOT / "docs")]) == 1
    said = capsys.readouterr()
    assert "1 runs, $0.00000" in said.out
    assert "is in the repository" in said.err


def test_sending_needs_the_paid_backend_to_have_been_chosen() -> None:
    with pytest.raises(CheckError, match="SCOUT_LLM_BACKEND=anthropic"):
        backend_for(SETTINGS.model_copy(update={"llm_backend": "fake"}), send=True)
    assert isinstance(backend_for(SEND, send=False), FakeBackend)
    keyed = SEND.model_copy(update={"anthropic_api_key": SecretStr("unused")})
    assert isinstance(backend_for(keyed, send=True), AnthropicBackend)


def test_there_are_ten_requests_and_none_is_an_eval_query() -> None:
    asked = requests_in(REQUESTS)
    evaluated = tomllib.loads((ROOT / "eval/queries/queries.toml").read_text(encoding="utf-8"))
    assert len(asked) == len(set(asked)) == 10
    assert not set(asked) & {query["text"] for query in evaluated["query"]}

    known = {*asked, *(query["text"] for query in evaluated["query"])}
    for later, how_many in (("whole_runs_2.txt", 5), ("whole_runs_3.txt", 3)):
        round_of = requests_in(REQUESTS.with_name(later))
        assert len(set(round_of)) == how_many
        assert not set(round_of) & known
        known |= set(round_of)
