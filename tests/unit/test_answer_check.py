"""The paid check's limits, and that it keeps what it paid for. The SDK client is a stub."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, cast

import anthropic
import pytest
from anthropic.types import Message as SdkMessage
from anthropic.types import TextBlock as SdkTextBlock
from anthropic.types import Usage as SdkUsage
from pydantic import SecretStr
from scripts import answer_check
from scripts.answer_check import (
    ROOT,
    Ask,
    CheckError,
    Purse,
    Recorder,
    Sender,
    check,
    folder_for,
    from_saved_run,
    likely_cost,
    main,
    most_it_could_cost,
    paid_sender,
)

from scout.graph.answer import build_request
from scout.graph.parse import ParseResult
from scout.graph.state import Services
from scout.graph.trace import SCHEMA_VERSION, LookupNames, filters_to_json
from scout.llm.anthropic_backend import AnthropicBackend
from scout.llm.fake_backend import FakeBackend
from scout.llm.pricing import Usage, cost_usd
from scout.retrieval.filters import Filters
from scout.retrieval.search import RetrievalError
from tests.unit.tool_fakes import SETTINGS, VOCABULARY, FakeListings, candidate, stored_listing

ASK = Ask(
    name="quiet",
    query="somewhere quiet for two",
    parsed=ParseResult(
        filters=Filters(min_accommodates=2),
        semantic_query="quiet",
        unsupported_constraints=(),
        ungrounded=(),
    ),
    searches=((Filters(min_accommodates=2), "quiet", 20),),
    stop_reason="finished",
)

REVIEW = "So quiet at night."


def recommending(*evidence: tuple[str, str]) -> SdkTextBlock:
    """The one listing recommended, on the evidence given as (document, words)."""
    picked = {
        "evidence": [{"document": document, "words": words} for document, words in evidence],
        "reason": "One guest found it quiet.",
        "listing": 1,
    }
    return SdkTextBlock(
        type="text", text=json.dumps({"first": picked, "second": None, "third": None})
    )


QUIET = recommending(("listing 1 review 1", "so quiet at night"))


class StubClient:
    """The SDK's client: one canned answer, or one failure, each time it is asked."""

    def __init__(self, answer: SdkMessage | Exception) -> None:
        self.answer = answer
        self.sent: list[dict[str, Any]] = []

    @property
    def messages(self) -> StubClient:
        return self

    def create(self, **params: Any) -> SdkMessage:
        self.sent.append(params)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def answered(*content: Any, stop_reason: str = "end_turn") -> SdkMessage:
    return SdkMessage(
        id="msg_stub",
        content=list(content),
        model="claude-haiku-5-5",
        role="assistant",
        stop_reason=cast(Any, stop_reason),
        type="message",
        usage=SdkUsage(input_tokens=4_000, output_tokens=400),
    )


COST = cost_usd("claude-haiku-5-5", Usage(input_tokens=4_000, output_tokens=400))


def services(times: int = 1) -> Services:
    """One listing with one review, for each time the request is asked."""
    listed = [stored_listing(amenities=["Kitchen"])]
    reads: list[Any] = [[(1,)], [(date(2026, 6, 1), REVIEW)], listed] * times
    listings = FakeListings(search_candidates=[candidate(41, name="Sarah's loft")], reads=reads)
    return Services(
        settings=SETTINGS, backend=FakeBackend(), grounding=VOCABULARY, retriever=listings
    )


def sender(client: StubClient, purse: Purse) -> Sender:
    recorder = Recorder(cast(anthropic.Anthropic, client))
    backend = AnthropicBackend(SecretStr("unused"), client=cast(anthropic.Anthropic, recorder))
    return Sender(backend, purse, recorder)


def record(folder: Path, number: int = 1) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads((folder / f"{number:02}-quiet.json").read_text()))


def saved_before_asks_had_a_kind(folder: Path, asked: Filters, *searched: Filters) -> Path:
    names = LookupNames.from_grounding(VOCABULARY)
    parsed_as = {
        "semantic_query": "quiet",
        "amenities": ["Piano"],
        "unsupported_constraints": [
            {"constraint": "free in June", "kind": "dates", "reason": "no dates"}
        ],
    }
    old = {
        "schema_version": 1,
        "query": "somewhere quiet, free in June, with a piano",
        "parse": {
            "filters": filters_to_json(asked, names),
            "semantic_query": "quiet",
            "suggested_amenities": [],
            "unsupported_constraints": [
                {"constraint": "free in June", "reason": "no dates"},
                {"constraint": "Piano", "reason": "Scout has no filter for this amenity"},
            ],
            "responses": [{"raw_output": json.dumps(parsed_as), "error": None}],
        },
        "attempts": [
            {"filters": filters_to_json(filters, names), "semantic_query": "quiet", "limit": 20}
            for filters in searched
        ],
        "stop_reason": "timeout",
    }
    path = folder / "old.json"
    path.write_text(json.dumps(old))
    return path


def test_a_run_saved_before_asks_had_a_kind_still_has_each_one_s(tmp_path: Path) -> None:
    """The model's own answer has it, and the names no filter knows are sorted by code."""
    ask = from_saved_run(saved_before_asks_had_a_kind(tmp_path, Filters()), VOCABULARY)

    kinds = [(item.constraint, item.kind) for item in ask.parsed.unsupported_constraints]
    assert kinds == [("free in June", "dates"), ("Piano", "amenity")]
    assert ask.stop_reason == "timeout"


def test_a_run_saved_today_can_be_searched_again_too(tmp_path: Path) -> None:
    """The two shapes differ in what they say of how each search went, which is not read."""
    saved = saved_before_asks_had_a_kind(tmp_path, Filters(), Filters())
    older = from_saved_run(saved, VOCABULARY)
    saved.write_text(json.dumps(json.loads(saved.read_text()) | {"schema_version": SCHEMA_VERSION}))
    assert SCHEMA_VERSION != 1
    assert from_saved_run(saved, VOCABULARY) == older


def test_a_saved_search_is_held_to_the_request_s_stay_when_it_is_run_again(tmp_path: Path) -> None:
    """A saved run gives the stay once, and its searches may have loosened the filter on it."""
    asked = Filters(max_minimum_nights=14, stay_nights=14)
    searched = (asked, Filters(max_minimum_nights=30, stay_nights=14), Filters(stay_nights=14))

    ask = from_saved_run(saved_before_asks_had_a_kind(tmp_path, asked, *searched), VOCABULARY)

    assert ask.parsed.filters == asked
    assert tuple(filters for filters, _, _ in ask.searches) == searched


def test_a_dry_run_writes_the_request_and_calls_nothing(tmp_path: Path) -> None:
    assert check([ASK], services(), tmp_path, None)

    kept = record(tmp_path)
    assert kept["request"]["model"] == SETTINGS.model_answer
    assert "response" not in kept
    assert "Not sent" in (tmp_path / "01-quiet.txt").read_text()


def test_an_answer_is_kept_as_it_came_beside_what_the_model_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client, purse = StubClient(answered(QUIET)), Purse(max_calls=1, max_usd=1.0)

    assert check([ASK], services(), tmp_path, sender(client, purse))

    kept = record(tmp_path)
    assert kept["request"] == json.loads(json.dumps(client.sent[0]))
    assert "One guest found it quiet." in kept["response"]["content"][0]["text"]
    assert kept["read"]["reasons_kept"] == 1
    assert (kept["cost_usd"], purse.spent_usd, purse.calls) == (COST, COST, 1)
    page = (tmp_path / "01-quiet.txt").read_text()
    assert "One guest found it quiet." in page
    assert '<document id="listing 1 review 1" written="June 2026">' in page
    printed = capsys.readouterr().out
    assert "Sarah" not in printed
    assert REVIEW not in printed


def test_the_evidence_thrown_away_is_reported_and_why(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """By kind where it can be pasted, and word for word in the files."""
    reply = recommending(
        ("listing 1 review 1", "so quiet at night"), ("listing 1 review 1", "a sauna in the garden")
    )
    client, purse = StubClient(answered(reply)), Purse(max_calls=1, max_usd=1.0)

    assert check([ASK], services(), tmp_path, sender(client, purse))

    printed = capsys.readouterr().out
    assert "2 pieces of evidence, thrown away: not_found." in printed
    assert "sauna" not in printed
    assert [piece["dropped"] for piece in record(tmp_path)["read"]["evidence"]] == [
        None,
        "not_found",
    ]
    page = (tmp_path / "01-quiet.txt").read_text()
    assert "not_found, for listing 1: listing 1 review 1: a sauna in the garden" in page


def test_a_reply_cut_short_is_kept_with_the_answer_the_guest_would_get(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reply = SdkTextBlock(type="text", text=QUIET.text[:-20])
    client = StubClient(answered(reply, stop_reason="max_tokens"))
    assert check([ASK], services(), tmp_path, sender(client, Purse(max_calls=1, max_usd=1.0)))

    assert record(tmp_path)["response"]["stop_reason"] == "max_tokens"
    page = " ".join((tmp_path / "01-quiet.txt").read_text().split())
    assert "My answer was cut short, so there may be better ones." in page
    assert "One guest found it quiet." in page
    assert record(tmp_path)["read"]["reasons_kept"] == 1
    printed = capsys.readouterr().out
    assert "LlmCutShortError, 0.0 s" in printed
    assert "1 reasons kept, thrown away: none. 1 pieces of evidence" in printed


def test_the_limits_hold_over_a_batch_of_twenty(tmp_path: Path) -> None:
    """Each call is checked against what all those before it cost."""
    worst = most_it_could_cost(build_request_for_the_ask())

    def made(calls: int, usd: float) -> int:
        client, out = StubClient(answered(QUIET)), tmp_path / f"{calls} {usd}"
        out.mkdir()
        check([ASK] * 25, services(25), out, sender(client, Purse(calls, usd)))
        return len(client.sent)

    assert made(20, 1.0) == 20
    assert made(20, 14 * COST + worst + 1e-9) == 15
    assert made(20, 14 * COST + worst - 1e-9) == 14


def test_a_reply_in_another_shape_is_kept_and_said_to_be_unreadable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    client = StubClient(answered(SdkTextBlock(type="text", text='{"answer": "Quiet."}')))
    assert check([ASK], services(), tmp_path, sender(client, Purse(max_calls=1, max_usd=1.0)))
    assert "NO REASONS: unreadable" in capsys.readouterr().out


def test_no_more_calls_are_made_than_allowed(tmp_path: Path) -> None:
    client, purse = StubClient(answered(QUIET)), Purse(max_calls=2, max_usd=1.0)

    assert not check([ASK] * 3, services(3), tmp_path, sender(client, purse))
    assert len(client.sent) == purse.calls == 2


def test_a_call_is_not_made_if_it_could_pass_the_money_allowed(tmp_path: Path) -> None:
    """What is spent and the most the next could cost, not what it will probably cost."""
    check([ASK], services(), tmp_path, None)
    asked = build_request_for_the_ask()
    allowed = COST + most_it_could_cost(asked)
    client = StubClient(answered(QUIET))
    purse = Purse(max_calls=5, max_usd=allowed)

    assert not check([ASK] * 3, services(3), tmp_path, sender(client, purse))
    assert len(client.sent) == 2

    client, purse = StubClient(answered(QUIET)), Purse(max_calls=5, max_usd=allowed - 1e-9)
    assert not check([ASK] * 3, services(3), tmp_path, sender(client, purse))
    assert len(client.sent) == 1


def build_request_for_the_ask() -> Any:
    return build_request(answer_check.brief_for(ASK, services()), model=SETTINGS.model_answer)


def test_the_most_a_call_could_cost_is_well_above_what_it_likely_will() -> None:
    asked = build_request_for_the_ask()
    assert 0 < likely_cost(asked) < 0.8 * most_it_could_cost(asked)


def test_a_call_that_timed_out_is_counted_as_the_most_it_could_have_cost(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It may have been billed. It is not tried again, and nothing after it is asked."""
    client = StubClient(anthropic.APITimeoutError(request=cast(Any, None)))
    purse = Purse(max_calls=5, max_usd=1.0)

    assert not check([ASK] * 2, services(2), tmp_path, sender(client, purse))

    assert len(client.sent) == 1
    assert purse.spent_usd == most_it_could_cost(build_request_for_the_ask())
    kept = record(tmp_path)
    assert kept["cost_is_a_ceiling"] is True
    assert "LlmTimeoutError" in kept["error"]
    assert f"counted as at most ${purse.spent_usd:.5f}" in capsys.readouterr().out


def test_a_reply_scout_cannot_read_is_priced_and_kept_and_the_next_is_asked(
    tmp_path: Path,
) -> None:
    client = StubClient(answered())
    purse = Purse(max_calls=5, max_usd=1.0)

    assert check([ASK] * 2, services(2), tmp_path, sender(client, purse))

    assert purse.spent_usd == pytest.approx(2 * COST)
    assert record(tmp_path)["response"]["id"] == "msg_stub"
    assert "LlmSchemaError" in record(tmp_path, 2)["error"]


def test_a_paid_reply_is_on_disk_before_anything_reads_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This script is there to test the reading, so the reading may well be what breaks."""

    def broken(*_: object) -> None:
        raise ZeroDivisionError

    monkeypatch.setattr(answer_check, "answer_from", broken)
    client, purse = StubClient(answered(QUIET)), Purse(max_calls=1, max_usd=1.0)
    with pytest.raises(ZeroDivisionError):
        check([ASK], services(), tmp_path, sender(client, purse))
    assert record(tmp_path)["response"]["id"] == "msg_stub"
    assert record(tmp_path)["cost_usd"] == COST


def test_nothing_found_makes_no_call(tmp_path: Path) -> None:
    client, purse = StubClient(answered(QUIET)), Purse(max_calls=1, max_usd=1.0)
    empty = Services(
        settings=SETTINGS, backend=FakeBackend(), grounding=VOCABULARY, retriever=FakeListings()
    )
    assert check([ASK], empty, tmp_path, sender(client, purse))
    assert client.sent == []


def test_sending_needs_the_paid_backend_to_have_been_chosen() -> None:
    with pytest.raises(CheckError, match="SCOUT_LLM_BACKEND=anthropic"):
        paid_sender(SETTINGS.model_copy(update={"llm_backend": "fake"}), Purse(1, 1.0))


def test_nothing_is_written_where_git_could_commit_it() -> None:
    for tracked in (ROOT, ROOT / "eval", ROOT / "data" / ".." / "docs"):
        with pytest.raises(CheckError, match="in the repository"):
            folder_for(tracked)


def test_a_folder_with_files_in_it_is_not_written_over(tmp_path: Path) -> None:
    """A dry run after a paid one would replace the replies that were paid for."""
    assert folder_for(tmp_path / "new") == tmp_path / "new"
    (tmp_path / "01-quiet.json").write_text("{}")
    with pytest.raises(CheckError, match="already holds files"):
        folder_for(tmp_path)


def test_a_database_error_is_told_without_the_listing_it_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its text holds an id. Any other says what to do about it."""

    def failing(failure: Exception) -> str:
        def opened(*_: object) -> None:
            raise failure

        monkeypatch.setattr(answer_check, "get_settings", lambda: SETTINGS)
        monkeypatch.setattr(answer_check, "open_services", opened)
        assert main([str(tmp_path / "run.json"), "--out", str(tmp_path / type(failure).__name__)])
        return capsys.readouterr().err

    assert failing(RetrievalError("listing 987 is gone")) == "the check failed: RetrievalError\n"
    assert "load the data first" in failing(RuntimeError("load the data first"))


def test_asking_for_nothing_is_a_mistake() -> None:
    with pytest.raises(SystemExit) as stopped:
        main([])
    assert stopped.value.code == 2


@pytest.mark.parametrize("changed", [{"redacted": True}, {"schema_version": 0}])
def test_a_run_that_cannot_be_searched_again_is_refused(
    changed: dict[str, Any], tmp_path: Path
) -> None:
    saved = tmp_path / "agent.json"
    saved.write_text(json.dumps({"schema_version": 1, "redacted": False} | changed))
    with pytest.raises(CheckError, match="without --redact"):
        from_saved_run(saved, VOCABULARY)
