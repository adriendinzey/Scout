"""What an answer is written from, on a real database with the model faked.

The corpus is the graph's: invented listings in a schema of its own. Reviews are added
for a few of them here, because it has none.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from psycopg import sql
from scripts import whole_runs
from scripts.answer_check import brief_for, check, from_saved_run

from scout.config import SearchMode
from scout.graph.answer import build_request
from scout.graph.build import open_services, run_query
from scout.graph.offers import CONSIDERED, WHOLE_PLACE
from scout.graph.state import RunResult, Services
from scout.graph.trace import LookupNames, run_to_json
from scout.llm.backend import LlmRequest, TextBlock
from scout.llm.fake_backend import FakeBackend, FakeTurn, json_turn, text_turn, tool_use_turn
from tests.integration.graph_corpus import (
    WORKSPACE,
    Connection,
    asks_for_an_answer,
    corpus,
    graph_settings,
    in_schema,
    lookup_ids,
    outbound_connections,
    stand_in_encoder,
    the_answer,
    the_model,
)

#: Fixtures, named here because pytest finds them by name rather than by use.
__all__ = ["corpus", "outbound_connections", "stand_in_encoder"]

pytestmark = pytest.mark.integration

ASKED: dict[str, Any] = {
    "neighbourhoods": ["Northside"],
    "max_price": 90,
    "semantic_query": "good for working remotely",
    "unsupported_constraints": [],
    "implied_amenities": [WORKSPACE],
}


@pytest.fixture(scope="module")
def reviewed(corpus: Connection) -> Connection:
    """One review for every listing in Northside, naming a host."""
    corpus.execute(
        sql.SQL(
            "INSERT INTO {} (listing_id, date, comments) "
            "SELECT id, %s, %s FROM {} WHERE neighbourhood_id = %s"
        ).format(in_schema("reviews"), in_schema("listings")),
        (
            date(2026, 5, 1),
            "Marisol was a wonderful host.<br/>The desk was ideal.",
            lookup_ids(corpus, "neighbourhoods")["Northside"],
        ),
    )
    return corpus


@pytest.fixture
def services(reviewed: Connection) -> Iterator[Services]:
    settings = graph_settings(mode="fixed", max_relaxations=0)
    with open_services(settings, FakeBackend(router=the_model(ASKED))) as opened:
        yield opened


@pytest.fixture
def run(services: Services) -> RunResult:
    return run_query("somewhere in Northside to work from, under £90 a night", services)


def saved(run: RunResult, services: Services, folder: Path) -> Path:
    path = folder / "fixed.json"
    names = LookupNames.from_grounding(services.grounding)
    path.write_text(json.dumps(run_to_json(run, names)), encoding="utf-8")
    return path


def test_a_saved_run_is_searched_again_to_the_same_listings(
    run: RunResult, services: Services, tmp_path: Path
) -> None:
    ask = from_saved_run(saved(run, services, tmp_path), services.grounding)
    brief = brief_for(ask, services)

    assert ask.parsed.filters == run.parsed.filters
    listings = [item.listing for item in brief.considered]
    assert {listing.candidate.id for listing in listings} <= {c.id for c in run.candidates}
    assert len(listings) == CONSIDERED
    whole = [item for item in listings if item.candidate.room_type == WHOLE_PLACE]
    assert len(whole) >= 3
    assert all(item.meets_request for item in listings)


def test_what_is_sent_is_scrubbed_and_says_which_listings_have_the_amenity(
    run: RunResult, services: Services, tmp_path: Path
) -> None:
    ask = from_saved_run(saved(run, services, tmp_path), services.grounding)
    brief = brief_for(ask, services)
    request = build_request(brief, model=services.settings.model_answer)

    sources = brief.sources()
    reviews = [source.text for source in sources if source.review is not None]
    assert len(reviews) == CONSIDERED
    assert all("Marisol" not in text and "The desk was ideal." in text for text in reviews)
    (block,) = request.messages[0].content
    assert isinstance(block, TextBlock)
    assert "Marisol" not in block.text
    assert all(source.text in block.text for source in sources)
    facts = [source.text.split("\n") for source in sources if source.review is None]
    held = [f"Lists {WORKSPACE}." in lines for lines in facts]
    assert held == [f"Does not list {WORKSPACE}." not in lines for lines in facts]
    # Half the corpus has a workspace, and its ids are in insertion order.
    assert held == [item.listing.candidate.id % 12 == 1 for item in brief.considered]
    assert True in held
    assert False in held


def test_a_dry_run_of_the_check_sends_nothing(
    run: RunResult, services: Services, tmp_path: Path
) -> None:
    ask = from_saved_run(saved(run, services, tmp_path), services.grounding)

    assert check([ask], services, tmp_path, None)

    (page,) = tmp_path.glob("01-*.txt")
    assert "Not sent: a dry run." in page.read_text(encoding="utf-8")


def test_a_run_ends_in_an_answer_from_what_it_found(run: RunResult) -> None:
    answer, times = run.answer, run.answer_times

    assert answer.no_reasons is None
    assert answer.evidence_dropped == answer.dropped == ()
    assert len(answer.recommendations) == 2
    found = {candidate.id for candidate in run.candidates}
    for item in answer.recommendations:
        listing = item.listing.candidate
        assert listing.id in found
        assert item.listing.meets_request
        assert listing.price_gbp is not None and listing.price_gbp <= 90
        assert item.has_reviews
        # What the listing's own row says, whether or not the reason mentions it.
        assert (WORKSPACE in item.listed) is (listing.id % 12 == 1)
        assert (WORKSPACE in item.not_listed) is not (WORKSPACE in item.listed)
    assert answer.opening[0] == "I searched up to £90 a night."
    assert times.write_ms is not None
    assert 0 < times.rank_ms + times.reviews_ms < 3000


def a_model_that_wants_a_backup(
    asked: dict[str, Any], searched: dict[str, Any]
) -> Callable[[LlmRequest], FakeTurn]:
    """Parses to ``asked``, searches once if it is an agent, and recommends one backup only."""

    def model(request: LlmRequest) -> FakeTurn:
        if asks_for_an_answer(request):
            (block,) = request.messages[0].content
            assert isinstance(block, TextBlock)
            backup = re.search(r"Backups: listing (\d)", block.text)
            assert backup is not None
            fact = {"document": f"listing {backup[1]} facts", "words": "Area: Northside."}
            pick = {"evidence": [fact], "reason": "It suits you.", "listing": int(backup[1])}
            return json_turn({"first": pick, "second": None, "third": None})
        if request.response_schema is not None:
            return json_turn(asked)
        if len(request.messages) > 1:
            return text_turn("Done.")
        text = asked["semantic_query"]
        return tool_use_turn("search_listings", {**searched, "semantic_query": text})

    return model


@pytest.mark.parametrize("mode", ["agent", "fixed"])
def test_a_room_is_a_backup_behind_a_whole_place_in_either_mode(
    reviewed: Connection, mode: SearchMode
) -> None:
    searched = {"neighbourhoods": ["Northside"], "max_price": 90}
    backend = FakeBackend(router=a_model_that_wants_a_backup(ASKED, searched))
    with open_services(graph_settings(mode=mode), backend) as opened:
        result = run_query("somewhere in Northside to work from, under £90 a night", opened)

    first, backup = result.answer.recommendations
    assert (first.trade, first.reason) == (None, None)
    assert first.listing.candidate.room_type == WHOLE_PLACE
    assert backup.trade == "If you would take a private room instead of your own place"
    assert backup.listing.candidate.room_type == "Private room"
    assert backup.listing.meets_request
    assert result.stop_reason == "finished"
    assert result.usage.call_count == (4 if mode == "agent" else 2)


def test_what_a_dearer_place_gives_up_is_its_own_price_against_the_budget(
    reviewed: Connection,
) -> None:
    """The one search the agent makes starts where the budget ends."""
    asked = {**ASKED, "room_types": [WHOLE_PLACE], "min_accommodates": 2}
    searched = {
        "neighbourhoods": ["Northside"],
        "room_types": [WHOLE_PLACE],
        "min_accommodates": 2,
        "min_price": 91,
        "max_price": 120,
    }
    backend = FakeBackend(router=a_model_that_wants_a_backup(asked, searched))
    with open_services(graph_settings(), backend) as opened:
        result = run_query("a flat in Northside for two, under £90 a night", opened)

    (backup,) = result.answer.recommendations
    price = backup.listing.candidate.price_gbp
    assert price is not None and 90 < price <= 120
    assert backup.listing.missed == ("max_price",)
    assert backup.trade == f"If you could go £{price - 90:g} over your £90 a night"
    assert result.answer.opening == (
        "I read your budget as up to £90 a night.",
        # It never looked under £90, so it cannot say that nothing there would do.
        "What follows is not sure to meet everything you asked for, and I may not have seen "
        "every place that fits, so there may be better ones.",
    )


def test_a_search_that_ran_out_of_time_still_ends_in_an_answer(reviewed: Connection) -> None:
    """The search has one second, and the agent's second turn takes longer than that.

    Held to the search's clock, ranking would have a millisecond and the run would fail.
    """

    def slow_agent(request: LlmRequest) -> FakeTurn:
        if asks_for_an_answer(request):
            return the_answer(request)
        if request.response_schema is not None:
            return json_turn(ASKED)
        if len(request.messages) > 1:
            time.sleep(1.2)
        search = {"neighbourhoods": ["Northside"], "semantic_query": "desk"}
        return tool_use_turn("search_listings", {**search, "limit": len(request.messages)})

    settings = graph_settings(query_timeout_s=21.0, answer_timeout_s=20.0)
    with open_services(settings, FakeBackend(router=slow_agent)) as opened:
        result = run_query("somewhere in Northside to work from, under £90 a night", opened)

    assert result.stop_reason == "timeout"
    assert result.candidates
    assert result.answer.no_reasons is None
    assert result.answer.recommendations
    assert "I ran out of time, so there may be better ones" in " ".join(result.answer.opening)
    assert result.usage.calls[-1].label == "answer"


def test_a_dry_batch_takes_every_request_through_a_whole_run(
    reviewed: Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(whole_runs, "get_settings", graph_settings)
    requests = tmp_path / "requests.txt"
    requests.write_text("# two of them\nsomewhere quiet\n\nsomewhere loud\n")
    out = tmp_path / "out"

    assert whole_runs.main(["--requests", str(requests), "--out", str(out)]) == 0

    for number, query in ((1, "somewhere quiet"), (2, "somewhere loud")):
        run = json.loads((out / f"{number:02}.json").read_text(encoding="utf-8"))
        assert (run["query"], run["mode"], run["stop_reason"]) == (query, "agent", "finished")
        assert any(item["reason"] for item in run["answer"]["recommendations"])
        assert "How it was found" in (out / f"{number:02}.txt").read_text(encoding="utf-8")
