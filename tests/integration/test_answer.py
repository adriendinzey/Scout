"""What an answer is written from, on a real database with the model faked.

The corpus is the graph's: invented listings in a schema of its own. Reviews are added
for a few of them here, because it has none.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from psycopg import sql
from scripts.answer_check import brief_for, check, from_saved_run

from scout.graph.answer import CONSIDERED, WHOLE_PLACE, build_request
from scout.graph.build import open_services, run_query
from scout.graph.state import RunResult, Services
from scout.graph.trace import LookupNames, run_to_json
from scout.llm.backend import TextBlock
from scout.llm.fake_backend import FakeBackend, json_turn
from tests.integration.graph_corpus import (
    WORKSPACE,
    Connection,
    corpus,
    graph_settings,
    in_schema,
    lookup_ids,
    outbound_connections,
    stand_in_encoder,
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
    with open_services(settings, FakeBackend([json_turn(ASKED)])) as opened:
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
    assert {listing.candidate.id for listing in brief.found} == {c.id for c in run.candidates}
    assert len(brief.considered) == CONSIDERED
    whole = [item for item in brief.listings if item.candidate.room_type == WHOLE_PLACE]
    assert len(whole) >= 3
    assert all(item.meets_request for item in brief.listings)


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
    held = [f"Listed among its amenities: {WORKSPACE}." in lines for lines in facts]
    # Half the corpus has a workspace, and its ids are in insertion order.
    assert held == [item.candidate.id % 12 == 1 for item in brief.listings]
    assert True in held
    assert False in held


def test_a_dry_run_of_the_check_sends_nothing(
    run: RunResult, services: Services, tmp_path: Path
) -> None:
    ask = from_saved_run(saved(run, services, tmp_path), services.grounding)

    assert check([ask], services, tmp_path, None)

    (page,) = tmp_path.glob("01-*.txt")
    assert "Not sent: a dry run." in page.read_text(encoding="utf-8")
