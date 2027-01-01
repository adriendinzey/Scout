"""One search through the whole graph, on a real database: a query in, ranked listings out.

Only the model and the encoder are stood in for. Parse talks to a scripted
`FakeBackend`, and the encoder is a deterministic function of the text rather
than a model download. Everything else is what `scout ask` and the evaluation
harness run: `open_services` reads the vocabulary from the corpus's lookup
tables, opens the pool and checks the Brindle index, and the compiled graph runs
Parse into a real filtered search through `run_query`.

Every run here is `--mode fixed --no-relax`: a request parsed and searched once,
with nothing decided after it, so what came back can be checked against what was
asked. What the modes do next is `test_modes.py`'s. The corpus is
`graph_corpus.py`'s.

What is asserted is what only a real run can show:

* a run returns listings that satisfy every filter Parse produced -- checked
  against the fixture by a query of its own, not by trusting the search -- and
  ranks them by their true distance to the semantic query Parse wrote;
* a disjunction runs a branch per value and merges them without losing or
  repeating a listing;
* a query nothing matches is an ordinary run with no candidates, with no
  exception and nothing logged as a warning, because that is exactly the
  outcome both modes are built to act on;
* the `--json` document of a real run has the documented shape, and every
  value in it is JSON-native; its redacted form, the one posted in public,
  leaves out the listing names, their ids, the search text and the closing
  explanation, and nothing else;
* no connection is opened through Python's socket module, which is where the
  Anthropic SDK's HTTP client and a model download would open theirs. The
  database is reached through libpq, below that module.

What is *not* asserted is completeness. Brindle is an approximate index and can
return a few matching listings short on a selective filter, so every check here
holds whatever subset of the matches comes back. How many it misses is a
measurement, and belongs to the evaluation.
"""

from __future__ import annotations

import json
import logging
import math
import socket
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pytest
from psycopg import sql

from scout.config import Settings
from scout.data.amenities import indexed_amenity_names
from scout.graph.build import open_services, run_query
from scout.graph.fixed import without_relaxing
from scout.graph.parse import Grounding, UngroundedValue
from scout.graph.state import RunResult
from scout.graph.trace import LookupNames, redact_for_posting, render_trace, run_to_json
from scout.llm.backend import LlmRequest, Message, TextBlock
from scout.llm.fake_backend import FakeBackend, FakeTurn
from scout.retrieval.filters import Filters
from scout.retrieval.search import Candidate
from scout.tools.search import MAX_SEARCH_LIMIT
from tests.documented_shape import documented_example, key_differences
from tests.integration.graph_corpus import (
    NEIGHBOURHOODS,
    NO_PRIVATE_ROOMS,
    NOTHING_MATCHES_BODY,
    NOTHING_MATCHES_QUERY,
    ROOM_TYPES,
    UNINDEXED_AMENITY,
    WORKSPACE,
    WORKSPACE_COLUMN,
    Connection,
    TextEncoder,
    asks_for_an_answer,
    corpus,
    count_where,
    graph_settings,
    in_schema,
    lookup_ids,
    not_matching,
    outbound_connections,
    stand_in_encoder,
    the_model,
)

#: Fixtures, named here because pytest finds them by name rather than by use.
__all__ = ["corpus", "outbound_connections", "stand_in_encoder"]

pytestmark = pytest.mark.integration

# -------------------------------------------------------------- the queries --
#
# Each is a query and the body a model would answer it with: names, never ids,
# because that is what Parse's response schema asks for.

MAIN_QUERY = "somewhere quiet to work in Northside for two, near a park, under £150, with a desk"
MAIN_BODY: dict[str, Any] = {
    "neighbourhoods": ["Northside"],
    "max_price": 150,
    "min_accommodates": 2,
    "amenities": [WORKSPACE],
    "semantic_query": "quiet place to work near a park",
    "unsupported_constraints": [
        {"constraint": "near a park", "reason": "Scout has no map of parks to filter by"}
    ],
}

DISJUNCTION_QUERY = "a flat in Northside or Harbour under £45"
DISJUNCTION_BODY: dict[str, Any] = {
    "neighbourhoods": ["Northside", "Harbour"],
    "max_price": 45,
    "semantic_query": "flat",
    "unsupported_constraints": [],
}

#: Shaped like the example in `docs/ARCHITECTURE.md`: a disjunction, an
#: unsupported ask, and a name the vocabulary does not hold. Every list in the
#: example is then non-empty in the real document too, so each element's keys
#: are compared as well as the top level's.
DOCUMENTED_QUERY = "an entire flat for two in Northside or Harbour under £150 with a desk and wifi"
DOCUMENTED_BODY: dict[str, Any] = {
    "neighbourhoods": ["Northside", "Harbour"],
    "room_types": ["Entire home/apt"],
    "max_price": 150,
    "min_accommodates": 2,
    "amenities": [WORKSPACE, UNINDEXED_AMENITY],
    "semantic_query": "flat with a desk",
    "unsupported_constraints": [
        {"constraint": "with wifi", "reason": "Scout has no filter for wifi", "kind": "amenity"}
    ],
}


def _cosine_distances(conn: Connection, ids: Sequence[int], query: str) -> dict[int, float]:
    """Each listing's cosine distance to `query`, worked out here from its stored vector."""
    (target,) = TextEncoder().encode([query])
    rows = conn.execute(
        sql.SQL("SELECT id, embedding::real[] FROM {} WHERE id = ANY(%s)").format(
            in_schema("listings")
        ),
        (list(ids),),
    ).fetchall()
    distances = {}
    for listing_id, vector in rows:
        dot = sum(a * b for a, b in zip(target, vector, strict=True))
        norms = math.sqrt(sum(a * a for a in target)) * math.sqrt(sum(b * b for b in vector))
        distances[int(listing_id)] = 1.0 - dot / norms
    return distances


# --------------------------------------------------------------- services --


@pytest.fixture(scope="module")
def settings(corpus: Connection) -> Settings:
    """One search and nothing after it: `--mode fixed --no-relax`."""
    return without_relaxing(graph_settings(mode="fixed"))


@dataclass(frozen=True)
class Run:
    """One query through the graph, with what it was run with."""

    result: RunResult
    backend: FakeBackend
    grounding: Grounding

    @property
    def names(self) -> LookupNames:
        return LookupNames.from_grounding(self.grounding)


def run(settings: Settings, query: str, body: Mapping[str, Any]) -> Run:
    """One query on services of its own, opened and closed as `scout ask` does.

    A pool of its own makes each test independent of the others' order: its
    first search is the first on its connection, whatever ran before it.
    """
    backend = FakeBackend(router=the_model(body))
    with open_services(settings, backend) as services:
        result = run_query(query, services)
    return Run(result=result, backend=backend, grounding=services.grounding)


@pytest.fixture(scope="module")
def ids(corpus: Connection) -> dict[str, dict[str, int]]:
    """Each lookup table's ids, read from the fixture rather than from the run."""
    return {
        table: lookup_ids(corpus, table)
        for table in ("neighbourhoods", "room_types", "property_types")
    }


# --------------------------------------------------------------- a run --


def test_a_query_runs_end_to_end_into_listings_that_satisfy_every_filter(
    corpus: Connection, settings: Settings, ids: dict[str, dict[str, int]]
) -> None:
    northside = ids["neighbourhoods"]["Northside"]
    outcome = run(settings, MAIN_QUERY, MAIN_BODY)
    result = outcome.result

    # Parse was grounded in this database: the names became this fixture's ids.
    assert result.parsed.filters == Filters(
        neighbourhood_ids=(northside,),
        max_price=150,
        min_accommodates=2,
        amenities=(WORKSPACE,),
    )
    assert result.parsed.semantic_query == "quiet place to work near a park"

    candidates = result.candidates
    condition = sql.SQL(
        "neighbourhood_id = %(hood)s AND price_gbp <= 150 AND accommodates >= 2 AND {}"
    ).format(sql.Identifier(WORKSPACE_COLUMN))
    matching = count_where(corpus, condition, {"hood": northside})
    assert matching >= 20, "the fixture no longer gives this query enough to find"
    assert candidates, f"{matching} listings match and the run returned none"
    assert len(candidates) <= matching

    # Every candidate meets every filter, by the fixture's own reckoning...
    listing_ids = [c.id for c in candidates]
    assert not_matching(corpus, listing_ids, condition, {"hood": northside}) == []
    # ...and by what the candidate itself carries, lookups resolved to names.
    for candidate in candidates:
        assert candidate.neighbourhood == "Northside"
        assert candidate.price_gbp is not None and candidate.price_gbp <= 150
        assert candidate.accommodates >= 2
    assert len(set(listing_ids)) == len(listing_ids)

    # Ranked by the semantic query Parse wrote -- not the user's words -- at
    # each listing's true distance from it, closest first.
    expected = _cosine_distances(corpus, listing_ids, result.parsed.semantic_query)
    for candidate in candidates:
        assert candidate.distance == pytest.approx(expected[candidate.id], abs=1e-5)
    ranked = [(c.distance, c.id) for c in candidates]
    assert ranked == sorted(ranked), "candidates are not closest first"


def test_the_attempt_records_what_was_searched_what_came_back_and_how_long_it_took(
    settings: Settings,
) -> None:
    result = run(settings, MAIN_QUERY, MAIN_BODY).result

    (attempt,) = result.attempts
    assert attempt.filters == result.parsed.filters
    assert attempt.semantic_query == result.parsed.semantic_query
    assert (attempt.limit, attempt.ef_search) == (MAX_SEARCH_LIMIT, None)
    # One neighbourhood is no disjunction: one statement, pinned to nothing.
    assert len(attempt.branches) == 1
    assert attempt.branches[0].branch == {}
    # The real count, three ways: what the statement returned, what the record
    # says, and what the run hands on.
    assert attempt.branches[0].rows == attempt.rows == len(result.candidates)
    # Every listing was compared; the price ceiling leaves out unpriced ones, and
    # the answer will have to say so.
    assert attempt.exact and not attempt.post_filtered
    assert attempt.null_excluding_columns == ("price_gbp",)

    assert attempt.branches[0].latency_ms > 0
    assert attempt.embed_ms >= 0
    assert attempt.latency_ms >= attempt.embed_ms + attempt.branches[0].latency_ms
    assert result.parse_ms >= 0
    assert result.elapsed_ms >= result.parse_ms + attempt.latency_ms

    # One call to parse and one to answer, priced, and nothing else billed.
    assert [(call.label, call.model) for call in result.usage.calls] == [
        ("parse", settings.model_parse),
        ("answer", settings.model_answer),
    ]
    assert result.usage.total_cost_usd > 0
    # One search through the tool, and nothing decided after it.
    (call,) = result.tool_calls
    assert (call.name, call.turn) == ("search_listings", None)
    assert call.latency_ms >= attempt.latency_ms
    assert (result.mode, result.stop_reason) == ("fixed", "finished")
    assert result.relaxations == ()
    assert result.unmet_filters == ()


def test_parse_is_asked_once_with_the_vocabulary_this_database_holds(settings: Settings) -> None:
    """The prompt and the response schema are built from the fixture's lookup
    tables, read by `open_services` -- not from a vocabulary built by hand."""
    backend = run(settings, MAIN_QUERY, MAIN_BODY).backend

    request, for_the_answer = backend.calls
    assert asks_for_an_answer(for_the_answer)
    assert request.model == settings.model_parse
    assert request.messages == (Message.user(MAIN_QUERY),)
    assert request.response_schema is not None
    properties = request.response_schema["properties"]
    assert properties["neighbourhoods"]["items"]["enum"] == sorted(NEIGHBOURHOODS)
    assert properties["room_types"]["items"]["enum"] == sorted(ROOM_TYPES)
    # Only amenities with a column are offered; the one without is not.
    assert properties["amenities"]["items"]["enum"] == sorted(indexed_amenity_names())
    assert "Synthetic City" in request.system


def test_a_name_the_database_does_not_hold_never_reaches_the_search(
    settings: Settings, ids: dict[str, dict[str, int]]
) -> None:
    """A model that names a neighbourhood or an amenity Scout does not have has
    invented it. The run goes ahead on what was grounded, and says what was not."""
    body = {
        **MAIN_BODY,
        "neighbourhoods": ["Northside", "Atlantis"],
        "amenities": [WORKSPACE, UNINDEXED_AMENITY],
    }
    result = run(settings, MAIN_QUERY, body).result

    assert result.parsed.ungrounded == (
        UngroundedValue("neighbourhoods", "Atlantis"),
        UngroundedValue("amenities", UNINDEXED_AMENITY),
    )
    assert {item.constraint for item in result.parsed.unsupported_constraints} >= {
        "Atlantis",
        UNINDEXED_AMENITY,
    }
    (attempt,) = result.attempts
    assert attempt.filters.neighbourhood_ids == (ids["neighbourhoods"]["Northside"],)
    assert attempt.filters.amenities == (WORKSPACE,)
    # Not a post-filter on the amenity array: the ungrounded name never got there.
    assert not attempt.post_filtered
    assert result.candidates
    assert {c.neighbourhood for c in result.candidates} == {"Northside"}


# ------------------------------------------------------------ a disjunction --


def test_a_disjunction_is_one_statement_that_finds_every_match_in_either_area(
    corpus: Connection, settings: Settings, ids: dict[str, dict[str, int]]
) -> None:
    wanted = {name: ids["neighbourhoods"][name] for name in ("Northside", "Harbour")}
    result = run(settings, DISJUNCTION_QUERY, DISJUNCTION_BODY).result

    condition = sql.SQL("neighbourhood_id = ANY(%(hoods)s) AND price_gbp <= 45")
    matching = count_where(corpus, condition, {"hoods": list(wanted.values())})
    listing_ids = [c.id for c in result.candidates]
    assert not_matching(corpus, listing_ids, condition, {"hoods": list(wanted.values())}) == []
    assert len(set(listing_ids)) == len(listing_ids) == matching
    assert {c.neighbourhood for c in result.candidates} == set(wanted)
    (attempt,) = result.attempts
    assert attempt.found_all and len(attempt.branches) == 1


def test_a_disjunction_runs_a_branch_per_value_and_merges_without_losing_or_repeating(
    corpus: Connection, settings: Settings, ids: dict[str, dict[str, int]]
) -> None:
    """With Brindle's index."""
    settings = settings.model_copy(update={"search_method": "brindle_index"})
    wanted = {name: ids["neighbourhoods"][name] for name in ("Northside", "Harbour")}
    outcome = run(settings, DISJUNCTION_QUERY, DISJUNCTION_BODY)
    result = outcome.result
    (attempt,) = result.attempts

    assert len(attempt.branches) == 2
    assert not attempt.post_filtered
    pinned = [dict(branch.branch) for branch in attempt.branches]
    assert sorted(pinned, key=lambda b: b["neighbourhood_ids"]) == sorted(
        ({"neighbourhood_ids": hood} for hood in wanted.values()),
        key=lambda b: b["neighbourhood_ids"],
    )

    condition = sql.SQL("neighbourhood_id = ANY(%(hoods)s) AND price_gbp <= 45")
    params = {"hoods": list(wanted.values())}
    matching = count_where(corpus, condition, params)
    # Fewer matches than one search returns, so nothing is truncated and the merge
    # has to keep every row each branch returned.
    assert 10 <= matching < MAX_SEARCH_LIMIT, "the fixture no longer fits this query"
    listing_ids = [c.id for c in result.candidates]
    assert not_matching(corpus, listing_ids, condition, params) == []

    # Both branches contributed, each only its own neighbourhood, and the
    # merge lost nothing: what each branch returned is exactly what the merged
    # ranking holds from that neighbourhood. That also catches a branch that
    # returned another's rows. A listing has one neighbourhood, so these
    # branches cannot overlap and the merge has nothing to deduplicate here;
    # its deduplication is unit-tested (tests/unit/test_retrieve.py). Repeats
    # are still checked, because no listing may be shown twice either way.
    assert len(listing_ids) == len(set(listing_ids)), "a listing appears twice"
    by_name = {hood: name for name, hood in wanted.items()}
    returned = {by_name[b.branch["neighbourhood_ids"]]: b.rows for b in attempt.branches}
    assert all(rows > 0 for rows in returned.values()), f"a branch found nothing: {returned}"
    assert Counter(c.neighbourhood for c in result.candidates) == returned
    assert attempt.rows == len(result.candidates) == sum(returned.values())
    ranked = [(c.distance, c.id) for c in result.candidates]
    assert ranked == sorted(ranked), "the branches were not merged into one ranking"

    # The JSON names each branch by its neighbourhood, never by its id.
    document = run_to_json(result, outcome.names)
    branches = document["attempts"][0]["branches"]
    assert sorted(b["branch"]["neighbourhood"] for b in branches) == ["Harbour", "Northside"]
    assert "neighbourhood_ids" not in json.dumps(document)


# ------------------------------------------------------------ no matches --


def test_a_query_nothing_matches_completes_with_no_candidates_and_no_error(
    corpus: Connection,
    settings: Settings,
    ids: dict[str, dict[str, int]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The input the whole agent loop is built on: over-constrained is a result.

    Each filter on its own matches listings; together they match none. The run
    has to end the way a successful one does -- no exception, nothing logged as
    a warning -- with an attempt that says what was searched and that it came
    back empty.
    """
    hood = ids["neighbourhoods"][NO_PRIVATE_ROOMS]
    private = ids["room_types"]["Private room"]
    assert count_where(corpus, sql.SQL("neighbourhood_id = %(hood)s"), {"hood": hood}) > 0
    assert count_where(corpus, sql.SQL("room_type_id = %(room)s"), {"room": private}) > 0
    both = sql.SQL("neighbourhood_id = %(hood)s AND room_type_id = %(room)s")
    assert count_where(corpus, both, {"hood": hood, "room": private}) == 0

    caplog.set_level(logging.DEBUG)
    outcome = run(settings, NOTHING_MATCHES_QUERY, NOTHING_MATCHES_BODY)
    result = outcome.result

    assert result.candidates == ()
    assert result.parsed.filters == Filters(neighbourhood_ids=(hood,), room_type_ids=(private,))
    (attempt,) = result.attempts
    assert attempt.filters == result.parsed.filters
    assert attempt.rows == 0
    assert [branch.rows for branch in attempt.branches] == [0]
    assert attempt.latency_ms > 0
    # Every listing was checked, so the empty result is proof and not a miss.
    assert attempt.exact and attempt.found_all
    assert not attempt.post_filtered
    # Thin, and with relaxing turned off there was nothing to do about it.
    assert result.stop_reason == "search_budget"
    assert result.unmet_filters == ("neighbourhoods", "room_types")

    warnings = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert warnings == [], f"an empty result was logged as a problem: {warnings}"

    assert "none: every searchable listing was checked, and none matches" in render_trace(
        result, outcome.names
    )
    document = run_to_json(result, outcome.names)
    assert document["candidates"] == []
    assert document["attempts"][0]["rows"] == 0


# --------------------------------------------------------- the JSON shape --


def test_the_json_of_a_real_run_has_the_documented_shape(settings: Settings) -> None:
    """Built from the database's own values, not from a run assembled by hand.

    A float4 column read back, a NULL, a lookup name: anything psycopg adapts
    to a type JSON cannot carry fails here, as does any key the code emits that
    `docs/ARCHITECTURE.md` does not document.
    """
    outcome = run(settings, DOCUMENTED_QUERY, DOCUMENTED_BODY)
    result = outcome.result
    document = run_to_json(result, outcome.names)

    # The comparison the unit tests make against the documented example, on a
    # real run: the same keys in the same order at every level.
    assert key_differences(documented_example(), document) == []

    # JSON-native all the way down: printed as `scout ask --json` prints it,
    # it parses back to the same document. A tuple or a Decimal would not.
    # `allow_nan=False` is stricter than the command, which would print a NaN
    # as `NaN` -- not JSON, and a real run has none to print.
    printed = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False)
    assert json.loads(printed) == document

    parse = document["parse"]
    assert document["query"] == DOCUMENTED_QUERY
    assert sorted(parse["filters"]["neighbourhoods"]) == ["Harbour", "Northside"]
    assert parse["filters"]["room_types"] == ["Entire home/apt"]
    # The name with no column stays out of the filters, listed once as unsupported.
    assert parse["filters"]["amenities"] == [WORKSPACE]
    assert parse["ungrounded"] == [{"field": "amenities", "value": UNINDEXED_AMENITY}]
    assert parse["unsupported_constraints"] == DOCUMENTED_BODY["unsupported_constraints"]
    assert [response["error"] for response in parse["responses"]] == [None]

    (attempt,) = document["attempts"]
    assert attempt["filters"] == parse["filters"]
    assert [branch["branch"] for branch in attempt["branches"]] == [{}]
    assert attempt["null_excluding_columns"] == ["price_gbp"]

    candidates = document["candidates"]
    assert candidates, "the documented shape needs a candidate to compare"
    assert [c["id"] for c in candidates] == [c.id for c in result.candidates]
    assert len(candidates) == attempt["rows"]
    # Every field of a candidate but its coordinates, which are an area rather
    # than an address and have no place in a pasted report.
    omitted = {"latitude", "longitude"}
    assert set(candidates[0]) == set(Candidate.__dataclass_fields__) - omitted
    assert [call["label"] for call in document["usage"]["calls"]] == ["parse", "answer"]
    assert document["usage"]["cost_usd"] > 0
    assert document["redacted"] is False


def test_the_redacted_json_of_a_real_run_loses_names_ids_and_search_text_and_nothing_else(
    settings: Settings,
) -> None:
    """`--json --redact`: what the bug-report template asks to be pasted.

    The redaction is an allowlist that fails closed, so a real value of a type
    it did not expect -- a price psycopg handed back as a Decimal, say -- would
    be dropped as quietly as a name is. On a real run, exactly the listing
    names, both ids, the search text, the closing explanation, the reasons and
    what guests wrote go, and everything else stays as it was.
    """
    outcome = run(settings, DOCUMENTED_QUERY, DOCUMENTED_BODY)
    document = run_to_json(outcome.result, outcome.names)
    redacted = redact_for_posting(document)

    assert redacted["redacted"] is True
    assert set(document) - set(redacted) == {"explanation"}
    changed = {key for key in redacted if redacted[key] != document[key]}
    assert changed == {"redacted", "attempts", "candidates", "tool_calls", "answer"}
    answer = document["answer"]
    assert answer["recommendations"], "nothing to redact"
    assert redacted["answer"] == answer | {
        "recommendations": [
            {k: v for k, v in item.items() if k not in {"reason", "quotes"}}
            for item in answer["recommendations"]
        ]
    }
    # Parse never saw a listing, so its semantic query stays. The search text an
    # attempt or a call records goes, because in agent mode it is written after the
    # agent has read the titles.
    (attempt,) = document["attempts"]
    assert redacted["attempts"] == [{k: v for k, v in attempt.items() if k != "semantic_query"}]
    (call,) = document["tool_calls"]
    kept = {k: v for k, v in call["arguments"].items() if k != "semantic_query"}
    assert redacted["tool_calls"] == [call | {"arguments": kept}]

    identifying = {"id", "source_listing_id", "name"}
    assert document["candidates"], "nothing to redact"
    assert redacted["candidates"] == [
        {k: v for k, v in candidate.items() if k not in identifying}
        for candidate in document["candidates"]
    ]
    posted = json.dumps(redacted, ensure_ascii=False)
    assert not [c.name for c in outcome.result.candidates if c.name in posted]


# ------------------------------------------------------- many queries --


def test_one_graph_and_one_set_of_services_serve_query_after_query(settings: Settings) -> None:
    """How the evaluation harness runs: services opened once, then query after query.

    Each run keeps its own records and its own bill, and the two parse requests share
    their cacheable prefix byte for byte. Anything in the system
    prompt or the response schema that varied by query -- the query itself, a
    timestamp, a set iterated in hash order -- would cost every query a cache
    miss, and the only symptom would be the bill. (Both runs share one
    vocabulary, so a vocabulary rendered unsorted is caught by the test of the
    request itself, not here.)
    """
    bodies = {MAIN_QUERY: MAIN_BODY, NOTHING_MATCHES_QUERY: NOTHING_MATCHES_BODY}

    def model(request: LlmRequest) -> FakeTurn:
        (block,) = request.messages[0].content
        assert isinstance(block, TextBlock)
        return the_model(bodies.get(block.text, {}))(request)

    backend = FakeBackend(router=model)
    with open_services(settings, backend) as services:
        first = run_query(MAIN_QUERY, services)
        second = run_query(NOTHING_MATCHES_QUERY, services)

    assert first.candidates and second.candidates == ()
    assert len(first.attempts) == len(second.attempts) == 1
    assert first.usage is not second.usage
    # Nothing was found the second time, so there was nothing to ask the model about.
    assert [call.label for call in first.usage.calls] == ["parse", "answer"]
    assert [call.label for call in second.usage.calls] == ["parse"]

    one, _, two = backend.calls
    assert one.system == two.system
    # As bytes, as the schema is sent: dict equality would ignore key order.
    assert json.dumps(one.response_schema) == json.dumps(two.response_schema)
    assert one.messages != two.messages


# ---------------------------------------------------------- the guard --


def test_the_guard_against_outbound_connections_bites(
    outbound_connections: list[str],
) -> None:
    """Otherwise "no network call" above would be a claim no test could fail.

    Each way in is tried: `create_connection` is what the Anthropic SDK's HTTP
    client calls, and `connect` and `connect_ex` on a socket are what a
    requests- or urllib3-based download calls.
    """
    address = ("192.0.2.1", 443)  # TEST-NET-1: routes nowhere, if it ever got that far.
    refused = "nothing but the database may be reached"
    with pytest.raises(AssertionError, match=refused):
        socket.create_connection(address, timeout=0.1)
    with socket.socket() as raw:
        # So that a guard which stopped biting fails fast instead of waiting on
        # the network for minutes.
        raw.settimeout(0.1)
        with pytest.raises(AssertionError, match=refused):
            raw.connect(address)
        with pytest.raises(AssertionError, match=refused):
            raw.connect_ex(address)
    assert outbound_connections == [repr(address)] * 3
    # Cleared, so the guard's own check passes for these deliberate attempts.
    outbound_connections.clear()
