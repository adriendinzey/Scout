"""The trace a person reads and the JSON shape a script relies on.

Both are pure functions of a finished run, so every case here is a run built by
hand: no graph, no database, no model. The trace is asserted line by line
where a line carries a fact -- what was parsed, what was searched, how many
came back, and every way a result can be weaker than it looks -- because a
trace that quietly stops saying "checked after the scan" reads exactly like a
complete search.

The JSON is asserted as a *shape*: the exact keys at every level, names rather
than ids, nothing that is not JSON-native, and agreement with the example in
`docs/ARCHITECTURE.md`, so the documented contract and the code cannot drift
apart without a failing test.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from scout import __version__
from scout.graph.parse import (
    Grounding,
    ParseAttempt,
    ParseResult,
    UngroundedValue,
    UnsupportedConstraint,
)
from scout.graph.state import RunResult, ToolCall, ToolRefusal
from scout.graph.trace import (
    OMITTED_CANDIDATE_FIELDS,
    SCHEMA_VERSION,
    SHOWN_CANDIDATES,
    WIDTH,
    LookupNames,
    describe_filters,
    filters_to_json,
    render_trace,
    run_to_json,
)
from scout.llm.pricing import Usage
from scout.llm.usage import UsageAccumulator
from scout.retrieval.filters import Filters, NearFilter
from scout.retrieval.search import Attempt, BranchRun, Candidate

ARCHITECTURE = Path(__file__).resolve().parents[2] / "docs" / "ARCHITECTURE.md"

HACKNEY, ISLINGTON, CAMDEN = 7, 9, 3
ENTIRE_HOME, PRIVATE_ROOM = 1, 2
GROUNDING = Grounding(
    city="London",
    neighbourhoods={"Hackney": HACKNEY, "Islington": ISLINGTON, "Camden": CAMDEN},
    room_types={"Entire home/apt": ENTIRE_HOME, "Private room": PRIVATE_ROOM},
    property_types={"Entire rental unit": 4},
    amenities=frozenset({"Dedicated workspace"}),
)
NAMES = LookupNames.from_grounding(GROUNDING)

QUERY = "quiet flat for two in Hackney or Islington under 150 a night with wifi"
FILTERS = Filters(
    neighbourhood_ids=(HACKNEY, ISLINGTON),
    room_type_ids=(ENTIRE_HOME,),
    max_price=150,
    min_accommodates=2,
)


def candidate(listing_id: int, distance: float, **fields: Any) -> Candidate:
    base = Candidate(
        id=listing_id,
        source_listing_id=1_000_000 + listing_id,
        name=f"Listing {listing_id}",
        distance=distance,
        neighbourhood="Hackney",
        room_type="Entire home/apt",
        property_type="Entire rental unit",
        latitude=51.54,
        longitude=-0.06,
        price_gbp=147.0,
        accommodates=2,
        bedrooms=1,
        beds=1,
        bathrooms=1.0,
        minimum_nights=2,
        rating=4.9,
        location_score=4.8,
        number_of_reviews=62,
        instant_bookable=None,
        host_is_superhost=False,
    )
    return replace(base, **fields)


def branch(field: str, lookup_id: int, rows: int, latency_ms: float) -> BranchRun:
    return BranchRun(branch=MappingProxyType({field: lookup_id}), rows=rows, latency_ms=latency_ms)


def attempt(**fields: Any) -> Attempt:
    base = Attempt(
        filters=FILTERS,
        semantic_query="quiet flat",
        limit=100,
        ef_search=100,
        branches=(
            branch("neighbourhood_ids", HACKNEY, 30, 41.0),
            branch("neighbourhood_ids", ISLINGTON, 17, 12.0),
        ),
        requested_branches=2,
        fanout_capped=False,
        post_filter_columns=(),
        null_excluding_columns=("price_gbp",),
        rows=47,
        cold=False,
        embed_ms=8.0,
        latency_ms=62.0,
    )
    return replace(base, **fields)


def parsed(**fields: Any) -> ParseResult:
    base = ParseResult(
        filters=FILTERS,
        semantic_query="quiet flat",
        unsupported_constraints=(
            UnsupportedConstraint(constraint="with wifi", reason="Scout has no filter for wifi"),
        ),
        ungrounded=(UngroundedValue("amenities", "Wifi"),),
        attempts=(ParseAttempt(raw_output='{"max_price": 150}'),),
    )
    return replace(base, **fields)


def usage(*calls: Usage) -> UsageAccumulator:
    accumulator = UsageAccumulator()
    for call in calls:
        accumulator.record_usage("parse", "claude-haiku-4-5", call)
    return accumulator


def run(**fields: Any) -> RunResult:
    candidates = fields.pop("candidates", tuple(candidate(i, 0.5 + i / 100) for i in range(1, 4)))
    base = RunResult(
        query=QUERY,
        parsed=parsed(),
        candidates=candidates,
        attempts=(attempt(rows=len(candidates)),),
        tool_calls=(),
        stop_reason=None,
        usage=usage(Usage(input_tokens=1412, output_tokens=96)),
        parse_ms=840.0,
        elapsed_ms=1204.0,
    )
    return replace(base, **fields)


#: One call that ran and one that was refused: between them, every key a tool
#: call has.
TOOL_CALLS = (
    ToolCall(
        name="count_matches",
        arguments=MappingProxyType({"max_price": 185}),
        result=MappingProxyType({"count": 57}),
        error=None,
        latency_ms=12.0,
        repeated=False,
        turn=1,
    ),
    ToolCall(
        name="search_listings",
        arguments=None,
        result=None,
        error=ToolRefusal(code="unknown_name", fields=("neighbourhoods",)),
        latency_ms=0.4,
        repeated=False,
        turn=2,
    ),
)


def lines_of(text: str) -> list[str]:
    return text.splitlines()


def line_starting(text: str, prefix: str) -> str:
    matches = [line for line in lines_of(text) if line.startswith(prefix)]
    assert len(matches) == 1, f"expected one line starting {prefix!r}, got {matches}"
    return matches[0]


# --- Filters, as a person reads them ---------------------------------------------


def test_filters_are_named_in_field_order_with_units() -> None:
    filters = Filters(
        neighbourhood_ids=(HACKNEY, ISLINGTON),
        room_type_ids=(PRIVATE_ROOM,),
        min_price=40,
        max_price=150.5,
        min_accommodates=2,
        min_rating=4.7,
        host_is_superhost=True,
        instant_bookable=False,
        amenities=("Dedicated workspace",),
        near=NearFilter(latitude=51.5, longitude=-0.12, radius_km=2),
    )

    assert describe_filters(filters, NAMES) == (
        "neighbourhoods=[Hackney, Islington], room_types=[Private room], min_price=£40, "
        "max_price=£150.5, min_accommodates=2, min_rating=4.7, instant_bookable=false, "
        "host_is_superhost=true, amenities=[Dedicated workspace], "
        "near=51.5000,-0.1200 within 2 km"
    )


def test_a_float4_bound_reads_as_written() -> None:
    # 4.7 is what the user and the filter said; 4.7000000000000002 is noise.
    assert describe_filters(Filters(min_rating=4.7), NAMES) == "min_rating=4.7"


def test_an_empty_filter_set_says_the_whole_corpus_is_in_play() -> None:
    assert describe_filters(Filters(), NAMES) == "nothing constrained: every listing is a candidate"


def test_a_lookup_id_outside_the_vocabulary_is_shown_as_unknown_not_dropped() -> None:
    filters = Filters(neighbourhood_ids=(HACKNEY, 999))

    assert describe_filters(filters, NAMES) == "neighbourhoods=[Hackney, <unknown id 999>]"
    assert NAMES.name("neighbourhood_ids", 999) == "<unknown id 999>"


# --- The trace -------------------------------------------------------------------


def test_the_trace_says_what_was_asked_parsed_and_could_not_be_expressed() -> None:
    text = render_trace(run(), NAMES)

    assert line_starting(text, "Query:") == f"Query:       {QUERY}"
    assert line_starting(text, "Parsed:") == (
        "Parsed:      neighbourhoods=[Hackney, Islington], room_types=[Entire home/apt], "
        "max_price=£150,"
    )
    assert "             min_accommodates=2" in lines_of(text)
    assert line_starting(text, "Semantic:") == "Semantic:    quiet flat"
    assert line_starting(text, "Unsupported:") == (
        'Unsupported: "with wifi" (Scout has no filter for wifi)'
    )


def test_every_unsupported_ask_gets_its_own_line_under_one_label() -> None:
    asks = (
        UnsupportedConstraint(constraint="free in June", reason="dates are not searchable"),
        UnsupportedConstraint(constraint="Atlantis", reason="not a neighbourhood Scout knows"),
    )
    text = render_trace(run(parsed=parsed(unsupported_constraints=asks)), NAMES)

    index = lines_of(text).index('Unsupported: "free in June" (dates are not searchable)')
    assert lines_of(text)[index + 1] == '             "Atlantis" (not a neighbourhood Scout knows)'


def test_no_unsupported_line_when_everything_was_expressible() -> None:
    text = render_trace(run(parsed=parsed(unsupported_constraints=())), NAMES)

    assert "Unsupported:" not in text


def test_a_rejected_parse_answer_is_shown_with_why() -> None:
    responses = (
        ParseAttempt(raw_output='{"min_rating": 7}', error="min_rating: at most 5"),
        ParseAttempt(raw_output='{"min_rating": 4.5}'),
    )
    text = render_trace(run(parsed=parsed(attempts=responses)), NAMES)

    assert line_starting(text, "Parse:") == (
        "Parse:       answer 1 was rejected and retried: min_rating: at most 5"
    )


def test_an_attempt_shows_branches_rows_and_latency() -> None:
    text = render_trace(run(attempts=(attempt(),)), NAMES)

    assert line_starting(text, "Attempt 1:") == (
        "Attempt 1:   2 branches, 47 rows, 62 ms (embedding 8 ms)"
    )
    assert "               neighbourhood=Hackney: 30 rows in 41 ms" in lines_of(text)
    assert "               neighbourhood=Islington: 17 rows in 12 ms" in lines_of(text)


def test_a_single_statement_lists_no_branches() -> None:
    single = attempt(branches=(BranchRun(MappingProxyType({}), 5, 9.0),), requested_branches=1)
    text = render_trace(run(attempts=(single,)), NAMES)

    assert "1 branch, 47 rows" in line_starting(text, "Attempt 1:")
    assert "rows in" not in text


def test_a_cold_attempt_says_so() -> None:
    text = render_trace(run(attempts=(attempt(cold=True, latency_ms=336.0),)), NAMES)

    assert "cold: the first search on this connection" in text


def test_every_way_a_result_is_weaker_than_it_looks_is_stated() -> None:
    weakened = attempt(
        branches=(BranchRun(MappingProxyType({}), 5, 22.0),),
        requested_branches=6,
        fanout_capped=True,
        post_filter_columns=("neighbourhood_id", "room_type_id"),
        null_excluding_columns=("bedrooms", "price_gbp"),
    )
    text = " ".join(render_trace(run(attempts=(weakened,)), NAMES).split())

    assert "fan-out capped: 6 branches were needed" in text
    assert "checked after the scan: neighbourhood_id, room_type_id" in text
    assert "Only the 100 closest listings were checked" in text
    assert "a short result does not mean fewer listings match" in text
    assert "excludes listings with no bedrooms, price_gbp" in text


def test_a_clean_attempt_states_no_caveats() -> None:
    clean = attempt(null_excluding_columns=())
    text = render_trace(run(attempts=(clean,)), NAMES)

    assert "after the scan" not in text
    assert "fan-out" not in text
    assert "excludes" not in text


def test_an_attempt_that_searched_other_filters_than_parse_shows_them() -> None:
    relaxed = attempt(filters=FILTERS.model_copy(update={"max_price": 185.0}))
    text = render_trace(run(attempts=(attempt(), relaxed)), NAMES)

    assert line_starting(text, "Attempt 2:")
    flat = " ".join(text.split())
    assert flat.count("searched ") == 1
    assert (
        "searched neighbourhoods=[Hackney, Islington], room_types=[Entire home/apt], "
        "max_price=£185, min_accommodates=2" in flat
    )


def test_candidates_are_listed_closest_first_with_the_fields_a_filter_tests() -> None:
    candidates = (
        candidate(1, 0.5921, name="Bright flat by the park"),
        candidate(2, 0.6, price_gbp=None, rating=None, number_of_reviews=0, bedrooms=None),
        candidate(3, 0.61, rating=None, number_of_reviews=3, price_gbp=1267.0),
    )
    text = render_trace(run(candidates=candidates), NAMES)
    listed = lines_of(text)

    first = listed.index("   1   0.592  Bright flat by the park")
    assert listed[first + 1] == (
        "              £147/night · sleeps 2 · 1 bedroom · 4.90 from 62 reviews · "
        "Entire home/apt · Hackney"
    )
    assert (
        "no price · sleeps 2 · no reviews ·" in listed[listed.index("   2   0.600  Listing 2") + 1]
    )
    assert "£1,267/night" in text
    assert "unrated, 3 reviews" in text
    assert line_starting(text, "Results:") == "Results:     3 listings, closest first."


def test_only_the_first_few_candidates_are_printed() -> None:
    many = tuple(candidate(i, i / 100) for i in range(1, 31))
    text = render_trace(run(candidates=many), NAMES)

    assert f"Showing {SHOWN_CANDIDATES}; --json has all." in " ".join(text.split())
    assert f"{SHOWN_CANDIDATES:>4}   " in text
    assert f"{SHOWN_CANDIDATES + 1:>4}   " not in text


def test_a_redacted_trace_points_at_the_redacted_json() -> None:
    many = tuple(candidate(i, i / 100) for i in range(1, 31))
    text = " ".join(render_trace(run(candidates=many), NAMES, redact=True).split())

    assert f"Showing {SHOWN_CANDIDATES}; --json --redact has all." in text


def test_a_full_candidate_pool_is_not_presented_as_a_count_of_matches() -> None:
    full = tuple(candidate(i, i / 1000) for i in range(1, 101))
    text = " ".join(render_trace(run(candidates=full), NAMES).split())

    assert "100 listings, closest first. 100 is the most one search returns" in text
    assert "so more may match" in text


def test_only_a_search_that_filled_its_limit_says_more_may_match() -> None:
    """Candidates come from every search, so their number says nothing about one."""
    gathered = tuple(candidate(i, 0.5 + i / 100) for i in range(1, 26))
    short = render_trace(
        run(
            candidates=gathered,
            attempts=(attempt(rows=20, limit=20), attempt(rows=12, limit=20)),
        ),
        NAMES,
    )
    full = render_trace(
        run(
            candidates=gathered,
            attempts=(attempt(rows=12, limit=20), attempt(rows=20, limit=20)),
        ),
        NAMES,
    )

    assert "25 listings, closest first. Showing 10" in short
    assert "25 listings, closest first. 20 is the most one search returns" in full


def test_searches_for_different_things_are_not_called_closest_first() -> None:
    text = render_trace(
        run(attempts=(attempt(rows=3), attempt(rows=3, semantic_query="flat by a park"))), NAMES
    )

    assert line_starting(text, "Results:") == "Results:     3 listings, the latest search's first."


def test_no_match_is_reported_as_a_result() -> None:
    text = render_trace(run(candidates=(), attempts=(attempt(rows=0),)), NAMES)

    assert line_starting(text, "Results:") == "Results:     the search returned no listings"


def test_no_match_after_a_post_filter_says_more_may_exist() -> None:
    post_filtered = attempt(rows=0, post_filter_columns=("has_gym",))
    text = " ".join(render_trace(run(candidates=(), attempts=(post_filtered,)), NAMES).split())

    assert "returned no listings. Some conditions were checked after the scan" in text


def test_a_long_name_is_cut_with_an_ellipsis_and_every_line_fits() -> None:
    long_name = "An extraordinarily long listing title " * 4
    asks = (UnsupportedConstraint(constraint="x " * 80, reason="a very long reason"),)
    text = render_trace(
        run(
            candidates=(candidate(1, 0.5, name=long_name, neighbourhood="Kensington and Chelsea"),),
            parsed=parsed(unsupported_constraints=asks),
        ),
        NAMES,
    )

    assert all(len(line) <= WIDTH for line in lines_of(text))
    assert "…" in line_starting(text, "   1   0.500  An extraordinarily")


def test_a_wrapped_detail_line_never_splits_a_neighbourhood_name() -> None:
    wide = candidate(
        1,
        0.5,
        price_gbp=1325.0,
        accommodates=10,
        bedrooms=3,
        number_of_reviews=19,
        neighbourhood="Richmond upon Thames",
    )
    listed = lines_of(render_trace(run(candidates=(wide,)), NAMES))

    assert any(
        line.strip() == "Richmond upon Thames" or line.endswith("Richmond upon Thames")
        for line in listed
    )


def test_control_characters_in_a_listing_name_never_reach_the_terminal() -> None:
    hostile = candidate(1, 0.5, name="Cosy flat\x1b]0;pwned\x07\x1b[2J by the park")
    asks = (UnsupportedConstraint(constraint="a\x1b[31m red\x1b[0m door", reason="no filter"),)
    text = render_trace(
        run(candidates=(hostile,), parsed=parsed(unsupported_constraints=asks)), NAMES
    )

    assert "\x1b" not in text
    assert "\x07" not in text
    assert "Cosy flat]0;pwned[2J by the park" in text
    assert '"a[31m red[0m door"' in text


def test_bidirectional_overrides_cannot_reorder_a_line() -> None:
    reversed_name = candidate(1, 0.5, name="Cosy flat \u202e0001£ ylthgin\u202c by the park")
    text = render_trace(run(candidates=(reversed_name,)), NAMES)

    assert not set(text) & {"\u202a", "\u202b", "\u202c", "\u202d", "\u202e", "\u2066", "\u2069"}
    assert "Cosy flat 0001£ ylthgin by the park" in text


def test_the_totals_line_says_how_long_and_what_it_cost() -> None:
    cached = usage(Usage(input_tokens=1412, output_tokens=96, cache_read_tokens=1300))
    text = render_trace(run(usage=cached), NAMES)
    totals = lines_of(text)[-1]

    assert totals.startswith("Took 1.2 s: parse 840 ms in 1 call, search 62 ms. ")
    assert "1,412 input + 96 output tokens (1,300 read from cache)" in totals
    assert re.search(r"\$0\.\d{4}$", totals)


def test_startup_is_reported_apart_from_the_run() -> None:
    text = render_trace(run(), NAMES, startup_ms=6900.0)

    assert lines_of(text)[-2].startswith("Took 1.2 s:")
    assert lines_of(text)[-1] == (
        "Startup 6.9 s before that: the embedding model and the connection pool, loaded once "
        "per process."
    )
    assert "Startup" not in render_trace(run(), NAMES)


def test_the_trace_is_byte_identical_for_the_same_run() -> None:
    assert render_trace(run(), NAMES) == render_trace(run(), NAMES)


# --- The JSON shape --------------------------------------------------------------

TOP_LEVEL_KEYS = [
    "schema_version",
    "scout_version",
    "redacted",
    "query",
    "parse",
    "attempts",
    "candidates",
    "tool_calls",
    "stop_reason",
    "usage",
    "elapsed_ms",
]

FILTER_KEYS = [
    "neighbourhoods",
    "room_types",
    "property_types",
    "min_price",
    "max_price",
    "min_accommodates",
    "min_bedrooms",
    "min_beds",
    "min_bathrooms",
    "max_minimum_nights",
    "min_rating",
    "min_location_score",
    "min_reviews",
    "instant_bookable",
    "host_is_superhost",
    "amenities",
    "near",
]


def test_the_top_level_keys_are_the_documented_ones_in_order() -> None:
    document = run_to_json(run(), NAMES)

    assert list(document) == TOP_LEVEL_KEYS
    assert document["schema_version"] == SCHEMA_VERSION == 1
    assert document["scout_version"] == __version__


def test_every_filter_key_is_present_whether_constrained_or_not() -> None:
    assert list(filters_to_json(Filters(), NAMES)) == FILTER_KEYS
    assert list(filters_to_json(FILTERS, NAMES)) == FILTER_KEYS


def test_a_new_filter_field_cannot_slip_into_the_json_undocumented() -> None:
    # Filters' own field list, with the three id fields renamed to names. A
    # field added to Filters appears in the JSON on its own, and fails here
    # until FILTER_KEYS and the documented example are updated with it.
    renamed = {
        "neighbourhood_ids": "neighbourhoods",
        "room_type_ids": "room_types",
        "property_type_ids": "property_types",
    }
    assert [renamed.get(field, field) for field in Filters.model_fields] == FILTER_KEYS


def test_lookups_appear_as_names_never_ids() -> None:
    document = run_to_json(run(), NAMES)

    assert document["parse"]["filters"]["neighbourhoods"] == ["Hackney", "Islington"]
    assert document["parse"]["filters"]["room_types"] == ["Entire home/apt"]
    assert [b["branch"] for b in document["attempts"][0]["branches"]] == [
        {"neighbourhood": "Hackney"},
        {"neighbourhood": "Islington"},
    ]
    assert "neighbourhood_ids" not in json.dumps(document)


def test_unconstrained_filters_are_null_or_empty() -> None:
    filters = filters_to_json(Filters(), NAMES)

    assert filters["neighbourhoods"] == filters["amenities"] == []
    assert filters["max_price"] is None
    assert filters["near"] is None


def test_a_near_filter_is_serialized_as_its_three_numbers() -> None:
    near = NearFilter(latitude=51.5, longitude=-0.12, radius_km=2)

    assert filters_to_json(Filters(near=near), NAMES)["near"] == {
        "latitude": 51.5,
        "longitude": -0.12,
        "radius_km": 2.0,
    }


def test_parse_carries_every_response_and_the_ungrounded_names() -> None:
    responses = (
        ParseAttempt(raw_output='{"min_rating": 7}', error="min_rating: at most 5"),
        ParseAttempt(raw_output='{"min_rating": 4.5}'),
    )
    document = run_to_json(run(parsed=parsed(attempts=responses)), NAMES)

    assert document["parse"]["responses"] == [
        {"raw_output": '{"min_rating": 7}', "error": "min_rating: at most 5"},
        {"raw_output": '{"min_rating": 4.5}', "error": None},
    ]
    assert document["parse"]["ungrounded"] == [{"field": "amenities", "value": "Wifi"}]
    assert document["parse"]["unsupported_constraints"] == [
        {"constraint": "with wifi", "reason": "Scout has no filter for wifi"}
    ]
    assert document["parse"]["latency_ms"] == 840.0


def test_an_attempt_carries_its_record_in_full() -> None:
    record = run_to_json(run(), NAMES)["attempts"][0]

    assert record == {
        "filters": filters_to_json(FILTERS, NAMES),
        "semantic_query": "quiet flat",
        "limit": 100,
        "ef_search": 100,
        "branches": [
            {"branch": {"neighbourhood": "Hackney"}, "rows": 30, "latency_ms": 41.0},
            {"branch": {"neighbourhood": "Islington"}, "rows": 17, "latency_ms": 12.0},
        ],
        "requested_branches": 2,
        "fanout_capped": False,
        "post_filter_columns": [],
        "null_excluding_columns": ["price_gbp"],
        "rows": 3,
        "cold": False,
        "embed_ms": 8.0,
        "latency_ms": 62.0,
    }


def test_candidates_carry_every_field_but_their_coordinates() -> None:
    document = run_to_json(run(), NAMES)
    first = document["candidates"][0]

    assert {"latitude", "longitude"} == OMITTED_CANDIDATE_FIELDS
    assert not OMITTED_CANDIDATE_FIELDS & set(first)
    assert set(first) == set(Candidate.__dataclass_fields__) - OMITTED_CANDIDATE_FIELDS
    assert first["name"] == "Listing 1"
    assert first["price_gbp"] == 147.0
    assert [c["id"] for c in document["candidates"]] == [1, 2, 3]


def test_usage_carries_each_call_and_the_totals() -> None:
    priced = usage(
        Usage(input_tokens=1000, output_tokens=50), Usage(input_tokens=1100, output_tokens=60)
    )
    block = run_to_json(run(usage=priced), NAMES)["usage"]

    assert [call["label"] for call in block["calls"]] == ["parse", "parse"]
    assert set(block["calls"][0]) == {
        "label",
        "model",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "cost_usd",
    }
    assert block["input_tokens"] == 2100
    assert block["output_tokens"] == 110
    assert block["cost_usd"] == pytest.approx(priced.total_cost_usd)
    assert block["cost_usd"] > 0


def test_the_loop_fields_are_present_before_any_loop_sets_them() -> None:
    document = run_to_json(run(), NAMES)

    assert document["tool_calls"] == []
    assert document["stop_reason"] is None


def test_a_tool_call_and_a_stop_reason_serialize_when_a_loop_sets_them() -> None:
    document = run_to_json(run(tool_calls=TOOL_CALLS, stop_reason="tool_budget"), NAMES)

    assert document["tool_calls"] == [
        {
            "name": "count_matches",
            "arguments": {"max_price": 185},
            "result": {"count": 57},
            "error": None,
            "latency_ms": 12.0,
            "repeated": False,
            "turn": 1,
        },
        {
            "name": "search_listings",
            "arguments": None,
            "result": None,
            "error": {"code": "unknown_name", "fields": ["neighbourhoods"]},
            "latency_ms": 0.4,
            "repeated": False,
            "turn": 2,
        },
    ]
    assert document["stop_reason"] == "tool_budget"


def test_the_document_survives_a_round_trip_through_json() -> None:
    document = run_to_json(run(tool_calls=TOOL_CALLS), NAMES)

    assert json.loads(json.dumps(document)) == document


# --- The documented example and the code agree -----------------------------------


def documented_example() -> dict[str, Any]:
    """The JSON example under "The `--json` shape" in docs/ARCHITECTURE.md."""
    text = ARCHITECTURE.read_text(encoding="utf-8")
    section = text[text.index("#### The `--json` shape") :]
    block = re.search(r"```json\n(.*?)\n```", section, re.DOTALL)
    assert block, "docs/ARCHITECTURE.md has no JSON example under the --json shape"
    example: dict[str, Any] = json.loads(block.group(1))
    return example


def key_differences(documented: Any, emitted: Any, path: str = "$") -> list[str]:
    """Every place the two documents disagree on keys, at any depth.

    Values are not compared -- the example is illustrative -- but wherever
    both sides have an object, they must have the same keys in the same order,
    and wherever both have a non-empty list, its first elements must agree.
    """
    if isinstance(documented, dict) and isinstance(emitted, dict):
        if list(documented) != list(emitted):
            return [f"{path}: documented {list(documented)}, emitted {list(emitted)}"]
        return [
            difference
            for key in documented
            for difference in key_differences(documented[key], emitted[key], f"{path}.{key}")
        ]
    if isinstance(documented, list) and isinstance(emitted, list) and documented and emitted:
        return key_differences(documented[0], emitted[0], f"{path}[0]")
    return []


def test_the_documented_example_has_exactly_the_keys_the_code_emits() -> None:
    emitted = run_to_json(run(), NAMES)

    assert key_differences(documented_example(), emitted) == []


def documented_tool_calls() -> list[dict[str, Any]]:
    """The two calls under "One tool call" in docs/ARCHITECTURE.md."""
    text = ARCHITECTURE.read_text(encoding="utf-8")
    section = text[text.index("##### One tool call") :]
    block = re.search(r"```json\n(.*?)\n```", section, re.DOTALL)
    assert block, "docs/ARCHITECTURE.md has no JSON example of a tool call"
    calls: list[dict[str, Any]] = json.loads(block.group(1))
    return calls


def test_the_documented_tool_calls_have_exactly_the_keys_the_code_emits() -> None:
    ran, refused = documented_tool_calls()
    emitted_ran, emitted_refused = run_to_json(run(tool_calls=TOOL_CALLS), NAMES)["tool_calls"]

    assert list(ran) == list(emitted_ran)
    assert key_differences(refused, emitted_refused) == []
    # Which is null is what tells the two apart.
    assert (ran["error"], refused["arguments"], refused["result"]) == (None, None, None)


def test_the_key_comparison_catches_a_drift() -> None:
    emitted = run_to_json(run(), NAMES)
    drifted = json.loads(json.dumps(emitted))
    del drifted["attempts"][0]["branches"][0]["latency_ms"]
    drifted["parse"]["filters"]["max_nightly_price"] = drifted["parse"]["filters"].pop("max_price")

    differences = key_differences(drifted, emitted)

    assert any(d.startswith("$.parse.filters:") for d in differences)
    assert any(d.startswith("$.attempts[0].branches[0]:") for d in differences)


def test_the_documented_example_states_the_current_schema_version() -> None:
    assert documented_example()["schema_version"] == SCHEMA_VERSION
