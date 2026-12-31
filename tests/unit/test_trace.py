"""The trace a person reads and the JSON shape a script relies on.

Both are pure functions of a finished run, so every case here is a run built by
hand: no graph, no database, no model. The trace is asserted line by line
where a line carries a fact -- what was parsed, what each step changed, how many
came back, why the run stopped, what it cost, and every way a result can be
weaker than it looks -- because a trace that quietly stops saying "checked after
the scan" reads exactly like a complete search.

The JSON is asserted as a *shape*: the exact keys at every level, names rather
than ids, nothing that is not JSON-native, and agreement with the example in
`docs/ARCHITECTURE.md`, so the documented contract and the code cannot drift
apart without a failing test.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import date
from decimal import Decimal
from types import MappingProxyType
from typing import Any, get_args

import pytest

from scout import __version__
from scout.config import SearchMode
from scout.graph.answer import Brief, answer_from, build_request
from scout.graph.evidence import Evidence
from scout.graph.offers import shortlist
from scout.graph.parse import (
    Grounding,
    ParseAttempt,
    ParseResult,
    UngroundedValue,
    UnsupportedConstraint,
)
from scout.graph.relaxation import AppliedRelaxation, DropFilter, MoveBound
from scout.graph.state import (
    Answer,
    AnswerTimes,
    GuestQuote,
    Recommendation,
    RunResult,
    RunStopReason,
    ToolCall,
    ToolRefusal,
)
from scout.graph.trace import (
    OMITTED_CANDIDATE_FIELDS,
    REDACTED_EXPLANATION,
    REDACTED_SEARCH,
    SCHEMA_VERSION,
    SHOWN_CANDIDATES,
    WIDTH,
    LookupNames,
    describe_filters,
    describe_spend,
    dollar_limit,
    filters_to_json,
    render_answer,
    render_run,
    render_trace,
    run_to_json,
    tool_arguments,
)
from scout.llm.fake_backend import FakeBackend, json_turn
from scout.llm.pricing import Usage
from scout.llm.usage import UsageAccumulator
from scout.retrieval.filters import Filters, NearFilter
from scout.retrieval.query import _NULLABLE_COLUMNS
from scout.retrieval.ranking import RankedListing
from scout.retrieval.search import Attempt, BranchRun, Candidate
from scout.tools import ToolErrorCode
from scout.tools.detail import ReviewExcerpt
from tests.documented_shape import (
    ARCHITECTURE,
    documented_example,
    documented_relaxation,
    documented_tool_calls,
    documented_trace,
    key_differences,
)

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
    return BranchRun(
        MappingProxyType({field: lookup_id}), rows=rows, latency_ms=latency_ms, from_index=True
    )


def every_listing(rows: int, **fields: Any) -> Attempt:
    """A search as it runs by default: one statement, and no index in it."""
    return attempt(
        ef_search=None,
        branches=(BranchRun(MappingProxyType({}), rows, 90.0, from_index=False),),
        null_excluding_columns=(),
        index_rows=None,
        exact=True,
        rows=rows,
        **fields,
    )


def attempt(**fields: Any) -> Attempt:
    """A search with Brindle's index, unless ``fields`` say otherwise."""
    base = Attempt(
        filters=FILTERS,
        semantic_query="quiet flat",
        limit=100,
        ef_search=100,
        branches=(
            branch("neighbourhood_ids", HACKNEY, 30, 41.0),
            branch("neighbourhood_ids", ISLINGTON, 17, 12.0),
        ),
        post_filter_columns=(),
        null_excluding_columns=("price_gbp",),
        index_rows=47,
        exact=False,
        rows=47,
        embed_ms=8.0,
        latency_ms=62.0,
    )
    return replace(base, **fields)


def parsed(**fields: Any) -> ParseResult:
    base = ParseResult(
        filters=FILTERS,
        semantic_query="quiet flat",
        unsupported_constraints=(
            UnsupportedConstraint(
                constraint="with wifi", reason="Scout has no filter for wifi", kind="amenity"
            ),
        ),
        ungrounded=(UngroundedValue("amenities", "Wifi"),),
        attempts=(ParseAttempt(raw_output='{"max_price": 150}'),),
    )
    return replace(base, **fields)


def usage(
    *calls: Usage, agent: tuple[Usage, ...] = (), answer: tuple[Usage, ...] = ()
) -> UsageAccumulator:
    accumulator = UsageAccumulator()
    for call in calls:
        accumulator.record_usage("parse", "claude-haiku-5-5", call)
    for call in agent:
        accumulator.record_usage("agent", "claude-haiku-5-5", call)
    for call in answer:
        accumulator.record_usage("answer", "claude-haiku-5-5", call)
    return accumulator


def tool_call(name: str, arguments: dict[str, Any], result: dict[str, Any], **fields: Any) -> Any:
    base = ToolCall(
        name=name,
        arguments=MappingProxyType(arguments),
        result=MappingProxyType(result),
        error=None,
        latency_ms=12.0,
        repeated=False,
        turn=1,
    )
    return replace(base, **fields)


def search_call(made: Attempt) -> ToolCall:
    """The call behind an attempt, as either mode records it."""
    return tool_call(
        "search_listings",
        {
            **tool_arguments(made.filters, NAMES),
            "semantic_query": made.semantic_query,
            "limit": made.limit,
        },
        {"returned": made.rows, "limit": made.limit},
        latency_ms=made.latency_ms + 1,
    )


def count_call(count: int, **changed: Any) -> ToolCall:
    """A count of the request's filters with ``changed`` on top. ``None`` drops one."""
    filters = FILTERS.model_copy(update=changed)
    return tool_call("count_matches", tool_arguments(filters, NAMES), {"count": count})


def run(**fields: Any) -> RunResult:
    """A finished agent run. Its searches come with their tool calls unless a test sets those."""
    candidates = fields.pop("candidates", tuple(candidate(i, 0.5 + i / 100) for i in range(1, 4)))
    attempts = fields.pop("attempts", (attempt(rows=len(candidates)),))
    base = RunResult(
        query=QUERY,
        mode="agent",
        parsed=parsed(),
        candidates=candidates,
        attempts=attempts,
        tool_calls=tuple(search_call(made) for made in attempts),
        relaxations=(),
        stop_reason="finished",
        explanation=EXPLANATION,
        unmet_filters=(),
        answer=an_answer(*candidates),
        answer_times=AnswerTimes(rank_ms=15.0, reviews_ms=11.0, write_ms=4200.0),
        thin_threshold=5,
        usage=usage(Usage(input_tokens=1412, output_tokens=96)),
        parse_ms=840.0,
        elapsed_ms=1204.0,
    )
    return replace(base, **fields)


def an_answer(*found: Candidate) -> Answer:
    """The first of ``found`` recommended, with everything a recommendation can carry."""
    return Answer(
        opening=("I searched up to £150 a night.", "I can't check \u201cfree in June\u201d."),
        recommendations=tuple(
            Recommendation(
                listing=RankedListing(listing, missed=("min_rating",)),
                trade="If a rating of 4.20 would do, under the 4.5 I looked for",
                price="£147 a night",
                listed=("Dedicated workspace",),
                not_listed=("Crib",),
                reason="One guest found the street quiet.",
                quotes=(GuestQuote(("The street is quiet.",), date(2026, 5, 1)),),
                facts=("Sleeps 2 guests.",),
                dropped=None,
                has_reviews=True,
            )
            for listing in found[:1]
        ),
    )


EXPLANATION = "I searched Hackney and Islington up to £150 and changed nothing."

LOOSER = FILTERS.model_copy(update={"max_price": 172.5})
#: What the fixed path records when it raises the ceiling once.
RAISED = AppliedRelaxation(
    relaxation=MoveBound(field="max_price"),
    filters=LOOSER,
    matches_before=2,
    matches_after=9,
    reason="raised max_price from £150 to £172.5 (matching listings: 2 before, 9 after)",
)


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


# --- The trace: what was asked ------------------------------------------------------


def flat(text: str) -> str:
    """The text on one line, for a sentence that wraps."""
    return " ".join(text.split())


def test_the_trace_says_what_was_asked_parsed_and_could_not_be_expressed() -> None:
    text = render_trace(run(), NAMES)

    assert line_starting(text, "Query:") == f"Query:       {QUERY}"
    assert line_starting(text, "Parsed:") == (
        "Parsed:      neighbourhoods=[Hackney, Islington], room_types=[Entire home/apt], "
        "max_price=£150,"
    )
    assert "             min_accommodates=2" in lines_of(text)
    assert line_starting(text, "Search text:") == 'Search text: "quiet flat"'
    assert line_starting(text, "Unsupported:") == (
        'Unsupported: "with wifi" (Scout has no filter for wifi)'
    )


def test_the_trace_says_which_mode_ran_and_who_was_choosing() -> None:
    assert line_starting(render_trace(run(), NAMES), "Mode:") == (
        "Mode:        agent (Claude chooses each step)"
    )
    assert line_starting(render_trace(run(mode="fixed"), NAMES), "Mode:") == (
        "Mode:        fixed (hardcoded rules choose each step)"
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


# --- The trace: the steps ---------------------------------------------------------------


def steps(result: RunResult, *, redact: bool = False) -> list[str]:
    """The lines between the table's header and the reason the run stopped."""
    listed = lines_of(render_trace(result, NAMES, redact=redact))
    start = next(i for i, line in enumerate(listed) if line.startswith(" #  Tool"))
    end = next(i for i, line in enumerate(listed) if line.startswith("Stopped:"))
    return listed[start + 1 : end - 1]


def test_every_tool_call_is_a_step_with_what_changed_what_came_back_and_how_long() -> None:
    raised = attempt(filters=LOOSER, branches=(), null_excluding_columns=(), rows=11, limit=11)
    result = run(
        attempts=(raised,),
        tool_calls=(
            count_call(3),
            count_call(9, max_price=172.5),
            tool_call(
                "field_stats",
                {**tool_arguments(FILTERS.model_copy(update={"max_price": None}), NAMES)}
                | {"field": "price"},
                {"matches": 400, "non_null": 400, "min": 38.0, "median": 180.0, "max": 1833.0},
                latency_ms=44.0,
            ),
            search_call(raised),
        ),
    )

    assert steps(result) == [
        " 1  count_matches    as asked                                         3 matches"
        "                12 ms",
        " 2  count_matches    max_price £150 → £172.5                          9 matches"
        "                12 ms",
        " 3  field_stats      price: without max_price                         median £180, from"
        " £38    44 ms",
        "                                                                      to £1,833",
        " 4  search_listings  max_price £150 → £172.5                          11 listings"
        " (limit)      63 ms",
    ]


@pytest.mark.parametrize(
    ("changed", "shown"),
    [
        ({}, "as asked"),
        # The tools sort names and Parse keeps them by id. That is not a change.
        ({"neighbourhood_ids": (ISLINGTON, HACKNEY)}, "as asked"),
        ({"max_price": 185}, "max_price £150 → £185"),
        ({"max_price": None}, "without max_price"),
        ({"room_type_ids": ()}, "without room_types"),
        ({"max_price": None, "room_type_ids": ()}, "without room_types and max_price"),
        ({"neighbourhood_ids": (HACKNEY,)}, "neighbourhoods [Hackney, Islington] → [Hackney]"),
        ({"min_rating": 4.5}, "plus min_rating 4.5"),
        ({"instant_bookable": False}, "plus instant_bookable false"),
        (
            {"max_price": 185, "min_accommodates": 3, "room_type_ids": ()},
            "max_price £150 → £185, min_accommodates 2 → 3, without room_types",
        ),
        # Zero is a filter, not a missing one.
        ({"min_reviews": 0}, "plus min_reviews 0"),
    ],
)
def test_a_step_says_how_its_filters_differ_from_the_request(
    changed: dict[str, Any], shown: str
) -> None:
    (row, *more) = steps(run(attempts=(), tool_calls=(count_call(1, **changed),)))

    # Its own column, wrapped, so the text is put back together before comparing.
    what = " ".join(line[21:70].strip() for line in (row, *more))
    assert what.strip() == shown


def test_one_of_several_amenities_given_up_is_named() -> None:
    asked = FILTERS.model_copy(update={"amenities": ("Desk", "Gym")})
    fewer = asked.model_copy(update={"amenities": ("Gym",)})
    call = tool_call("count_matches", tool_arguments(fewer, NAMES), {"count": 4})
    result = run(parsed=parsed(filters=asked), attempts=(), tool_calls=(call,))

    assert "without amenities [Desk]" in steps(result)[0]


def test_a_search_is_described_by_what_was_searched_not_by_its_arguments() -> None:
    """The attempt is the record of what ran, and the two must not be able to disagree quietly."""
    raised = attempt(filters=LOOSER)
    result = run(attempts=(raised,), tool_calls=(search_call(attempt()),))

    assert "max_price £150 → £172.5" in steps(result)[0]


def test_new_search_words_are_shown_and_withheld_from_a_redacted_trace() -> None:
    """The agent writes them after reading listing names, and can quote one."""
    reworded = run(attempts=(attempt(), attempt(semantic_query="like Sarah's flat")))

    shown, posted = flat("\n".join(steps(reworded))), flat("\n".join(steps(reworded, redact=True)))

    assert shown.count("ranked by") == 1
    assert 'as asked, ranked by "like Sarah\'s flat"' in shown
    assert "Sarah" not in posted
    assert f"as asked, ranked by {REDACTED_SEARCH}" in posted


def test_a_repeated_search_does_not_take_the_next_one_s_record() -> None:
    """It ran nothing, so it has no attempt, and the search after it still has its own."""
    first = attempt(branches=())
    second = attempt(filters=LOOSER, branches=(), rows=2, exact=True, index_rows=None)
    again = replace(search_call(first), latency_ms=0.0, repeated=True)
    result = run(
        attempts=(first, second), tool_calls=(search_call(first), again, search_call(second))
    )

    one, repeat, two = (line for line in steps(result) if "search_listings" in line)
    assert "as asked" in one and "as asked" in repeat
    assert "max_price £150 → £172.5" in two
    listed = steps(result)
    assert "without the index" in "".join(listed[listed.index(two) :])
    assert "without the index" not in "".join(listed[: listed.index(two)])


def test_an_opened_listing_is_named_by_its_place_in_the_results_never_by_id() -> None:
    result = run(
        candidates=(candidate(880011, 0.5), candidate(880022, 0.6)),
        attempts=(),
        tool_calls=(
            tool_call("get_listing", {"listing_id": 880022}, {"amenities": 29}),
            tool_call("get_reviews", {"listing_id": 880011}, {"returned": 3, "stored": 5}),
            tool_call("get_reviews", {"listing_id": 990099}, {"returned": 0, "stored": 0}),
        ),
    )

    opened, read, unknown = steps(result)
    assert "listing 2 in the results" in opened and "its details" in opened
    # Not its review count, which the listing itself shows: Scout stores only a few.
    assert "listing 1 in the results" in read and "3 of 5 stored reviews" in read
    assert "a listing not in the results" in unknown and "0 of 0 stored reviews" in unknown
    assert "880022" not in render_trace(result, NAMES)
    assert "990099" not in render_trace(result, NAMES)


def test_a_refused_call_says_what_was_wrong_and_a_repeat_says_nothing_ran() -> None:
    refused = ToolCall(
        name="count_matches",
        arguments=None,
        result=None,
        error=ToolRefusal(code="guest_floor", fields=("min_accommodates",)),
        latency_ms=0.3,
        repeated=False,
        turn=1,
    )
    again = replace(count_call(3), latency_ms=0.0, repeated=True)
    first, second = steps(run(attempts=(), tool_calls=(refused, again)))[0::2]

    assert "room for fewer guests than the request" in first
    assert first.split()[-3:] == ["refused", "0", "ms"]
    assert second.split()[-3:] == ["3", "matches", "repeat"]


def test_every_kind_of_refusal_has_words_for_it() -> None:
    for code in get_args(ToolErrorCode):
        call = replace(count_call(0), arguments=None, result=None, error=ToolRefusal(code, ()))
        (row,) = steps(run(attempts=(), tool_calls=(call,)))
        assert code not in row
        assert "refused" in row


@pytest.mark.parametrize(
    ("matches", "said"), [(4, "none of 4 state it"), (0, "no listing matches")]
)
def test_statistics_over_no_values_are_not_shown_as_zeros(matches: int, said: str) -> None:
    nothing = {"matches": matches, "non_null": 0, "min": None, "median": None, "max": None}
    arguments = {**tool_arguments(FILTERS, NAMES), "field": "price"}
    result = run(attempts=(), tool_calls=(tool_call("field_stats", arguments, nothing),))

    (row,) = steps(result)
    assert said in row
    assert "£" not in row[70:]


@pytest.mark.parametrize(
    ("stated", "covers"), [(37, ", over 37 of 41 listings"), (41, "")], ids=["some", "all"]
)
def test_a_median_says_how_many_listings_it_covers_when_some_do_not_state_the_value(
    stated: int, covers: str
) -> None:
    ratings = {"matches": 41, "non_null": stated, "min": 3.5, "median": 4.8, "max": 5}
    result = run(attempts=(), tool_calls=(tool_call("field_stats", {"field": "rating"}, ratings),))

    came_back = flat(" ".join(line[70:92] for line in steps(result)))
    assert came_back == f"median 4.8, from 3.5 to 5{covers}"


def test_a_statistic_that_is_not_a_price_has_no_pound_sign() -> None:
    ratings = {"matches": 9, "non_null": 9, "min": 3.5, "median": 4.82, "max": 5}
    result = run(attempts=(), tool_calls=(tool_call("field_stats", {"field": "rating"}, ratings),))

    assert "median 4.82, from 3.5 to 5" in flat("\n".join(line[70:92] for line in steps(result)))


def test_a_price_is_as_exact_as_the_agent_was_given_it() -> None:
    """It may set its next ceiling at the median, and the two have to be recognisably equal."""
    prices = {"matches": 9, "non_null": 9, "min": 31.67, "median": 82.5, "max": 1833.0}
    result = run(attempts=(), tool_calls=(tool_call("field_stats", {"field": "price"}, prices),))

    assert "median £82.5, from £31.67 to £1,833" in flat(
        "\n".join(line[70:92] for line in steps(result))
    )


@pytest.mark.parametrize("mode", get_args(SearchMode))
def test_a_run_out_of_time_says_a_call_may_be_missing_and_where_the_time_went(
    mode: SearchMode,
) -> None:
    """A call the clock cut off has no record. Without this its minute is the model's fault."""
    cut_off = run(
        mode=mode,
        stop_reason="timeout",
        candidates=(),
        attempts=(),
        tool_calls=(),
        explanation=None,
    )
    text = flat(render_trace(cut_off, NAMES))

    assert "No tool call finished." in text
    assert "Results: none: no search finished" in text
    assert "on a call that was cut off" in text
    with_a_step = steps(run(mode=mode, stop_reason="timeout"))
    assert "time ran out here. A call that was cut off is not listed" in with_a_step[-1]
    assert "cut off" not in render_trace(run(mode=mode), NAMES)


def test_a_run_that_called_no_tool_says_so() -> None:
    text = render_trace(run(candidates=(), attempts=(), tool_calls=()), NAMES)

    assert "No tool was called." in text
    assert line_starting(text, "Results:") == "Results:     none: nothing was searched"


# --- The trace: what is weak about a search ------------------------------------------------


def test_a_search_that_fanned_out_shows_each_branch() -> None:
    text = flat(render_trace(run(attempts=(attempt(),)), NAMES))

    assert (
        "2 scans merged: neighbourhood=Hackney: 30 rows in 41 ms; "
        "neighbourhood=Islington: 17 rows in 12 ms" in text
    )


def test_a_branch_the_index_did_not_answer_says_so() -> None:
    by_index = branch("neighbourhood_ids", HACKNEY, 30, 41.0)
    read_whole = replace(branch("neighbourhood_ids", ISLINGTON, 2, 12.0), from_index=False)
    mixed = attempt(branches=(by_index, read_whole), rows=100, index_rows=98)
    text = flat(render_trace(run(attempts=(mixed,)), NAMES))

    assert (
        "neighbourhood=Hackney: 30 rows in 41 ms; "
        "neighbourhood=Islington: 2 rows in 12 ms, without the index" in text
    )


def test_a_single_statement_lists_no_branches() -> None:
    single = attempt(branches=(BranchRun(MappingProxyType({}), 5, 9.0, from_index=True),))
    text = render_trace(run(attempts=(single,)), NAMES)

    assert "merged" not in text
    assert "rows in" not in text


@pytest.mark.parametrize(
    ("rows", "says"),
    [
        (100, "every searchable listing was checked, without the index"),
        (3, "every searchable listing was checked, without the index: no others match"),
        (0, "every searchable listing was checked, without the index: none matches"),
    ],
)
def test_a_search_the_index_did_not_answer_says_so(rows: int, says: str) -> None:
    """Postgres reads the whole table where it expects that to be quicker, and the index
    must not get the credit, nor be said to have missed anything."""
    read_whole = attempt(
        branches=(), null_excluding_columns=(), rows=rows, index_rows=None, exact=True
    )
    _, *notes = steps(run(attempts=(read_whole,)))
    assert flat("\n".join(notes)).strip() == says


@pytest.mark.parametrize(
    ("rows", "says"),
    [
        (100, "every searchable listing was checked: these are the closest"),
        (3, "every searchable listing was checked: no others match"),
        (0, "every searchable listing was checked: none matches"),
    ],
)
def test_a_search_of_every_listing_says_what_that_proves_and_names_no_index(
    rows: int, says: str
) -> None:
    result = run(attempts=(every_listing(rows),))
    _, *notes = steps(result)
    assert flat("\n".join(notes)).strip() == says
    assert "index" not in render_trace(result, NAMES)

    (recorded,) = run_to_json(result, NAMES)["attempts"]
    assert (recorded["exact"], recorded["rows"]) == (True, rows)
    assert (recorded["ef_search"], recorded["index_rows"]) == (None, None)
    assert recorded["post_filter_columns"] == []
    assert [branch["from_index"] for branch in recorded["branches"]] == [False]


def test_every_way_a_result_is_weaker_than_it_looks_is_stated() -> None:
    weakened = attempt(
        filters=FILTERS.model_copy(update={"amenities": ("Sauna",)}),
        branches=(BranchRun(MappingProxyType({}), 5, 22.0, from_index=True),),
        post_filter_columns=("amenities", "maximum_nights"),
        null_excluding_columns=("bedrooms", "price_gbp"),
    )
    text = flat(render_trace(run(attempts=(weakened,)), NAMES))

    assert "checked after the scan: amenities and maximum_nights" in text
    assert "Only the 100 closest listings were checked" in text
    assert "a short result does not mean fewer listings match" in text
    assert "leaves out listings that do not state their bedrooms or price" in text


def test_every_value_a_listing_may_not_state_has_a_plain_name() -> None:
    """ "No bedrooms" reads as a studio, and `price_gbp` as nothing a guest would say."""
    columns = tuple(sorted(_NULLABLE_COLUMNS))
    text = flat("\n".join(steps(run(attempts=(attempt(null_excluding_columns=columns),)))))

    said = text.split("do not state their ")[1]
    assert said.count(",") == len(columns) - 2
    assert said.endswith("rating"), said
    assert "_" not in said


def test_a_clean_search_states_no_caveats() -> None:
    clean = attempt(null_excluding_columns=(), branches=(), rows=100, index_rows=100)
    assert len(steps(run(attempts=(clean,)))) == 1


def test_a_search_that_filled_its_limit_is_not_warned_about_being_short() -> None:
    filled = attempt(
        rows=100,
        index_rows=100,
        post_filter_columns=("has_gym",),
    )
    text = flat(render_trace(run(attempts=(filled,)), NAMES))

    assert "short result" not in text
    assert "checked after the scan: has_gym, so a closer match may be missing" in text


def test_a_length_of_stay_adds_no_caveat_to_a_full_search_and_is_shown_once() -> None:
    asked = Filters(max_minimum_nights=14, stay_nights=14)
    found = attempt(
        filters=asked,
        branches=(),
        null_excluding_columns=(),
        rows=100,
        index_rows=100,
        post_filter_columns=("maximum_nights",),
    )
    result = run(parsed=parsed(filters=asked), attempts=(found,))
    text = render_trace(result, NAMES)

    assert len(steps(result)) == 1, "a note under the search"
    assert "max_minimum_nights=14" in text and "stay_nights" not in text
    beside = replace(found, post_filter_columns=("has_gym", "maximum_nights"))
    text = flat(render_trace(run(parsed=parsed(filters=asked), attempts=(beside,)), NAMES))
    assert "maximum_nights" not in text and "checked after the scan: has_gym, so" in text
    # Unless it may be what left a search short that was not checked.
    short = replace(found, rows=4, index_rows=4)
    text = flat(render_trace(run(parsed=parsed(filters=asked), attempts=(short,)), NAMES))
    assert "checked after the scan: maximum_nights. Only the 100 closest" in text
    # The record keeps what the trace has no need to say.
    (recorded,) = run_to_json(result, NAMES)["attempts"]
    assert recorded["post_filter_columns"] == ["maximum_nights"]
    assert "stay_nights" not in recorded["filters"]


def test_a_short_search_that_was_not_checked_says_more_may_match() -> None:
    """With the check turned off, or with no time left for it."""
    short = attempt(null_excluding_columns=(), branches=(), rows=4, index_rows=4)
    assert "not every listing was checked, and the index can miss some that match" in flat(
        render_trace(run(attempts=(short,)), NAMES)
    )


def test_a_count_and_a_checked_search_that_disagree_are_blamed_on_the_data() -> None:
    checked = attempt(rows=2, index_rows=1, exact=True, branches=())
    result = run(attempts=(checked,), tool_calls=(count_call(3), search_call(checked)))

    text = flat("\n".join(steps(result)))

    assert "but this search returned 2: the data changed between the two" in text
    assert "approximate" not in text


def test_a_search_that_missed_listings_a_count_found_says_so() -> None:
    """Otherwise "2 matches" and then "0 listings" reads as a mistake in the trace."""
    short = attempt(rows=0, limit=20, branches=())
    result = run(candidates=(), attempts=(short,), tool_calls=(count_call(2), search_call(short)))

    assert (
        "2 listings match by exact count, but this search returned 0: the index is approximate"
        in flat("\n".join(steps(result)))
    )


@pytest.mark.parametrize(
    ("rows", "count", "counted"),
    [
        (2, 2, {}),
        # A search stops at its limit, however many match.
        (20, 900, {}),
        # A count of other filters says nothing about this search.
        (0, 9, {"max_price": 185}),
    ],
    ids=["all of them", "a full search", "another filter set"],
)
def test_a_search_that_missed_nothing_is_not_said_to_have(
    rows: int, count: int, counted: dict[str, Any]
) -> None:
    made = attempt(rows=rows, limit=20, branches=())
    result = run(attempts=(made,), tool_calls=(count_call(count, **counted), search_call(made)))

    assert "exact count" not in render_trace(result, NAMES)


# --- The trace: what the fixed path loosened ---------------------------------------------


def fixed_run(**fields: Any) -> RunResult:
    return run(**{"mode": "fixed", "explanation": "Found 3 listings in 2 searches.", **fields})


def test_a_loosened_filter_is_shown_before_the_search_that_used_it() -> None:
    result = fixed_run(
        attempts=(attempt(rows=2), attempt(filters=LOOSER, rows=9)),
        relaxations=(RAISED,),
        unmet_filters=("max_price",),
    )

    listed = steps(result)
    loosened = next(i for i, line in enumerate(listed) if "loosened: raised max_price" in line)
    searches = [i for i, line in enumerate(listed) if "search_listings" in line]
    assert searches[0] < loosened < searches[1]
    assert "chosen next" not in "\n".join(listed)


def test_a_relaxation_no_search_used_is_not_shown_as_searched() -> None:
    """Time ran out after it was chosen, although its reason still reads as done."""
    result = fixed_run(attempts=(attempt(rows=2),), relaxations=(RAISED,), stop_reason="timeout")

    text = flat("\n".join(steps(result)))
    assert result.relaxations_searched == 0
    assert "loosened:" not in text
    assert (
        "chosen next, but time ran out before a search used it: raised max_price from £150 to "
        "£172.5" in text
    )
    assert [step["searched"] for step in run_to_json(result, NAMES)["relaxations"]] == [False]


def test_only_the_last_of_several_relaxations_can_go_unused() -> None:
    dropped = replace(
        RAISED,
        relaxation=DropFilter(field="room_type_ids"),
        filters=LOOSER.model_copy(update={"room_type_ids": ()}),
        reason="dropped room_types [Entire home/apt] (matching listings: 9 before, 12 after)",
    )
    result = fixed_run(
        attempts=(attempt(rows=2), attempt(filters=LOOSER, rows=3)),
        relaxations=(RAISED, dropped),
        stop_reason="timeout",
    )

    text = flat("\n".join(steps(result)))
    assert "loosened: raised max_price" in text
    assert "before a search used it: dropped room_types" in text
    assert [step["searched"] for step in run_to_json(result, NAMES)["relaxations"]] == [True, False]


# --- The trace: how it ended ----------------------------------------------------------------

AGENT_STOPS: dict[RunStopReason, str] = {
    "finished": "the agent decided it was done",
    "tool_budget": "the agent had used all 1 tool call it may make",
    "search_budget": "the agent had used all 1 search it may make",
    "cost_ceiling": "the query had reached the most it may cost",
    "timeout": "the time allowed for searching ran out",
    "error": "the agent's last answer could not be used: refused, empty or cut short",
}


@pytest.mark.parametrize("reason", get_args(RunStopReason))
def test_why_the_agent_stopped_is_said_in_words_beside_the_reason_s_name(
    reason: RunStopReason,
) -> None:
    text = render_trace(run(stop_reason=reason), NAMES)

    assert line_starting(text, "Stopped:") == f"Stopped:     {AGENT_STOPS[reason]} ({reason})"


@pytest.mark.parametrize(
    ("fields", "words"),
    [
        (
            {"stop_reason": "finished", "attempts": (attempt(rows=5),)},
            "the last search found enough",
        ),
        (
            # With nothing to loosen either, which is not why it stopped.
            {
                "stop_reason": "finished",
                "attempts": (attempt(filters=Filters(min_accommodates=2), rows=20, limit=20),),
            },
            "the last search found enough, meaning 5 or more (finished)",
        ),
        (
            {"stop_reason": "finished", "attempts": (attempt(rows=4),)},
            "the last search found fewer than 5, and nothing was left that the rules may loosen",
        ),
        (
            # Enough is what this run was configured to call it.
            {"stop_reason": "finished", "attempts": (attempt(rows=8),), "thin_threshold": 8},
            "the last search found enough, meaning 8 or more (finished)",
        ),
        (
            # A search that filled its limit is enough, however few that is.
            {"stop_reason": "finished", "attempts": (attempt(rows=3, limit=3),)},
            "the last search found enough, meaning 3 or more (finished)",
        ),
        (
            {"stop_reason": "search_budget", "relaxations": (RAISED,)},
            "the last search found fewer than 5, and the rules had loosened filters 1 time, the "
            "most they may",
        ),
        (
            {"stop_reason": "search_budget"},
            "the search found fewer than 5, and loosening filters was turned off",
        ),
        ({"stop_reason": "timeout"}, "the time allowed for searching ran out"),
    ],
)
def test_why_the_fixed_path_stopped_is_said_in_words(fields: dict[str, Any], words: str) -> None:
    assert f"Stopped: {words}" in flat(render_trace(fixed_run(**fields), NAMES))


def test_the_closing_explanation_is_shown_as_whoever_wrote_it() -> None:
    assert line_starting(render_trace(run(), NAMES), "Agent says:") == f"Agent says:  {EXPLANATION}"
    assert line_starting(render_trace(fixed_run(), NAMES), "In short:") == (
        "In short:    Found 3 listings in 2 searches."
    )


@pytest.mark.parametrize("mode", get_args(SearchMode))
def test_the_explanation_is_never_in_a_redacted_trace(mode: SearchMode) -> None:
    text = render_trace(run(mode=mode, explanation="Sarah's flat suits."), NAMES, redact=True)

    assert "Sarah" not in text
    assert REDACTED_EXPLANATION in text


def test_a_run_a_limit_ended_has_no_words_from_the_agent_to_show() -> None:
    text = render_trace(run(stop_reason="tool_budget", explanation=None), NAMES)

    assert "Agent says:" not in text
    assert "None" not in text


@pytest.mark.parametrize("mode", get_args(SearchMode))
@pytest.mark.parametrize("reason", get_args(RunStopReason))
def test_filters_the_listings_may_not_meet_are_shown_however_the_run_ended(
    reason: RunStopReason, mode: SearchMode
) -> None:
    result = run(mode=mode, stop_reason=reason, unmet_filters=("room_types", "max_price"))

    assert (
        "Not met: room_types=[Entire home/apt], max_price=£150. The search loosened these, so "
        "some listings here may not meet them" in flat(render_trace(result, NAMES))
    )


def test_a_run_that_kept_every_filter_says_that_too() -> None:
    text = render_trace(run(), NAMES)

    assert line_starting(text, "Filters met:") == (
        "Filters met: every listing here meets every filter in the request"
    )
    assert "Not met:" not in text


def test_with_nothing_found_every_filter_asked_for_is_listed() -> None:
    names = ("neighbourhoods", "room_types", "max_price", "min_accommodates")
    text = render_trace(run(candidates=(), unmet_filters=names), NAMES)

    assert "Not met: neighbourhoods=[Hackney, Islington], room_types=[Entire home/apt]" in flat(
        text
    )
    assert "min_accommodates=2. Nothing was found that meets the request" in flat(text)


def test_a_request_with_no_filter_has_none_to_meet() -> None:
    text = render_trace(run(parsed=parsed(filters=Filters())), NAMES)

    assert "Not met:" not in text
    assert "Filters met:" not in text


# --- The trace: what was found ----------------------------------------------------------------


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
    assert listed[first - 1] == "   #  Distance (lower is closer)"


def test_only_the_first_few_candidates_are_printed() -> None:
    many = tuple(candidate(i, i / 100) for i in range(1, 31))
    text = render_trace(run(candidates=many), NAMES)

    assert f"Showing {SHOWN_CANDIDATES}; --json has all." in flat(text)
    assert f"{SHOWN_CANDIDATES:>4}   " in text
    assert f"{SHOWN_CANDIDATES + 1:>4}   " not in text


def test_a_redacted_trace_points_at_the_redacted_json() -> None:
    many = tuple(candidate(i, i / 100) for i in range(1, 31))
    text = flat(render_trace(run(candidates=many), NAMES, redact=True))

    assert f"Showing {SHOWN_CANDIDATES}; --json --redact has all." in text


def test_only_a_search_that_filled_its_limit_says_more_may_match() -> None:
    """Candidates come from every search, so their number says nothing about one.
    And any search that hit its ceiling leaves the list incomplete, not just the last."""
    gathered = tuple(candidate(i, 0.5 + i / 100) for i in range(1, 26))

    def results(*rows: int) -> str:
        attempts = tuple(attempt(rows=found, limit=20) for found in rows)
        return flat(render_trace(run(candidates=gathered, attempts=attempts), NAMES))

    assert "25 listings, closest first. Showing 10" in results(13, 12)
    for full in (results(12, 20), results(20, 12)):
        assert "A search stopped at its limit of 20, so more may match." in full
        assert "20 listings (limit)" in full


@pytest.mark.parametrize("last", [3, 0], ids=["the last search found some", "it found none"])
def test_searches_for_different_things_are_not_called_closest_first(last: int) -> None:
    """Nor said to start with the last search's, which may have found nothing."""
    attempts = (attempt(rows=3), attempt(rows=last, semantic_query="flat by a park"))
    text = render_trace(run(attempts=attempts), NAMES)

    assert line_starting(text, "Results:") == (
        "Results:     3 listings, the most recently found first."
    )


def test_no_match_is_reported_as_a_result() -> None:
    text = render_trace(run(candidates=(), attempts=(attempt(rows=0),)), NAMES)

    assert line_starting(text, "Results:") == "Results:     none: no search returned a listing"


def test_what_each_search_changed_is_said_from_the_record() -> None:
    """The agent's own account of it was wrong on its first real run."""
    first = attempt(rows=0, index_rows=0, exact=True)
    second = attempt(filters=FILTERS.model_copy(update={"max_price": None}), rows=5)
    third = attempt(filters=LOOSER, rows=100)
    result = run(
        attempts=(first, second, third),
        tool_calls=(search_call(first), count_call(3), search_call(second), search_call(third)),
        explanation="I did not loosen any filter.",
    )

    for redact in (False, True):
        lines = render_trace(result, NAMES, redact=redact).splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith("Searched:"))
        assert [line.strip() for line in lines[start : start + 4]] == [
            "Searched:    each compared with the request, not with the search before",
            "step 1, as asked: 0 listings",
            "step 3, without max_price: 5 listings",
            # The price is back, so this did not build on the search before it.
            "step 4, max_price £150 → £172.5: 100 listings (limit)",
        ]


def test_a_search_that_only_changed_its_words_says_so() -> None:
    """Otherwise two searches read as the same one run twice."""
    first = attempt(rows=3, limit=10)
    second = attempt(rows=4, limit=10, semantic_query="top floor flat")
    result = run(attempts=(first, second), tool_calls=(search_call(first), search_call(second)))

    said = flat(render_trace(result, NAMES))
    posted = flat(render_trace(result, NAMES, redact=True))

    assert 'step 2, as asked, ranked by "top floor flat": 4 listings' in said
    assert "top floor flat" not in posted
    assert f"step 2, as asked, ranked by {REDACTED_SEARCH}: 4 listings" in posted


def test_a_run_that_searched_nothing_has_no_line_about_its_searches() -> None:
    assert "Searched:" not in render_trace(run(attempts=(), tool_calls=(), candidates=()), NAMES)


def test_an_amenity_only_hinted_at_is_shown_as_not_required() -> None:
    hinted = parsed(suggested_amenities=("Dedicated workspace",))
    text = render_trace(run(parsed=hinted), NAMES)

    assert line_starting(text, "Suggested:") == (
        "Suggested:   Dedicated workspace. Hinted at and not asked for, so not required"
    )
    assert "Suggested:" not in render_trace(run(), NAMES)


def test_no_match_after_checking_every_listing_is_said_to_be_proof() -> None:
    checked = attempt(rows=0, index_rows=0, exact=True, post_filter_columns=("has_gym",))
    text = flat(render_trace(run(candidates=(), attempts=(checked,)), NAMES))

    assert (
        "Results: none: every searchable listing was checked, and none matches these searches"
        in text
    )
    assert "after the scan" not in text


@pytest.mark.parametrize(
    ("index_rows", "rows", "says"),
    [
        (
            4,
            8,
            "the index found only 4, so every searchable listing was checked, which found all 8",
        ),
        (
            12,
            100,
            "the index found only 12, so every searchable listing was checked, which found the "
            "closest 100",
        ),
        (8, 8, "every searchable listing was checked: no others match"),
        (0, 0, "every searchable listing was checked: none matches"),
    ],
)
def test_a_search_that_checked_every_listing_says_what_the_index_had_missed(
    index_rows: int, rows: int, says: str
) -> None:
    """And drops the warnings about a short result, which are no longer true of it."""
    checked = attempt(
        index_rows=index_rows,
        rows=rows,
        exact=True,
        post_filter_columns=("has_gym",),
    )
    text = flat(render_trace(run(attempts=(checked,)), NAMES))

    assert says in text
    assert "does not mean fewer listings match" not in text


def test_where_the_index_answered_only_a_part_it_is_not_said_to_have_missed_the_rest() -> None:
    by_index = branch("neighbourhood_ids", HACKNEY, 3, 41.0)
    read_whole = replace(branch("neighbourhood_ids", ISLINGTON, 5, 12.0), from_index=False)
    mixed = attempt(branches=(by_index, read_whole), index_rows=3, rows=8, exact=True)
    text = flat(render_trace(run(attempts=(mixed,)), NAMES))

    assert "every searchable listing was checked: no others match" in text
    assert "the index found only" not in text


def test_where_nobody_saw_what_answered_the_trace_does_not_say() -> None:
    unseen = replace(branch("neighbourhood_ids", HACKNEY, 3, 41.0), from_index=None)
    checked = attempt(branches=(unseen,), index_rows=None, rows=8, exact=True)
    text = flat(render_trace(run(attempts=(checked,)), NAMES))

    assert "every searchable listing was checked: no others match" in text
    assert "without the index" not in text and "the index found" not in text
    full = attempt(branches=(unseen, unseen), index_rows=None, rows=100)
    assert "without the index" not in flat(render_trace(run(attempts=(full,)), NAMES))


def test_no_match_after_a_post_filter_says_more_may_exist() -> None:
    post_filtered = attempt(rows=0, post_filter_columns=("has_gym",))
    text = flat(render_trace(run(candidates=(), attempts=(post_filtered,)), NAMES))

    assert "no search returned a listing. Some conditions were checked after the scan" in text


def test_a_long_name_is_cut_with_an_ellipsis_and_every_line_fits() -> None:
    long_name = "An extraordinarily long listing title " * 4
    asks = (UnsupportedConstraint(constraint="x " * 80, reason="a very long reason"),)
    everything = Filters(**dict.fromkeys(("max_price", "min_price"), 9), min_bedrooms=3)
    text = render_trace(
        run(
            candidates=(candidate(1, 0.5, name=long_name, neighbourhood="Kensington and Chelsea"),),
            parsed=parsed(unsupported_constraints=asks),
            attempts=(
                attempt(filters=everything, semantic_query="a long way of saying it " * 9),
                attempt(post_filter_columns=("bedrooms",) * 9),
            ),
            relaxations=(RAISED,),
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


def test_control_characters_never_reach_the_terminal() -> None:
    hostile = candidate(1, 0.5, name="Cosy flat\x1b]0;pwned\x07\x1b[2J by the park")
    asks = (UnsupportedConstraint(constraint="a\x1b[31m red\x1b[0m door", reason="no filter"),)
    text = render_trace(
        run(
            candidates=(hostile,),
            parsed=parsed(unsupported_constraints=asks),
            explanation="All\x1b[2J done",
            attempts=(attempt(semantic_query="by\x1b[2J a park"),),
        ),
        NAMES,
    )

    assert "\x1b" not in text
    assert "\x07" not in text
    assert "Cosy flat]0;pwned[2J by the park" in text
    assert '"a[31m red[0m door"' in text


def test_bidirectional_overrides_cannot_reorder_a_line() -> None:
    reversed_name = candidate(1, 0.5, name="Cosy flat ‮0001£ ylthgin‬ by the park")
    text = render_trace(run(candidates=(reversed_name,)), NAMES)

    assert not set(text) & {"‪", "‫", "‬", "‭", "‮", "⁦", "⁩"}
    assert "Cosy flat 0001£ ylthgin by the park" in text


# --- The trace: what it took ------------------------------------------------------------------

#: A parse read from the cache, at Haiku 5.5's prices: $0.0000838.
CACHED_PARSE = Usage(input_tokens=24, output_tokens=128, cache_read_tokens=1736)
#: The agent's first turn, which writes its own prefix, and its second, which reads it.
FIRST_TURN = Usage(input_tokens=300, output_tokens=200, cache_write_tokens=4000)
SECOND_TURN = Usage(input_tokens=700, output_tokens=100, cache_read_tokens=4000)


def test_what_parse_cost_is_split_from_what_the_agent_cost() -> None:
    spent = usage(CACHED_PARSE, agent=(FIRST_TURN, SECOND_TURN))
    text = render_trace(run(usage=spent), NAMES)

    assert line_starting(text, "Cost:") == (
        "Cost:        $0.00087 for 3 model calls: 1 to parse ($0.00008), 2 by the agent ($0.00079)"
    )


@pytest.mark.parametrize(
    ("parse", "agent"),
    # Tokens of output at $0.50 a million: each pair rounds, one by one, to a sum a
    # unit away from its total.
    [(168, 1008), (248, 2248), (172, 988), (1, 9)],
)
def test_the_parts_of_a_bill_add_up_to_its_total(parse: int, agent: int) -> None:
    spent = usage(Usage(output_tokens=parse), agent=(Usage(output_tokens=agent),))

    total, *parts = (
        Decimal(found) for found in re.findall(r"\$(\d\.\d{5})", describe_spend(spent))
    )

    assert len(parts) == 2
    assert sum(parts) == total
    assert total == Decimal(f"{spent.total_cost_usd:.5f}")


@pytest.mark.parametrize(
    ("parse", "agent"),
    # Totals halfway between two units, where the same calls added up in another order
    # land a hair to the other side and round the other way.
    [(177, (2633, 1060)), (1083, (265, 2744, 1698)), (1194, (1470, 242, 2718, 472, 2314))],
)
def test_the_parts_add_up_whatever_order_the_calls_are_summed_in(
    parse: int, agent: tuple[int, ...]
) -> None:
    turns = tuple(Usage(output_tokens=turn) for turn in agent)

    total, *parts = (
        Decimal(found)
        for found in re.findall(
            r"\$(\d\.\d{5})", describe_spend(usage(Usage(output_tokens=parse), agent=turns))
        )
    )

    assert sum(parts) == total


def test_a_limit_is_shown_as_it_was_set() -> None:
    shown = [dollar_limit(limit) for limit in (0.1, 5.0, 0.004, 0.0125, 0.0000001)]

    assert shown == ["$0.10", "$5.00", "$0.004", "$0.0125", "$0.0000001"]


def test_a_run_with_one_kind_of_call_does_not_repeat_the_total() -> None:
    assert describe_spend(usage(CACHED_PARSE)) == "$0.00008 for 1 model call, to parse"
    assert describe_spend(usage()) == "$0.00000 for 0 model calls"


def test_every_kind_of_token_is_counted_cache_writes_included() -> None:
    spent = usage(CACHED_PARSE, agent=(FIRST_TURN, SECOND_TURN))

    assert line_starting(render_trace(run(usage=spent), NAMES), "Tokens:") == (
        "Tokens:      1,024 input, 4,000 written to the cache, 5,736 read from the cache, "
        "428 output"
    )
    uncached = usage(Usage(input_tokens=1412, output_tokens=96))
    assert line_starting(render_trace(run(usage=uncached), NAMES), "Tokens:") == (
        "Tokens:      1,412 input, 96 output"
    )


def test_what_is_printed_is_the_answer_and_then_how_it_was_found() -> None:
    text = render_run(run(), NAMES, startup_ms=5800.0)

    answer, trace = text.split("\n\nHow it was found\n\n")
    assert answer == render_answer(run().answer)
    assert trace == render_trace(run(), NAMES, startup_ms=5800.0)
    hidden = render_run(run(), NAMES, redact=True)
    assert "Listing " not in hidden
    assert "One guest found" not in hidden
    assert "The street is quiet." not in hidden


def test_the_answer_names_its_listings_by_their_place_among_the_candidates() -> None:
    result = run()
    second = result.candidates[1]
    document = run_to_json(replace(result, answer=an_answer(second)), NAMES)

    (item,) = document["answer"]["recommendations"]
    assert document["candidates"][item["candidate"] - 1]["id"] == second.id
    assert item["quotes"] == [{"passages": ["The street is quiet."], "written": "2026-05-01"}]
    assert document["answer"]["write_ms"] == 4200.0


def test_the_time_is_split_between_parsing_the_tools_and_the_rest() -> None:
    result = run(
        attempts=(attempt(), attempt()),
        tool_calls=(count_call(1), search_call(attempt()), search_call(attempt())),
        elapsed_ms=10300.0,
    )

    assert flat(render_trace(result, NAMES)).count(
        "Took: 10.3 s: parse 840 ms, 3 tool calls 138 ms (2 of them searches), the answer 4.2 s "
        "(ranking 15 ms, reviews 11 ms, the model 4.2 s), and the rest waiting for the agent to "
        "choose"
    )
    unasked = replace(
        result, answer_times=AnswerTimes(rank_ms=15.0, reviews_ms=11.0, write_ms=None)
    )
    assert "the answer 26 ms (ranking 15 ms, reviews 11 ms), and" in flat(
        render_trace(unasked, NAMES)
    )
    assert "waiting" not in render_trace(replace(result, mode="fixed"), NAMES)


def test_an_agent_run_that_ran_out_of_time_reports_its_cost_as_a_floor() -> None:
    """A model call cut off by the clock may have been billed, and never came back to say."""
    late = run(stop_reason="timeout", explanation=None)
    unanswered = replace(run(), answer=replace(run().answer, no_reasons="timed_out"))
    failed = replace(run(), answer=replace(run().answer, no_reasons="call_failed"))

    for floor in (late, unanswered, replace(unanswered, mode="fixed"), failed):
        cost = line_starting(render_trace(floor, NAMES), "Cost:")
        assert cost.startswith("Cost:        at least $")
    for exact in (run(), replace(late, mode="fixed")):
        assert "at least" not in line_starting(render_trace(exact, NAMES), "Cost:")


def test_the_trace_says_why_there_are_no_reasons_or_fewer() -> None:
    """The answer says only what that means for the guest."""

    def told(**answer: Any) -> str:
        return render_trace(replace(run(), answer=replace(run().answer, **answer)), NAMES)

    assert line_starting(told(no_reasons="timed_out"), "No reasons:") == (
        "No reasons:  the model did not answer in time"
    )
    assert "reply was cut short" in line_starting(told(cut_short=True), "Reasons:")
    assert "easons:" not in told()


def test_a_backup_is_under_what_it_gives_up_and_a_redacted_answer_keeps_that() -> None:
    for redact in (False, True):
        shown = render_answer(run().answer, redact=redact).splitlines()
        heading = shown.index("If a rating of 4.20 would do, under the 4.5 I looked for:")
        assert shown[heading + 2].startswith("  1  ")
    main = replace(run().answer.recommendations[0], trade=None)
    assert "If " not in render_answer(replace(run().answer, recommendations=(main,)))


def test_startup_is_reported_apart_from_the_run() -> None:
    text = render_trace(run(), NAMES, startup_ms=6900.0)

    assert line_starting(text, "Took:").startswith("Took:        1.2 s:")
    assert lines_of(text)[-1] == (
        "Startup:     6.9 s before that, loading the embedding model and connecting to the database"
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
    "mode",
    "parse",
    "attempts",
    "candidates",
    "tool_calls",
    "relaxations",
    "stop_reason",
    "explanation",
    "unmet_filters",
    "answer",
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
    assert document["schema_version"] == SCHEMA_VERSION == 3
    assert document["scout_version"] == __version__


def test_every_filter_key_is_present_whether_constrained_or_not() -> None:
    assert list(filters_to_json(Filters(), NAMES)) == FILTER_KEYS
    assert list(filters_to_json(FILTERS, NAMES)) == FILTER_KEYS


def test_a_new_filter_field_cannot_slip_into_the_json_undocumented() -> None:
    # Filters' own field list, with the three id fields renamed to names. A
    # field added to Filters appears in the JSON on its own, and fails here
    # until FILTER_KEYS and the documented example are updated with it. The length
    # of the stay is left out: `max_minimum_nights` says it already.
    renamed = {
        "neighbourhood_ids": "neighbourhoods",
        "room_type_ids": "room_types",
        "property_type_ids": "property_types",
    }
    shown = [field for field in Filters.model_fields if field != "stay_nights"]
    assert [renamed.get(field, field) for field in shown] == FILTER_KEYS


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
        {"constraint": "with wifi", "reason": "Scout has no filter for wifi", "kind": "amenity"}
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
            {
                "branch": {"neighbourhood": "Hackney"},
                "rows": 30,
                "latency_ms": 41.0,
                "from_index": True,
            },
            {
                "branch": {"neighbourhood": "Islington"},
                "rows": 17,
                "latency_ms": 12.0,
                "from_index": True,
            },
        ],
        "post_filter_columns": [],
        "null_excluding_columns": ["price_gbp"],
        "index_rows": 47,
        "exact": False,
        "rows": 3,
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


def test_how_the_run_went_is_carried_whichever_mode_it_was() -> None:
    agent = run_to_json(run(unmet_filters=("max_price",)), NAMES)
    fixed = run_to_json(fixed_run(stop_reason="search_budget"), NAMES)

    assert (agent["mode"], agent["stop_reason"]) == ("agent", "finished")
    assert agent["explanation"] == EXPLANATION
    assert agent["unmet_filters"] == ["max_price"]
    assert agent["relaxations"] == []
    assert (fixed["mode"], fixed["stop_reason"]) == ("fixed", "search_budget")


def test_a_relaxation_carries_the_filters_it_gave_and_whether_they_were_searched() -> None:
    result = fixed_run(attempts=(attempt(), attempt(filters=LOOSER)), relaxations=(RAISED,))

    assert run_to_json(result, NAMES)["relaxations"] == [
        {
            "reason": RAISED.reason,
            "filters": filters_to_json(LOOSER, NAMES),
            "matches_before": 2,
            "matches_after": 9,
            "searched": True,
        }
    ]


def test_a_tool_call_that_ran_and_one_that_was_refused_serialize_alike() -> None:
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
    document = run_to_json(run(tool_calls=TOOL_CALLS, relaxations=(RAISED,)), NAMES)

    assert json.loads(json.dumps(document)) == document


# --- The documented example and the code agree -----------------------------------


def test_the_documented_example_has_exactly_the_keys_the_code_emits() -> None:
    emitted = run_to_json(run(attempts=(every_listing(20),)), NAMES)

    assert key_differences(documented_example(), emitted) == []


def test_the_documented_tool_calls_have_exactly_the_keys_the_code_emits() -> None:
    ran, refused = documented_tool_calls()
    emitted_ran, emitted_refused = run_to_json(run(tool_calls=TOOL_CALLS), NAMES)["tool_calls"]

    assert list(ran) == list(emitted_ran)
    assert key_differences(refused, emitted_refused) == []
    # Which is null is what tells the two apart.
    assert (ran["error"], refused["arguments"], refused["result"]) == (None, None, None)


def test_the_documented_relaxation_has_exactly_the_keys_the_code_emits() -> None:
    result = fixed_run(attempts=(attempt(), attempt(filters=LOOSER)), relaxations=(RAISED,))

    assert list(documented_relaxation()) == list(run_to_json(result, NAMES)["relaxations"][0])


def test_the_key_comparison_catches_a_drift() -> None:
    emitted = run_to_json(run(), NAMES)
    drifted = json.loads(json.dumps(emitted))
    del drifted["attempts"][0]["branches"][0]["latency_ms"]
    drifted["parse"]["filters"]["max_nightly_price"] = drifted["parse"]["filters"].pop("max_price")

    differences = key_differences(drifted, emitted)

    assert any(d.startswith("$.parse.filters:") for d in differences)
    assert any(d.startswith("$.attempts[0].branches[0]:") for d in differences)


def documented_run() -> RunResult:
    """The invented run whose trace `docs/ARCHITECTURE.md` shows."""
    asked = Filters(
        neighbourhood_ids=(HACKNEY,),
        room_type_ids=(ENTIRE_HOME,),
        max_price=90,
        min_accommodates=2,
        min_rating=4.8,
    )
    raised = asked.model_copy(update={"max_price": 115.0})
    found_five = every_listing(5, filters=raised, limit=5, latency_ms=335.0)
    search = replace(found_five, null_excluding_columns=("price_gbp", "rating"))
    without_price = tool_arguments(asked.model_copy(update={"max_price": None}), NAMES)
    prices = {"matches": 412, "non_null": 396, "min": 41.0, "median": 128.0, "max": 640.0}
    found = (
        ("Bright flat by the park", 0.592, 97.0, 4.9, 62),
        ("Top floor flat with a view", 0.604, 112.0, 4.86, 41),
        ("Garden flat on a quiet street", 0.611, 88.0, 4.95, 19),
        ("Small flat near the canal", 0.623, 104.0, 4.81, 133),
        ("Converted workshop, one bedroom", 0.64, 115.0, 5.0, 4),
    )
    candidates = tuple(
        candidate(
            number, distance, name=name, price_gbp=price, rating=rating, number_of_reviews=reviews
        )
        for number, (name, distance, price, rating, reviews) in enumerate(found, start=1)
    )
    request = "quiet flat for two in Hackney to work from, under 90 a night, rated 4.8, with wifi"
    understood = parsed(filters=asked, ungrounded=(), suggested_amenities=("Dedicated workspace",))
    return RunResult(
        query=request,
        mode="agent",
        parsed=understood,
        candidates=candidates,
        attempts=(search,),
        tool_calls=(
            tool_call("count_matches", tool_arguments(asked, NAMES), {"count": 2}, latency_ms=71.0),
            tool_call("field_stats", {**without_price, "field": "price"}, prices, latency_ms=44.0),
            tool_call(
                "count_matches", tool_arguments(raised, NAMES), {"count": 14}, latency_ms=41.0
            ),
            search_call(search),
        ),
        relaxations=(),
        stop_reason="finished",
        explanation=(
            "Under £90 the choice was only two places, while half of the well rated flats in "
            "Hackney cost more than £128, so a small step up in price opened up the most."
        ),
        unmet_filters=("max_price",),
        answer=documented_answer(request, understood, candidates, search),
        answer_times=AnswerTimes(rank_ms=15.0, reviews_ms=11.0, write_ms=4200.0),
        thin_threshold=5,
        usage=usage(
            Usage(input_tokens=30, output_tokens=162, cache_read_tokens=4600),
            agent=(
                Usage(input_tokens=420, output_tokens=310, cache_write_tokens=4300),
                Usage(input_tokens=790, output_tokens=240, cache_read_tokens=4300),
                Usage(input_tokens=1130, output_tokens=180, cache_read_tokens=4300),
                Usage(input_tokens=1380, output_tokens=210, cache_read_tokens=4300),
                Usage(input_tokens=2370, output_tokens=208, cache_read_tokens=4300),
            ),
            answer=(Usage(input_tokens=1900, output_tokens=860, cache_read_tokens=1700),),
        ),
        parse_ms=1400.0,
        elapsed_ms=14100.0,
    )


def documented_answer(
    query: str, asked: ParseResult, candidates: tuple[Candidate, ...], search: Attempt
) -> Answer:
    """The answer to that run, by the code that writes one, from an invented reply."""
    limit = asked.filters.max_price or 0
    found = sorted(
        (
            RankedListing(item, missed=() if (item.price_gbp or 0) <= limit else ("max_price",))
            for item in candidates
        ),
        key=lambda item: not item.meets_request,
    )
    wrote = {
        "Garden flat on a quiet street": ["A calm street, and we slept with the windows open."],
        "Bright flat by the park": [
            "Lovely light. You can hear the main road in the morning, but the bedroom is at the "
            "back and very quiet."
        ],
    }
    considered = tuple(
        Evidence(
            item,
            tuple(
                ReviewExcerpt(date(2026, 5, 1), text)
                for text in wrote.get(item.candidate.name, ["A nice place."])
            ),
            amenities=("Dedicated workspace",) if item.meets_request else (),
            missing=() if item.meets_request else ("Dedicated workspace",),
            trade=trade,
        )
        for item, trade in shortlist(found, asked.filters)
    )
    brief = Brief(query, asked, (search,), "finished", considered)
    reply = {
        "first": {
            "evidence": [
                {"document": "listing 1 review 1", "words": "A calm street"},
                {"document": "listing 1 facts", "words": "Sleeps 2 guests."},
            ],
            "reason": "One guest called the street calm and slept with the windows open. "
            "It sleeps the two of you.",
            "listing": 1,
        },
        "second": {
            "evidence": [
                {"document": "listing 2 review 1", "words": "the bedroom is at the back"},
            ],
            "reason": "One guest could hear the main road in the morning, but found the bedroom "
            "at the back very quiet.",
            "listing": 2,
        },
        "third": None,
    }
    request = build_request(brief, model="claude-haiku-5-5")
    return answer_from(brief, FakeBackend([json_turn(reply)]).complete(request))


def test_the_documented_output_is_what_the_code_prints() -> None:
    """Drawn by hand, it kept old wording, and a cost its own tokens did not add up to."""
    assert documented_trace() == render_run(documented_run(), NAMES, startup_ms=5800.0)


def test_the_readme_s_made_up_answer_is_what_the_code_prints() -> None:
    """All of it, and the page says that it is invented."""
    readme = ARCHITECTURE.parents[1].joinpath("README.md").read_text(encoding="utf-8")
    said, shown = readme.split("```\nAnswer:", 1)
    assert "This one is made up" in said.rsplit("\n\n", 2)[-2]

    assert "Answer:" + shown.split("\n```", 1)[0] == render_answer(documented_run().answer)


def test_the_documented_example_states_the_current_schema_version() -> None:
    assert documented_example()["schema_version"] == SCHEMA_VERSION
