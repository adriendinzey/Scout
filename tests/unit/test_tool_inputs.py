"""What a tool accepts, what it refuses, and what it raises.

Every call goes through the same path the agent's loop will use -- `call_tool`
with the arguments as the model sent them -- against a database stand-in that
records whether it was reached. A refusal must name the argument at fault, must
come back as a result rather than an exception, and must never reach the
database. A database failure must do the opposite: raise, and never come back
looking like an empty answer.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, get_args

import psycopg
import pytest
from psycopg import sql

from scout.retrieval.filters import Filters
from scout.retrieval.query import _DISJUNCTIVE_FILTERS, _SCALAR_FILTERS
from scout.retrieval.search import RetrievalError
from scout.tools import (
    REGISTRY,
    UNEXPECTED_ARGUMENT,
    UNKNOWN_TOOL,
    ToolOutcome,
    call_tool,
    check_guest_floor,
)
from scout.tools.base import (
    _COLUMN_ARGUMENTS,
    _NAMED_TO_FILTERS,
    ToolError,
    canonical_arguments,
    filter_arguments,
)
from scout.tools.counts import STATS_COLUMNS, StatsField, stats_column
from scout.tools.search import MAX_SEARCH_LIMIT, SearchListingsInput
from tests.unit.tool_fakes import SETTINGS, FakeListings, candidate, context

SRC = Path(__file__).resolve().parents[2] / "src" / "scout"

#: The three tools that take a filter set, each with the arguments it needs
#: besides the filters.
FILTER_TOOLS: dict[str, dict[str, Any]] = {
    "search_listings": {"semantic_query": "quiet flat"},
    "count_matches": {},
    "field_stats": {"field": "price"},
}

#: What the database stand-in answers each of them with, when a call is allowed.
ANSWERS: dict[str, list[list[tuple[Any, ...]] | Exception]] = {
    "search_listings": [],
    "count_matches": [[(5,)]],
    "field_stats": [[(5, 4, 90.0, 120.0, 180.0)]],
}


def refused(outcome: ToolOutcome) -> ToolError:
    assert outcome.error is not None, f"expected a refusal, got {outcome.result!r}"
    assert outcome.result is None
    assert outcome.arguments is None, "a refused call must not record its arguments"
    return outcome.error


def error_json(outcome: ToolOutcome) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(outcome.content())
    return body["error"]


# --- Malformed arguments ---------------------------------------------------------


@pytest.mark.parametrize("tool", sorted(REGISTRY))
def test_an_argument_the_tool_does_not_take_is_refused_by_name(tool: str) -> None:
    listings = FakeListings()
    arguments = {**FILTER_TOOLS.get(tool, {"listing_id": 1}), "price_ceiling": 150}
    outcome = call_tool(tool, arguments, context(listings))

    error = refused(outcome)
    assert error.code == "invalid_argument"
    assert error.fields == (UNEXPECTED_ARGUMENT,)
    assert "price_ceiling" in error.message, "the model must be told which key to drop"
    assert error_json(outcome)["fields"] == list(error.fields)
    assert not listings.touched


@pytest.mark.parametrize("tool", sorted(REGISTRY))
def test_a_key_the_model_invented_is_never_recorded_as_a_field(tool: str) -> None:
    """`fields` is what a record of a refused call keeps, and what may be
    posted. The key is the model's own text -- it could be a listing's title."""
    planted = "Sarah's canalside flat"
    arguments = {**FILTER_TOOLS.get(tool, {"listing_id": 1}), planted: True}
    error = refused(call_tool(tool, arguments, context()))
    assert planted not in error.fields
    assert error.fields == (UNEXPECTED_ARGUMENT,)


def test_arguments_that_are_not_an_object_are_a_fault_of_the_whole_call() -> None:
    """The price window is the one rule attributed to two fields; a body that
    is not an object must not be blamed on it."""
    error = refused(call_tool("count_matches", ["max_price"], context()))  # type: ignore[arg-type]
    assert error.code == "invalid_argument"
    assert error.fields == ()


@pytest.mark.parametrize("tool", sorted(FILTER_TOOLS))
def test_a_name_list_sent_as_a_bare_string_is_refused(tool: str) -> None:
    listings = FakeListings()
    arguments = {**FILTER_TOOLS[tool], "neighbourhoods": "Hackney"}
    error = refused(call_tool(tool, arguments, context(listings)))
    assert error.code == "invalid_argument"
    assert error.fields == ("neighbourhoods",)
    assert not listings.touched


@pytest.mark.parametrize("tool", sorted(FILTER_TOOLS))
def test_a_value_outside_a_filter_bound_is_refused_naming_the_filter(tool: str) -> None:
    listings = FakeListings()
    arguments = {**FILTER_TOOLS[tool], "min_rating": 7}
    error = refused(call_tool(tool, arguments, context(listings)))
    assert error.code == "invalid_argument"
    assert error.fields == ("min_rating",)
    assert not listings.touched


def test_an_empty_price_window_names_both_ends() -> None:
    """`Filters` checks this across two fields and reports no location of its
    own. Left as it is, the refusal would name nothing for the model to fix."""
    listings = FakeListings()
    error = refused(
        call_tool("count_matches", {"min_price": 200, "max_price": 100}, context(listings))
    )
    assert error.code == "invalid_argument"
    assert error.fields == ("min_price", "max_price")
    assert "exceeds max_price" in error.message
    assert not listings.touched


def test_the_cross_field_rule_the_refusal_attributes_is_the_only_one_filters_has() -> None:
    """A second model-level rule on `Filters` would be attributed to the price
    fields. Add its fields to the attribution before this passes."""
    assert set(Filters.__pydantic_decorators__.model_validators) == {"_price_range_is_satisfiable"}


def test_a_refusal_never_echoes_the_value_it_refused() -> None:
    """The message goes to the model, which has its own call already; it may
    also end up somewhere a listing's text should not."""
    planted = "Sarah's lovely flat"
    error = refused(call_tool("count_matches", {"min_price": planted}, context()))
    assert planted not in error.message
    assert planted not in json.dumps(error.to_json())


def test_a_blank_semantic_query_is_refused() -> None:
    listings = FakeListings()
    error = refused(call_tool("search_listings", {"semantic_query": "   "}, context(listings)))
    assert error.fields == ("semantic_query",)
    assert not listings.touched


@pytest.mark.parametrize("limit", [0, MAX_SEARCH_LIMIT + 1, 500])
def test_a_search_limit_outside_its_range_is_refused(limit: int) -> None:
    listings = FakeListings()
    arguments = {"semantic_query": "quiet flat", "limit": limit}
    error = refused(call_tool("search_listings", arguments, context(listings)))
    assert error.code == "invalid_argument"
    assert error.fields == ("limit",)
    assert not listings.touched


@pytest.mark.parametrize(("tool", "limit"), [("get_listing", None), ("get_reviews", 3)])
def test_a_listing_id_below_one_is_refused(tool: str, limit: int | None) -> None:
    listings = FakeListings()
    arguments: dict[str, Any] = {"listing_id": 0}
    if limit is not None:
        arguments["limit"] = limit
    error = refused(call_tool(tool, arguments, context(listings)))
    assert error.fields == ("listing_id",)
    assert not listings.touched


def test_get_reviews_refuses_more_than_its_cap() -> None:
    error = refused(call_tool("get_reviews", {"listing_id": 1, "limit": 6}, context()))
    assert error.fields == ("limit",)


def test_a_tool_that_is_not_offered_is_a_refusal_not_an_exception() -> None:
    outcome = call_tool("relax_filters", {"max_price": 200}, context())
    error = refused(outcome)
    assert outcome.tool == UNKNOWN_TOOL, "the name sent is the model's own text"
    assert "'relax_filters'" in error.message
    assert error.code == "unknown_tool"
    assert error.fields == ()
    for name in REGISTRY:
        assert name in error.message


# --- Values Pydantic would let through -------------------------------------------


def test_a_broken_character_in_the_search_text_is_refused_not_a_system_failure() -> None:
    """Half of a surrogate pair is legal JSON and not legal text. Let through,
    the encoder fails on it and the run ends as if the system had broken."""
    listings = FakeListings()
    arguments = json.loads('{"semantic_query": "flat \\ud800"}')
    error = refused(call_tool("search_listings", arguments, context(listings)))
    assert error.code == "invalid_argument"
    assert error.fields == ("semantic_query",)
    assert not listings.touched


@pytest.mark.parametrize("value", [float("inf"), "inf", float("-inf"), float("nan")])
@pytest.mark.parametrize("field", ["min_price", "max_price", "min_bathrooms", "min_rating"])
def test_a_bound_that_is_not_a_finite_number_is_refused(field: str, value: object) -> None:
    """Infinity is not JSON, so a record of the call could not be stored."""
    listings = FakeListings()
    error = refused(call_tool("count_matches", {field: value}, context(listings)))
    assert error.fields == (field,)
    assert not listings.touched


@pytest.mark.parametrize(
    ("tool", "field"),
    [
        ("count_matches", "max_price"),
        ("count_matches", "min_accommodates"),
        ("search_listings", "limit"),
        ("get_listing", "listing_id"),
        ("get_reviews", "limit"),
    ],
)
def test_true_is_not_a_number(tool: str, field: str) -> None:
    """Pydantic reads it as 1, so `max_price: true` would search at a pound a night."""
    listings = FakeListings()
    arguments = {**FILTER_TOOLS.get(tool, {"listing_id": 1}), field: True}
    error = refused(call_tool(tool, arguments, context(listings)))
    assert error.code == "invalid_argument"
    assert error.fields == (field,)
    assert not listings.touched


@pytest.mark.parametrize("value", [True, False])
def test_true_and_false_are_still_answers_to_a_yes_or_no_filter(value: bool) -> None:
    listings = FakeListings()
    arguments = {"semantic_query": "flat", "host_is_superhost": value}
    assert call_tool("search_listings", arguments, context(listings)).error is None
    assert listings.searches[0][0].host_is_superhost is value


# --- A refusal stays small -------------------------------------------------------


@pytest.mark.parametrize(
    "arguments",
    [
        {"neighbourhoods": [f"Nowhere {i}" for i in range(1_000)]},
        {"neighbourhoods": list(range(1_000))},
        {f"invented_{i}": 1 for i in range(1_000)},
        {"neighbourhoods": ["x" * 100_000]},
        {"y" * 100_000: 1},
        {"neighbourhoods": ["\U000e0001" * 100 + str(i) for i in range(50)]},
    ],
    ids=[
        "unknown names",
        "wrong types",
        "invented keys",
        "a huge name",
        "a huge key",
        "names that grow when escaped",
    ],
)
def test_a_refusal_is_small_however_much_was_wrong(arguments: dict[str, Any]) -> None:
    """It is read, and paid for, on every later turn of the conversation."""
    outcome = call_tool("count_matches", arguments, context())
    error = refused(outcome)
    assert len(outcome.content()) < 2_000
    assert len(error.fields) <= 10
    outcome.content().encode("utf-8")


def test_an_enormous_listing_id_is_a_small_refusal() -> None:
    outcome = call_tool("get_listing", {"listing_id": 10**4000}, context(FakeListings(reads=[[]])))
    assert refused(outcome).code == "not_found"
    assert len(outcome.content()) < 200


@pytest.mark.parametrize("bad_items", [1, 10, 50])
def test_fields_name_every_argument_however_many_mistakes_came_first(bad_items: int) -> None:
    """`fields` is what a record keeps and what the evaluation counts by."""
    wrong = {"neighbourhoods": [1] * bad_items, "max_price": "abc", "field": "zzz"}
    error = refused(call_tool("field_stats", wrong, context()))
    assert set(error.fields) == {"neighbourhoods", "max_price", "field"}
    assert error.code == "unknown_field"

    unknown = {"neighbourhoods": [f"N{i}" for i in range(bad_items)], "amenities": ["Moat"]}
    error = refused(call_tool("count_matches", unknown, context()))
    assert error.fields == ("neighbourhoods", "amenities")


def test_a_refusal_says_how_many_mistakes_it_left_out() -> None:
    error = refused(
        call_tool("count_matches", {"neighbourhoods": [f"N{i}" for i in range(25)]}, context())
    )
    assert "and 15 more" in error.message


# --- Names the database does not hold --------------------------------------------


@pytest.mark.parametrize("tool", sorted(FILTER_TOOLS))
def test_an_invented_neighbourhood_is_refused_with_the_closest_real_one(tool: str) -> None:
    """Parse would record it and carry on; a tool refuses, because dropping it
    and searching anyway would quietly widen the search the model asked for."""
    listings = FakeListings()
    arguments = {**FILTER_TOOLS[tool], "neighbourhoods": ["Hackney", "Islingtn"]}
    outcome = call_tool(tool, arguments, context(listings))

    error = refused(outcome)
    assert error.code == "unknown_name"
    assert error.fields == ("neighbourhoods",)
    assert "'Islingtn'" in error.message
    assert "'Islington'" in error.message
    assert not listings.touched


def test_an_amenity_without_an_indexed_column_is_an_unknown_name() -> None:
    """The vocabulary offers only the amenities the index can filter on, as it
    does to Parse."""
    error = refused(call_tool("count_matches", {"amenities": ["Wifi"]}, context()))
    assert error.code == "unknown_name"
    assert error.fields == ("amenities",)


def test_every_unknown_name_is_reported_once() -> None:
    error = refused(
        call_tool(
            "count_matches",
            {"room_types": ["Castle", "Castle"], "amenities": ["Hot tub"]},
            context(),
        )
    )
    assert error.fields == ("room_types", "amenities")
    assert error.message.count("'Castle'") == 1


def test_names_are_resolved_to_the_ids_the_search_needs() -> None:
    listings = FakeListings()
    arguments = {
        "semantic_query": "loft with a lift",
        "neighbourhoods": ["Islington", "Hackney"],
        "room_types": ["Entire home/apt"],
        "property_types": ["Loft"],
        "amenities": ["Elevator"],
        "max_price": 180,
        "min_accommodates": 2,
    }
    outcome = call_tool("search_listings", arguments, context(listings))

    assert outcome.error is None
    ((filters, semantic_query, limit),) = listings.searches
    assert filters == Filters(
        neighbourhood_ids=(1, 2),
        room_type_ids=(1,),
        property_type_ids=(2,),
        amenities=("Elevator",),
        max_price=180.0,
        min_accommodates=2,
    )
    assert semantic_query == "loft with a lift"
    assert limit == 10


# --- The guest-count floor -------------------------------------------------------


class TestGuestFloor:
    """The one relaxation no caller may make, enforced where every caller passes."""

    def test_no_floor_allows_anything(self) -> None:
        assert check_guest_floor(Filters(), None) is None
        assert check_guest_floor(Filters(min_accommodates=1), None) is None

    def test_meeting_or_raising_the_floor_is_allowed(self) -> None:
        assert check_guest_floor(Filters(min_accommodates=4), 4) is None
        assert check_guest_floor(Filters(min_accommodates=6), 4) is None

    def test_lowering_it_is_refused(self) -> None:
        error = check_guest_floor(Filters(min_accommodates=3), 4)
        assert error is not None
        assert error.code == "guest_floor"
        assert error.fields == ("min_accommodates",)
        assert "at least 4" in error.message

    def test_leaving_it_out_is_refused(self) -> None:
        """Clearing the filter is the most a relaxation could lower it."""
        error = check_guest_floor(Filters(max_price=200.0), 4)
        assert error is not None
        assert error.code == "guest_floor"
        assert "left out" in error.message

    @pytest.mark.parametrize("tool", sorted(FILTER_TOOLS))
    @pytest.mark.parametrize("lowered", [3, None])
    def test_every_filter_tool_refuses_a_filter_set_whose_only_change_lowers_the_floor(
        self, tool: str, lowered: int | None
    ) -> None:
        listings = FakeListings()
        parsed = {"neighbourhoods": ["Hackney"], "max_price": 150.0, "min_accommodates": 4}
        answering = FakeListings(reads=list(ANSWERS[tool]))
        allowed = call_tool(
            tool, {**FILTER_TOOLS[tool], **parsed}, context(answering, guest_floor=4)
        )
        assert allowed.error is None, "the parsed filter set itself must be allowed"

        lowered_set = {**parsed, "min_accommodates": lowered}
        outcome = call_tool(
            tool, {**FILTER_TOOLS[tool], **lowered_set}, context(listings, guest_floor=4)
        )
        assert refused(outcome).code == "guest_floor"
        assert not listings.touched

    def test_another_relaxation_with_the_floor_kept_is_allowed(self) -> None:
        listings = FakeListings()
        outcome = call_tool(
            "search_listings",
            {"semantic_query": "flat", "max_price": 300.0, "min_accommodates": 4},
            context(listings, guest_floor=4),
        )
        assert outcome.error is None
        assert listings.searches


# --- The length of the stay -------------------------------------------------------


class TestLengthOfStay:
    """One number from the guest, held against the longest stay a listing takes as well."""

    @staticmethod
    def _longest_stay_held(tool: str, sent: int | None, stay_nights: int | None) -> int | None:
        """The nights a call's own statement holds the longest stay to."""
        listings = FakeListings(reads=list(ANSWERS[tool]))
        arguments = {**FILTER_TOOLS[tool], "max_minimum_nights": sent}
        outcome = call_tool(tool, arguments, context(listings, stay_nights=stay_nights))
        assert outcome.error is None
        assert outcome.arguments is not None and "stay_nights" not in outcome.arguments
        if listings.searches:
            return listings.searches[0][0].stay_nights
        ((statement, params),) = listings.transactions[0].statements
        assert isinstance(statement, sql.Composed) and isinstance(params, tuple)
        # Last of the conditions, so its value is the last bound.
        return params[-1] if '"maximum_nights" < ' in statement.as_string() else None

    @pytest.mark.parametrize("tool", sorted(FILTER_TOOLS))
    @pytest.mark.parametrize("sent", [14, 15, 90, 7, None])
    def test_the_request_s_stay_is_held_whatever_the_call_does_with_the_shortest_one(
        self, tool: str, sent: int | None
    ) -> None:
        assert self._longest_stay_held(tool, sent, stay_nights=14) == 14

    @pytest.mark.parametrize("tool", sorted(FILTER_TOOLS))
    @pytest.mark.parametrize("sent", [21, None])
    def test_with_no_stay_in_the_request_the_call_s_own_counts_if_it_has_one(
        self, tool: str, sent: int | None
    ) -> None:
        assert self._longest_stay_held(tool, sent, stay_nights=None) == sent

    def test_a_stay_of_no_nights_is_refused_naming_only_the_argument_there_is(self) -> None:
        error = refused(call_tool("count_matches", {"max_minimum_nights": 0}, context()))
        assert error.fields == ("max_minimum_nights",)

    def test_no_tool_takes_the_longest_stay_as_an_argument(self) -> None:
        for tool, arguments in FILTER_TOOLS.items():
            error = refused(call_tool(tool, {**arguments, "stay_nights": 3}, context()))
            assert error.fields == (UNEXPECTED_ARGUMENT,)


# --- field_stats' allowlist ------------------------------------------------------


class TestStatsAllowlist:
    @pytest.mark.parametrize("field", ["price_gbp", "host_name", "price; DROP TABLE listings"])
    def test_a_field_off_the_allowlist_is_refused_before_any_sql(self, field: str) -> None:
        listings = FakeListings()
        outcome = call_tool("field_stats", {"field": field}, context(listings))
        error = refused(outcome)
        assert error.code == "unknown_field"
        assert error.fields == ("field",)
        assert not listings.touched

    def test_the_allowlist_refuses_again_where_the_sql_is_composed(self) -> None:
        with pytest.raises(ValueError, match="not a field"):
            stats_column("host_name")

    def test_every_allowed_field_becomes_an_identifier_never_text(self) -> None:
        for field, column in STATS_COLUMNS.items():
            assert stats_column(field).as_string(None) == f'"{column}"'

    def test_the_schema_s_choices_and_the_allowlist_are_the_same_fields(self) -> None:
        assert set(get_args(StatsField)) == set(STATS_COLUMNS)


# --- The limit -------------------------------------------------------------------


def test_a_search_limit_is_held_to_the_configured_candidate_pool() -> None:
    """A ranked scan returns at most `ef_search` rows. A limit above it would be
    cut short without a word, which the model would read as few matches."""
    small = SETTINGS.model_copy(update={"ef_search": 5, "candidate_pool": 5})
    listings = FakeListings()
    outcome = call_tool(
        "search_listings",
        {"semantic_query": "flat", "limit": 15},
        context(listings, settings=small),
    )
    assert outcome.error is None
    assert listings.searches[0][2] == 5
    assert json.loads(outcome.content())["limit"] == 5
    assert outcome.arguments is not None
    assert outcome.arguments["limit"] == 5, "what is recorded is what ran"


def test_two_limits_that_run_alike_are_recorded_alike() -> None:
    """Or the loop's no-repeat rule would spend a second search on the same one."""
    small = SETTINGS.model_copy(update={"ef_search": 10, "candidate_pool": 10})
    recorded = [
        call_tool(
            "search_listings",
            {"semantic_query": "flat", "limit": limit},
            context(FakeListings(), settings=small),
        ).arguments
        for limit in (15, 20)
    ]
    assert recorded[0] == recorded[1]


# --- Canonical arguments ---------------------------------------------------------


class TestCanonicalArguments:
    def test_two_spellings_of_one_call_are_one_call(self) -> None:
        first = call_tool(
            "count_matches",
            {"neighbourhoods": ["Islington", "Hackney", "Hackney"], "min_rating": None},
            context(FakeListings(reads=[[(5,)]])),
        )
        second = call_tool(
            "count_matches",
            {"neighbourhoods": ["Hackney", "Islington"]},
            context(FakeListings(reads=[[(5,)]])),
        )
        assert first.arguments == second.arguments == {"neighbourhoods": ["Hackney", "Islington"]}

    def test_a_bound_of_zero_is_kept_because_it_is_not_no_bound(self) -> None:
        assert canonical_arguments(SearchListingsInput(semantic_query="flat", min_bedrooms=0)) == {
            "min_bedrooms": 0,
            "semantic_query": "flat",
            "limit": 10,
        }

    def test_the_tool_s_own_arguments_are_always_recorded(self) -> None:
        outcome = call_tool("search_listings", {"semantic_query": "flat"}, context(FakeListings()))
        assert outcome.arguments == {"semantic_query": "flat", "limit": 10}


def test_an_outcome_carries_exactly_one_of_a_result_and_an_error() -> None:
    error = ToolError(code="not_found", message="no", fields=("listing_id",))
    with pytest.raises(ValueError, match="exactly one"):
        ToolOutcome(tool="get_listing", arguments=None, result=None, error=None, latency_ms=0.0)
    with pytest.raises(ValueError, match="exactly one"):
        ToolOutcome(tool="get_listing", arguments=None, result=error, error=error, latency_ms=0.0)


# --- Failures raise --------------------------------------------------------------


class TestADatabaseFailureIsNeverAnAnswer:
    """ "No listings matched" and "the database is down" must never look alike:
    the agent would start loosening filters to fix a broken connection."""

    def test_a_search_that_could_not_run_raises(self) -> None:
        failure = RetrievalError("the search for 'flat' failed at branch 1 of 1")
        listings = FakeListings(search_error=failure)
        with pytest.raises(RetrievalError) as info:
            call_tool("search_listings", {"semantic_query": "flat"}, context(listings))
        assert info.value is failure

    @pytest.mark.parametrize(
        ("tool", "arguments", "what"),
        [
            ("count_matches", {"max_price": 100}, "count_matches could not count"),
            ("field_stats", {"field": "rating"}, "field_stats could not describe rating"),
            ("get_listing", {"listing_id": 7}, "get_listing could not read listing 7"),
            (
                "get_reviews",
                {"listing_id": 7},
                "could not read the reviews of listing 7",
            ),
        ],
    )
    def test_a_read_that_fails_raises_with_what_it_was_reading(
        self, tool: str, arguments: dict[str, Any], what: str
    ) -> None:
        dropped = psycopg.OperationalError("server closed the connection unexpectedly")
        listings = FakeListings(reads=[dropped])
        with pytest.raises(RetrievalError, match=what) as info:
            call_tool(tool, arguments, context(listings))
        assert info.value.__cause__ is dropped

    def test_a_failure_partway_through_get_reviews_raises_too(self) -> None:
        """The listing was found; reading its reviews was not. That is not "no
        reviews"."""
        listings = FakeListings(reads=[[(4,)], psycopg.OperationalError("connection lost")])
        with pytest.raises(RetrievalError, match="could not read the reviews"):
            call_tool("get_reviews", {"listing_id": 7}, context(listings))


# --- A listing that does not exist ------------------------------------------------


@pytest.mark.parametrize("tool", ["get_listing", "get_reviews"])
def test_a_listing_id_that_does_not_exist_is_a_refusal(tool: str) -> None:
    listings = FakeListings(reads=[[]])
    error = refused(call_tool(tool, {"listing_id": 99_999}, context(listings)))
    assert error.code == "not_found"
    assert error.fields == ("listing_id",)


# --- No model in this layer ------------------------------------------------------


def test_no_tool_module_imports_an_llm_the_graph_or_the_sdk() -> None:
    """Checked twice: what each module names, and what importing the package
    actually loads, so an indirect import through a helper is caught too."""
    forbidden = ("anthropic", "scout.llm", "scout.graph", "langgraph", "langchain")
    for path in sorted((SRC / "tools").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                names = [node.module]
            for name in names:
                assert not name.startswith(forbidden), f"{path.name} imports {name}"

    loaded = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, scout.tools; print('\\n'.join(sorted(sys.modules)))",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert not [module for module in loaded if module.startswith(forbidden)]


def test_a_refused_search_never_costs_a_search() -> None:
    """Refused before the database, so nothing was embedded or scanned -- the
    loop still counts the call, but the database did no work for it."""
    listings = FakeListings(search_candidates=[candidate(1)])
    call_tool("search_listings", {"semantic_query": "flat", "min_rating": 9}, context(listings))
    assert listings.searches == []


# --- Naming a filter to the model --------------------------------------------------


class TestFilterArguments:
    """A caveat about a condition names the argument the model can change, never
    the column, which the model has never seen."""

    def test_every_column_the_mapping_filters_on_has_its_argument(self) -> None:
        """Ties the map to the filter-to-SQL mapping, both ways round."""
        for field, spec in _SCALAR_FILTERS.items():
            assert field in _COLUMN_ARGUMENTS[spec.column]
        id_fields = {filters_field: name for name, filters_field in _NAMED_TO_FILTERS.items()}
        for filters_field, column in _DISJUNCTIVE_FILTERS.items():
            assert _COLUMN_ARGUMENTS[column] == (id_fields[filters_field],)
        mapped = {spec.column for spec in _SCALAR_FILTERS.values()} | set(
            _DISJUNCTIVE_FILTERS.values()
        )
        assert set(_COLUMN_ARGUMENTS) == mapped | {"amenities"}

    def test_only_the_end_of_a_range_that_is_set_is_named(self) -> None:
        assert filter_arguments(["price_gbp"], Filters(max_price=150.0)) == ["max_price"]
        assert filter_arguments(["price_gbp"], Filters(min_price=10.0, max_price=150.0)) == [
            "min_price",
            "max_price",
        ]

    def test_an_indexed_amenity_column_is_the_amenities_argument(self) -> None:
        filters = Filters(amenities=("Elevator",))
        assert filter_arguments(["has_elevator"], filters) == ["amenities"]

    def test_names_come_in_argument_order_whatever_order_the_columns_came_in(self) -> None:
        filters = Filters(
            neighbourhood_ids=(1, 2), room_type_ids=(1, 2), amenities=("Elevator",), min_rating=4.0
        )
        columns = ["rating", "has_elevator", "room_type_id", "neighbourhood_id"]
        assert filter_arguments(columns, filters) == [
            "neighbourhoods",
            "room_types",
            "min_rating",
            "amenities",
        ]

    def test_a_column_with_no_argument_is_kept_rather_than_dropped(self) -> None:
        assert filter_arguments(["latitude"], Filters()) == ["latitude"]
