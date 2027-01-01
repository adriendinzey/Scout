"""What a tool hands back to the model: small, honest, and the same every time.

Ten results in one conversation is the agent's whole context window if each is
verbose, so the shapes are compact. Compact must not mean misleading: a short
search has to say it is not a count, a filter that dropped unrated listings has
to say so, and a field the source does not publish is `null`, never zero.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from scout.data.document import NAME_PLACEHOLDER, review_display_text
from scout.retrieval.filters import Filters
from scout.retrieval.search import RetrievalError
from scout.tools import call_tool
from scout.tools.counts import CountResult, FieldStatsResult
from scout.tools.detail import (
    _LISTING_COLUMNS,
    MAX_EXCERPT_CHARS,
    ReviewExcerpt,
    ReviewsResult,
    listing_detail,
    review_excerpt,
)
from scout.tools.search import SearchListingsResult, listing_row, short_result_note
from tests.unit.tool_fakes import (
    LOOKUPS,
    FakeListings,
    candidate,
    context,
    search_result,
    stored_listing,
)

ARCHITECTURE = Path(__file__).resolve().parents[2] / "docs" / "ARCHITECTURE.md"

CORE_KEYS = [
    "id",
    "name",
    "distance",
    "neighbourhood",
    "room_type",
    "price",
    "accommodates",
    "rating",
    "reviews",
]


# --- search_listings --------------------------------------------------------------


class TestListingRow:
    def test_an_unconstrained_row_carries_only_the_core_fields(self) -> None:
        row = listing_row(candidate(7, distance=0.123456), Filters())
        assert list(row) == CORE_KEYS
        assert row["distance"] == 0.123
        assert row["name"] == "Listing 7"

    def test_a_field_the_filters_narrowed_on_is_shown_so_its_bound_can_be_judged(self) -> None:
        filters = Filters(
            min_bedrooms=2, max_minimum_nights=3, host_is_superhost=False, property_type_ids=(1,)
        )
        row = listing_row(candidate(7, bedrooms=3, minimum_nights=1), filters)
        assert list(row) == [
            *CORE_KEYS,
            "property_type",
            "bedrooms",
            "minimum_nights",
            "host_is_superhost",
        ]
        assert row["bedrooms"] == 3
        assert row["minimum_nights"] == 1

    @pytest.mark.parametrize(
        ("filters", "key"),
        [
            (Filters(property_type_ids=(1,)), "property_type"),
            (Filters(min_bedrooms=1), "bedrooms"),
            (Filters(min_beds=1), "beds"),
            (Filters(min_bathrooms=1.0), "bathrooms"),
            (Filters(max_minimum_nights=3), "minimum_nights"),
            (Filters(min_location_score=4.0), "location_score"),
            (Filters(instant_bookable=True), "instant_bookable"),
            (Filters(host_is_superhost=True), "host_is_superhost"),
        ],
    )
    def test_each_narrowing_filter_adds_its_own_field(self, filters: Filters, key: str) -> None:
        assert list(listing_row(candidate(7), filters)) == [*CORE_KEYS, key]

    def test_a_bound_of_zero_still_counts_as_narrowing(self) -> None:
        assert "bedrooms" in listing_row(candidate(7), Filters(min_bedrooms=0))

    def test_an_unpublished_value_is_null_not_zero(self) -> None:
        row = listing_row(candidate(7, price_gbp=None, rating=None), Filters())
        assert row["price"] is None
        assert row["rating"] is None

    def test_no_coordinates_and_no_airbnb_id(self) -> None:
        row = listing_row(candidate(7), Filters(min_location_score=4.0))
        assert not {"latitude", "longitude", "source_listing_id"} & set(row)


class TestShortResults:
    """What a short search says about how many match, which the model cannot see."""

    def test_when_every_listing_was_checked_the_note_says_these_are_all_of_them(self) -> None:
        result = search_result(
            Filters(neighbourhood_ids=(1, 2, 3), room_type_ids=(1, 2)),
            [candidate(1)],
            limit=10,
            ef_search=100,
            post_filter_columns=("neighbourhood_id", "room_type_id"),
            exact=True,
        )

        body = SearchListingsResult(result).to_json()

        assert (
            body["note"] == "Every searchable listing was checked: no others match these filters."
        )
        assert "post_filtered" not in body, "a warning about a check that no longer matters"

    @pytest.mark.parametrize("ef_search", [None, 100], ids=["every listing", "the index"])
    def test_a_full_result_needs_no_note(self, ef_search: int | None) -> None:
        ten = [candidate(i) for i in range(10)]
        full = search_result(Filters(), ten, limit=10, ef_search=ef_search)
        assert short_result_note(full) is None
        assert "note" not in SearchListingsResult(full).to_json()

    def test_a_short_search_of_every_listing_says_so_and_warns_of_nothing(self) -> None:
        asked = Filters(amenities=("Wifi",), max_minimum_nights=14, stay_nights=14)
        body = SearchListingsResult(search_result(asked, [candidate(1)], limit=10)).to_json()
        assert body.keys() == {"returned", "limit", "listings", "note"}
        assert (
            body["note"] == "Every searchable listing was checked: no others match these filters."
        )

    def test_a_post_filtered_search_says_its_condition_ran_on_the_closest_rows_only(self) -> None:
        short = search_result(
            Filters(neighbourhood_ids=(1, 2, 3), room_type_ids=(1, 2)),
            [candidate(1)],
            limit=10,
            ef_search=100,
            post_filter_columns=("neighbourhood_id", "room_type_id"),
        )
        note = short_result_note(short)
        assert note is not None
        assert "the filters on neighbourhoods and room_types could not be applied" in note
        assert "only the 100 closest of the listings matching the rest" in note
        assert "they were checked on" in note
        assert "neighbourhood_id" not in note
        assert "count_matches" in note

    def test_one_post_filtered_condition_is_described_in_the_singular(self) -> None:
        short = search_result(
            Filters(neighbourhood_ids=(1, 2, 3, 4, 5)),
            [],
            limit=10,
            ef_search=100,
            post_filter_columns=("neighbourhood_id",),
        )
        note = short_result_note(short)
        assert note is not None
        assert "the filter on neighbourhoods could not be applied" in note
        assert "it was checked on only" in note

    def test_a_length_of_stay_does_not_make_a_full_result_look_weaker_than_it_is(self) -> None:
        """It is checked after the scan on every search that has one, and most listings pass."""
        asked = Filters(amenities=("Wifi",), max_minimum_nights=14, stay_nights=14)

        def result(*after_the_scan: str, limit: int) -> dict[str, Any]:
            found = search_result(
                asked,
                [candidate(1)],
                limit=limit,
                ef_search=100,
                post_filter_columns=after_the_scan,
            )
            return SearchListingsResult(found).to_json()

        assert set(result("maximum_nights", limit=1)) == {"returned", "limit", "listings"}
        assert result("amenities", "maximum_nights", limit=1)["post_filtered"] == ["amenities"]
        # Short, and nobody checked every listing: it may be what left it short.
        short = result("maximum_nights", limit=10)
        assert short["post_filtered"] == ["maximum_nights"]
        assert "the filter on maximum_nights could not be applied inside" in short["note"]

    def test_a_short_pushed_down_search_still_points_at_the_exact_count(self) -> None:
        note = short_result_note(
            search_result(Filters(min_rating=4.9), [], limit=10, ef_search=100)
        )
        assert note is not None
        assert "the index can miss most of them" in note
        assert "count_matches" in note

    def test_the_result_names_its_caveats_only_when_there_are_some(self) -> None:
        plain = SearchListingsResult(search_result(Filters(), [candidate(1)], limit=1)).to_json()
        assert set(plain) == {"returned", "limit", "listings"}

        caveated = SearchListingsResult(
            search_result(
                Filters(min_rating=4.5, neighbourhood_ids=(1, 2, 3, 4, 5)),
                [candidate(1)],
                limit=5,
                ef_search=100,
                post_filter_columns=("neighbourhood_id",),
                null_excluding_columns=("rating",),
            )
        ).to_json()
        assert caveated["post_filtered"] == ["neighbourhoods"]
        assert caveated["excludes_unknown"] == ["min_rating"]
        assert caveated["returned"] == 1
        assert caveated["limit"] == 5


def test_the_documented_search_result_is_the_real_shape() -> None:
    """The agent's prompt quotes `docs/ARCHITECTURE.md` section 2; a key the
    example names and the code does not write would teach the model a lie."""
    text = ARCHITECTURE.read_text(encoding="utf-8")
    section = text[text.index("### The tools") : text.index("### The limits")]
    match = re.search(r"```json\n(.*?)```", section, re.DOTALL)
    assert match is not None
    documented = json.loads(match.group(1))
    real = SearchListingsResult(
        search_result(
            Filters(max_price=150.0),
            [candidate(1)],
            limit=10,
            post_filter_columns=("neighbourhood_id",),
            null_excluding_columns=("price_gbp",),
        )
    ).to_json()
    assert set(documented) <= set(real)
    assert list(documented["listings"][0]) == list(real["listings"][0]) == CORE_KEYS


def test_a_search_result_keeps_the_attempt_for_the_trace() -> None:
    listings = FakeListings(search_candidates=[candidate(3, 0.2), candidate(4, 0.3)])
    outcome = call_tool(
        "search_listings", {"semantic_query": "flat", "limit": 5}, context(listings)
    )
    assert isinstance(outcome.result, SearchListingsResult)
    attempt = outcome.result.search.attempt
    assert attempt.limit == 5
    assert [c.id for c in outcome.result.search.candidates] == [3, 4]
    assert [row["id"] for row in json.loads(outcome.content())["listings"]] == [3, 4]


def test_a_result_is_compact_json_and_keeps_its_characters() -> None:
    listings = FakeListings(search_candidates=[candidate(3, name="Café near Brick Lane")])
    content = call_tool("search_listings", {"semantic_query": "café"}, context(listings)).content()
    assert content == json.dumps(json.loads(content), ensure_ascii=False, separators=(",", ":"))
    assert "Café near Brick Lane" in content


# --- count_matches and field_stats -------------------------------------------------


def test_a_count_is_one_number_and_any_exclusion_it_made() -> None:
    assert CountResult(Filters(), 12, ()).to_json() == {"count": 12}
    assert CountResult(Filters(min_rating=4.5), 3, ("rating",)).to_json() == {
        "count": 3,
        "excludes_unknown": ["min_rating"],
    }


@pytest.mark.parametrize(
    ("tool", "answer"),
    [("count_matches", (5,)), ("field_stats", (5, 4, 1.0, 2.0, 3.0))],
)
def test_a_real_call_says_which_filter_left_out_unpublished_values(
    tool: str, answer: tuple[object, ...]
) -> None:
    """Through the call itself, so the caveat cannot be lost on the way."""
    arguments = {"min_rating": 4.5} | ({"field": "price"} if tool == "field_stats" else {})
    outcome = call_tool(tool, arguments, context(FakeListings(reads=[[answer]])))
    assert json.loads(outcome.content())["excludes_unknown"] == ["min_rating"]


def test_field_stats_say_how_many_values_they_were_taken_over() -> None:
    listings = FakeListings(reads=[[(40, 28, 45.0, 123.456, 400.0)]])
    outcome = call_tool("field_stats", {"field": "price"}, context(listings))
    assert json.loads(outcome.content()) == {
        "field": "price",
        "matches": 40,
        "non_null": 28,
        "min": 45.0,
        "median": 123.46,
        "max": 400.0,
    }


def test_a_float4_statistic_reads_as_written() -> None:
    """Postgres hands a `float4` minimum back widened: 4.7 as 4.69999981."""
    listings = FakeListings(reads=[[(10, 10, 4.699999809265137, 4.8, 4.900000095367432)]])
    body = json.loads(call_tool("field_stats", {"field": "rating"}, context(listings)).content())
    assert (body["min"], body["max"]) == (4.7, 4.9)


def test_an_integer_field_s_extremes_stay_integers() -> None:
    listings = FakeListings(reads=[[(10, 10, 1, 2.5, 6)]])
    body = json.loads(
        call_tool("field_stats", {"field": "accommodates"}, context(listings)).content()
    )
    assert (body["min"], body["median"], body["max"]) == (1, 2.5, 6)


def test_stats_over_nothing_are_null_not_zero() -> None:
    result = FieldStatsResult("price", Filters(), 0, 0, None, None, None, ())
    assert result.to_json() == {
        "field": "price",
        "matches": 0,
        "non_null": 0,
        "min": None,
        "median": None,
        "max": None,
    }


# --- get_listing -------------------------------------------------------------------


class TestListingDetail:
    def test_the_stored_fields_come_back_by_name_and_as_written(self) -> None:
        body = listing_detail(stored_listing(), LOOKUPS).to_json()
        assert body == {
            "id": 7,
            "name": "Loft & garden by the canal",
            "neighbourhood": "Hackney",
            "room_type": "Entire home/apt",
            "property_type": "Loft",
            "price": 149.99,
            "accommodates": 3,
            "bedrooms": 1,
            "beds": None,
            "bathrooms": 1.5,
            "minimum_nights": 2,
            "maximum_nights": 90,
            "rating": 4.7,
            "location_score": None,
            "cleanliness_score": 4.9,
            "reviews": 12,
            "instant_bookable": None,
            "host_is_superhost": False,
            "amenities": ["Dedicated workspace", "elevator", "Wifi"],
        }

    def test_what_a_listing_does_not_show(self) -> None:
        """The description is host-written and kept out; the ids and the point
        lead back to the listing and its host (docs/DATA.md section 4)."""
        assert not {"description", "source_listing_id", "latitude", "longitude", "doc_text"} & set(
            _LISTING_COLUMNS
        )

    def test_a_lookup_id_the_process_does_not_know_raises_rather_than_guessing(self) -> None:
        with pytest.raises(RetrievalError, match="neighbourhood id 99"):
            listing_detail(stored_listing(neighbourhood_id=99), LOOKUPS)


# --- get_reviews -------------------------------------------------------------------


class TestReviewExcerpts:
    def test_a_name_in_a_review_is_removed_exactly_as_it_was_before_embedding(self) -> None:
        raw = "Marisol was a wonderful host.<br/>Thanks Marisol!"
        excerpt = review_excerpt(raw)
        assert "Marisol" not in excerpt
        assert excerpt.count(NAME_PLACEHOLDER) == 2
        assert excerpt == review_display_text(raw)

    @pytest.mark.parametrize(
        "raw",
        ["房子很干净。<br/>" + "位置非常好。" * 200, "See " + "x" * 600],
        ids=["chinese with one line break", "one long unbroken run"],
    )
    def test_an_early_space_does_not_throw_the_rest_of_the_review_away(self, raw: str) -> None:
        """Cutting back to the last space, wherever it was, left 7 of 1,211 characters."""
        assert len(review_excerpt(raw)) == MAX_EXCERPT_CHARS + 1

    @pytest.mark.parametrize("before", range(MAX_EXCERPT_CHARS - 8, MAX_EXCERPT_CHARS + 2))
    def test_a_cut_never_splits_a_placeholder(self, before: int) -> None:
        excerpt = review_excerpt("好" * before + NAME_PLACEHOLDER + "好" * 50)
        assert len(excerpt) <= MAX_EXCERPT_CHARS + 1
        assert "[" not in excerpt.replace(NAME_PLACEHOLDER, "")

    def test_a_cut_moves_back_at_most_forty_characters(self) -> None:
        near = review_excerpt("x" * 460 + " " + "y" * 600)
        far = review_excerpt("x" * 459 + " " + "y" * 600)
        assert near == "x" * 460 + "…"
        assert len(far) == MAX_EXCERPT_CHARS + 1

    def test_a_word_ending_exactly_at_the_cap_is_kept_whole(self) -> None:
        raw = "x" * 480 + " " + "y" * 19 + " z"
        assert review_excerpt(raw) == raw[:MAX_EXCERPT_CHARS] + "…"

    def test_names_are_removed_before_markup_is(self) -> None:
        """The other way round, the line break no longer ends a sentence, and
        "Kitchenette" reads as a name in the middle of one."""
        assert review_excerpt("Lovely flat<br/>Kitchenette spotless") == (
            "Lovely flat Kitchenette spotless"
        )

    def test_a_long_review_is_cut_at_a_space_and_marked(self) -> None:
        excerpt = review_excerpt("lovely " * 200)
        assert len(excerpt) <= MAX_EXCERPT_CHARS + 1
        assert excerpt.endswith("lovely…")

    def test_a_review_with_no_spaces_is_still_capped(self) -> None:
        excerpt = review_excerpt("非常好" * 400)
        assert len(excerpt) == MAX_EXCERPT_CHARS + 1
        assert excerpt.endswith("…")

    def test_the_result_says_how_many_are_stored_not_the_listing_s_review_count(self) -> None:
        result = ReviewsResult(
            listing_id=7,
            stored=5,
            reviews=(ReviewExcerpt(date(2026, 5, 1), "Quiet street."),),
        )
        assert result.to_json() == {
            "stored": 5,
            "reviews": [{"date": "2026-05-01", "text": "Quiet street."}],
        }

    def test_get_reviews_shows_the_rows_it_read_scrubbed_in_order(self) -> None:
        listings = FakeListings(
            reads=[
                [(2,)],
                [
                    (date(2026, 5, 2), "Natasha was lovely, very quiet flat."),
                    (date(2026, 4, 1), "Great location."),
                ],
            ]
        )
        outcome = call_tool("get_reviews", {"listing_id": 7, "limit": 2}, context(listings))
        body = json.loads(outcome.content())
        assert body["stored"] == 2
        assert [review["date"] for review in body["reviews"]] == ["2026-05-02", "2026-04-01"]
        assert "Natasha" not in outcome.content()
        ((_, params),) = listings.transactions[0].statements[1:]
        assert params == (7,)

    def test_a_review_that_is_only_markup_does_not_take_a_place(self) -> None:
        """The embedded document passes over it; a reader should too."""
        listings = FakeListings(
            reads=[
                [(3,)],
                [
                    (date(2026, 5, 3), "<br/>  <br />"),
                    (date(2026, 5, 2), "Quiet street."),
                    (date(2026, 5, 1), "Great location."),
                ],
            ]
        )
        outcome = call_tool("get_reviews", {"listing_id": 7, "limit": 2}, context(listings))
        body = json.loads(outcome.content())
        assert body["stored"] == 3
        assert [review["text"] for review in body["reviews"]] == [
            "Quiet street.",
            "Great location.",
        ]

    def test_a_listing_with_no_reviews_is_an_empty_list_not_a_refusal(self) -> None:
        listings = FakeListings(reads=[[(0,)], []])
        outcome = call_tool("get_reviews", {"listing_id": 7}, context(listings))
        assert outcome.error is None
        assert json.loads(outcome.content()) == {"stored": 0, "reviews": []}
