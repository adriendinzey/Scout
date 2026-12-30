"""The parts of `scripts/needs_check.py` its numbers rest on. No database and no model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest
from scripts.needs_check import (
    KEPT,
    NO,
    NOT_STATED,
    YES,
    has_it,
    shortlist_for,
    shown_first,
    verdict,
    with_wishes,
)

from scout.graph.offers import CONSIDERED, WHOLE_PLACES_CONSIDERED, is_whole, shortlist
from scout.retrieval.filters import Filters
from scout.retrieval.ranking import RankedListing
from tests.unit.tool_fakes import candidate

ROOM = {"room_type": "Private room", "property_type": "Private room in home"}
ASKED = Filters(max_price=90)


def ranked(listing_id: int, *missed: str, **fields: Any) -> RankedListing:
    return RankedListing(candidate(listing_id, **fields), missed=missed)


def chosen(
    found: Sequence[RankedListing], having: dict[int, tuple[int, ...]], by_need: Sequence[int] = ()
) -> list[int]:
    ids = [item.candidate.id for item in found]
    has = {listing_id: having.get(listing_id, (NO,)) for listing_id in ids}
    order = [*by_need, *(each for each in ids if each not in by_need)]
    return [offer.listing.candidate.id for offer in shortlist_for(found, ASKED, has, order)]


def test_the_extra_search_holds_every_filter_and_never_loosens_one() -> None:
    asked = Filters(max_price=90, min_beds=4, amenities=("Gym",), stay_nights=3)
    wishes = [Filters(min_beds=2), Filters(min_bathrooms=2), Filters(amenities=("Crib",))]
    assert with_wishes(asked, wishes) == Filters(
        max_price=90, min_beds=4, min_bathrooms=2, amenities=("Crib", "Gym"), stay_nights=3
    )


def test_a_place_that_does_not_state_its_beds_is_not_one_without_them() -> None:
    wish = Filters(min_beds=3)
    assert has_it(candidate(1, beds=3), wish, ()) == YES
    assert has_it(candidate(1, beds=2), wish, ("min_beds",)) == NO
    assert has_it(candidate(1, beds=None), wish, ("min_beds",)) == NOT_STATED


def test_a_rooms_bedroom_count_settles_nothing() -> None:
    assert has_it(candidate(1, bedrooms=3, **ROOM), Filters(min_bedrooms=3), ()) == NOT_STATED


def test_an_amenity_that_is_not_listed_is_a_no() -> None:
    assert has_it(candidate(1), Filters(amenities=("Crib",)), ("amenity:Crib",)) == NO


def test_with_nothing_that_was_looked_for_it_is_todays_shortlist() -> None:
    found = [ranked(listing_id) for listing_id in range(1, 13)]
    today = [offer.listing.candidate.id for offer in shortlist(found, ASKED)]
    assert chosen(found, {}) == today
    assert chosen(found, {3: (NOT_STATED,)}) == today


def test_places_are_kept_for_what_was_looked_for_and_the_rest_are_todays_best() -> None:
    found = [ranked(listing_id) for listing_id in range(1, 21)]
    having = dict.fromkeys(range(10, 21), (YES,))
    assert chosen(found, having, by_need=[20, 19]) == [20, 19, 10, 11, 1, 2, 3, 4]
    assert KEPT == 4
    assert CONSIDERED == 8


def test_the_most_important_need_comes_first_and_not_stated_beats_no() -> None:
    found = [ranked(listing_id) for listing_id in range(1, 5)]
    having = {1: (NO, YES), 2: (YES, NO), 3: (YES, NOT_STATED), 4: (YES, YES)}
    assert chosen(found, having) == [4, 3, 2, 1]


def test_a_need_never_puts_a_place_that_breaks_the_request_ahead_of_one_that_does_not() -> None:
    found = [ranked(1), ranked(2, "max_price", price_gbp=95.0)]
    assert chosen(found, {2: (YES,)}) == [1, 2]


def test_a_room_does_not_go_ahead_of_a_whole_place_that_meets_the_request() -> None:
    found = [ranked(1, **ROOM), ranked(2)]
    has = {1: (YES,), 2: (NO,)}
    considered = shortlist_for(found, ASKED, has, [1, 2])
    assert shown_first(considered) == [2, 1]


def test_whole_places_still_have_their_share() -> None:
    rooms = [ranked(listing_id, **ROOM) for listing_id in range(1, 12)]
    whole = [ranked(listing_id, "max_price", price_gbp=95.0) for listing_id in range(12, 16)]
    considered = shortlist_for(
        [*rooms, *whole], ASKED, {item.candidate.id: (YES,) for item in [*rooms, *whole]}, range(16)
    )
    listings = [offer.listing.candidate for offer in considered]
    assert len(listings) == CONSIDERED
    assert sum(map(is_whole, listings)) == WHOLE_PLACES_CONSIDERED


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ([2, 2, 2, 1], [3, 3, 2, 1], "clearly better"),
        ([2, 2, 2, 1], [3, 2, 2, 1], "a little better"),
        ([3, 3, 3, 0], [3, 3, 3, 2], "a little better"),
        ([3, 3, 3, 1], [3, 3, 3, 1], "the same"),
        ([3, 2, 2, 1], [2, 2, 2, 2], "worse"),
        ([1, 1, 1, 3, 3, 3], [3, 3, 3, 0, 1, 1], "the same"),
        ([2, 1, 1, 2, 2, 2, 2, 2], [3, 3, 2, 0, 0, 0, 0, 0], "worse"),
    ],
)
def test_a_verdict_counts_a_loss_before_a_gain(
    before: list[int], after: list[int], expected: str
) -> None:
    assert verdict(before, after) == expected
