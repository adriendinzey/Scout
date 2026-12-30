"""The parts of `scripts/needs_check.py` its numbers rest on. No database and no model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from scripts.needs_check import (
    COMPLAINT,
    ENOUGH,
    NO,
    NO_COMPLAINT,
    NO_REVIEWS,
    NOT_STATED,
    YES,
    complains,
    has_it,
    heard_from_guests,
    shortlist_for,
    shown_first,
    verdict,
    with_wishes,
)

from scout.graph.offers import (
    CONSIDERED,
    WHOLE_PLACES_CONSIDERED,
    Offer,
    is_whole,
    shortlist,
)
from scout.retrieval.filters import Filters
from scout.retrieval.ranking import RankedListing
from tests.unit.tool_fakes import candidate

ROOM = {"room_type": "Private room", "property_type": "Private room in home"}
ASKED = Filters(max_price=90)


def ranked(listing_id: int, *missed: str, **fields: Any) -> RankedListing:
    return RankedListing(candidate(listing_id, **fields), missed=missed)


def considered(
    today: Sequence[RankedListing],
    new: Sequence[RankedListing],
    having: Mapping[int, tuple[int, ...]],
    *,
    by_need: Sequence[int] = (),
    guests: Mapping[int, int] | None = None,
) -> tuple[Offer, ...]:
    """The shortlist when ``new`` is what only the extra search found, ranked after the rest."""
    found = [*today, *new]
    ids = [item.candidate.id for item in found]
    return shortlist_for(
        shortlist(today, ASKED),
        found,
        ASKED,
        {listing_id: having.get(listing_id, (NO,)) for listing_id in ids},
        {listing_id: (guests or {}).get(listing_id, NO_COMPLAINT) for listing_id in ids},
        [*by_need, *(each for each in ids if each not in by_need)],
    )


def ids_of(offered: Sequence[Offer]) -> list[int]:
    return [offer.listing.candidate.id for offer in offered]


TODAY = [ranked(listing_id) for listing_id in range(1, 9)]
NEW = [ranked(listing_id) for listing_id in range(11, 17)]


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
    assert ids_of(considered(TODAY, NEW, {})) == [*range(1, 9)]
    assert ids_of(considered(TODAY, NEW, {13: (NOT_STATED,)})) == [*range(1, 9)]


def test_when_enough_of_todays_places_fit_none_is_exchanged() -> None:
    having = dict.fromkeys([5, 6, 7, 8, *range(11, 17)], (YES,))
    assert ENOUGH == 4
    assert ids_of(considered(TODAY, NEW, having)) == [5, 6, 7, 8, 1, 2, 3, 4]


def test_new_places_only_make_up_the_number_and_the_last_without_it_give_way() -> None:
    having = dict.fromkeys([2, 7, *range(11, 17)], (YES,))
    found = ids_of(considered(TODAY, NEW, having, by_need=[15, 12]))
    assert found == [15, 12, 2, 7, 1, 3, 4, 5]


def test_a_place_guests_complain_of_does_not_come_in() -> None:
    having = dict.fromkeys([11, 12], (YES,))
    found = ids_of(considered(TODAY, NEW, having, guests={11: COMPLAINT, 12: NO_REVIEWS}))
    assert found == [12, *range(1, 8)]


def test_a_place_guests_complain_of_is_not_one_that_fits() -> None:
    having = dict.fromkeys([1, 2, 3, 4, 11], (YES,))
    found = ids_of(considered(TODAY, NEW, having, guests={1: COMPLAINT}))
    assert found == [2, 3, 4, 11, 1, 5, 6, 7]


def test_a_place_with_everything_looked_for_never_gives_way() -> None:
    having = dict.fromkeys(range(1, 6), (YES, NO))
    having |= {6: (YES, YES), 7: (YES, YES), 8: (YES, YES)}
    having |= dict.fromkeys(range(11, 17), (YES, YES))
    assert ids_of(considered(TODAY, NEW, having)) == [6, 7, 8, 11, 1, 2, 3, 4]


def test_a_new_place_that_has_no_more_than_todays_does_not_come_in() -> None:
    having = dict.fromkeys([*range(1, 9), *range(11, 17)], (YES, NO))
    assert set(ids_of(considered(TODAY, NEW, having))) == set(range(1, 9))


def test_the_most_important_need_comes_first_and_not_stated_beats_no() -> None:
    having = {1: (NO, YES), 2: (YES, NO), 3: (YES, NOT_STATED), 4: (YES, YES)}
    assert ids_of(considered(TODAY[:4], [], having)) == [4, 3, 2, 1]


def test_a_reviewed_place_comes_in_before_one_nobody_has_reviewed() -> None:
    having = dict.fromkeys([1, 2, 3, 11, 12], (YES,))
    found = ids_of(considered(TODAY, NEW, having, guests={11: NO_REVIEWS}))
    assert 12 in found
    assert 11 not in found


def test_a_need_never_puts_a_place_that_breaks_the_request_ahead_of_one_that_does_not() -> None:
    over = ranked(2, "max_price", price_gbp=95.0)
    assert ids_of(considered([ranked(1), over], [], {2: (YES,)})) == [1, 2]
    assert ids_of(considered([ranked(1)], [over], {2: (YES,)})) == [1]


def test_a_room_does_not_go_ahead_of_a_whole_place_that_meets_the_request() -> None:
    offered = considered([ranked(1, **ROOM), ranked(2)], [], {1: (YES,)})
    assert shown_first(offered) == [2, 1]


def test_whole_places_still_have_their_share() -> None:
    rooms = [ranked(listing_id, **ROOM) for listing_id in range(1, 9)]
    whole = [ranked(listing_id, "max_price", price_gbp=95.0) for listing_id in range(9, 13)]
    more_rooms = [ranked(listing_id, **ROOM) for listing_id in range(21, 27)]
    having = dict.fromkeys(range(21, 27), (YES,))
    offered = considered([*rooms, *whole], more_rooms, having)
    listings = [offer.listing.candidate for offer in offered]
    assert len(listings) == CONSIDERED
    assert sum(map(is_whole, listings)) == WHOLE_PLACES_CONSIDERED
    assert {21, 22, 23, 24} <= {listing.id for listing in listings}


@pytest.mark.parametrize(
    "review",
    [
        "The bathroom was dirty.",
        "Nice host, but the shower didn\N{RIGHT SINGLE QUOTATION MARK}t work",
        "It was not clean and we asked for a refund.",
        "No, it was noisy all night",
        "I would not recommend this place",
    ],
)
def test_a_complaint_is_heard(review: str) -> None:
    assert complains(review)


@pytest.mark.parametrize(
    "review",
    [
        "Lovely, clean and quiet.",
        "It was never dirty and not at all noisy.",
        "Could not recommend it enough!",
        "Beautiful stained glass in the hall",
    ],
)
def test_praise_is_not_a_complaint(review: str) -> None:
    assert not complains(review)


def test_what_guests_say_of_a_place() -> None:
    fine = candidate(1, rating=4.8, number_of_reviews=9)
    assert heard_from_guests(fine, ["Lovely"]) == NO_COMPLAINT
    assert heard_from_guests(fine, ["Lovely", "Filthy"]) == COMPLAINT
    assert heard_from_guests(candidate(1, rating=3.9, number_of_reviews=3), ["Fine"]) == COMPLAINT
    assert heard_from_guests(candidate(1, rating=3.9, number_of_reviews=2), ["Fine"]) == (
        NO_COMPLAINT
    )
    assert heard_from_guests(candidate(1, rating=None, number_of_reviews=0), []) == NO_REVIEWS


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
