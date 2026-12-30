"""Which listings may be offered, as main picks or as backups, and what each trade is called.

Pure: no database and no model. What a listing breaks is given here. That the database works
it out as a search would is `tests/integration/test_tools.py`'s.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from itertools import product
from typing import Any

import pytest

from scout.data.amenities import INDEXED_AMENITY_NAMES
from scout.graph.evidence import Evidence
from scout.graph.offers import (
    CONSIDERED,
    RECOMMENDED,
    in_order,
    offers,
    shortlist,
)
from scout.retrieval.filters import Filters
from scout.retrieval.ranking import RankedListing
from scout.retrieval.vocabulary import LOOKUP_FIELDS, NamedFilters
from tests.unit.tool_fakes import candidate

ROOM = {"room_type": "Private room", "property_type": "Private room in home"}
ASKED = Filters(max_price=90, min_rating=4.5)


def ranked(listing_id: int, *missed: str, **fields: Any) -> RankedListing:
    return RankedListing(candidate(listing_id, **fields), missed=missed)


def room(listing_id: int, *missed: str, **fields: Any) -> RankedListing:
    return ranked(listing_id, *missed, **ROOM, **fields)


def considered(found: Sequence[RankedListing], asked: Filters = ASKED) -> list[int]:
    return [offer.listing.candidate.id for offer in shortlist(found, asked)]


def offered(*found: RankedListing, asked: Filters = ASKED) -> dict[int, str | None]:
    return {offer.listing.candidate.id: offer.trade for offer in offers(found, asked)}


# --- Main picks and backups --------------------------------------------------------------


def test_a_listing_that_meets_everything_is_a_main_pick_and_one_that_does_not_is_a_backup() -> None:
    assert offered(ranked(1), ranked(2, "max_price", price_gbp=102.0)) == {
        1: None,
        2: "If you could go £12 over your £90 a night",
    }


def test_a_room_beside_a_whole_place_that_meets_everything_is_a_backup() -> None:
    """Having your own place counts as a filter, though the guest did not say it."""
    assert offered(room(1), ranked(2)) == {
        1: "If you would take a private room instead of your own place",
        2: None,
    }


def test_rooms_are_main_picks_when_no_whole_place_does_or_a_kind_was_named() -> None:
    """The guest never asked for a whole place, so a dearer one takes nothing from a room."""
    assert offered(room(1), room(2)) == {1: None, 2: None}
    assert offered(room(1), ranked(2, "max_price", price_gbp=100.0)) == {
        1: None,
        2: "If you could go £10 over your £90 a night",
    }
    for asked in (Filters(room_type_ids=(1, 2)), Filters(property_type_ids=(3,))):
        assert offered(room(1), ranked(2), asked=asked) == {1: None, 2: None}


@pytest.mark.parametrize("kind_named", [True, False])
def test_no_combination_of_listings_makes_a_main_pick_of_one_that_gives_something_up(
    kind_named: bool,
) -> None:
    """Every set of three, from whole places and rooms that miss nothing, one filter or two."""
    asked = ASKED.model_copy(update={"room_type_ids": (1, 2) if kind_named else ()})
    misses = ((), ("max_price",), ("max_price", "min_rating"))
    kinds = [(whole, missed) for whole in (True, False) for missed in misses]
    for found in product(kinds, repeat=3):
        listings = [
            (ranked if whole else room)(n, *missed, price_gbp=100.0, rating=4.0)
            for n, (whole, missed) in enumerate(found, start=1)
        ]
        a_whole_one_fits = any(whole and not missed for whole, missed in found)
        gives_up = {
            n: len(missed) + (a_whole_one_fits and not whole and not kind_named)
            for n, (whole, missed) in enumerate(found, start=1)
        }
        got = offered(*listings, asked=asked)

        assert {n for n, trade in got.items() if trade is None} == {
            n for n, given_up in gives_up.items() if not given_up
        }
        backups = {n for n, trade in got.items() if trade is not None}
        if 0 in gives_up.values():
            assert backups == {n for n, given_up in gives_up.items() if given_up == 1}
        else:
            fewest = min(gives_up.values())
            assert backups == {n for n, given_up in gives_up.items() if given_up == fewest}


def test_two_compromises_are_offered_only_when_nothing_asks_for_fewer() -> None:
    two = ranked(1, "max_price", "min_rating", price_gbp=102.0, rating=4.2)

    assert list(offered(two, ranked(2, "min_rating", rating=4.2))) == [2]
    assert list(offered(two, ranked(2))) == [2]
    assert offered(two) == {
        1: "If you could go £12 over your £90 a night and a rating of 4.20 would do, "
        "under the 4.5 I looked for"
    }


def test_a_place_too_small_for_the_group_is_never_offered() -> None:
    asked = Filters(min_accommodates=4)
    small = ranked(1, "min_accommodates", accommodates=2)
    assert offered(small, ranked(2), asked=asked) == {2: None}
    assert offered(small, asked=asked) == {}


def test_a_place_that_does_not_take_the_stay_is_never_offered() -> None:
    """One that insists on a longer stay is a backup, because the guest could stay longer."""
    asked = Filters(max_minimum_nights=14, stay_nights=14)
    too_short = ranked(1, "stay_nights")
    assert offered(too_short, ranked(2), asked=asked) == {2: None}
    assert offered(too_short, asked=asked) == {}
    assert offered(ranked(3, "max_minimum_nights", minimum_nights=21), asked=asked) == {
        3: "If you could stay 21 nights instead of 14"
    }


@pytest.mark.parametrize(
    ("rating", "reviews", "kept"),
    [(3.49, 3, False), (1.0, 300, False), (3.5, 3, True), (1.0, 2, True), (None, 0, True)],
)
def test_a_place_guests_rate_terribly_is_offered_only_when_there_is_no_other(
    rating: float | None, reviews: int, kept: bool
) -> None:
    doubtful = ranked(1, rating=rating, number_of_reviews=reviews)
    assert (1 in offered(doubtful, ranked(2))) is kept
    assert offered(doubtful) == {1: None}


@pytest.mark.parametrize(("price", "is_offered"), [(112.5, True), (113.0, False), (640.0, False)])
def test_a_place_far_over_the_budget_is_offered_only_when_there_is_no_other(
    price: float, is_offered: bool
) -> None:
    """Up to a quarter over, which is £112.50 for a guest who has £90."""
    dear = ranked(2, "max_price", price_gbp=price)
    assert (2 in offered(ranked(1), dear)) is is_offered
    assert offered(dear) != {}


def test_a_place_far_over_the_budget_is_not_left_out_for_one_that_gives_up_more() -> None:
    """£115 for a guest who has £90, against another area, a poor rating and a week's stay."""
    asked = Filters(max_price=90, max_minimum_nights=2, min_rating=4.5, neighbourhood_ids=(1,))
    dear = ranked(1, "max_price", price_gbp=115.0)
    worse = ranked(
        2, "neighbourhood_ids", "max_minimum_nights", "min_rating", rating=3.6, minimum_nights=7
    )
    assert list(offered(dear, worse, asked=asked)) == [1]


def test_the_last_place_does_not_go_to_a_whole_place_far_over_the_budget() -> None:
    """Three rooms that met a £60 budget once lost one of them to a flat for £640."""
    asked = Filters(max_price=60)
    found = [*map(room, (1, 2, 3)), ranked(4, "max_price", price_gbp=640.0)]
    assert considered(found, asked) == [1, 2, 3]


def test_a_terrible_whole_place_does_not_make_backups_of_the_rooms() -> None:
    assert offered(ranked(1, rating=2.0), room(2)) == {2: None}


# --- What a trade is called -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("missed", "asked", "listing", "heading"),
    [
        (
            "max_price",
            {"max_price": 90},
            {"price_gbp": 102.0},
            "you could go £12 over your £90 a night",
        ),
        (
            "max_price",
            {"max_price": 166.67, "max_minimum_nights": 3},
            {"price_gbp": 170.5},
            "you could go £11.50 over your £500 for 3 nights",
        ),
        (
            "min_price",
            {"min_price": 90},
            {"price_gbp": 60.0},
            "you could go £30 under your £90 a night",
        ),
        (
            "min_rating",
            {"min_rating": 4.5},
            {"rating": 4.38},
            "a rating of 4.38 would do, under the 4.5 I looked for",
        ),
        (
            "min_location_score",
            {"min_location_score": 5},
            {"location_score": 4.6},
            "a location score of 4.60 would do, under the 5 I looked for",
        ),
        (
            "min_bedrooms",
            {"min_bedrooms": 3},
            {"bedrooms": 1},
            "you would take 1 bedroom instead of 3",
        ),
        ("min_beds", {"min_beds": 3}, {"beds": 2}, "you would take 2 beds instead of 3"),
        (
            "min_bathrooms",
            {"min_bathrooms": 2},
            {"bathrooms": 1.5},
            "you would take 1.5 bathrooms instead of 2",
        ),
        (
            "min_reviews",
            {"min_reviews": 10},
            {"number_of_reviews": 3},
            "you would take 3 reviews instead of 10",
        ),
        (
            "max_price",
            {"max_price": 49.99, "max_minimum_nights": 7},
            {"price_gbp": 50.0},
            "you could go £0.07 over your £349.93 for 7 nights",
        ),
        (
            "min_bedrooms",
            {"min_bedrooms": 1},
            {"bedrooms": 0},
            "you would take a place with no bedrooms listed",
        ),
        (
            "min_reviews",
            {"min_reviews": 20},
            {"number_of_reviews": 0},
            "you would take a place with no reviews listed",
        ),
        (
            "instant_bookable",
            {"instant_bookable": True},
            {"instant_bookable": False},
            "you could do without instant booking",
        ),
        # No London listing says whether it can be booked instantly.
        (
            "instant_bookable",
            {"instant_bookable": True},
            {"instant_bookable": None},
            "you could do without being sure of instant booking",
        ),
        (
            "host_is_superhost",
            {"host_is_superhost": True},
            {"host_is_superhost": None},
            "you could do without being sure of a superhost",
        ),
        (
            "host_is_superhost",
            {"host_is_superhost": False},
            {"host_is_superhost": True},
            "you could take a chance on a superhost",
        ),
        ("neighbourhood_ids", {"neighbourhood_ids": (2,)}, {}, "you would stay in Hackney instead"),
        ("room_type_ids", {"room_type_ids": (1,)}, ROOM, "you would take a private room instead"),
        ("room_type_ids", {"room_type_ids": (2,)}, {}, "you would take a whole place instead"),
        # By its room type, which can differ: this one is a room in a hotel all the same.
        (
            "room_type_ids",
            {"room_type_ids": (3,)},
            {**ROOM, "property_type": "Room in hotel"},
            "you would take a private room instead",
        ),
        *(
            ("property_type_ids", {"property_type_ids": (2,)}, {"property_type": kind}, told)
            for kind, told in (
                ("Entire rental unit", "you would take a whole rental unit instead"),
                ("Private room in home", "you would take a private room in a home instead"),
                ("Room in aparthotel", "you would take a room in an aparthotel instead"),
                ("Island", "you would take an island instead"),
                ("Other", "you would take another kind of place"),
            )
        ),
        (
            "max_minimum_nights",
            {"max_minimum_nights": 2},
            {"minimum_nights": 5},
            "you could stay 5 nights instead of 2",
        ),
        (
            "max_minimum_nights",
            {"max_minimum_nights": 2, "max_price": 100},
            {"minimum_nights": 5, "price_gbp": 100.0},
            "you could stay 5 nights instead of 2, £300 over your £200",
        ),
        (
            "max_minimum_nights",
            {"max_minimum_nights": 2, "max_price": 100},
            {"minimum_nights": 5, "price_gbp": 40.0},
            "you could stay 5 nights instead of 2",
        ),
        ("amenity:Elevator", {"amenities": ("Elevator",)}, {}, "you could do without a lift"),
    ],
)
def test_a_trade_is_worked_out_from_the_request_and_the_listing(
    missed: str, asked: dict[str, Any], listing: dict[str, Any], heading: str
) -> None:
    assert offered(ranked(1, missed, **listing), asked=Filters(**asked)) == {1: f"If {heading}"}


@pytest.mark.parametrize(
    ("missed", "field", "called"),
    [
        ("max_price", "price_gbp", "price"),
        ("min_bedrooms", "bedrooms", "bedrooms"),
        ("min_rating", "rating", "rating"),
    ],
)
def test_a_value_the_listing_does_not_state_is_not_made_up(
    missed: str, field: str, called: str
) -> None:
    asked = Filters(max_price=90, min_bedrooms=1, min_rating=4)
    assert offered(ranked(1, missed, **{field: None}), asked=asked) == {
        1: f"If you would take a place with no {called} listed"
    }


def test_a_longer_stay_does_not_hide_that_no_price_is_listed() -> None:
    asked = Filters(max_price=90, max_minimum_nights=2)
    missed = ("max_price", "max_minimum_nights")
    unpriced = ranked(1, *missed, price_gbp=None, minimum_nights=5)
    trade = offered(unpriced, asked=asked)[1]
    assert trade is not None
    assert "no price listed" in trade and "stay 5 nights instead of 2" in trade
    assert offered(unpriced, ranked(2), asked=asked) == {2: None}  # Two things, beside a main pick.


def test_a_price_that_is_not_stated_is_one_thing_given_up_and_not_two() -> None:
    asked = Filters(min_price=50, max_price=90)
    unpriced = ranked(1, "min_price", "max_price", price_gbp=None)
    trade = "If you would take a place with no price listed"
    assert offered(unpriced, ranked(2), asked=asked) == {1: trade, 2: None}


@pytest.mark.parametrize(
    ("missed", "trade"),
    [
        (
            ("room_type_ids", "property_type_ids"),
            "If you would take a private room instead",
        ),
        (
            ("max_price", "max_minimum_nights"),
            "If you could stay 5 nights instead of 2, £350 over your £200",
        ),
    ],
    ids=["a room for a loft", "a longer stay at a dearer place"],
)
def test_two_filters_that_one_compromise_breaks_are_one_thing_given_up(
    missed: tuple[str, ...], trade: str
) -> None:
    asked = Filters(room_type_ids=(1,), property_type_ids=(2,), max_price=100, max_minimum_nights=2)
    other = room(1, *missed, price_gbp=110.0, minimum_nights=5)
    assert offered(other, ranked(2), asked=asked) == {1: trade, 2: None}


@pytest.mark.parametrize("nights", range(1, 31))
def test_no_trade_is_for_nothing(nights: int) -> None:
    """A penny a night over the budget is never taken for the budget."""
    for pence in (4999, 5000, 14286, 16667):
        asked = Filters(max_price=pence / 100, max_minimum_nights=nights)
        dearer = ranked(1, "max_price", price_gbp=(pence + 1) / 100, minimum_nights=1)
        (trade,) = offered(dearer, asked=asked).values()
        assert trade is not None
        assert "go £0 " not in trade


def test_every_amenity_a_filter_can_hold_is_given_up_in_everyday_words() -> None:
    """And never by the name the data has for it: "Pets allowed" is no thing to do without."""
    for name in INDEXED_AMENITY_NAMES:
        asked = Filters(amenities=(name,))
        (trade,) = offered(ranked(1, f"amenity:{name}"), asked=asked).values()
        assert trade is not None
        assert re.fullmatch(r"If you could do without [a-z -]+", trade), trade


def test_every_filter_a_listing_can_break_has_a_trade_in_words() -> None:
    """So that a filter added later is not first noticed by a run that crashes on it."""
    everything = Filters(
        neighbourhood_ids=(1,),
        room_type_ids=(1,),
        property_type_ids=(1,),
        min_price=1,
        max_price=2,
        min_accommodates=2,
        min_bedrooms=3,
        min_beds=3,
        min_bathrooms=3,
        max_minimum_nights=1,
        min_rating=5,
        min_location_score=5,
        min_reviews=50,
        instant_bookable=True,
        host_is_superhost=True,
        amenities=("Crib",),
    )
    names = {LOOKUP_FIELDS.get(name, name) for name in NamedFilters.model_fields} - {"amenities"}
    assert set(everything.apart()) == {*names, "amenity:Crib"}
    for name in everything.apart():
        trades = offered(ranked(987_654, name, name="Sarah's loft"), asked=everything)
        assert bool(trades) is (name != "min_accommodates"), name
        # And no trade says which listing it is: it is printed when a run is posted.
        assert not re.search(r"Sarah|loft|987.?654", str(trades.values())), name


# --- Which are considered -------------------------------------------------------------------


def test_at_most_eight_are_considered_best_ranked_first() -> None:
    everything = [ranked(n) for n in range(1, 21)]
    assert considered(everything) == [*range(1, CONSIDERED + 1)]
    assert CONSIDERED == 8


def test_whole_places_from_further_down_take_the_lowest_ranked_rooms_places() -> None:
    """A search by distance can fill the list with rooms, and leave no flat to put first."""
    found = [
        *map(room, (1, 2, 3, 4)),
        ranked(5),
        *map(room, (6, 7, 8, 9)),
        *map(ranked, (10, 11, 12)),
    ]
    assert considered(found) == [1, 2, 3, 4, 5, 6, 10, 11]


def test_a_whole_place_that_misses_something_is_not_crowded_out_by_rooms() -> None:
    """Or a guest could be told that there is none, with one there for £5 more."""
    dearer = [ranked(n, "max_price", price_gbp=95.0) for n in (9, 10, 11, 12)]
    found = [*map(room, range(1, 9)), *dearer]
    assert considered(found) == [1, 2, 3, 4, 5, 9, 10, 11]


def test_a_guest_who_asked_for_a_room_loses_none_to_whole_places() -> None:
    flats = [ranked(n, "room_type_ids") for n in (9, 10, 11)]
    found = [*map(room, range(1, 9)), *flats]
    assert considered(found, Filters(room_type_ids=(2,))) == [*range(1, 9)]


def test_only_what_may_be_offered_is_considered() -> None:
    worse = ranked(9, "max_price", "min_rating", price_gbp=100.0, rating=4.0)
    found = [*map(room, (1, 2)), worse, ranked(3), ranked(4, rating=2.1)]
    assert considered(found) == [1, 2, 3]


# --- In what order -------------------------------------------------------------------------

TRADE = "If you could go £12 over your £90 a night"


@pytest.mark.parametrize(
    ("trades", "picked", "order"),
    [
        ((TRADE, TRADE, None, TRADE), (1, 3), (3, 1)),
        ((TRADE, TRADE, None, TRADE), (1, 2), (3, 1, 2)),
        ((TRADE, TRADE, None, TRADE), (1, 2, 4), (3, 1, 2)),
        ((TRADE, TRADE, None, TRADE), (1, 2, 4, 3), (3, 1, 2)),
        ((TRADE, None, None), (3, 1, 2), (3, 2, 1)),
        ((TRADE, None, None), (1,), (2, 1)),
        ((TRADE, TRADE), (2, 1), (2, 1)),
        ((None,) * 5, (4, 2, 4, 5, 1), (4, 2, 5)),
    ],
    ids=[
        "moved up",
        "added",
        "added, for the third",
        "a fourth",
        "in the model's order",
        "the best ranked is added",
        "nothing but backups",
        "at most three, none twice",
    ],
)
def test_main_picks_come_first_and_one_is_added_if_none_was_picked(
    trades: tuple[str | None, ...], picked: tuple[int, ...], order: tuple[int, ...]
) -> None:
    flats = [Evidence(ranked(n), (), trade=trade) for n, trade in enumerate(trades, start=1)]
    assert in_order(picked, flats, ASKED) == order
    assert RECOMMENDED == 3


@pytest.mark.parametrize(
    ("picked", "order"),
    [((1, 2, 3), (1, 2, 4)), ((2,), (2, 4)), ((5, 1), (1, 5)), ((1, 2, 5), (1, 2, 5))],
    ids=["in place of the third", "after the only one", "one was picked", "one was picked last"],
)
def test_a_guest_offered_only_rooms_learns_of_the_whole_place_on_offer(
    picked: tuple[int, ...], order: tuple[int, ...]
) -> None:
    """Three rooms, and no word of the flat for £5 more, would have them stop looking."""
    rooms = [Evidence(room(n), ()) for n in (1, 2, 3)]
    found = [*rooms, *(Evidence(ranked(n), (), trade=TRADE) for n in (4, 5))]
    assert in_order(picked, found, ASKED) == order
    # Somebody who asked for a room is not told of a flat they did not ask for.
    assert in_order((1, 2, 3), found, Filters(room_type_ids=(2,))) == (1, 2, 3)
