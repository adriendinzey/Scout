"""Which of the listings a run found may be offered, and what taking each would cost a guest.

Code decides this, from the ranking and what the database says each listing breaks. A model
only chooses among what is offered here, and is never asked what a listing gives up.

- **A main pick** meets every filter. Having your own place counts as one more, so when the
  guest named no kind of place and a whole one meets the rest, a room is not a main pick.
- **A backup** gives one thing up. It comes after the main picks, under a heading that names
  it: "If you could go £12 over your £90 a night". When there is no main pick and nothing
  gives up so little, those that give up the fewest things are offered, and all are named.
- **Never offered:** a place too small for the group, and one that guests rate terribly
  while there is another.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, NamedTuple

from scout.graph.parse import ROOM_TYPE_OF_HOME
from scout.retrieval.filters import Filters
from scout.retrieval.ranking import RankedListing
from scout.retrieval.search import Candidate

#: The most listings the model may choose from. Eight with three reviews each is a few
#: thousand tokens, which costs under a tenth of a cent.
CONSIDERED: Final = 8

#: The most it may recommend, main picks and backups together.
RECOMMENDED: Final = 3

#: Of those considered, how many are whole places, when that many are on offer. A search by
#: distance can fill the list with rooms, and then there would be none to put first, or to
#: offer for a little more.
WHOLE_PLACES_CONSIDERED: Final = 3

#: Rated under this by at least this many guests, a place is offered only if there is no
#: other. That is 0.66% of London's rated listings, whose median is 4.83.
TERRIBLE_RATING: Final = 3.5
TERRIBLE_REVIEWS: Final = 3

#: The room type of a place the guest has to themselves, as the source data spells it.
WHOLE_PLACE: Final = ROOM_TYPE_OF_HOME["flat_or_house"]

#: What a guest does without in a listing that lacks an amenity, for each one a filter can hold.
_DOES_WITHOUT: Final[Mapping[str, str]] = {
    "Dedicated workspace": "a dedicated workspace",
    "Self check-in": "self check-in",
    "Bathtub": "a bathtub",
    "Dryer": "a tumble dryer",
    "Dishwasher": "a dishwasher",
    "Patio or balcony": "a patio or balcony",
    "Free parking on premises": "free parking on the premises",
    "Private entrance": "a private entrance",
    "Elevator": "a lift",
    "Crib": "a cot",
    "Pets allowed": "bringing a pet",
    "Air conditioning": "air conditioning",
    "Gym": "a gym",
}

#: For each filter on what a listing states, the field of `Candidate` it is held against and
#: what that is called. Group size is not here, because it is never given up.
STATED: Final[Mapping[str, tuple[str, str]]] = {
    "min_price": ("price_gbp", "price"),
    "max_price": ("price_gbp", "price"),
    "min_bedrooms": ("bedrooms", "bedrooms"),
    "min_beds": ("beds", "beds"),
    "min_bathrooms": ("bathrooms", "bathrooms"),
    "max_minimum_nights": ("minimum_nights", "nights"),
    "min_rating": ("rating", "rating"),
    "min_location_score": ("location_score", "location score"),
    "min_reviews": ("number_of_reviews", "reviews"),
    "instant_bookable": ("instant_bookable", "instant booking"),
    "host_is_superhost": ("host_is_superhost", "superhost status"),
}


class Offer(NamedTuple):
    """One listing that may be recommended."""

    listing: RankedListing
    #: What a guest who takes it gives up, as a heading. ``None`` for a main pick.
    trade: str | None


def offers(ranked: Sequence[RankedListing], asked: Filters) -> tuple[Offer, ...]:
    """Every listing that may be recommended, in rank order. See the module docstring."""
    fit = [item for item in ranked if "min_accommodates" not in item.missed]
    fit = [item for item in fit if not _rated_terribly(item.candidate)] or fit
    own_place = not names_a_kind(asked) and any(
        item.meets_request and is_whole(item.candidate) for item in fit
    )
    given_up = [_given_up(item, asked, own_place=own_place) for item in fit]
    # Beside a main pick one thing given up is enough. Without one, the least there is.
    fewest = 1 if [] in given_up else min(map(len, given_up), default=0)
    return tuple(
        Offer(item, f"If {listed(trades, 'and')}" if trades else None)
        for item, trades in zip(fit, given_up, strict=True)
        if len(trades) in (0, fewest)
    )


def shortlist(ranked: Sequence[RankedListing], asked: Filters) -> tuple[RankedListing, ...]:
    """The listings the model may choose from: the best ranked on offer, still in rank order.

    With whole places from further down in place of the lowest-ranked rooms, when fewer than
    :data:`WHOLE_PLACES_CONSIDERED` made it.
    """
    offered = offers(ranked, asked)
    whole = [offer for offer in offered if is_whole(offer.listing.candidate)]
    whole = whole[:WHOLE_PLACES_CONSIDERED]
    considered = [*whole, *(offer for offer in offered if offer not in whole)][:CONSIDERED]
    return tuple(offer.listing for offer in offered if offer in considered)


def in_order(picked: Sequence[int], trades: Sequence[str | None]) -> tuple[int, ...]:
    """The listings to recommend, by number: main picks, then backups, in the order picked.

    ``trades`` is each considered listing's, by its number from 1. When there is a main
    pick and none was picked, the best ranked is put first.
    """
    main = [number for number, trade in enumerate(trades, start=1) if trade is None]
    first = [number for number in dict.fromkeys(picked) if number in main] or main[:1]
    backups = [number for number in dict.fromkeys(picked) if number not in main]
    return (*first, *backups)[:RECOMMENDED]


def names_a_kind(asked: Filters) -> bool:
    """Whether the guest said what kind of place they want."""
    return bool(asked.room_type_ids or asked.property_type_ids)


def is_whole(listing: Candidate) -> bool:
    return listing.room_type == WHOLE_PLACE


def _rated_terribly(listing: Candidate) -> bool:
    return (
        listing.rating is not None
        and listing.rating < TERRIBLE_RATING
        and listing.number_of_reviews >= TERRIBLE_REVIEWS
    )


# --- What a listing gives up, in words ----------------------------------------------


def _given_up(item: RankedListing, asked: Filters, *, own_place: bool) -> list[str]:
    room = own_place and not is_whole(item.candidate)
    trades = [f"{_another_kind(item.candidate)} instead of your own place"] if room else []
    trades += [_trade(name, item.candidate, asked) for name in item.missed]
    return list(dict.fromkeys(trades))  # A price that is not stated misses both its bounds.


def _another_kind(listing: Candidate) -> str:
    kind = "whole place" if is_whole(listing) else listing.room_type.lower()
    return f"you would take a {kind}"


def _trade(name: str, listing: Candidate, asked: Filters) -> str:
    """What a guest has to accept to take ``listing``, which breaks the filter ``name``.

    True of the listing and of the filter, whatever words the guest used: "well reviewed"
    reaches the filters as 4.5, so that is what was looked for and not what was asked.
    """
    if name.startswith("amenity:"):
        return f"you could do without {_DOES_WITHOUT[name.removeprefix('amenity:')]}"
    match name:
        case "neighbourhood_ids":
            return f"you would stay in {listing.neighbourhood} instead"
        case "room_type_ids":
            return f"{_another_kind(listing)} instead"
        case "property_type_ids":
            return "you would take another kind of place"
    field, called = STATED[name]
    has, wanted = getattr(listing, field), getattr(asked, name)
    if has is None:
        return f"you would take a place that does not state its {called}"
    match name:
        case "min_price" | "max_price":
            # A night's price when the stay asked for cannot be booked.
            nights = asked.max_minimum_nights or 1
            nights = nights if listing.minimum_nights <= nights else 1
            budget = stay_total(wanted, nights)
            apart = pounds(abs(round(has, 2) * nights - budget))
            stay = "a night" if nights == 1 else f"for {nights} nights"
            way = "over" if name == "max_price" else "under"
            return f"you could go {apart} {way} your {pounds(budget)} {stay}"
        case "min_rating" | "min_location_score":
            return f"a {called} of {has:.2f} would do, under the {wanted:g} I looked for"
        case "instant_bookable" | "host_is_superhost":
            return f"you would take a place {'without' if wanted else 'with'} {called}"
        case "max_minimum_nights":
            return f"you could stay {count(has, 'night')} instead of {wanted}"
        case _:
            return f"you would take {count(has, called.removesuffix('s'))} instead of {wanted:g}"


# --- Words and figures ------------------------------------------------------------------


def listed(parts: Sequence[str], word: str) -> str:
    """``parts`` as a sentence lists them: "a, b or c"."""
    *most, last = parts
    return f"{', '.join(most)} {word} {last}" if most else last


def count(number: float, noun: str) -> str:
    return f"{number:g} {noun}{'' if number == 1 else 's'}"


def pounds(amount: float) -> str:
    """Pence only when there are any, so that no price is rounded into the budget."""
    pence = round(amount, 2)
    return f"£{pence:,.0f}" if pence == int(pence) else f"£{pence:,.2f}"


def stay_total(nightly: float, nights: int) -> float:
    """The nights' total, as the whole pounds it was divided from when it nearly is one.

    "£500 for 3 nights" reaches the filters as 166.67, which three times over is £500.01.
    """
    total = nightly * nights
    if abs(total - round(total)) <= 0.01 * nights:
        total = round(total)
    return total
