"""Which of the listings a run found may be offered, and what taking each would cost a guest.

Code decides this, from the ranking and what the database says each listing breaks. A model
only chooses among what is offered here, and is never asked what a listing gives up.

- **A main pick** meets every filter. Having your own place counts as one more, so when the
  guest named no kind of place and a whole one meets the rest, a room is not a main pick.
- **A backup** gives one thing up. It comes after the main picks, under a heading that names
  it: "If you could go £12 over your £90 a night". When there is no main pick and nothing
  gives up so little, those that give up the fewest things are offered, and all are named.
- **Never offered:** a place too small for the group, or that does not take a stay that long.
  Nor, while there is another, one that guests rate terribly or one far over the budget.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, NamedTuple

from scout.data.parsers import OTHER_PROPERTY_TYPE
from scout.graph.evidence import Evidence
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

#: A place that costs more a night than this many times the budget is offered only if there is
#: no other. A little over is a trade, and £640 for a guest who has £60 is not.
FAR_OVER_BUDGET: Final = 1.25

#: The room type of a place the guest has to themselves, as the source data spells it.
WHOLE_PLACE: Final = ROOM_TYPE_OF_HOME["flat_or_house"]

#: What a guest does without in a listing that breaks a filter which is met or not: each
#: amenity one can hold, and the last two.
DOES_WITHOUT: Final[Mapping[str, str]] = {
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
    "instant_bookable": "instant booking",
    "host_is_superhost": "a superhost",
}

#: The filters a listing may not break and still be offered, whatever else there is.
NEVER_GIVEN_UP: Final = frozenset({"min_accommodates", "stay_nights"})

#: For each filter on what a listing states, the field of `Candidate` it is held against and
#: what that is called. Those never given up are not here.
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
    fit = [item for item in ranked if NEVER_GIVEN_UP.isdisjoint(item.missed)]
    fit = [item for item in fit if not _rated_terribly(item.candidate)] or fit
    own_place = not names_a_kind(asked) and any(
        item.meets_request and is_whole(item.candidate) for item in fit
    )
    given_up = [_given_up(item, asked, own_place=own_place) for item in fit]
    # Beside a main pick one thing given up is enough. Without one, the least there is.
    fewest = 1 if [] in given_up else min(map(len, given_up), default=0)
    offered = [
        Offer(item, f"If {listed(trades, 'and')}" if trades else None)
        for item, trades in zip(fit, given_up, strict=True)
        if len(trades) in (0, fewest)
    ]
    # After the count, so that a dear place is never left out for one that gives up more.
    return tuple([o for o in offered if not _far_over_budget(o.listing, asked)] or offered)


def shortlist(ranked: Sequence[RankedListing], asked: Filters) -> tuple[Offer, ...]:
    """What the model may choose from: the best ranked on offer, still in rank order.

    With whole places from further down in place of the lowest-ranked rooms, when the guest
    named no kind of place and fewer than :data:`WHOLE_PLACES_CONSIDERED` made it.
    """
    offered = offers(ranked, asked)
    whole = [] if names_a_kind(asked) else [o for o in offered if is_whole(o.listing.candidate)]
    whole = whole[:WHOLE_PLACES_CONSIDERED]
    considered = [*whole, *(offer for offer in offered if offer not in whole)][:CONSIDERED]
    return tuple(offer for offer in offered if offer in considered)


def in_order(
    picked: Sequence[int], considered: Sequence[Evidence], asked: Filters
) -> tuple[int, ...]:
    """The listings to recommend, by number from 1: main picks, then backups, as picked.

    Two are put there if the model passed over them. When none of its picks is a main one, the
    best ranked is first. When all of them are rooms, and the guest named no kind of place,
    the best whole place on offer has the last place, so that they learn of it.
    """
    numbered = list(enumerate(considered, start=1))
    main = [number for number, item in numbered if item.trade is None]
    chosen = list(dict.fromkeys(picked))
    first = [number for number in chosen if number in main] or main[:1]
    order = [*first, *(number for number in chosen if number not in main)][:RECOMMENDED]
    whole = [number for number, item in numbered if is_whole(item.listing.candidate)]
    if whole and not names_a_kind(asked) and set(order).isdisjoint(whole):
        order = [*order[: RECOMMENDED - 1], whole[0]]
    return tuple(order)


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


def _far_over_budget(item: RankedListing, asked: Filters) -> bool:
    price = item.candidate.price_gbp or 0
    return "max_price" in item.missed and price > (asked.max_price or 0) * FAR_OVER_BUDGET


# --- What a listing gives up, in words ----------------------------------------------


def _given_up(item: RankedListing, asked: Filters, *, own_place: bool) -> list[str]:
    # The trade for another room says what the property is, and the one for a longer stay what
    # it costs, if that is known.
    said = {"property_type_ids"} if "room_type_ids" in item.missed else set()
    if "max_minimum_nights" in item.missed and item.candidate.price_gbp is not None:
        said.add("max_price")
    missed = [name for name in item.missed if name not in said]
    trades = [_trade(name, item.candidate, asked) for name in missed]
    if own_place and not is_whole(item.candidate):
        trades.insert(0, f"{_another_room(item.candidate)} of your own place")
    return list(dict.fromkeys(trades))  # A price that is not listed misses both its bounds.


def _another_room(listing: Candidate) -> str:
    kind = "whole place" if is_whole(listing) else listing.room_type.lower()
    return f"you would take a {kind} instead"


def _another_property(listing: Candidate) -> str:
    """Such as "a whole loft" and "a private room in an earthen home"."""
    if listing.property_type == OTHER_PROPERTY_TYPE:
        return "you would take another kind of place"
    parts = listing.property_type.lower().replace("entire ", "whole ").split(" in ")
    kind = " in ".join(f"{'an' if part[0] in 'aeiou' else 'a'} {part}" for part in parts)
    return f"you would take {kind} instead"


def _trade(name: str, listing: Candidate, asked: Filters) -> str:
    """What a guest has to accept to take ``listing``, which breaks the filter ``name``.

    True of the listing and of the filter, whatever words the guest used: "well reviewed"
    reaches the filters as 4.5, so that is what was looked for and not what was asked.
    """
    if thing := DOES_WITHOUT.get(name.removeprefix("amenity:")):
        if getattr(asked, name, True) is False:  # A host who is not a superhost, say.
            return f"you could take a chance on {thing}"
        unknown = getattr(listing, name, False) is None
        return f"you could do without {'being sure of ' if unknown else ''}{thing}"
    match name:
        case "neighbourhood_ids":
            return f"you would stay in {listing.neighbourhood} instead"
        case "room_type_ids":
            return _another_room(listing)
        case "property_type_ids":
            return _another_property(listing)
    field, called = STATED[name]
    has, wanted = getattr(listing, field), getattr(asked, name)
    if not has:  # Not stated, or stated to be none.
        return f"you would take a place with no {called} listed"
    nights = asked.max_minimum_nights or 1
    match name:
        case "min_price" | "max_price":
            budget = stay_total(wanted, nights)
            apart = pounds(abs(round(has, 2) * nights - budget))
            way = "over" if name == "max_price" else "under"
            stay = "a night" if nights == 1 else f"for {nights} nights"
            return f"you could go {apart} {way} your {pounds(budget)} {stay}"
        case "max_minimum_nights":
            longer = f"you could stay {count(has, 'night')} instead of {wanted}"
            budget = stay_total(asked.max_price or 0, nights)
            over = round(listing.price_gbp or 0, 2) * has - budget
            return (
                f"{longer}, {pounds(over)} over your {pounds(budget)}"
                if over > 0 and budget
                else longer
            )
        case "min_rating" | "min_location_score":
            return f"a {called} of {has:.2f} would do, under the {wanted:g} I looked for"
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
    Rounding to the penny is off by half of one at most. Allowing for more would take a price
    a penny a night over the budget for the budget itself.
    """
    total = nightly * nights
    if abs(total - round(total)) <= 0.005 * nights + 1e-9:
        total = round(total)
    return total
