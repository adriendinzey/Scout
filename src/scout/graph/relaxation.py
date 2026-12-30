"""Loosening one filter by rule: the closed set of moves the fixed baseline can make.

Pure. A filter set and a history go in; what may be loosened, what loosening it
produces, and which move to take come out. Counting is the caller's job.

**The vocabulary covers every filter the agent could loosen.** A baseline that
could not touch one of them would lose for a reason that has nothing to do with
who decides. Three filters are left out:

* ``min_accommodates``. A place that cannot fit the group is no answer. No move
  names it, so loosening it cannot be written down; the tool layer refuses it
  as well, whichever mode asks.
* ``stay_nights``. Nor is a place that does not take the stay. A move can let in
  one that insists on a longer stay, which is ``max_minimum_nights``.
* ``near``. Widening a radius needs one to widen. Parse never sets ``near``,
  because Scout has no gazetteer, and no tool takes it.

**A move says what to loosen, never by how much.** The amount is a constant
here, so a move cannot carry a surprising one. Nor is there a move that removes a
price or a rating outright: it would match at least as many listings as moving
it, so a rule that takes the biggest count would always remove it, and the
request's budget would never survive one thin search. A floor stepped to zero is
cleared instead: ``min_bedrooms=0`` still excludes every listing that does not
publish a bedroom count, and clearing it excludes none.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

from scout.retrieval.filters import Filters

# --- The vocabulary ------------------------------------------------------------

#: Bounds that move a step at a time.
BoundField = Literal[
    "min_reviews",
    "min_location_score",
    "min_rating",
    "min_beds",
    "min_bathrooms",
    "min_bedrooms",
    "min_price",
    "max_price",
    "max_minimum_nights",
]

#: Filters with no degree to them: held, or given up whole.
WholeField = Literal[
    "instant_bookable",
    "host_is_superhost",
    "property_type_ids",
    "room_type_ids",
    "neighbourhood_ids",
]


class _Move(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MoveBound(_Move):
    """Move one bound a step: a ceiling up, a floor down."""

    kind: Literal["move_bound"] = "move_bound"
    field: BoundField

    @property
    def constraint(self) -> str:
        return self.field


class DropAmenity(_Move):
    """Stop requiring one amenity.

    Each amenity is a constraint of its own, because a listing must have all of
    them: giving up the desk and then the washer loosens two different asks.
    """

    kind: Literal["drop_amenity"] = "drop_amenity"
    amenity: str = Field(min_length=1)

    @property
    def constraint(self) -> str:
        return f"amenity:{self.amenity}"


class DropFilter(_Move):
    """Give up one filter altogether."""

    kind: Literal["drop_filter"] = "drop_filter"
    field: WholeField

    @property
    def constraint(self) -> str:
        return self.field


#: One way to loosen a filter set. Closed: a move on any other field, or of any
#: other kind, fails validation instead of producing a filter nobody expected.
Relaxation = Annotated[MoveBound | DropAmenity | DropFilter, Field(discriminator="kind")]

# --- The step sizes ------------------------------------------------------------

PRICE_STEP: Final = 0.15
SCORE_STEP: Final = 0.2
BATHROOM_STEP: Final = 0.5

# --- The rules -----------------------------------------------------------------

#: Moves that change *what* was asked for rather than how strictly: another
#: area, another kind of place, a longer stay. Always counted, but taken only
#: when no other permitted move would add a listing -- see :func:`choose`.
LAST_RESORT: Final[frozenset[str]] = frozenset(
    {"max_minimum_nights", "property_type_ids", "room_type_ids", "neighbourhood_ids"}
)


def _stepped(field: BoundField, bound: float) -> float | None:
    """``bound`` one step looser, or ``None`` once a floor has reached zero."""
    looser: float
    match field:
        case "max_price":
            return round(bound * (1 + PRICE_STEP), 2)
        case "max_minimum_nights":
            return bound + 1
        case "min_price":
            looser = round(bound * (1 - PRICE_STEP), 2)
        case "min_rating" | "min_location_score":
            looser = round(bound - SCORE_STEP, 2)
        case "min_bathrooms":
            looser = bound - BATHROOM_STEP
        case "min_bedrooms" | "min_beds":
            looser = bound - 1
        case "min_reviews":
            looser = bound // 2
    return looser if looser > 0 else None


def _is_set(relaxation: Relaxation, filters: Filters) -> bool:
    if isinstance(relaxation, DropAmenity):
        return relaxation.amenity in filters.amenities
    return getattr(filters, relaxation.field) not in (None, ())


def apply(relaxation: Relaxation, filters: Filters) -> Filters:
    """``filters`` with one constraint loosened and every other one untouched.

    Raises:
        ValueError: if ``filters`` does not hold the constraint. Returning them
            unchanged would record a relaxation that never happened.
    """
    if not _is_set(relaxation, filters):
        raise ValueError(f"nothing to loosen: {relaxation.constraint} is not set on {filters}")
    changed: dict[str, Any]
    match relaxation:
        case MoveBound(field=field):
            changed = {field: _stepped(field, getattr(filters, field))}
        case DropAmenity(amenity=amenity):
            changed = {"amenities": tuple(a for a in filters.amenities if a != amenity)}
        case DropFilter(field=field):
            changed = {field: Filters.model_fields[field].default}
    # Validated, not copied: a loosened filter set obeys every bound any other does.
    return Filters.model_validate({**filters.model_dump(), **changed})


def is_allowed(relaxation: Relaxation, history: Sequence[Relaxation], filters: Filters) -> bool:
    """Whether the rules permit this move now.

    Not when the constraint is not set, not when the step would change nothing
    (15% more than £0 is £0), and never the constraint loosened last time: one
    ceiling pushed up three times running is a different request. That has a
    price. The area can be given up while a second step on the price would
    still have added a listing, because that step is not an option.
    """
    if history and history[-1].constraint == relaxation.constraint:
        return False
    return _is_set(relaxation, filters) and apply(relaxation, filters) != filters


def may_relax(history: Sequence[Relaxation], max_relaxations: int) -> bool:
    """Whether the budget leaves room for another relaxation."""
    return len(history) < max_relaxations


def moves(filters: Filters, history: Sequence[Relaxation]) -> tuple[Relaxation, ...]:
    """Every move the rules permit now, in the order that settles a tie.

    Whole conditions first, then bounds, then the last resorts. The order only
    matters when two moves would match equally many listings, usually none. A
    condition given up is then out of the way of the next move, where a bound
    moved one step may still be in it.
    """
    possible: list[Relaxation] = [
        DropFilter(field="instant_bookable"),
        DropFilter(field="host_is_superhost"),
        *(DropAmenity(amenity=amenity) for amenity in filters.amenities),
        MoveBound(field="min_reviews"),
        MoveBound(field="min_location_score"),
        MoveBound(field="min_rating"),
        MoveBound(field="min_beds"),
        MoveBound(field="min_bathrooms"),
        MoveBound(field="min_bedrooms"),
        MoveBound(field="min_price"),
        MoveBound(field="max_price"),
        MoveBound(field="max_minimum_nights"),
        DropFilter(field="property_type_ids"),
        DropFilter(field="room_type_ids"),
        DropFilter(field="neighbourhood_ids"),
    ]
    return tuple(move for move in possible if is_allowed(move, history, filters))


@dataclass(frozen=True, slots=True)
class Option:
    """A permitted move, the filters it gives, and how many listings match those."""

    relaxation: Relaxation
    filters: Filters
    matches: int


def choose(options: Sequence[Option], matches: int) -> Option:
    """The move that opens up the most listings.

    ``matches`` is how many the filters match as they stand. The last resorts
    are considered only when no other option adds a listing. Compared on count
    alone they would always win -- all of London holds more than any one
    borough of it -- and every thin search in Hackney would stop being about
    Hackney before the price had moved at all.

    When nothing adds a listing, the first option is taken: two conditions may
    be blocking together, and loosening one is what lets the next move count.

    Raises:
        ValueError: if there are no options.
    """
    if not options:
        raise ValueError("there is no move to choose from")
    helpful = [option for option in options if option.matches > matches]
    same_request = [o for o in helpful if o.relaxation.constraint not in LAST_RESORT]
    return max(same_request or helpful or options, key=lambda option: option.matches)


@dataclass(frozen=True, slots=True)
class AppliedRelaxation:
    """One filter the rules chose to loosen, what that opens up, and why.

    Chosen, not necessarily searched with: if time ran out before the next
    search, the last one was never used, although ``reason`` still reads as done.
    """

    relaxation: Relaxation
    #: The whole filter set afterwards, which the next search runs on if there
    #: is time for one.
    filters: Filters
    #: Exact counts, before and after. Not what a search returned.
    matches_before: int
    matches_after: int
    reason: str


# --- Saying what changed ---------------------------------------------------------

_PRICE_ARGUMENTS: Final = frozenset({"min_price", "max_price"})


def describe_change(before: Mapping[str, Any], after: Mapping[str, Any]) -> str:
    """What differs between two filter sets, as a person reads it.

    Both are the arguments a tool was called with, by name, a filter left out
    being unconstrained. The text comes from comparing the two rather than from
    the move that was meant to turn one into the other, so it cannot claim a
    change that was not searched.

    Raises:
        ValueError: if nothing differs.
    """
    changes = [
        _describe_field(field, before.get(field), after.get(field))
        for field in dict.fromkeys((*before, *after))
        if before.get(field) != after.get(field)
    ]
    if not changes:
        raise ValueError("the two filter sets are the same; there is no change to describe")
    *most, last = changes
    return f"{', '.join(most)} and {last}" if most else last


def _describe_field(field: str, old: Any, new: Any) -> str:
    if field == "amenities":
        given_up = [name for name in old or () if name not in (new or ())]
        if given_up and not set(new or ()) - set(old or ()):
            return f"dropped {field} {_shown(field, given_up)}"
    if new is None:
        return f"dropped {field} {_shown(field, old)}"
    if old is None:
        return f"set {field} to {_shown(field, new)}"
    verb = "changed"
    if isinstance(old, int | float) and isinstance(new, int | float):
        verb = "raised" if new > old else "lowered"
    return f"{verb} {field} from {_shown(field, old)} to {_shown(field, new)}"


def _shown(field: str, value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return f"{'£' if field in _PRICE_ARGUMENTS else ''}{format(value, '.15g')}"
    return f"[{', '.join(value)}]"
