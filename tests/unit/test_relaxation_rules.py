"""The fixed baseline's rules: what it may loosen, by how much, and which move it takes.

These are the guarantees the comparison with the agent rests on. If the baseline
could drop the group size, push one ceiling up for ever, or say it did something
it did not, a result in its favour or against it would mean nothing.
"""

from __future__ import annotations

from typing import Any, get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from scout.graph.relaxation import (
    LAST_RESORT,
    BoundField,
    DropAmenity,
    DropFilter,
    MoveBound,
    Option,
    Relaxation,
    WholeField,
    apply,
    choose,
    describe_change,
    is_allowed,
    may_relax,
    moves,
)
from scout.retrieval.filters import Filters

RELAXATIONS: TypeAdapter[Relaxation] = TypeAdapter(Relaxation)

#: Everything a request can constrain, each at a value with room to loosen.
FULL = Filters(
    neighbourhood_ids=(1, 2),
    room_type_ids=(1,),
    property_type_ids=(4,),
    min_price=50.0,
    max_price=150.0,
    min_accommodates=4,
    min_bedrooms=2,
    min_beds=3,
    min_bathrooms=1.5,
    max_minimum_nights=3,
    stay_nights=3,
    min_rating=4.7,
    min_location_score=4.5,
    min_reviews=20,
    instant_bookable=True,
    host_is_superhost=True,
    amenities=("Desk", "Washer"),
)
EVERY_MOVE = moves(FULL, ())


def option(relaxation: Relaxation, matches: int) -> Option:
    return Option(relaxation=relaxation, filters=Filters(), matches=matches)


# --- The vocabulary is closed, and complete -------------------------------------


def test_every_filter_is_loosenable_except_the_group_size_the_stay_and_the_radius() -> None:
    """A filter added later fails here until someone decides whether the baseline
    can loosen it, so the baseline cannot quietly end up with fewer moves."""
    covered = {*get_args(BoundField), *get_args(WholeField), "amenities"}

    assert set(Filters.model_fields) - covered == {"min_accommodates", "stay_nights", "near"}
    assert covered <= set(Filters.model_fields)


def test_every_move_in_the_vocabulary_is_offered_when_everything_is_set() -> None:
    offered = {move.constraint for move in EVERY_MOVE}

    assert offered == {
        *get_args(BoundField),
        *get_args(WholeField),
        "amenity:Desk",
        "amenity:Washer",
    }
    assert len(EVERY_MOVE) == len(offered)


@pytest.mark.parametrize(
    "written",
    [
        {"kind": "move_bound", "field": "min_accommodates"},
        {"kind": "drop_filter", "field": "min_accommodates"},
        {"kind": "move_bound", "field": "near"},
        {"kind": "move_bound", "field": "neighbourhood_ids"},
        {"kind": "drop_filter", "field": "max_price"},
        {"kind": "move_bound", "field": "max_price", "by": 5.0},
        {"kind": "drop_amenity", "amenity": ""},
        {"kind": "drop_everything"},
        {"field": "max_price"},
    ],
)
def test_a_move_outside_the_vocabulary_fails_validation(written: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RELAXATIONS.validate_python(written)


@pytest.mark.parametrize("move", EVERY_MOVE, ids=lambda move: move.constraint)
def test_a_move_survives_being_written_down_and_read_back(move: Relaxation) -> None:
    assert RELAXATIONS.validate_python(RELAXATIONS.dump_python(move)) == move


# --- Applying a move ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "before", "after"),
    [
        ("max_price", 100.0, 115.0),
        ("max_price", 40.0, 46.0),
        ("max_price", 172.5, 198.37),
        ("min_price", 100.0, 85.0),
        ("min_rating", 4.7, 4.5),
        ("min_rating", 4.8, 4.6),
        ("min_location_score", 4.5, 4.3),
        ("min_bathrooms", 2.0, 1.5),
        ("min_bedrooms", 3, 2),
        ("min_beds", 2, 1),
        ("min_reviews", 20, 10),
        ("max_minimum_nights", 2, 3),
    ],
)
def test_a_bound_moves_one_step(field: Any, before: float, after: float) -> None:
    loosened = apply(MoveBound(field=field), Filters.model_validate({field: before}))

    assert loosened == Filters.model_validate({field: after})


@pytest.mark.parametrize(
    ("field", "last_step"),
    [
        ("min_bedrooms", 1),
        ("min_beds", 1),
        ("min_bathrooms", 0.5),
        ("min_reviews", 1),
        ("min_rating", 0.2),
        ("min_location_score", 0.1),
        ("min_price", 0.0),
        ("min_bedrooms", 0),
    ],
)
def test_a_floor_that_reaches_zero_is_cleared_not_zeroed(field: Any, last_step: float) -> None:
    """A floor of zero still drops every listing that does not publish the value."""
    loosened = apply(MoveBound(field=field), Filters.model_validate({field: last_step}))

    assert loosened == Filters()


def test_dropping_an_amenity_keeps_the_others() -> None:
    assert apply(DropAmenity(amenity="Desk"), FULL).amenities == ("Washer",)


@pytest.mark.parametrize("field", get_args(WholeField))
def test_dropping_a_filter_leaves_it_unconstrained(field: Any) -> None:
    assert getattr(apply(DropFilter(field=field), FULL), field) == getattr(Filters(), field)


@pytest.mark.parametrize("move", EVERY_MOVE, ids=lambda move: move.constraint)
def test_a_move_changes_its_own_constraint_and_nothing_else(move: Relaxation) -> None:
    loosened = apply(move, FULL)

    changed = {
        field for field in Filters.model_fields if getattr(loosened, field) != getattr(FULL, field)
    }
    assert changed == {"amenities" if isinstance(move, DropAmenity) else move.field}


@pytest.mark.parametrize("move", EVERY_MOVE, ids=lambda move: move.constraint)
def test_no_move_ever_loosens_the_group_size_or_the_length_of_the_stay(move: Relaxation) -> None:
    assert apply(move, FULL).min_accommodates == FULL.min_accommodates
    assert apply(move, FULL).stay_nights == FULL.stay_nights


@pytest.mark.parametrize("move", EVERY_MOVE, ids=lambda move: move.constraint)
def test_loosening_what_is_not_set_is_an_error_not_a_no_op(move: Relaxation) -> None:
    with pytest.raises(ValueError, match="nothing to loosen"):
        apply(move, Filters(min_accommodates=4))


# --- What the rules permit -----------------------------------------------------------


@pytest.mark.parametrize("move", EVERY_MOVE, ids=lambda move: move.constraint)
def test_the_constraint_just_loosened_may_not_be_loosened_again(move: Relaxation) -> None:
    assert is_allowed(move, (), FULL)
    assert not is_allowed(move, (move,), FULL)
    assert move not in moves(FULL, (move,))


def test_a_constraint_may_be_loosened_again_once_another_has_been() -> None:
    price, rating = MoveBound(field="max_price"), MoveBound(field="min_rating")

    assert is_allowed(price, (price, rating), FULL)
    assert not is_allowed(rating, (price, rating), FULL)


def test_two_amenities_are_two_constraints() -> None:
    desk, washer = DropAmenity(amenity="Desk"), DropAmenity(amenity="Washer")

    assert is_allowed(washer, (desk,), apply(desk, FULL))


def test_a_constraint_that_is_not_set_offers_no_move() -> None:
    assert moves(Filters(min_accommodates=2), ()) == ()
    assert [m.constraint for m in moves(Filters(max_price=90), ())] == ["max_price"]


def test_a_step_that_would_change_nothing_is_not_a_move() -> None:
    """15% more than £0 is £0: allowed, it would spend a relaxation on nothing."""
    assert moves(Filters(max_price=0.0), ()) == ()


@pytest.mark.parametrize(
    ("used", "limit", "allowed"), [(0, 3, True), (2, 3, True), (3, 3, False), (0, 0, False)]
)
def test_the_budget_counts_relaxations(used: int, limit: int, allowed: bool) -> None:
    history = [MoveBound(field="max_price")] * used

    assert may_relax(history, limit) is allowed


# --- Choosing --------------------------------------------------------------------------


def test_the_move_that_opens_up_the_most_listings_is_taken() -> None:
    options = [
        option(MoveBound(field="min_rating"), 6),
        option(DropAmenity(amenity="Desk"), 31),
        option(MoveBound(field="max_price"), 12),
    ]

    assert choose(options, matches=2) == options[1]


def test_the_area_is_not_given_up_while_anything_else_would_help() -> None:
    options = [
        option(MoveBound(field="max_price"), 3),
        option(DropFilter(field="neighbourhood_ids"), 5_000),
    ]

    assert choose(options, matches=2) == options[0]


#: The moves that change what was asked for. Written out here, not read from the
#: rules, so that moving one in or out of the last resorts fails a test.
CHANGES_THE_REQUEST = {
    "neighbourhood_ids",
    "room_type_ids",
    "property_type_ids",
    "max_minimum_nights",
}


@pytest.mark.parametrize("move", EVERY_MOVE, ids=lambda move: move.constraint)
def test_a_big_count_wins_unless_the_move_changes_the_request(move: Relaxation) -> None:
    price, rating = MoveBound(field="max_price"), MoveBound(field="min_rating")
    modest = option(rating if move == price else price, 3)
    big = option(move, 5_000)

    expected = modest if move.constraint in CHANGES_THE_REQUEST else big
    assert choose([modest, big], matches=2) == expected


@pytest.mark.parametrize("matches", [0, 3])
def test_the_area_is_given_up_when_nothing_else_adds_a_listing(matches: int) -> None:
    options = [
        option(MoveBound(field="max_price"), matches),
        option(DropFilter(field="neighbourhood_ids"), 40),
        option(DropFilter(field="room_type_ids"), 12),
    ]

    assert choose(options, matches=matches) == options[1]


def test_when_nothing_helps_the_first_move_is_taken_rather_than_giving_up() -> None:
    """Two conditions can block together; loosening one lets the next one count."""
    options = [option(move, 0) for move in EVERY_MOVE]

    assert choose(options, matches=0) == options[0]
    assert options[0].relaxation.constraint not in LAST_RESORT


def test_a_tie_is_settled_by_the_order_of_the_moves() -> None:
    options = [
        option(DropAmenity(amenity="Desk"), 9),
        option(MoveBound(field="max_price"), 9),
    ]

    assert choose(options, matches=2) == options[0]


def test_the_last_resorts_come_after_every_other_move() -> None:
    order = [move.constraint in LAST_RESORT for move in EVERY_MOVE]

    assert any(order)
    assert order == sorted(order)


def test_choosing_from_nothing_is_an_error() -> None:
    with pytest.raises(ValueError, match="no move"):
        choose([], matches=0)


# --- Saying what changed -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("before", "after", "text"),
    [
        ({"max_price": 40.0}, {"max_price": 46.0}, "raised max_price from £40 to £46"),
        ({"min_rating": 4.7}, {"min_rating": 4.5}, "lowered min_rating from 4.7 to 4.5"),
        ({"min_bedrooms": 1}, {}, "dropped min_bedrooms 1"),
        ({"host_is_superhost": True}, {}, "dropped host_is_superhost true"),
        (
            {"amenities": ["Desk", "Washer"]},
            {"amenities": ["Desk"]},
            "dropped amenities [Washer]",
        ),
        ({"amenities": ["Desk"]}, {}, "dropped amenities [Desk]"),
        (
            {"neighbourhoods": ["Camden", "Hackney"], "min_accommodates": 2},
            {"min_accommodates": 2},
            "dropped neighbourhoods [Camden, Hackney]",
        ),
        (
            {"max_price": 40.0, "min_rating": 4.7},
            {"max_price": 46.0},
            "raised max_price from £40 to £46 and dropped min_rating 4.7",
        ),
        # Not moves the baseline makes, but if one ever happened the text says so.
        ({}, {"max_price": 40.0}, "set max_price to £40"),
        (
            {"amenities": ["Desk"]},
            {"amenities": ["Washer"]},
            "changed amenities from [Desk] to [Washer]",
        ),
    ],
)
def test_a_change_is_described_from_the_two_filter_sets(
    before: dict[str, Any], after: dict[str, Any], text: str
) -> None:
    assert describe_change(before, after) == text


def test_describing_no_change_is_an_error() -> None:
    with pytest.raises(ValueError, match="the same"):
        describe_change({"max_price": 40.0}, {"max_price": 40.0})
