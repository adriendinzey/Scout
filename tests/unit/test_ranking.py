"""The ranking rule, on made-up listings.

The rule is what an answer's first recommendation rests on, so each clause is
tested against the one it overrides, on both sides of its boundary.
"""

from __future__ import annotations

import itertools
import random
from typing import Any

import pytest

from scout.retrieval.ranking import (
    PRIOR_RATING,
    TIE_DISTANCE,
    RankedListing,
    rank_listings,
    weighed_rating,
)
from scout.retrieval.search import Candidate, Measurement
from tests.unit.tool_fakes import candidate


def listing(
    listing_id: int, distance: float, *, meets: bool = True, **fields: Any
) -> tuple[Candidate, Measurement]:
    # The search's own distance is deliberately absurd: nothing may rank by it.
    found = candidate(listing_id, distance=1.9 - distance, **fields)
    return found, Measurement(distance=distance, meets_request=meets)


def rank(*listings: tuple[Candidate, Measurement]) -> tuple[RankedListing, ...]:
    return rank_listings(
        [found for found, _ in listings], {found.id: measured for found, measured in listings}
    )


def order(*listings: tuple[Candidate, Measurement]) -> list[int]:
    return [ranked.candidate.id for ranked in rank(*listings)]


# ------------------------------------------------------------ distance first --


def test_beyond_a_tie_the_closer_listing_wins_whatever_the_ratings_say() -> None:
    assert order(
        listing(1, 0.30 + TIE_DISTANCE + 0.001, rating=5.0, number_of_reviews=500),
        listing(2, 0.30, rating=2.0, number_of_reviews=500),
    ) == [2, 1]


def test_within_a_tie_the_better_rated_listing_wins() -> None:
    assert order(
        listing(1, 0.300, rating=4.2, number_of_reviews=80),
        listing(2, 0.300 + TIE_DISTANCE - 0.001, rating=4.9, number_of_reviews=80),
    ) == [2, 1]


def test_a_tie_is_measured_from_its_closest_listing_not_from_neighbour_to_neighbour() -> None:
    """Three listings 0.015 apart: the third is within 0.02 of the second, not the first."""
    ranked = order(
        listing(1, 0.300, rating=4.0, number_of_reviews=80),
        listing(2, 0.315, rating=4.5, number_of_reviews=80),
        listing(3, 0.330, rating=5.0, number_of_reviews=80),
    )
    assert ranked == [2, 1, 3]


def test_listings_further_away_never_reorder_the_ones_before_them() -> None:
    near = [
        listing(1, 0.300, rating=4.0, number_of_reviews=80),
        listing(2, 0.310, rating=4.9, number_of_reviews=80),
    ]
    far = [listing(10 + n, 0.40 + n * 0.007, rating=5.0, number_of_reviews=90) for n in range(9)]
    assert order(*near, *far)[:2] == order(*near)


# ----------------------------------------------------- how a rating is weighed --


def test_one_perfect_review_does_not_beat_two_hundred_very_good_ones() -> None:
    assert order(
        listing(1, 0.300, rating=5.0, number_of_reviews=1),
        listing(2, 0.310, rating=4.9, number_of_reviews=200),
    ) == [2, 1]


def test_an_unrated_listing_is_average_neither_dropped_nor_last() -> None:
    assert order(
        listing(1, 0.300, rating=None, number_of_reviews=0),
        listing(2, 0.301, rating=4.95, number_of_reviews=60),
        listing(3, 0.302, rating=3.9, number_of_reviews=60),
    ) == [2, 1, 3]


def test_a_rating_moves_from_the_average_towards_itself_as_reviews_accumulate() -> None:
    weighed = [weighed_rating(5.0, reviews) for reviews in (0, 1, 10, 100, 10_000)]
    assert weighed[0] == PRIOR_RATING
    assert weighed == sorted(weighed)
    assert len(set(weighed)) == len(weighed)
    assert weighed[-1] == pytest.approx(5.0, abs=0.001)


def test_equal_ratings_fall_to_the_more_reviewed_then_the_closer_then_the_id() -> None:
    average = {"rating": PRIOR_RATING}  # weighs the same at any review count
    assert order(
        listing(9, 0.300, **average, number_of_reviews=5),  # the closest, and the highest id
        listing(2, 0.310, **average, number_of_reviews=50),
        listing(3, 0.305, **average, number_of_reviews=5),
        listing(5, 0.305, **average, number_of_reviews=5),
        listing(4, 0.305, **average, number_of_reviews=5),
    ) == [2, 9, 3, 4, 5]


# ------------------------------------------------------- what was asked for first --


def test_a_listing_that_meets_the_request_precedes_a_closer_better_one_that_does_not() -> None:
    ranked = rank(
        listing(1, 0.10, meets=False, rating=5.0, number_of_reviews=300),
        listing(2, 0.70, meets=True, rating=3.0, number_of_reviews=300),
    )
    assert [(r.candidate.id, r.meets_request) for r in ranked] == [(2, True), (1, False)]


def test_a_tie_on_distance_does_not_mix_listings_that_meet_the_request_with_others() -> None:
    assert order(
        listing(1, 0.300, meets=False, rating=5.0, number_of_reviews=300),
        listing(2, 0.300, meets=True, rating=4.0, number_of_reviews=300),
        listing(3, 0.301, meets=False, rating=4.0, number_of_reviews=300),
        listing(4, 0.301, meets=True, rating=5.0, number_of_reviews=300),
    ) == [4, 2, 1, 3]


# ------------------------------------------------------------------ the order --


def test_the_order_does_not_depend_on_the_order_listings_were_found_in() -> None:
    values = random.Random(7)  # noqa: S311 - shuffling test data, not a secret
    listings = [
        listing(
            n,
            round(values.uniform(0.3, 0.4), 2),  # coarse, so distances really do collide
            meets=values.random() < 0.7,
            rating=values.choice([None, 4.5, 4.9, 5.0]),
            number_of_reviews=values.choice([1, 40]),
        )
        for n in range(1, 60)
    ]
    expected = order(*listings)
    assert sorted(expected) == list(range(1, 60))
    for _ in range(20):
        values.shuffle(listings)
        assert order(*listings) == expected


def test_a_listing_several_searches_found_appears_once_at_its_distance_to_the_request() -> None:
    measured = {1: Measurement(0.42, True), 2: Measurement(0.35, True)}
    first, second = [candidate(1, 0.1), candidate(2, 0.2)], [candidate(1, 0.6)]
    for found in ([*first, *second], [*second, *first]):
        ranked = rank_listings(found, measured)
        assert [(r.candidate.id, r.candidate.distance) for r in ranked] == [(2, 0.35), (1, 0.42)]


def test_a_listing_with_no_measurement_raises_rather_than_dropping_out() -> None:
    with pytest.raises(KeyError):
        rank_listings([candidate(1), candidate(2)], {1: Measurement(0.3, True)})


def test_ranking_nothing_is_nothing() -> None:
    assert rank_listings([], {}) == ()


def test_every_boundary_case_keeps_each_listing_exactly_once() -> None:
    steps = (0.0, TIE_DISTANCE / 2, TIE_DISTANCE, TIE_DISTANCE * 1.5)
    for gaps in itertools.product(steps, repeat=3):
        distances = itertools.accumulate(gaps, initial=0.3)
        listings = [listing(n, distance) for n, distance in enumerate(distances, start=1)]
        assert sorted(order(*listings)) == [1, 2, 3, 4]
