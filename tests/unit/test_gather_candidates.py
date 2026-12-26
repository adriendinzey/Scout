"""What a run hands on to be ranked: every listing its searches found, once.

A loosened search returns the closest few of a larger set, so the listings that
met the request as it was asked can be missing from it. Keeping only the latest
search's would lose the best answers exactly when the run worked hardest.
"""

from __future__ import annotations

import pytest

from scout.graph.state import gather_candidates, loosened_filters, unmet_filters
from scout.retrieval.filters import Filters
from scout.retrieval.search import Candidate, SearchResult
from tests.unit.tool_fakes import candidate, search_result


def search(text: str, *found: Candidate) -> SearchResult:
    return search_result(Filters(), found, semantic_query=text)


def ids(candidates: tuple[Candidate, ...]) -> list[int]:
    return [found.id for found in candidates]


def test_a_listing_missing_from_the_second_search_is_still_there() -> None:
    first = search("quiet flat", candidate(1, 0.1), candidate(2, 0.2))
    second = search("flat by a park", candidate(3, 0.3), candidate(4, 0.4))

    assert set(ids(gather_candidates([first, second]))) == {1, 2, 3, 4}


def test_a_listing_both_searches_found_appears_once_as_the_later_returned_it() -> None:
    first = search("quiet flat", candidate(1, 0.1), candidate(2, 0.2))
    second = search("flat by a park", candidate(2, 0.6), candidate(3, 0.7))

    gathered = gather_candidates([first, second])

    assert sorted(ids(gathered)) == [1, 2, 3]
    assert {found.id: found.distance for found in gathered}[2] == 0.6


def test_an_empty_last_search_does_not_wipe_out_earlier_finds() -> None:
    first = search("quiet flat", candidate(1, 0.1), candidate(2, 0.2))

    assert ids(gather_candidates([first, search("a castle")])) == [1, 2]


def test_different_texts_put_the_latest_search_first_and_never_sort_across_them() -> None:
    """0.9 to one text is not further than 0.1 to another."""
    oldest = search("quiet flat", candidate(1, 0.05), candidate(9, 0.06))
    middle = search("flat by a park", candidate(5, 0.50), candidate(4, 0.51))
    latest = search("flat by the water", candidate(8, 0.90), candidate(5, 0.95))

    assert ids(gather_candidates([oldest, middle, latest])) == [8, 5, 4, 1, 9]


def test_one_text_throughout_ranks_the_whole_set_by_distance() -> None:
    first = search("quiet flat", candidate(2, 0.2), candidate(7, 0.4))
    second = search("quiet flat", candidate(3, 0.3), candidate(1, 0.4))

    assert ids(gather_candidates([first, second])) == [2, 3, 1, 7]


def test_one_search_is_handed_on_exactly_as_it_ranked() -> None:
    only = search("quiet flat", candidate(2, 0.2), candidate(7, 0.4))

    assert gather_candidates([only]) == only.candidates


def test_no_search_gathers_nothing() -> None:
    assert gather_candidates([]) == ()


# --- Which of the request's filters those listings may not meet ------------------


ASKED = Filters(
    neighbourhood_ids=(1, 2),
    max_price=150,
    min_accommodates=2,
    min_rating=4.5,
    instant_bookable=True,
    amenities=("Elevator", "Pets allowed"),
)
EVERY_FILTER_ASKED = (
    "neighbourhoods",
    "max_price",
    "min_accommodates",
    "min_rating",
    "instant_bookable",
    "amenities",
)


def found_with(**changed: object) -> SearchResult:
    """A search that found something, with the request's filters but for ``changed``."""
    return search_result(ASKED.model_copy(update=changed), [candidate(1)])


def test_a_search_with_the_filters_as_asked_leaves_nothing_unmet() -> None:
    assert unmet_filters(ASKED, [found_with()]) == ()


@pytest.mark.parametrize(
    ("changed", "unmet"),
    [
        ({"max_price": 185}, ("max_price",)),
        ({"max_price": None}, ("max_price",)),
        ({"min_rating": 4.0}, ("min_rating",)),
        ({"min_rating": 0.0}, ("min_rating",)),
        ({"instant_bookable": None}, ("instant_bookable",)),
        ({"instant_bookable": False}, ("instant_bookable",)),
        ({"neighbourhood_ids": (1, 2, 3)}, ("neighbourhoods",)),
        ({"neighbourhood_ids": ()}, ("neighbourhoods",)),
        ({"amenities": ("Elevator",)}, ("amenities",)),
        ({"max_price": None, "amenities": ()}, ("max_price", "amenities")),
    ],
)
def test_a_loosened_filter_is_unmet(changed: dict[str, object], unmet: tuple[str, ...]) -> None:
    assert unmet_filters(ASKED, [found_with(**changed)]) == unmet


@pytest.mark.parametrize(
    "changed",
    [
        {"max_price": 100},
        {"min_accommodates": 4},
        {"min_rating": 4.8},
        {"neighbourhood_ids": (1,)},
        {"amenities": ("Dedicated workspace", "Elevator", "Pets allowed")},
        {"min_bedrooms": 2},
    ],
)
def test_a_tighter_filter_still_meets_the_request(changed: dict[str, object]) -> None:
    assert unmet_filters(ASKED, [found_with(**changed)]) == ()


def test_one_loosened_search_among_several_is_enough_to_say_so() -> None:
    """Its listings are among the candidates, and some may break the filter."""
    assert unmet_filters(ASKED, [found_with(), found_with(max_price=185)]) == ("max_price",)
    assert unmet_filters(ASKED, [found_with(max_price=185), found_with()]) == ("max_price",)


def test_a_loosened_search_that_found_nothing_changes_nothing() -> None:
    nothing = search_result(ASKED.model_copy(update={"max_price": 185}))
    assert unmet_filters(ASKED, [found_with(), nothing]) == ()


@pytest.mark.parametrize("searches", [[], [search_result(ASKED)]], ids=["no search", "no result"])
def test_with_no_listings_nothing_the_request_asked_for_was_met(
    searches: list[SearchResult],
) -> None:
    assert unmet_filters(ASKED, searches) == EVERY_FILTER_ASKED


def test_a_request_with_no_filters_has_none_to_miss() -> None:
    assert unmet_filters(Filters(), []) == ()


@pytest.mark.parametrize(
    ("used", "let_go"),
    [
        ({"max_price": 150, "amenities": ("Gym", "Crib")}, ()),
        ({"max_price": 120, "amenities": ("Gym", "Crib"), "min_rating": 4.5}, ()),
        ({"max_price": 185, "amenities": ("Gym", "Crib")}, ("max_price",)),
        ({"amenities": ("Gym",)}, ("max_price", "amenities")),
    ],
    ids=["as asked", "stricter, and one added", "a bound moved", "one dropped, one of two dropped"],
)
def test_a_filter_is_loosened_only_when_it_lets_more_through(
    used: dict[str, object], let_go: tuple[str, ...]
) -> None:
    asked = Filters(max_price=150, amenities=("Gym", "Crib"))
    assert loosened_filters(asked, Filters.model_validate(used)) == let_go
