"""What a run hands on to be ranked: every listing its searches found, once.

A loosened search returns the closest few of a larger set, so the listings that
met the request as it was asked can be missing from it. Keeping only the latest
search's would lose the best answers exactly when the run worked hardest.
"""

from __future__ import annotations

from dataclasses import replace

from scout.graph.state import gather_candidates
from scout.retrieval.filters import Filters
from scout.retrieval.search import Candidate, SearchResult
from tests.unit.tool_fakes import candidate, search_result


def search(text: str, *found: Candidate) -> SearchResult:
    result = search_result(Filters(), found)
    return replace(result, attempt=replace(result.attempt, semantic_query=text))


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
