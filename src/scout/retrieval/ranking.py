"""The order an answer considers listings in. Pure: no database, no model.

A search returns listings by distance. What a run gathers needs more than that,
because the closest listing is not always the best one to recommend:

1. **A listing that meets the request comes before one that does not.** When a
   filter was loosened to find more, a flat over the stated price can sit closer
   to the request's wording than every flat under it. It is a compromise, so it
   follows the listings that need none.
2. **Then the closer listing, when the difference means something.** Listings
   within `TIE_DISTANCE` of the closest of them are tied on distance.
3. **Within a tie, the better-rated listing**, its rating weighed by how many
   reviews it rests on, and then the more reviewed.

Distance and then id settle whatever is left, so the order is total: the same
listings rank the same way whichever search found them first.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final

from scout.retrieval.search import Candidate, Measurement

#: Two listings this close in cosine distance are equally relevant.
#:
#: Exact ties are too rare to break: 50 embeddings are shared among London's
#: 92,633 listings. Five requests, each worded two other ways, moved listings
#: relative to each other by a standard deviation of 0.019 to 0.076, so a gap
#: below the smallest of those reflects the phrasing rather than the listing.
#: The closest twenty listings of a search span about 0.1. Belongs to the
#: embedding model: measure it again if that changes.
TIE_DISTANCE: Final = 0.02

#: What a rating is averaged with before it is compared: this many reviews at
#: this rating.
#:
#: Three in four London listings with a single review are rated 5.0, so on the
#: raw rating one kind guest outranks 4.9 from two hundred. How ratings spread at
#: each review count says how many reviews a listing's own rating is worth: 28 to
#: 42 when the fit is weighted by review count, 36 to 154 when it is not and
#: single-review ratings dominate it. 30 is a judgement near the low end, around
#: a fitted mean of 4.74. Belongs to the snapshot.
PRIOR_REVIEWS: Final = 30
PRIOR_RATING: Final = 4.74


@dataclass(frozen=True, slots=True)
class RankedListing:
    """One listing in the order, and which of the request's filters it breaks."""

    #: `distance` is to the request, not to the words of the search that found it.
    candidate: Candidate
    #: By the names `Filters.apart` gives them. An answer has to say what they are.
    missed: tuple[str, ...]

    @property
    def meets_request(self) -> bool:
        """Whether it breaks no filter Parse set.

        True is not "everything asked for": what Parse could not express as a filter is
        only in its `unsupported_constraints`.
        """
        return not self.missed


def weighed_rating(rating: float | None, reviews: int) -> float:
    """A rating pulled towards the corpus's average, less so the more reviews it has.

    An unrated listing is average: unknown is neither zero nor perfect.
    """
    if rating is None:
        return PRIOR_RATING
    # Written as a step from the average rather than a mean of the two, which
    # leaves an exactly average rating exactly average at any review count. The
    # mean is off by a rounding error there, and that would settle the tie.
    return PRIOR_RATING + (rating - PRIOR_RATING) * reviews / (reviews + PRIOR_REVIEWS)


def rank_listings(
    candidates: Iterable[Candidate], measurements: Mapping[int, Measurement]
) -> tuple[RankedListing, ...]:
    """Every listing found, once, best first.

    `measurements` holds each candidate against the request, by listing id. The
    distance a candidate arrived with is replaced, never compared: it is to
    whatever text the search that found it used.

    Raises:
        KeyError: if a candidate has no measurement.
    """
    found = {candidate.id: candidate for candidate in candidates}
    measured = [
        RankedListing(
            candidate=replace(candidate, distance=measurements[listing_id].distance),
            missed=measurements[listing_id].missed,
        )
        for listing_id, candidate in found.items()
    ]
    measured.sort(
        key=lambda listing: (
            not listing.meets_request,
            listing.candidate.distance,
            listing.candidate.id,
        )
    )
    return tuple(
        listing for tied in _ties(measured) for listing in sorted(tied, key=_order_within_a_tie)
    )


def _ties(by_distance: Sequence[RankedListing]) -> Iterator[list[RankedListing]]:
    """Runs of listings no further than `TIE_DISTANCE` from the closest of the run.

    Anchored on the closest rather than compared pair by pair: "within 0.02 of
    each other" can hold for A and B and for B and C but not for A and C, which
    is not an order. A listing further away can only join the last run, so a
    larger candidate pool never reshuffles the runs before it.
    """
    tied: list[RankedListing] = []
    for listing in by_distance:
        if tied and (
            listing.meets_request != tied[0].meets_request
            or listing.candidate.distance - tied[0].candidate.distance > TIE_DISTANCE
        ):
            yield tied
            tied = []
        tied.append(listing)
    if tied:
        yield tied


def _order_within_a_tie(listing: RankedListing) -> tuple[float, int, float, int]:
    candidate = listing.candidate
    return (
        -weighed_rating(candidate.rating, candidate.number_of_reviews),
        -candidate.number_of_reviews,
        candidate.distance,
        candidate.id,
    )
