"""What an answer may cite: the listings a run found, ranked, with their reviews.

Two steps between the last search and the prose, and no model in either.
`rank_candidates` puts everything the run gathered in one order, measured
against the request rather than against whichever search found it.
`fetch_evidence` reads the reviews of the few listings an answer will consider.

What comes back is the whole of what an answer may draw on, so a citation of
anything else is a mistake code can catch. That includes things the run did see:
a listing ranked too low to be passed on, or a review only the agent read.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol

from scout.data.amenities import (
    columns_for_spelling,
    mentions_amenity,
    ordinary_amenities,
    ordinary_amenity,
)
from scout.graph.parse import ParseResult
from scout.retrieval.filters import Filters
from scout.retrieval.ranking import RankedListing, rank_listings
from scout.retrieval.search import Candidate, Measurement, RetrievalError
from scout.tools.base import ListingSource
from scout.tools.detail import ReviewExcerpt, fetch_listing, fetch_reviews

#: Reviews an answer may quote for one listing, each an excerpt of at most 500
#: characters.
REVIEWS_PER_LISTING: Final = 3


class Measurer(Protocol):
    """What ranking needs from the database: listings held against one request.

    `scout.retrieval.search.Retriever` is the real one.
    """

    def measure(
        self, listing_ids: Sequence[int], filters: Filters, semantic_query: str
    ) -> Mapping[int, Measurement]: ...


@dataclass(frozen=True, slots=True)
class Evidence:
    """One listing an answer may cite, and the guest reviews it may quote."""

    listing: RankedListing
    #: Newest first, names removed. Empty when no stored review has any text,
    #: which is not a reason to leave the listing out, nor proof that nobody
    #: reviewed it: the candidate's `number_of_reviews` says that.
    reviews: tuple[ReviewExcerpt, ...]
    #: What the listing's own list has of the amenities asked about, by our names for what
    #: is there and not by the name asked: a yoga mat meets a filter for a gym, and is not
    #: a gym. Never the host's spelling, which can be free text.
    amenities: tuple[str, ...] = ()
    #: Those asked about that its list does not so much as mention.
    missing: tuple[str, ...] = ()
    #: The rest of its list, as far as :func:`~scout.data.amenities.ordinary_amenities`
    #: has a name for it. What an answer can be told about an ask no filter expresses.
    ordinary: tuple[str, ...] = ()
    #: What a guest gives up by taking it, as a heading. ``None`` for a main pick.
    #: :func:`scout.graph.answer.consider` works it out.
    trade: str | None = None


def rank_candidates(
    candidates: Iterable[Candidate], parsed: ParseResult, *, retriever: Measurer
) -> tuple[RankedListing, ...]:
    """Everything a run found, from any number of searches, best first and each once.

    Ranked against what Parse understood: the user's own request is the
    yardstick, not the filters and wording a loop tried on the way.

    Hold `retriever` to the answer's clock (`Retriever.with_deadline`), never the
    search's: a search that ran out of time still has listings to rank, and its clock
    would give this read a millisecond. The same goes for the `source` that
    `fetch_evidence` reads from.

    Raises:
        RetrievalError: if the listings could not be measured. Never a shorter
            ranking.
    """
    found = tuple(candidates)
    measurements = retriever.measure(
        [candidate.id for candidate in found], parsed.filters, parsed.semantic_query
    )
    return rank_listings(found, measurements)


def fetch_evidence(
    listings: Iterable[RankedListing], *, source: ListingSource, amenities: Sequence[str] = ()
) -> tuple[Evidence, ...]:
    """The newest reviews of each listing, at most `REVIEWS_PER_LISTING`, in the order given.

    Reads each listing's reviews in turn, so pass the few an answer will
    consider rather than a whole ranking. ``amenities`` are the ones the request asked
    about, looked for in each listing's own list the way a filter would.

    Raises:
        RetrievalError: if the reviews could not be read, or a listing is no
            longer there. Never a listing shown as having no reviews.
    """
    return tuple(_evidence_for(listing, amenities, source) for listing in listings)


def _evidence_for(listing: RankedListing, wanted: Sequence[str], source: ListingSource) -> Evidence:
    reviews = _reviews(listing.candidate.id, source)
    detail = fetch_listing(listing.candidate.id, source)
    if detail is None:
        raise _gone(listing.candidate.id)
    there, missing = _asked_about(wanted, detail.amenities)
    return Evidence(listing, reviews, there, missing, ordinary_amenities(detail.amenities))


def _reviews(listing_id: int, source: ListingSource) -> tuple[ReviewExcerpt, ...]:
    result = fetch_reviews(listing_id, REVIEWS_PER_LISTING, source)
    if result is None:
        raise _gone(listing_id)
    return result.reviews


def _asked_about(
    wanted: Sequence[str], listed: Sequence[str]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """What a listing's own list has of ``wanted``, by our names for it, and what it lacks.

    Found the way an amenity filter finds it, by the wide group a spelling is in. One that
    was found and has no name of ours is neither: nothing can be said of it. Nor can it of
    one that a host's own words only mention, such as "Tumble dryer".
    """
    there: dict[str, None] = {}
    missing: list[str] = []
    names = {raw: ordinary_amenity(raw) for raw in listed}
    for name in wanted:
        group = columns_for_spelling(name)
        found = [
            ours
            for raw, ours in names.items()
            if ours == name
            or group & (columns_for_spelling(raw) | columns_for_spelling(ours or ""))
        ]
        there |= dict.fromkeys(ours for ours in found if ours)
        unsure = any(ours is None and mentions_amenity(raw, name) for raw, ours in names.items())
        missing += [] if found or unsure else [name]
    return tuple(there), tuple(missing)


def _gone(listing_id: int) -> RetrievalError:
    return RetrievalError(
        f"listing {listing_id} was ranked and is no longer in the database; the data was "
        f"reloaded under a running process, so run the query again"
    )
