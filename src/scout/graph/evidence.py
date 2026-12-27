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

from scout.data.amenities import ordinary_amenities
from scout.graph.parse import ParseResult
from scout.retrieval.filters import Filters
from scout.retrieval.ranking import RankedListing, rank_listings
from scout.retrieval.search import Candidate, Lookups, Measurement, RetrievalError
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
    #: Those of the amenities asked about that the listing's own list holds, by the
    #: name that was asked. Never the host's spelling, which can be free text.
    amenities: tuple[str, ...] = ()
    #: The rest of its list, as far as :func:`~scout.data.amenities.ordinary_amenities`
    #: has a name for it. What an answer can be told about an ask no filter expresses.
    ordinary: tuple[str, ...] = ()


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
    return Evidence(
        listing=listing,
        reviews=reviews,
        amenities=_which_of(wanted, detail.amenities, source.lookups),
        ordinary=ordinary_amenities(detail.amenities),
    )


def _reviews(listing_id: int, source: ListingSource) -> tuple[ReviewExcerpt, ...]:
    result = fetch_reviews(listing_id, REVIEWS_PER_LISTING, source)
    if result is None:
        raise _gone(listing_id)
    return result.reviews


def _which_of(wanted: Sequence[str], listed: Sequence[str], lookups: Lookups) -> tuple[str, ...]:
    """Which of ``wanted`` are in a listing's own list, matched as an amenity filter matches.

    "Free driveway parking on premises - 20 spaces" and "Free parking on premises" are
    one amenity to a filter, through the column both spellings map to, so they are one
    here.
    """
    columns = lookups.indexed_amenities
    held = {columns.get(name, name) for name in listed}
    return tuple(name for name in wanted if columns.get(name, name) in held)


def _gone(listing_id: int) -> RetrievalError:
    return RetrievalError(
        f"listing {listing_id} was ranked and is no longer in the database; the data was "
        f"reloaded under a running process, so run the query again"
    )
