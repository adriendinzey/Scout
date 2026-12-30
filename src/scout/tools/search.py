"""`search_listings`: the one tool that runs a filtered vector search.

It adds no retrieval logic of its own. Embedding, fan-out over disjunctions,
`ef_search`, the merge and the attempt record are `Retriever.search`'s. Both
modes search through this tool, so a search costs and means the same whichever
asked for it. What this module owns is the boundary: the arguments the model may
send, and a result small enough that four of them do not crowd the context, yet
honest about what a short one says of how many listings match.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

from pydantic import ConfigDict, Field, field_validator

from scout.retrieval.filters import Filters
from scout.retrieval.search import Candidate, SearchResult
from scout.retrieval.vocabulary import NamedFilters
from scout.tools.base import (
    ResultSummary,
    Tool,
    ToolArguments,
    ToolContext,
    ToolError,
    filter_arguments,
    ground_filters,
)

#: Listings a search returns when the model does not say. Enough to compare a
#: handful and to cite three; the Answer never shows more.
DEFAULT_SEARCH_LIMIT: Final = 10
#: The most one search returns. Asked for more, the model is refused, as the
#: schema tells it. Twenty rows is already ~1,200 tokens of result.
MAX_SEARCH_LIMIT: Final = 20

# Decimal places kept: distance separates neighbours at the third; prices and
# scores are written to two in the source.
_DISTANCE_PLACES: Final = 3
_VALUE_PLACES: Final = 2


def _is_encodable(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


class SearchListingsInput(ToolArguments, NamedFilters):
    """The arguments to `search_listings`: a filter set, what to rank by, how many."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "semantic_query": "quiet flat with a desk for working remotely",
                    "max_price": 150.0,
                    "min_accommodates": 2,
                    "limit": 10,
                }
            ]
        },
    )

    semantic_query: str = Field(
        description="What the guest wants, in a few words; listings are ranked by closeness to it"
    )
    limit: int = Field(
        default=DEFAULT_SEARCH_LIMIT,
        ge=1,
        le=MAX_SEARCH_LIMIT,
        description="Most listings to return, best first",
    )

    @field_validator("semantic_query")
    @classmethod
    def _semantic_query_is_not_blank(cls, text: str) -> str:
        stripped = text.strip()
        if not stripped:
            raise ValueError("must not be empty; describe the place wanted in a few words")
        # Half of a surrogate pair is a legal JSON string and not legal text.
        # The encoder cannot read it, and the failure would end the run as if
        # the system had broken rather than come back to the model.
        if not _is_encodable(stripped):
            raise ValueError("contains a broken character; write it as plain text")
        return stripped


# --- The result ----------------------------------------------------------------

# Shown for every listing: enough to judge relevance and price at a glance.
# Keys are the filter vocabulary's words, so a row reads against the filters.
#
# Shown only when the filter set constrains it: a field is "filter-relevant"
# when the search was narrowed on it, and then the model needs to see how close
# to the bound each listing sits. Filter field -> row key.
_CONSTRAINED_FIELDS: Final = {
    "property_type_ids": "property_type",
    "min_bedrooms": "bedrooms",
    "min_beds": "beds",
    "min_bathrooms": "bathrooms",
    "max_minimum_nights": "minimum_nights",
    "min_location_score": "location_score",
    "instant_bookable": "instant_bookable",
    "host_is_superhost": "host_is_superhost",
}


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, _VALUE_PLACES)


def _constrained(filters: Filters) -> list[str]:
    """The row keys a filter set narrowed on, in a fixed order."""
    return [
        key
        for field, key in _CONSTRAINED_FIELDS.items()
        if getattr(filters, field) not in (None, ())
    ]


def listing_row(candidate: Candidate, filters: Filters) -> dict[str, Any]:
    """One listing as the model reads it in a search result.

    ``null`` means the source does not publish the value -- never zero. The
    title is the host's own text: shown to the model, never posted publicly
    (`docs/DATA.md` § 4). No coordinates and no Airbnb id: nothing a decision
    needs.
    """
    row: dict[str, Any] = {
        "id": candidate.id,
        "name": candidate.name,
        "distance": round(candidate.distance, _DISTANCE_PLACES),
        "neighbourhood": candidate.neighbourhood,
        "room_type": candidate.room_type,
        "price": _rounded(candidate.price_gbp),
        "accommodates": candidate.accommodates,
        "rating": _rounded(candidate.rating),
        "reviews": candidate.number_of_reviews,
    }
    extra: dict[str, Any] = {
        "property_type": candidate.property_type,
        "bedrooms": candidate.bedrooms,
        "beds": candidate.beds,
        "bathrooms": _rounded(candidate.bathrooms),
        "minimum_nights": candidate.minimum_nights,
        "location_score": _rounded(candidate.location_score),
        "instant_bookable": candidate.instant_bookable,
        "host_is_superhost": candidate.host_is_superhost,
    }
    row.update((key, extra[key]) for key in _constrained(filters))
    return row


def short_result_note(search: SearchResult) -> str | None:
    """What fewer listings than the limit says about how many match.

    ``None`` when the search filled its limit. Usually that these are all of them,
    because every searchable listing was checked. When the check is turned off, or
    ran out of time, one sentence on why they may not be, because the model cannot see
    it: conditions the
    index could not take were applied to the at most ``ef_search`` rows the
    ranked scan returned on the others alone (on London a 3x2 disjunction
    returned 11 of 100 while 5,276 matched), and even fully pushed down, when few
    listings match, the index can miss most of them (on London, 4 of 8 on average).
    """
    attempt = search.attempt
    if attempt.rows >= attempt.limit:
        return None
    if attempt.found_all:
        return "Every searchable listing was checked: no others match these filters."
    if attempt.post_filtered:
        arguments = filter_arguments(attempt.post_filter_columns, attempt.filters)
        many = len(arguments) > 1
        reason = (
            f"the filter{'s' if many else ''} on {' and '.join(arguments)} could not be "
            f"applied inside the index, so {'they were' if many else 'it was'} checked on "
            f"only the {attempt.ef_search} closest of the listings matching the rest"
        )
    else:
        reason = "when few listings match, the index can miss most of them"
    return (
        f"Fewer than {attempt.limit} came back, which is not a count of matches: {reason}. "
        f"count_matches gives the exact number."
    )


@dataclass(frozen=True)
class SearchListingsResult:
    """A search's candidates and its attempt record, for the trace and the eval."""

    search: SearchResult

    def to_json(self) -> dict[str, Any]:
        """Ranked rows, plus what the model must know to read them.

        ``post_filtered`` names the filters applied after the ranked scan, so
        recall on them is weaker, unless every listing was then checked;
        ``excludes_unknown`` names the filters that
        dropped every listing not publishing the value (an unrated listing
        fails ``min_rating``). Both use the argument names the model writes,
        not columns it has never seen, but for ``maximum_nights``, which no
        argument is about. Each is present only when non-empty,
        and ``note`` only when the result is short.
        """
        attempt = self.search.attempt
        body: dict[str, Any] = {
            "returned": attempt.rows,
            "limit": attempt.limit,
            "listings": [
                listing_row(candidate, attempt.filters) for candidate in self.search.candidates
            ],
        }
        post_filtered = filter_arguments(attempt.weakened_by, attempt.filters)
        if post_filtered and not attempt.exact:
            body["post_filtered"] = post_filtered
        excludes_unknown = filter_arguments(attempt.null_excluding_columns, attempt.filters)
        if excludes_unknown:
            body["excludes_unknown"] = excludes_unknown
        note = short_result_note(self.search)
        if note is not None:
            body["note"] = note
        return body

    def summary(self) -> ResultSummary:
        return {"returned": self.search.attempt.rows, "limit": self.search.attempt.limit}


# --- The tool --------------------------------------------------------------------


class SearchListings(Tool[SearchListingsInput]):
    name = "search_listings"
    description = (
        "Rank the listings that match a filter set by how close they are to a short "
        "description of what the guest wants, best first. This is the expensive call and "
        "your searches are limited: when unsure whether a filter set is too strict, call "
        "count_matches first. Every filter is optional and a filter left out is "
        "unconstrained. Several neighbourhoods, room types or property types match any of "
        "them; amenities must all be present. Prices are per night in GBP. To loosen a "
        "filter, leave it out: a minimum of 0 still excludes every listing that does not "
        "publish the value. min_accommodates may be raised but never lowered below the "
        "group size. When fewer come back than the limit, the result says whether those are "
        "all that match."
    )
    input_model = SearchListingsInput

    def normalize(
        self, arguments: SearchListingsInput, context: ToolContext
    ) -> SearchListingsInput:
        """The limit held to the configured candidate pool.

        The pool never exceeds `ef_search`, and a ranked scan returns at most
        that many rows, so a larger limit would be cut short without a word.
        The limit that runs is the one recorded and the one the result shows.
        """
        pool = context.services.settings.candidate_pool
        if arguments.limit <= pool:
            return arguments
        return arguments.model_copy(update={"limit": pool})

    def run(
        self, arguments: SearchListingsInput, context: ToolContext
    ) -> SearchListingsResult | ToolError:
        """Search, after grounding the filters and checking the floor.

        Raises:
            RetrievalError: if the search could not run.
        """
        filters = ground_filters(arguments, context)
        if isinstance(filters, ToolError):
            return filters
        search = context.services.listings.search(
            filters, arguments.semantic_query, limit=arguments.limit
        )
        return SearchListingsResult(search=search)
