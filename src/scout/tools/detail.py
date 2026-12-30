"""`get_listing` and `get_reviews`: one listing in detail, and what guests said.

Both take a listing id the agent read in a search result. An id that does not
exist is the model's mistake -- usually a misremembered number -- so it is a
`not_found` refusal it can correct, while a database failure still raises.

What each leaves out is deliberate (`docs/DATA.md` § 4):

* **`get_listing` shows no description.** Descriptions are host-written, and
  about one in a hundred carries the host's first name ("Hi, I'm Sarah"), which
  no scrubber measured on them removes without wrecking the text. They are
  also long text a host controls. The decision is not to show them: the agent
  judges a listing from its title, its fields, its amenity list and its
  scrubbed reviews. No Airbnb id and no coordinates either: nothing a choice
  between listings needs.
* **`get_reviews` shows review text only after `review_display_text`**, the
  one path review text takes to the embedding and to a reader, so names are
  removed exactly as they were before embedding. No reviewer identity exists
  to show: it is dropped at load.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from itertools import islice
from typing import Any, Final

import psycopg
from psycopg import sql
from pydantic import ConfigDict, Field

from scout.data.document import NAME_PLACEHOLDER, plain_text, review_display_text
from scout.retrieval.search import Lookups, RetrievalError, float4_value, lookup_name
from scout.tools.base import (
    ListingSource,
    ResultSummary,
    Tool,
    ToolArguments,
    ToolContext,
    ToolError,
)

#: Reviews returned when the model does not say, and the most it may ask for: a
#: budget on context, not a mirror of how many the load keeps. Where the load
#: keeps fewer, fewer come back.
DEFAULT_REVIEW_LIMIT: Final = 3
MAX_REVIEW_LIMIT: Final = 5

#: The longest excerpt shown, in characters. London's median review is 186
#: characters and nine in ten are under 573, so most come through whole and a
#: five-review result stays well under a thousand tokens. Characters, not
#: words, because a review in Chinese or Japanese has no spaces to count.
MAX_EXCERPT_CHARS: Final = 500
_ELLIPSIS: Final = "…"

# How far back from the cap a cut may move to land on a space. A Latin word is
# rarely longer; text with no space that near the end (Chinese, a long URL) is
# cut where it is, rather than at whatever space came before it -- which may be
# the only one, near the start.
_MAX_BACKTRACK: Final = 40

_LISTING_ID_DESCRIPTION: Final = "A listing id from a search result"


def _not_found() -> ToolError:
    return ToolError(
        code="not_found",
        message="No listing has that id. Use an id from a search result.",
        fields=("listing_id",),
    )


# --- get_listing -----------------------------------------------------------------


class GetListingInput(ToolArguments):
    """The arguments to `get_listing`."""

    model_config = ConfigDict(json_schema_extra={"examples": [{"listing_id": 1234}]})

    listing_id: int = Field(ge=1, description=_LISTING_ID_DESCRIPTION)


# Everything stored about a listing that a guest would weigh, and nothing else:
# no description, no Airbnb id, no coordinates, no embedded document.
_LISTING_COLUMNS: Final = (
    "id",
    "name",
    "neighbourhood_id",
    "room_type_id",
    "property_type_id",
    "price_gbp",
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "minimum_nights",
    "maximum_nights",
    "rating",
    "location_score",
    "cleanliness_score",
    "number_of_reviews",
    "instant_bookable",
    "host_is_superhost",
    "amenities",
)

_LISTING: Final = sql.SQL("SELECT {columns} FROM {table} WHERE {id} = %s").format(
    columns=sql.SQL(", ").join(sql.Identifier(column) for column in _LISTING_COLUMNS),
    table=sql.Identifier("listings"),
    id=sql.Identifier("id"),
)


@dataclass(frozen=True)
class ListingDetail:
    """One listing's stored fields, lookups as names. ``None`` is unpublished, never zero."""

    id: int
    name: str
    neighbourhood: str
    room_type: str
    property_type: str
    price_gbp: float | None
    accommodates: int
    bedrooms: int | None
    beds: int | None
    bathrooms: float | None
    minimum_nights: int
    maximum_nights: int | None
    rating: float | None
    location_score: float | None
    cleanliness_score: float | None
    number_of_reviews: int
    instant_bookable: bool | None
    host_is_superhost: bool | None
    #: Every amenity the listing advertises, sorted, as the host spelled it.
    amenities: tuple[str, ...]

    def to_json(self) -> dict[str, Any]:
        """The listing as the model reads it, keyed as a search result's rows are."""
        return {
            "id": self.id,
            "name": self.name,
            "neighbourhood": self.neighbourhood,
            "room_type": self.room_type,
            "property_type": self.property_type,
            "price": self.price_gbp,
            "accommodates": self.accommodates,
            "bedrooms": self.bedrooms,
            "beds": self.beds,
            "bathrooms": self.bathrooms,
            "minimum_nights": self.minimum_nights,
            "maximum_nights": self.maximum_nights,
            "rating": self.rating,
            "location_score": self.location_score,
            "cleanliness_score": self.cleanliness_score,
            "reviews": self.number_of_reviews,
            "instant_bookable": self.instant_bookable,
            "host_is_superhost": self.host_is_superhost,
            "amenities": list(self.amenities),
        }

    def summary(self) -> ResultSummary:
        """How long its amenity list is. What it is called, and its id, stay out."""
        return {"amenities": len(self.amenities)}


def listing_detail(row: Sequence[Any], lookups: Lookups) -> ListingDetail:
    """A row of ``_LISTING`` as a :class:`ListingDetail`. Pure.

    Raises:
        RetrievalError: if a lookup id is not in ``lookups`` -- the data was
            reloaded under a running process.
    """
    values = dict(zip(_LISTING_COLUMNS, row, strict=True))
    listing_id: int = values["id"]
    return ListingDetail(
        id=listing_id,
        # As a search result shows it: the snapshot writes the odd `<br />`
        # and `&amp;` into a title.
        name=plain_text(values["name"]),
        neighbourhood=lookup_name(
            lookups.neighbourhoods, values["neighbourhood_id"], "neighbourhood", listing_id
        ),
        room_type=lookup_name(lookups.room_types, values["room_type_id"], "room type", listing_id),
        property_type=lookup_name(
            lookups.property_types, values["property_type_id"], "property type", listing_id
        ),
        price_gbp=float4_value(values["price_gbp"]),
        accommodates=values["accommodates"],
        bedrooms=values["bedrooms"],
        beds=values["beds"],
        bathrooms=float4_value(values["bathrooms"]),
        minimum_nights=values["minimum_nights"],
        maximum_nights=values["maximum_nights"],
        rating=float4_value(values["rating"]),
        location_score=float4_value(values["location_score"]),
        cleanliness_score=float4_value(values["cleanliness_score"]),
        number_of_reviews=values["number_of_reviews"],
        instant_bookable=values["instant_bookable"],
        host_is_superhost=values["host_is_superhost"],
        amenities=tuple(sorted(values["amenities"], key=lambda name: (name.casefold(), name))),
    )


def fetch_listing(listing_id: int, listings: ListingSource) -> ListingDetail | None:
    """One listing, or ``None`` when no listing has that id.

    Raises:
        RetrievalError: if the database could not answer.
    """
    try:
        with listings.read_transaction() as conn:
            row = conn.execute(_LISTING, (listing_id,)).fetchone()
    except psycopg.Error as exc:
        raise RetrievalError(f"get_listing could not read listing {listing_id}: {exc}") from exc
    return None if row is None else listing_detail(row, listings.lookups)


class GetListing(Tool[GetListingInput]):
    name = "get_listing"
    description = (
        "Every stored detail of one listing, by an id from a search result: its full "
        "amenity list, bedrooms, beds, bathrooms, minimum stay and scores. Use it to check "
        "something a search result does not show before recommending a listing."
    )
    input_model = GetListingInput

    def run(self, arguments: GetListingInput, context: ToolContext) -> ListingDetail | ToolError:
        """Raises: RetrievalError, if the database could not answer."""
        detail = fetch_listing(arguments.listing_id, context.services.listings)
        return _not_found() if detail is None else detail


# --- get_reviews -----------------------------------------------------------------


class GetReviewsInput(ToolArguments):
    """The arguments to `get_reviews`."""

    model_config = ConfigDict(json_schema_extra={"examples": [{"listing_id": 1234, "limit": 3}]})

    listing_id: int = Field(ge=1, description=_LISTING_ID_DESCRIPTION)
    limit: int = Field(
        default=DEFAULT_REVIEW_LIMIT,
        ge=1,
        le=MAX_REVIEW_LIMIT,
        description="Most reviews to return, newest first",
    )


def review_excerpt(comments: str) -> str:
    """A stored review as the model may read it: names removed, markup gone, capped.

    Through `review_display_text` first, so the scrubber sees the raw text, as
    it did before embedding; capped after. The cut lands on a space when there
    is one close to the cap, and never splits a ``[name]`` placeholder.
    """
    text = review_display_text(comments)
    if len(text) <= MAX_EXCERPT_CHARS:
        return text
    end = MAX_EXCERPT_CHARS
    # The character after the cut counts: a word that ends exactly there is whole.
    space = text.rfind(" ", 0, end + 1)
    if space >= end - _MAX_BACKTRACK:
        end = space
    placeholder = text.rfind(NAME_PLACEHOLDER, 0, end + len(NAME_PLACEHOLDER) - 1)
    if placeholder != -1 and placeholder < end < placeholder + len(NAME_PLACEHOLDER):
        end = placeholder
    return text[:end].rstrip() + _ELLIPSIS


@dataclass(frozen=True, slots=True)
class ReviewExcerpt:
    """One review: when it was written, and what it said, scrubbed."""

    date: date
    text: str


@dataclass(frozen=True)
class ReviewsResult:
    """The newest reviews of one listing, scrubbed, and how many are stored."""

    listing_id: int
    #: Reviews stored for the listing, of which the newest with any text are
    #: shown. The load keeps only the most recent few, so this is not the
    #: listing's review count.
    stored: int
    reviews: tuple[ReviewExcerpt, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "stored": self.stored,
            "reviews": [
                {"date": review.date.isoformat(), "text": review.text} for review in self.reviews
            ],
        }

    def summary(self) -> ResultSummary:
        return {"returned": len(self.reviews), "stored": self.stored}


_STORED_REVIEWS: Final = sql.SQL(
    "SELECT (SELECT count(*) FROM {reviews} WHERE {listing_id} = {listings}.{id}) "
    "FROM {listings} WHERE {listings}.{id} = %s"
).format(
    reviews=sql.Identifier("reviews"),
    listings=sql.Identifier("listings"),
    listing_id=sql.Identifier("listing_id"),
    id=sql.Identifier("id"),
)

# Newest first, ties broken on the review's own id, so a repeated call shows
# the same reviews in the same order. Every stored review, because one that is
# only markup shows as nothing and must not take a place from one that says
# something; the load keeps only a handful per listing.
_NEWEST_REVIEWS: Final = sql.SQL(
    "SELECT {date}, {comments} FROM {reviews} WHERE {listing_id} = %s "
    "ORDER BY {date} DESC, {id} DESC"
).format(
    date=sql.Identifier("date"),
    comments=sql.Identifier("comments"),
    reviews=sql.Identifier("reviews"),
    listing_id=sql.Identifier("listing_id"),
    id=sql.Identifier("id"),
)


def fetch_reviews(listing_id: int, limit: int, listings: ListingSource) -> ReviewsResult | None:
    """The newest ``limit`` reviews of a listing that say anything, scrubbed.

    ``None`` if there is no such listing; a listing with no reviews is an empty
    result. A review that is only markup shows as nothing, so it is passed over,
    as the embedded document passes over it.

    Raises:
        RetrievalError: if the database could not answer.
    """
    try:
        with listings.read_transaction() as conn:
            stored = conn.execute(_STORED_REVIEWS, (listing_id,)).fetchone()
            if stored is None:
                return None
            rows = conn.execute(_NEWEST_REVIEWS, (listing_id,)).fetchall()
    except psycopg.Error as exc:
        raise RetrievalError(f"could not read the reviews of listing {listing_id}: {exc}") from exc
    excerpts = (ReviewExcerpt(written, review_excerpt(comments)) for written, comments in rows)
    return ReviewsResult(
        listing_id=listing_id,
        stored=int(stored[0]),
        reviews=tuple(islice((excerpt for excerpt in excerpts if excerpt.text), limit)),
    )


class GetReviews(Tool[GetReviewsInput]):
    name = "get_reviews"
    description = (
        "The most recent guest reviews of one listing, by an id from a search result, "
        "newest first, with personal names replaced by [name]. Use them for qualities no "
        "filter expresses, such as quiet or a good host, and to quote a guest in the answer."
    )
    input_model = GetReviewsInput

    def run(self, arguments: GetReviewsInput, context: ToolContext) -> ReviewsResult | ToolError:
        """Raises: RetrievalError, if the database could not answer."""
        result = fetch_reviews(arguments.listing_id, arguments.limit, context.services.listings)
        return _not_found() if result is None else result
