"""The Answer node: up to three of the listings a run found, each with a reason it can back up.

Code decides everything but the reasons. It picks which listings the model may choose
from, writes every price, puts the listings in their final order, and holds each reason
the model wrote against the documents it was sent::

    ranked listings -> shortlist -> documents -> the model -> check its evidence -> Answer

What the model can get wrong is bounded by what comes back from it. For each listing it
recommends it returns evidence, words copied from that listing's own facts or reviews,
and a reason written from them. Code finds each piece in the document it names, and what
is printed is the document's own words from that place, never the model's copy. A piece
that is not there is thrown away, and a reason with none left goes with it. That matters
because the reviews are written by strangers, and one may be addressed to the model.

**A reason that could not be backed is dropped, not repaired**, and the listing stays
without one. When no reply can be used at all, or none was asked for, code writes the
answer with the same listings and facts and says why the reasons are missing.

**The model is not sent what it must not repeat.** Prices, ratings, review counts and
minimum stays are printed by code, so they are not among the facts. Titles are not
either: they are the host's advertising, and text a host could use to steer it. Listings
go by number, so no id leaves the process.

**The last node of both graphs**, so the two modes differ in how they search and not in how
they answer. :func:`answer_node` does the reads and the one call to the model, each inside
its share of the answer's time (:mod:`scout.graph.limits`). Everything above it is pure.

A read that fails, or takes too long, raises, as any database failure does: listings in no
particular order must not look ranked, nor a listing look unreviewed. A call to the model
that fails does not. The listings are there to be shown, and code can show them.
"""

from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, TypedDict

from langgraph.runtime import Runtime
from pydantic import BaseModel, ConfigDict, ValidationError

from scout.data.parsers import OTHER_PROPERTY_TYPE
from scout.graph.evidence import REVIEWS_PER_LISTING, Evidence, fetch_evidence, rank_candidates
from scout.graph.limits import ANSWER_READS_S, answer_call_s, out_of_time
from scout.graph.parse import ROOM_TYPE_OF_HOME, ParseResult
from scout.graph.passages import (
    Span,
    line_ends,
    loosened,
    merged,
    places,
    sentence_ends,
    widened,
)
from scout.graph.prompts.answer import SYSTEM_PROMPT, document, request_message
from scout.graph.state import (
    Answer,
    AnswerTimes,
    EvidenceDropped,
    GuestQuote,
    NoReasons,
    ReasonDropped,
    Recommendation,
    RunContext,
    ScoutState,
    loosened_filters,
)
from scout.llm.backend import (
    Effort,
    LlmApiError,
    LlmCutShortError,
    LlmError,
    LlmRefusalError,
    LlmRequest,
    LlmResponse,
    LlmResponseError,
    LlmTimeoutError,
    Message,
    takes_effort,
)
from scout.llm.pricing import rate_for
from scout.retrieval.filters import Filters
from scout.retrieval.ranking import RankedListing
from scout.retrieval.search import Attempt, Candidate, RetrievalError
from scout.tools.detail import ReviewExcerpt

logger = logging.getLogger(__name__)

#: The label this node's call is priced under.
USAGE_LABEL: Final = "answer"

#: The most listings the model may choose from. Eight with three reviews each is a few
#: thousand tokens, which costs under a tenth of a cent.
CONSIDERED: Final = 8

#: The most it may recommend.
RECOMMENDED: Final = 3

#: Of those considered, how many are whole places that meet the request, when that many
#: were found and the guest named no kind of place. A search by distance can fill the
#: list with rooms, and then there would be no whole place to put first.
WHOLE_PLACES_CONSIDERED: Final = 3

#: The room type of a place the guest has to themselves, as the source data spells it.
WHOLE_PLACE: Final = ROOM_TYPE_OF_HOME["flat_or_house"]


@dataclass(frozen=True, slots=True)
class Writing:
    """How much the model may think before it replies, and the room for both."""

    thinking: bool
    effort: Effort
    #: The ceiling on the reply, thinking included.
    max_tokens: int


#: How the answer is written: one way, for every query. The room is about the most there is
#: time for. The slowest real answers came at 190 tokens a second, and the call may have as
#: little as 11.5 seconds (`scout.graph.limits`). A larger ceiling could be cut off by the
#: clock, which also loses what the reply cost.
#:
#: Too little for `low`, which does not hold the thinking down as was hoped: of nine real
#: answers one was cut off at 2,200 tokens and another used 2,179. Turning thinking off, or
#: giving it more time and room, is to be decided by trying both.
WRITING: Final = Writing(thinking=True, effort="low", max_tokens=2150)


# --- Which listings are considered, and which may come first -----------------------


def shortlist(ranked: Sequence[RankedListing], asked: Filters) -> tuple[RankedListing, ...]:
    """The listings the model may choose from: the best ranked, still in rank order.

    With whole places from further down in place of the lowest-ranked rooms, when the
    guest named no kind of place and fewer than :data:`WHOLE_PLACES_CONSIDERED` made it.
    """
    best, rest = list(ranked[:CONSIDERED]), ranked[CONSIDERED:]
    if _kind_was_asked_for(asked):
        return tuple(best)
    missing = WHOLE_PLACES_CONSIDERED - sum(map(_is_a_whole_place_that_fits, best))
    promoted = [listing for listing in rest if _is_a_whole_place_that_fits(listing)]
    for listing in promoted[: max(missing, 0)]:
        lowest = max(i for i, kept in enumerate(best) if not _is_a_whole_place_that_fits(kept))
        del best[lowest]
        best.append(listing)
    return tuple(best)


def may_come_first(considered: Sequence[RankedListing], asked: Filters) -> tuple[int, ...]:
    """The numbers of the listings that may be recommended first. Empty when any may.

    A guest who named no kind of place is offered a whole one that meets the request
    first, if one was considered. When none was, a room may be the best there is, and so
    may a whole place that misses something. That is left to the model, which has read
    what each of them is.
    """
    if _kind_was_asked_for(asked):
        return ()
    whole = [n for n, item in enumerate(considered, start=1) if _is_a_whole_place_that_fits(item)]
    return () if len(whole) == len(considered) else tuple(whole)


def in_order(
    picked: Sequence[int], considered: Sequence[RankedListing], asked: Filters
) -> tuple[int, ...]:
    """The listings to recommend, by number, best first and at most :data:`RECOMMENDED`.

    ``picked`` is in the order the model put them, and that order is kept but for two
    rules. One that misses the request follows those that meet it. And the first is one
    that :func:`may_come_first` allows: one the model picked is moved up, or the best
    ranked is added.
    """
    order = sorted(dict.fromkeys(picked), key=lambda n: not considered[n - 1].meets_request)
    first = may_come_first(considered, asked)
    if first and order[0] not in first:
        best = next((number for number in picked if number in first), first[0])
        order = [best, *(number for number in order if number != best)]
    return tuple(order[:RECOMMENDED])


def _kind_was_asked_for(asked: Filters) -> bool:
    return bool(asked.room_type_ids or asked.property_type_ids)


def _is_whole(candidate: Candidate) -> bool:
    return candidate.room_type == WHOLE_PLACE


def _is_a_whole_place_that_fits(listing: RankedListing) -> bool:
    return listing.meets_request and _is_whole(listing.candidate)


# --- What the model is sent --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Source:
    """One document as it is sent, and what it is about."""

    #: What the model calls it, and names it by in its evidence.
    id: str
    #: The listing's number, from 1, which is all the model knows it by.
    listing: int
    #: A review as it was scrubbed, or a listing's facts, a line each.
    text: str
    #: The review it is. ``None`` for a listing's facts.
    review: ReviewExcerpt | None


@dataclass(frozen=True)
class Brief:
    """Everything an answer is written from: the request, the run, and the evidence for it."""

    query: str
    parsed: ParseResult
    attempts: tuple[Attempt, ...]
    #: Every listing the run found, best first.
    found: tuple[RankedListing, ...]
    #: The shortlist with its reviews. A listing's number is its place here, from 1.
    considered: tuple[Evidence, ...]

    @property
    def listings(self) -> tuple[RankedListing, ...]:
        """The shortlist by itself."""
        return tuple(evidence.listing for evidence in self.considered)

    def sources(self) -> tuple[Source, ...]:
        """Every document that is sent, in order."""
        return tuple(
            source
            for number, evidence in enumerate(self.considered, start=1)
            for source in _sources_of(number, evidence, wanted_amenities(self.parsed))
        )


def wanted_amenities(parsed: ParseResult) -> tuple[str, ...]:
    """The amenities the request asked for or hinted at, by the vocabulary's own names."""
    return tuple(dict.fromkeys((*parsed.filters.amenities, *parsed.suggested_amenities)))


def _document_id(listing: int, review: int | None) -> str:
    return f"listing {listing} {'facts' if review is None else f'review {review}'}"


def _sources_of(number: int, evidence: Evidence, wanted: Sequence[str]) -> list[Source]:
    facts = "\n".join(stored_facts(evidence, wanted))
    return [
        Source(id=_document_id(number, None), listing=number, text=facts, review=None),
        *(
            Source(
                id=_document_id(number, position), listing=number, text=review.text, review=review
            )
            for position, review in enumerate(evidence.reviews, start=1)
        ),
    ]


_KIND_OF_PLACE: Final = {
    WHOLE_PLACE: "A whole place, not a room in one.",
    "Private room": "A private room, not the whole place.",
    "Shared room": "A shared room, not the whole place.",
    "Hotel room": "A hotel room, not a whole place.",
}


def stored_facts(evidence: Evidence, wanted: Sequence[str]) -> tuple[str, ...]:
    """What Scout stores about a listing that a reason may rest on, a sentence each.

    No price, rating, review count or minimum stay, which the model must not write, and
    nothing the host wrote: an amenity is given by our name for it, or not at all. One that
    was asked about and is not listed is said to be missing. The others cannot be, because
    a host may have put it in words of their own. A value the source does not publish is
    left out. A room's
    bedroom count is often the whole home's, so for a room it says so: a request for
    three bedrooms was once met by seven rooms for one guest.
    """
    listing = evidence.listing.candidate
    facts = [_KIND_OF_PLACE.get(listing.room_type, f"Kind of place: {listing.room_type}.")]
    if listing.property_type != OTHER_PROPERTY_TYPE:
        facts.append(f"Type of property: {listing.property_type}.")
    facts.append(f"Area: {listing.neighbourhood}.")
    facts.append(f"Sleeps {_count(listing.accommodates, 'guest')}.")
    if listing.bedrooms is not None:
        shared = not _is_whole(listing) and listing.bedrooms > 1
        facts.append(
            f"{_count(listing.bedrooms, 'bedroom')} stated"
            + (", which may count the whole home and not what the guest gets." if shared else ".")
        )
    if listing.beds is not None:
        facts.append(f"{_count(listing.beds, 'bed')}.")
    if listing.bathrooms is not None:
        facts.append(f"{_count(listing.bathrooms, 'bathroom')}.")
    if listing.host_is_superhost:
        facts.append("The host is a superhost.")
    if listing.instant_bookable:
        facts.append("It can be booked instantly.")
    if not listing.number_of_reviews:
        facts.append("No guest has reviewed it yet.")
    facts += [f"Does not list {name}." for name in wanted if name not in evidence.amenities]
    listed = dict.fromkeys((*evidence.amenities, *evidence.ordinary))
    facts += [f"Lists {name}." for name in listed]
    return tuple(facts)


def _count(number: float, noun: str) -> str:
    return f"{number:g} {noun}{'' if number == 1 else 's'}"


def build_request(brief: Brief, *, model: str, writing: Writing = WRITING) -> LlmRequest:
    """The one call an answer makes. Everything about the query is in the user turn.

    ``writing`` is for trying another way on the same request, as
    `scripts/answer_check.py` does. A run has one.
    """
    listings = brief.listings
    meeting = [n for n, listing in enumerate(listings, start=1) if listing.meets_request]
    question = request_message(
        brief.query,
        listings=len(listings),
        meeting=meeting,
        first=may_come_first(listings, brief.parsed.filters),
    )
    documents = [
        document(source.id, source.text, written=source.review.date if source.review else None)
        for source in brief.sources()
    ]
    return LlmRequest(
        model=model,
        system=SYSTEM_PROMPT,
        messages=(Message.user("\n\n".join([*documents, question])),),
        response_schema=response_schema(),
        max_tokens=writing.max_tokens,
        effort=writing.effort if takes_effort(model) else None,
        thinking=writing.thinking,
    )


# --- What comes back ---------------------------------------------------------------


class EvidencePiece(BaseModel):
    """Words the model copied, and the document it says they are in."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document: str
    words: str


class PickedListing(BaseModel):
    """One listing the model recommends.

    In the order the model writes them. The evidence comes before the reason, so that the
    reason is written from it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence: tuple[EvidencePiece, ...]
    reason: str
    listing: int


class Reply(BaseModel):
    """The response schema: what the model is asked to return.

    A place for each recommendation rather than a list of them. As a list, four of five
    real answers stopped after one, and the API takes no upper limit on a list. Here the
    model has to say of the second and the third that there is none, and there can be no
    fourth.

    More lenient than what is asked for. An empty list of evidence costs its reason, not
    the reply, and every limit the API does not enforce is held to further down.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    first: PickedListing
    second: PickedListing | None = None
    third: PickedListing | None = None

    @property
    def recommendations(self) -> tuple[PickedListing, ...]:
        """The listings recommended, the best first."""
        return tuple(picked for picked in (self.first, self.second, self.third) if picked)


def response_schema() -> dict[str, Any]:
    """The JSON schema the reply must follow, the same for every query.

    It names every document and every number there could be rather than those of one
    query, because a schema that changed would be compiled afresh and would cost the
    cached prefix. Every field is required, so a place left empty is written as null.
    """
    schema = Reply.model_json_schema()
    for definition in (schema, *schema["$defs"].values()):
        # Written for whoever maintains this file. The prompt instructs the model.
        definition.pop("title", None)
        definition.pop("description", None)
        definition["required"] = list(definition["properties"])
        for field in definition["properties"].values():
            field.pop("title", None)
            field.pop("default", None)
    piece, picked = (schema["$defs"][model.__name__] for model in (EvidencePiece, PickedListing))
    numbers = range(1, CONSIDERED + 1)
    piece["properties"]["document"]["enum"] = [
        _document_id(number, review)
        for number in numbers
        for review in (None, *range(1, REVIEWS_PER_LISTING + 1))
    ]
    picked["properties"]["listing"]["enum"] = list(numbers)
    picked["properties"]["evidence"]["minItems"] = 1
    return schema


# --- Holding it to what was sent -----------------------------------------------------

#: The fewest characters a guest's words must have to be evidence of anything. "Great" and
#: "so quiet" are in many reviews and say nothing by themselves; "the street is quiet"
#: does. A Chinese, Japanese or Korean character counts as three, because it says about as
#: much as three letters.
SHORTEST_PASSAGE: Final = 12

#: The most good pieces of evidence used for one listing, as the prompt asks.
MOST_PIECES: Final = 4

#: The longest a reason may be, in words. The prompt asks for 40. This is half as many
#: again, so that one a little over is not lost and one that runs on is not shown.
LONGEST_REASON: Final = 60

# Money in words, or a number a night. A currency sign is looked for by its kind, and the
# request's own figures by their value (`budget_figures`).
_PRICE: Final = re.compile(
    r"(?<![^\W\d])(?:pounds?|quid|gbp|euros?|eur|dollars?|usd)(?![^\W\d])"
    r"|\d\W*(?:per\W+person\W+)?(?:(?:a|per|each)\W+night\b|/\s*night\b|nightly\b)",
    re.IGNORECASE,
)
_NUMBER: Final = re.compile(r"\d+(?:\.\d+)?")

# A link, a handle or an address. With a phone number, it is the one thing a planted review
# could have passed on that would do a reader harm, whether in the model's words or in the
# review's own, and nothing an answer has to say needs one.
#
# Some endings of names are also words, or parts of them, and "Clean.Es" or "room.TV" is a
# missing space. So those count in small letters, or in any after a name that no sentence
# ends with: one with a capital inside it, or a long one all in capitals. "great.me and my
# wife" is still taken for an address. That costs a quotation, and the other mistake would
# print an address. No list of endings can be complete.
_ENDINGS: Final = (
    "info|app|link|site|shop|store|online|page|website|live|club|pro|travel|holiday|london"
    "|rent|rentals|homes|apartments|properties|villas|me|ly|tv|cc|eu|de|fr|es|nl|ch|ru|ie|ca"
    "|au|nz|pl|pt|se|dk|cz|cn|jp"
)
_CONTACT: Final = re.compile(
    r"https?:|www\.|\S@\S|(?<!\w)@[a-z]|\w\.(?-i:[a-z]{2,6})/\w"
    r"|\w\.(?:com|net|org|co|uk|io|xyz|biz)\b"
    rf"|\w\.(?-i:{_ENDINGS})\b"
    rf"|\b(?!wifi\b)(?-i:\w*[a-z][A-Z]\w*|[A-Z\d-]{{6,}})\.(?:{_ENDINGS})\b",
    re.IGNORECASE,
)
# Ten digits or more with nothing longer than a bracket and a space between them. Dates and
# scores beside each other are that too, so they are taken out first, and what is left is a
# phone number if there is enough of it to ring. A date is a day and a month in either
# order and a year this century or last. Two may be joined by a dash, but not where dashes
# are also inside them, because 06-12-09-12-10 is a phone number.
_DIGITS: Final = re.compile(r"(?:\d[\s().\-/\u2013]{0,3}){10,}")
_DAY: Final = r"(?:0?[1-9]|[12]\d|3[01])"
_YEAR: Final = r"(?:(?:19|20)\d\d|\d\d)"
_DATE_OR_SCORE: Final = re.compile(
    rf"(?<![\d./-])(?:{_DAY}(?:[./]{_DAY}(?:[./]{_YEAR})?)?\s?[-\u2013]\s?)?"
    rf"{_DAY}[./]{_DAY}[./]{_YEAR}(?![./-]?\d)"
    rf"|(?<![\d./-]){_DAY}-{_DAY}-{_YEAR}(?![./-]?\d)"
    r"|(?<![\d./-])(?:10|\d(?:\.\d\d?)?)/(?:10|5)(?![./-]?\d)"
)
_ENOUGH_TO_RING: Final = 7

# Words in quotation marks. A single straight mark opens only where no word runs into it,
# which leaves apostrophes alone, and not before the '90s or rock 'n' roll.
_TYPED_QUOTE: Final = re.compile(
    r"[\"“”]([^\"“”]+)[\"“”]"
    r"|(?<!\w)['\u2018](?!\d|n\b)(.+?)['\u2019](?!\w)"
)

# Guests after the first who are said to have written something, and several who are. Each
# has to come straight before what it said, because "another" can be a bedroom, "another
# guest" can be somebody to share with, and "a second guest" can go on to be a bathroom. What
# is worded some other way gets through. That is the better mistake: this is one check on a
# reason whose evidence is printed under it, and the other one throws a true reason away.
_SAID: Final = (
    r"(?:said|says|found|finds|felt|thought|thinks|noted|notes|mentioned|mentions|called|calls"
    r"|described|describes|warned|warns|loved|liked|praised|praises|complained|complains"
    r"|reported|reports|wrote|writes|enjoyed|stayed|slept|heard|agreed)\b"
)
_ANOTHER_GUEST: Final = re.compile(
    rf"\b(?:another|a second|a third|the other)(?: guest (?:had|was|could|did)\b"
    rf"|(?: guest)? (?:also )?{_SAID})",
    re.IGNORECASE,
)
_SEVERAL_GUESTS: Final = re.compile(
    rf"\b(?:(three)|two|both|several|many|other) guests (?:also )?{_SAID}", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class Passage:
    """Where a piece of evidence is, out to the ends of the sentence or fact it is in."""

    source: Source
    span: Span


def check_piece(
    piece: EvidencePiece, listing: int, sources: Sequence[Source]
) -> Passage | EvidenceDropped:
    """The place in its document that a piece of evidence was copied from, or what is wrong.

    The words have to be in the document the piece names, as one unbroken run, allowing
    for what :mod:`scout.graph.passages` allows. The place in a review is then widened to
    whole sentences, which is what a reader is shown. A stored fact has to be copied
    whole, because part of one can say the opposite: "the whole place", from "a private
    room, not the whole place".
    """
    named = " ".join(piece.document.casefold().split())
    source = next((source for source in sources if source.id == named), None)
    if source is None:
        return "no_such_document"
    if source.listing != listing:
        return "another_listing"
    copied, a_fact = loosened(piece.words), source.review is None
    if not a_fact and _length(copied) < SHORTEST_PASSAGE:
        return "too_short"
    ends = (line_ends if a_fact else sentence_ends)(source.text)
    spans = [widened(place, source.text, ends) for place in places(piece.words, source.text)]
    if not spans:
        return "not_found"
    # The same words can be in two sentences, and the words of one fact can begin another:
    # "Pool", and "Pool table". One copied whole is the one that was meant. Otherwise it is
    # the first, and never a later one because of what is wrong with that: "I would not say
    # the flat was quiet" has the words "the flat was quiet" too.
    whole = [span for span in spans if loosened(source.text[slice(*span)]) == copied]
    if a_fact and not whole:
        return "part_of_a_fact"
    span = (whole or spans)[0]
    return "contact" if _holds_a_contact(source.text[slice(*span)]) else Passage(source, span)


def check_evidence(
    picked: PickedListing, sources: Sequence[Source]
) -> list[Passage | EvidenceDropped]:
    """What becomes of each piece of evidence for one listing, in order."""
    checked: list[Passage | EvidenceDropped] = []
    for piece in picked.evidence:
        full = sum(isinstance(found, Passage) for found in checked) >= MOST_PIECES
        checked.append("too_many" if full else check_piece(piece, picked.listing, sources))
    return checked


def _length(text: str) -> int:
    return len(text) + 2 * _wide(text)


def _wide(text: str) -> int:
    """How many Chinese, Japanese and Korean characters, which hold more than a letter does."""
    return sum(char.isalnum() and unicodedata.east_asian_width(char) == "W" for char in text)


def _holds_a_contact(text: str) -> bool:
    if _CONTACT.search(text):
        return True
    runs = (_DATE_OR_SCORE.sub("", run[0]) for run in _DIGITS.finditer(text))
    return any(sum(char.isdigit() for char in left) >= _ENOUGH_TO_RING for left in runs)


@dataclass(frozen=True, slots=True)
class CheckedReason:
    """A reason that may be shown, with what it rests on."""

    text: str
    quotes: tuple[GuestQuote, ...]
    facts: tuple[str, ...]


def check_reason(
    reason: str, evidence: Sequence[Passage], sources: Sequence[Source], brief: Brief
) -> CheckedReason | ReasonDropped:
    """The reason with what backs it, or why it may not be shown.

    ``evidence`` is what was left of it, and ``sources`` every document about the listing.
    What this cannot check is whether the evidence supports the claim. It shows the
    evidence instead, so that the reader can.
    """
    text = " ".join(reason.split())
    if not text:
        return "blank"
    if len(text.split()) + _wide(text) // 2 > LONGEST_REASON:
        return "too_long"
    if _names_a_price(text, brief.parsed.filters):
        return "price"
    if _holds_a_contact(text):
        return "contact"
    if not evidence:
        return "no_evidence"
    if not _quotes_only_what_was_sent(text, sources, brief.query):
        return "misquoted"
    if _guests_spoken_of(text) > max(1, _guests_behind(evidence)):
        return "miscounted"
    quotes: list[GuestQuote] = []
    facts: list[str] = []
    for source in dict.fromkeys(passage.source for passage in evidence):
        spans = [passage.span for passage in evidence if passage.source == source]
        said = merged(spans, source.text)
        if source.review is None:
            facts += [fact for passage in said for fact in passage.split("\n")]
        else:
            quotes.append(GuestQuote(passages=tuple(said), written=source.review.date))
    return CheckedReason(text=text, quotes=tuple(quotes), facts=tuple(facts))


def _guests_spoken_of(text: str) -> int:
    """The fewest guests ``text`` can mean, as far as :data:`_ANOTHER_GUEST` can tell."""
    several = _SEVERAL_GUESTS.search(text)
    at_once = 1 if several is None else 3 if several[1] else 2
    return max(at_once, 1 + sum(1 for _ in _ANOTHER_GUEST.finditer(text)))


def _guests_behind(evidence: Sequence[Passage]) -> int:
    """How many guests ``evidence`` quotes. Two passages of one review are one guest."""
    return len({passage.source.id for passage in evidence if passage.source.review is not None})


def _names_a_price(text: str, asked: Filters) -> bool:
    """Whether ``text`` gives an amount of money.

    The model is sent no listing's price. What it can repeat is the request's budget, so
    those figures are refused with or without a currency: "450 for three nights".
    """
    figures = {float(number) for number in _NUMBER.findall(text.replace(",", ""))}
    return (
        any(unicodedata.category(char) == "Sc" for char in text)
        or _PRICE.search(text) is not None
        or not figures.isdisjoint(budget_figures(asked))
    )


def _quotes_only_what_was_sent(text: str, sources: Sequence[Source], query: str) -> bool:
    """Whether words the model put in quotation marks are the guest's or the listing's own.

    It is told not to quote in a reason at all. If it does, the marks say somebody else
    wrote it, and code has not put them there.
    """
    typed = (match[1] or match[2] for match in _TYPED_QUOTE.finditer(text))
    sent = [query, *(source.text for source in sources)]
    return all(any(any(places(words, said)) for said in sent) for words in typed)


# --- What code writes --------------------------------------------------------------


def price_text(price: float | None, nights: int | None) -> str:
    """What a listing costs, in the terms the guest asked in.

    With a length of stay the total comes first, because a guest who asked for "three
    nights under £450" reads a lone figure as the total. It is the listed price times
    the nights, and called an estimate: there is one price for each listing, and it says
    nothing about fees.
    """
    if price is None:
        return "no price published"
    if nights is None:
        return f"{_pounds(price)} a night"
    nightly = f" ({_pounds(price)} a night)" if nights > 1 else ""
    return f"{_pounds(round(price, 2) * nights)} for {_count(nights, 'night')}{nightly}, estimated"


def budget_text(asked: Filters, attempts: Iterable[Attempt]) -> str | None:
    """How the budget was read, or ``None`` when the request set no price.

    Parse keeps a nightly figure and not whether the guest gave a total, so this says
    only what is true either way. "Searched" holds only if some search covered all of it
    and none went outside.
    """
    if asked.max_price is None and asked.min_price is None:
        return None
    nights = asked.max_minimum_nights
    if asked.max_price is None:
        spent = f"from {_pounds(asked.min_price or 0)} a night"
    elif asked.min_price:
        spent = f"from {_pounds(asked.min_price)} to {_pounds(asked.max_price)} a night"
    else:
        spent = f"up to {_pounds(asked.max_price)} a night"
    if asked.max_price is not None and nights is not None and nights > 1:
        total = _pounds(_total_of_a_rounded_price(asked.max_price, nights))
        spent += f", which is {'at most ' if asked.min_price else ''}{total} for {nights} nights"
    searched = [attempt.filters for attempt in attempts]
    if any({"min_price", "max_price"} & {*loosened_filters(asked, used)} for used in searched):
        return f"I read your budget as {spent}. Some searches went outside it."
    bounds = (asked.min_price, asked.max_price)
    if any((used.min_price, used.max_price) == bounds for used in searched):
        return f"I searched {spent}."
    return f"I read your budget as {spent}."


def budget_figures(asked: Filters) -> set[float]:
    """Every amount the request's budget comes to: a night, and for the stay."""
    nightly = [price for price in (asked.min_price, asked.max_price) if price]
    stays = [_total_of_a_rounded_price(price, asked.max_minimum_nights or 1) for price in nightly]
    return {round(amount, 2) for amount in (*nightly, *stays)}


def _total_of_a_rounded_price(nightly: float, nights: int) -> float:
    """The nights' total, as the whole pounds it was divided from when it nearly is one.

    "£500 for 3 nights" reaches the filters as 166.67, which three times over is £500.01.
    """
    total = nightly * nights
    if abs(total - round(total)) <= 0.01 * nights:
        total = round(total)
    return total


def _pounds(amount: float) -> str:
    """Pence only when there are any, so that no price is rounded into the budget."""
    pence = round(amount, 2)
    return f"£{pence:,.0f}" if pence == int(pence) else f"£{pence:,.2f}"


def found_text(
    found: Sequence[RankedListing], recommended: Iterable[RankedListing], asked: Filters
) -> str:
    """How many listings were found, and how many are rooms when that may surprise.

    A request that names no kind of place is met by a room in somebody's home. A guest
    who meant a whole place has to be told when rooms are most of what there was, so it
    is said whenever one of them is recommended.
    """
    count = f"I found {_count(len(found), 'listing')}"
    if _kind_was_asked_for(asked) or all(_is_whole(listing.candidate) for listing in recommended):
        return f"{count}."
    rooms = sum(not _is_whole(listing.candidate) for listing in found)
    if len(found) == 1:
        return f"{count}, a room and not a whole place."
    how_many = "all" if rooms == len(found) else f"{rooms}"
    of_them = "a room and not a whole place" if rooms == 1 else "rooms and not whole places"
    return f"{count}, {how_many} of them {of_them}."


def meeting_text(found: Sequence[RankedListing]) -> str | None:
    """How many of those found meet every filter in the request, unless all of them do.

    The model may pass over one that does, and a guest shown only the others has to be
    told that it was there.
    """
    meeting = sum(listing.meets_request for listing in found)
    if meeting == len(found):
        return None
    if not meeting:
        return "None meets every filter in your request."
    return f"{meeting} {'meets' if meeting == 1 else 'meet'} every filter in your request."


def nothing_found(parsed: ParseResult, attempts: Sequence[Attempt]) -> Answer:
    """The answer when there is nothing to recommend, saying no more than is known.

    Only a search on the request's own filters that checked every listing shows that none
    meets them. Any other says that a search found nothing, which is not the same.
    """
    if any(attempt.filters == parsed.filters and _found_none(attempt) for attempt in attempts):
        found = (
            "I checked every listing I can search, and none meets all the filters I took "
            "from your request."
        )
    elif attempts:
        found = "My search found nothing."
    else:
        found = "No search was finished, so I have nothing to recommend."
    budget = budget_text(parsed.filters, attempts) if attempts else None
    return Answer(opening=(found, *([budget] if budget else [])), recommendations=())


def _found_none(attempt: Attempt) -> bool:
    return attempt.found_all and not attempt.rows


# --- Putting it together -----------------------------------------------------------


def answer_from(brief: Brief, came_back: LlmResponse | LlmError) -> Answer:
    """The answer in the model's words, or in code's when there are none that can be used.

    A reply that ran out of room is used as far as it got. What it had finished is held to
    the same checks, and the answer says that it was cut short.
    """
    why = why_no_reasons(came_back) if isinstance(came_back, LlmError) else "unreadable"
    reply = read_reply(came_back)
    if reply is None:
        return answer_without_reasons(brief, why)
    answer = _checked(brief, reply, otherwise=why)
    if why != "cut_short" or answer.no_reasons is not None:
        return answer
    lost_some = "third" not in reply.model_fields_set
    if lost_some and not any(item.reason for item in answer.recommendations):
        # One listing with nothing said for it is worse than the best three.
        whole = answer_without_reasons(brief, why)
        return replace(whole, dropped=answer.dropped, evidence_dropped=answer.evidence_dropped)
    return replace(answer, cut_short=lost_some)


def read_reply(came_back: LlmResponse | LlmError) -> Reply | None:
    """What the model recommended, as far as there is any of it to read."""
    if isinstance(came_back, LlmCutShortError):
        return _finished_part(came_back.raw_output)
    if isinstance(came_back, LlmError):
        return None
    try:
        return Reply.model_validate(came_back.json_output)
    except ValidationError:
        return None


def _finished_part(text: str) -> Reply | None:
    """The recommendations a reply had finished when it was cut short, if any.

    Each place holds a whole JSON object or nothing: one that breaks off inside is left
    out, with everything after it. So nothing here is half a reason or half its evidence.
    """
    decoder, done, at = json.JSONDecoder(), {}, text.find("{") + 1
    for place in Reply.model_fields:
        name = re.compile(rf'\s*,?\s*"{place}"\s*:\s*').match(text, at)
        if name is None:
            break
        try:
            done[place], at = decoder.raw_decode(text, name.end())
        except json.JSONDecodeError:
            break
    try:
        return Reply.model_validate(done)
    except ValidationError:
        return None


def _checked(brief: Brief, reply: Reply, *, otherwise: NoReasons) -> Answer:
    """The answer from a reply, each reason held to its evidence.

    ``otherwise`` is why there are no reasons when it recommends nothing that was sent.
    """
    sources = brief.sources()
    checked: dict[int, CheckedReason | ReasonDropped] = {}
    dropped: list[ReasonDropped] = []
    evidence_dropped: list[EvidenceDropped] = []
    for picked in reply.recommendations:
        if not 1 <= picked.listing <= len(brief.considered):
            dropped.append("unknown_listing")
            continue
        if picked.listing in checked:  # A second reason for one listing adds nothing.
            continue
        pieces = check_evidence(picked, sources)
        evidence_dropped += [piece for piece in pieces if not isinstance(piece, Passage)]
        reason = check_reason(
            picked.reason,
            [piece for piece in pieces if isinstance(piece, Passage)],
            [source for source in sources if source.listing == picked.listing],
            brief,
        )
        checked[picked.listing] = reason
        if not isinstance(reason, CheckedReason):
            dropped.append(reason)
    if not checked:
        return answer_without_reasons(brief, otherwise)
    order = in_order(tuple(checked), brief.listings, brief.parsed.filters)
    return replace(
        _answer(brief, {number: checked.get(number) for number in order}),
        dropped=tuple(dropped),
        evidence_dropped=tuple(evidence_dropped),
    )


def why_no_reasons(failure: LlmError) -> NoReasons:
    """Why a call that raised left the answer without reasons."""
    if isinstance(failure, LlmTimeoutError):
        return "timed_out"
    if isinstance(failure, LlmRefusalError):
        return "refused"
    if isinstance(failure, LlmCutShortError):
        return "cut_short"
    return "unreadable" if isinstance(failure, LlmResponseError) else "call_failed"


def answer_without_reasons(brief: Brief, why: NoReasons) -> Answer:
    """The same listings and facts with no reasons: the best ranked, in rank order."""
    everything = range(1, len(brief.considered) + 1)
    order = in_order(everything, brief.listings, brief.parsed.filters)
    return _answer(brief, dict.fromkeys(order), no_reasons=why)


def _answer(
    brief: Brief,
    reasons: dict[int, CheckedReason | ReasonDropped | None],
    *,
    no_reasons: NoReasons | None = None,
) -> Answer:
    asked = brief.parsed.filters
    budget = budget_text(asked, brief.attempts)
    meeting = meeting_text(brief.found)
    recommended = [brief.listings[number - 1] for number in reasons]
    wanted = wanted_amenities(brief.parsed)
    return Answer(
        opening=(
            *([budget] if budget else []),
            found_text(brief.found, recommended, asked),
            *([meeting] if meeting else []),
        ),
        recommendations=tuple(
            _recommend(brief.considered[number - 1], reason, asked, wanted)
            for number, reason in reasons.items()
        ),
        no_reasons=no_reasons,
    )


def _recommend(
    evidence: Evidence,
    reason: CheckedReason | ReasonDropped | None,
    asked: Filters,
    wanted: Sequence[str],
) -> Recommendation:
    kept = reason if isinstance(reason, CheckedReason) else None
    return Recommendation(
        listing=evidence.listing,
        price=price_text(evidence.listing.candidate.price_gbp, asked.max_minimum_nights),
        listed=tuple(name for name in wanted if name in evidence.amenities),
        not_listed=tuple(name for name in wanted if name not in evidence.amenities),
        reason=None if kept is None else kept.text,
        quotes=() if kept is None else kept.quotes,
        facts=() if kept is None else kept.facts,
        dropped=None if isinstance(reason, CheckedReason) else reason,
        has_reviews=bool(evidence.reviews),
    )


# --- The node ------------------------------------------------------------------------


class AnswerUpdate(TypedDict):
    """What the node writes to the state, on every path that does not raise."""

    answer: Answer
    answer_times: AnswerTimes


def answer_node(state: ScoutState, runtime: Runtime[RunContext]) -> AnswerUpdate:
    """Rank what the run found, read its reviews, and say what to recommend and why.

    Raises:
        RetrievalError: if the listings could not be ranked or their reviews read, or
            doing it took longer than :data:`~scout.graph.limits.ANSWER_READS_S`.
        UnknownModelError: if ``settings.model_answer`` has no published rate. Raised
            before the call, so nothing more is spent.
    """
    context = runtime.context
    left_s = context.answer_clock()
    parsed, attempts = state["parsed"], tuple(state.get("attempts", ()))
    if not state["candidates"]:
        times = AnswerTimes(rank_ms=0.0, reviews_ms=0.0, write_ms=None)
        return {"answer": nothing_found(parsed, attempts), "answer_times": times}

    reads_s = _at_most(ANSWER_READS_S, left_s)
    source = context.services.retriever.with_deadline(reads_s)
    started = time.perf_counter()
    found = rank_candidates(state["candidates"], parsed, retriever=source)
    rank_ms = _elapsed_ms(started)
    started = time.perf_counter()
    considered = fetch_evidence(
        shortlist(found, parsed.filters), source=source, amenities=wanted_amenities(parsed)
    )
    _refuse_a_late_read(reads_s)
    reviews_ms = _elapsed_ms(started)

    brief = Brief(
        query=state["query"], parsed=parsed, attempts=attempts, found=found, considered=considered
    )
    started = time.perf_counter()
    came_back = _ask_the_model(brief, context, left_s)
    if isinstance(came_back, LlmResponse | LlmError):
        write_ms, answer = _elapsed_ms(started), answer_from(brief, came_back)
    else:
        write_ms, answer = None, answer_without_reasons(brief, came_back)
    return {"answer": answer, "answer_times": AnswerTimes(rank_ms, reviews_ms, write_ms)}


def _ask_the_model(
    brief: Brief, context: RunContext, left_s: Callable[[], float]
) -> LlmResponse | LlmError | NoReasons:
    """The model's reply, priced, or how the call failed, or why it was not made.

    The cost ceiling is the whole query's, so a run that has reached it is not billed for
    an answer as well. The call gets the time the answer has left and no more. A reply that
    came back unusable was billed like any other and is priced too.
    """
    services, usage = context.services, context.usage
    if usage.total_cost_usd >= services.settings.max_query_cost_usd:
        return "cost_ceiling"
    allowed_s = answer_call_s(left_s())
    if allowed_s is None:
        return "no_time"
    model = services.settings.model_answer
    rate_for(model)
    request = replace(build_request(brief, model=model), timeout_s=allowed_s)
    try:
        response = services.backend.complete(request)
    except (LlmResponseError, LlmApiError) as exc:
        if isinstance(exc, LlmResponseError):
            usage.record_failure(USAGE_LABEL, exc)
        # Never the error's text: a refusal's quotes the conversation, reviews and all.
        logger.warning("the answer's call failed: %s", type(exc).__name__)
        return exc
    usage.record(USAGE_LABEL, response)
    return response


def _at_most(limit_s: float, left_s: Callable[[], float]) -> Callable[[], float]:
    """A clock that starts now with ``limit_s``, or with what ``left_s`` says if less."""
    started = time.perf_counter()
    return lambda: min(left_s(), limit_s - (time.perf_counter() - started))


def _refuse_a_late_read(left_s: Callable[[], float]) -> None:
    """Raise once the reads' time is up, however the last of them ended.

    The database cancels a statement that outlasts it. This catches what it cannot, such
    as embedding the request taking the time instead.
    """
    if out_of_time(left_s()):
        raise RetrievalError(
            f"ranking what was found and reading its reviews passed their limit of "
            f"{ANSWER_READS_S:g} s, or the query ran out of time"
        )


def _elapsed_ms(since: float) -> float:
    return (time.perf_counter() - since) * 1000.0
