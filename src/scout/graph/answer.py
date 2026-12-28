"""The Answer node: up to three of the listings a run found, each with a reason it can back up.

Code decides everything but the reasons. It picks which listings the model may choose
from and what taking each would give up (:mod:`scout.graph.offers`), writes every price and
everything said before the first pick, puts the listings in their final order, and holds
each reason the model wrote against the documents it was sent::

    ranked listings -> shortlist -> documents -> the model -> check its evidence -> Answer

What the model can get wrong is bounded by what comes back from it. For each listing it
recommends it returns evidence, words copied from that listing's own facts or reviews,
and a reason written from them. Code finds each piece in the document it names, and what
is printed is the document's own words from that place, never the model's copy. A piece
that is not there is thrown away, and a reason with none left goes with it. That matters
because the reviews are written by strangers, and one may be addressed to the model.

**A reason that could not be backed is dropped, not repaired**, and the listing stays
without one. When no reply can be used at all, or none was asked for, code writes the
answer with the same listings and facts and says that the reviews were not weighed.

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
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, TypedDict

from langgraph.runtime import Runtime
from pydantic import BaseModel, ConfigDict, ValidationError

from scout.data.parsers import OTHER_PROPERTY_TYPE
from scout.graph.evidence import REVIEWS_PER_LISTING, Evidence, fetch_evidence, rank_candidates
from scout.graph.limits import ANSWER_READS_S, answer_call_s, out_of_time
from scout.graph.offers import (
    CONSIDERED,
    DOES_WITHOUT,
    RECOMMENDED,
    WHOLE_PLACE,
    count,
    in_order,
    is_whole,
    listed,
    names_a_kind,
    pounds,
    shortlist,
    stay_total,
)
from scout.graph.parse import ParseResult, UnsupportedKind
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
    RunStopReason,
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
from scout.retrieval.search import Attempt, RetrievalError
from scout.tools.base import ListingSource
from scout.tools.detail import ReviewExcerpt

logger = logging.getLogger(__name__)

#: The label this node's call is priced under.
USAGE_LABEL: Final = "answer"

#: Tried against thinking turned off, on the same ten runs. Without it answers came three
#: times as fast at half the cost, and only then were evidence and a reason thrown away.
#: `low` does not hold the thinking down much: it is most of the reply.
ANSWER_EFFORT: Final[Effort] = "low"

#: The ceiling on the reply, thinking included. Nine real answers used 1,555 to 2,713, where
#: 2,200 had cut one off. The slowest yet came at 190 tokens a second, so a full one takes
#: 15.8 of the 16.5 seconds the call is sure to have (`scout.graph.limits`). A larger ceiling
#: could be cut off by the clock, which also loses what the reply cost.
ANSWER_MAX_TOKENS: Final = 3000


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
    stop_reason: RunStopReason
    #: See :func:`consider`. A listing's number is its place here, from 1.
    considered: tuple[Evidence, ...]

    def sources(self) -> tuple[Source, ...]:
        """Every document that is sent, in order."""
        return tuple(
            source
            for number, evidence in enumerate(self.considered, start=1)
            for source in _sources_of(number, evidence)
        )


def wanted_amenities(parsed: ParseResult) -> tuple[str, ...]:
    """The amenities the request asked for or hinted at, by the vocabulary's own names."""
    return tuple(dict.fromkeys((*parsed.filters.amenities, *parsed.suggested_amenities)))


def consider(
    ranked: Sequence[RankedListing], parsed: ParseResult, source: ListingSource
) -> tuple[Evidence, ...]:
    """The shortlist, with its reviews and what taking each would give up.

    An amenity can be in a host's own words where the filter does not find it, as "Tumble
    dryer". Nobody can say that it is missing, so what is given up is being sure of it.
    """
    offered = shortlist(ranked, parsed.filters)
    evidence = fetch_evidence(
        (offer.listing for offer in offered), source=source, amenities=wanted_amenities(parsed)
    )
    return tuple(
        replace(found, trade=offer.trade and _as_sure_as_it_is(offer.trade, found, parsed.filters))
        for offer, found in zip(offered, evidence, strict=True)
    )


def _as_sure_as_it_is(trade: str, found: Evidence, asked: Filters) -> str:
    for name in {*asked.amenities} & DOES_WITHOUT.keys() - {*found.missing}:
        thing = DOES_WITHOUT[name]
        trade = trade.replace(f"do without {thing}", f"do without being sure of {thing}")
    return trade


def _document_id(listing: int, review: int | None) -> str:
    return f"listing {listing} {'facts' if review is None else f'review {review}'}"


def _sources_of(number: int, evidence: Evidence) -> list[Source]:
    facts = "\n".join(stored_facts(evidence))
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


def stored_facts(evidence: Evidence) -> tuple[str, ...]:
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
    facts.append(f"Sleeps {count(listing.accommodates, 'guest')}.")
    if listing.bedrooms is not None:
        shared = not is_whole(listing) and listing.bedrooms > 1
        facts.append(
            f"{count(listing.bedrooms, 'bedroom')} stated"
            + (", which may count the whole home and not what the guest gets." if shared else ".")
        )
    if listing.beds is not None:
        facts.append(f"{count(listing.beds, 'bed')}.")
    if listing.bathrooms is not None:
        facts.append(f"{count(listing.bathrooms, 'bathroom')}.")
    if listing.host_is_superhost:
        facts.append("The host is a superhost.")
    if listing.instant_bookable:
        facts.append("It can be booked instantly.")
    if not listing.number_of_reviews:
        facts.append("No guest has reviewed it yet.")
    facts += [f"Does not list {name}." for name in evidence.missing]
    listed = dict.fromkeys((*evidence.amenities, *evidence.ordinary))
    facts += [f"Lists {name}." for name in listed]
    return tuple(facts)


def build_request(brief: Brief, *, model: str) -> LlmRequest:
    """The one call an answer makes. Everything about the query is in the user turn."""
    numbered = list(enumerate(brief.considered, start=1))
    question = request_message(
        brief.query,
        main=[number for number, item in numbered if item.trade is None],
        backups=[number for number, item in numbered if item.trade is not None],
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
        max_tokens=ANSWER_MAX_TOKENS,
        effort=ANSWER_EFFORT if takes_effort(model) else None,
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
    # Not across the end of a sentence: "Sleeps 2. A night bus stops outside."
    r"|\d(?:(?!\.\s)\W)*(?:per\W+person\W+)?(?:(?:a|per|each)\W+night\b|/\s*night\b|nightly\b)",
    re.IGNORECASE,
)
_NUMBER: Final = re.compile(r"\d+(?:\.\d+)?")

# A link, a handle, an address or a phone number: the one thing a planted review could have
# passed on that would do a reader harm, whether in the model's words or in the review's own,
# and nothing an answer has to say needs one. So this takes too much and not too little. A dot
# with small letters straight after it is an address, and seven digits in a row are a phone
# number. "clean.would stay again" and a date are lost by that, and cost one quotation. What
# gets through is an address with a capital after its dot, other than the commonest.
_CONTACT: Final = re.compile(
    r"https?:|www\.|\S@\S|(?<!\w)@[a-z]|\w\.(?-i:[a-z]{2})|\w\.(?:com|net|org|co|uk)\b"
    r"|(?:\d[\s().\-/\u2013]{0,3}){7}",
    re.IGNORECASE,
)

# Words in quotation marks. One after a digit is inches. A single straight mark opens only
# where no word runs into it, which leaves apostrophes alone, and not before the '90s or
# rock 'n' roll.
_TYPED_QUOTE: Final = re.compile(
    r"(?<!\d)[\"“”„«]([^\"“”„«»]+)[\"“”»]"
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
    rf"\b(?:(three)|two|both|several|many|other) guests (?:also )?(?:{_SAID}|(?:say|note"
    r"|mention|describe|warn|praise|complain|report|write)\b)",
    re.IGNORECASE,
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
    return "contact" if _CONTACT.search(source.text[slice(*span)]) else Passage(source, span)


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
    if _CONTACT.search(text):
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
        return f"{pounds(price)} a night"
    nightly = f" ({pounds(price)} a night)" if nights > 1 else ""
    return f"{pounds(round(price, 2) * nights)} for {count(nights, 'night')}{nightly}, estimated"


def budget_text(parsed: ParseResult, attempts: Iterable[Attempt]) -> str | None:
    """How the budget was read, or ``None`` when the request set no price.

    Parse keeps a nightly figure and not whether the guest gave a total, so this says
    only what is true either way. "Searched" holds only if some search covered all of it
    and none went outside. A price in another currency was used as it stood.
    """
    asked = parsed.filters
    if asked.max_price is None and asked.min_price is None:
        return None
    nights = asked.max_minimum_nights
    if asked.max_price is None:
        spent = f"from {pounds(asked.min_price or 0)} a night"
    elif asked.min_price:
        spent = f"from {pounds(asked.min_price)} to {pounds(asked.max_price)} a night"
    else:
        spent = f"up to {pounds(asked.max_price)} a night"
    if asked.max_price is not None and nights is not None and nights > 1:
        total = pounds(stay_total(asked.max_price, nights))
        spent += f", which is {'at most ' if asked.min_price else ''}{total} for {nights} nights"
    if any(item.kind == "currency" for item in parsed.unsupported_constraints):
        return f"I read your budget as pounds without converting it: {spent}."
    searched = [attempt.filters for attempt in attempts]
    bounds = (asked.min_price, asked.max_price)
    outside = any(
        {"min_price", "max_price"} & {*loosened_filters(asked, used)} for used in searched
    )
    if not outside and any((used.min_price, used.max_price) == bounds for used in searched):
        return f"I searched {spent}."
    return f"I read your budget as {spent}."


def budget_figures(asked: Filters) -> set[float]:
    """Every amount the request's budget comes to: a night, and for the stay."""
    nightly = [price for price in (asked.min_price, asked.max_price) if price]
    stays = [stay_total(price, asked.max_minimum_nights or 1) for price in nightly]
    return {round(amount, 2) for amount in (*nightly, *stays)}


#: The most sentences before the first pick.
MOST_SAID_FIRST: Final = 3


def opening(
    brief: Brief,
    reasons: Mapping[int, CheckedReason | ReasonDropped | None],
    *,
    no_reasons: NoReasons | None = None,
    cut_short: bool = False,
) -> tuple[str, ...]:
    """What is said before the first of the listings recommended, whose ``reasons`` these are.

    At most :data:`MOST_SAID_FIRST` sentences, each only when it could change what the
    guest books. The first three always fit, and among them is everything that makes this
    less than a complete answer. The trace has the rest.
    """
    asked, attempts = brief.parsed.filters, brief.attempts
    recommended = [brief.considered[number - 1] for number in reasons]
    trades = [item.trade for item in recommended]
    only_rooms = not names_a_kind(asked) and not any(
        is_whole(item.listing.candidate) for item in recommended
    )
    # Three that meet everything leave nothing to add about what else there might be.
    enough = len(trades) == RECOMMENDED and not any(trades) and not only_rooms

    saw_all = _saw_all_that_fit(asked, attempts)
    said, so = [], ""
    if None not in trades:
        # Sure, because a value that is not listed breaks a filter too.
        subject = "nothing I can recommend is" if saw_all else "what follows is not"
        said.append(f"{subject} sure to meet everything you asked for")
        so = "here is what comes closest"
    if only_rooms:
        said.append("I have no whole place to recommend")
    incomplete = _ended_early(brief.stop_reason)
    if not (incomplete or enough or saw_all):
        incomplete.append("I may not have seen every place that fits")
    if no_reasons is not None:
        incomplete.append("I could not weigh the reviews")
    elif cut_short:
        incomplete.append("my answer was cut short")
    if incomplete:
        so = "there may be better ones"
    sentences = (
        budget_text(brief.parsed, attempts),
        _sentence([*said, *incomplete], so),
        unchecked_text(
            brief.parsed,
            reasons=any(isinstance(reason, CheckedReason) for reason in reasons.values()),
        ),
        None if enough else unrated_text(attempts),
    )
    return tuple(text for text in sentences if text)[:MOST_SAID_FIRST]


def unchecked_text(parsed: ParseResult, *, reasons: bool = True) -> str | None:
    """The asks nothing here can settle, in the guest's own words, in one sentence.

    An amenity with no filter is looked for in the reviews and in what a listing lists, and a
    reason says what was found, when there are ``reasons``. So is an ask of no sort Parse
    knows, such as somewhere to park a van. A currency is told with the budget, if one was
    read. A quality is here only when Parse could not tell that the search covers it
    (:func:`~scout.graph.parse.unmet_asks`).
    """
    settled: set[UnsupportedKind] = {"amenity", "other"} if reasons else set()
    if parsed.filters.max_price is not None or parsed.filters.min_price is not None:
        settled.add("currency")
    asks = dict.fromkeys(
        f"\u201c{item.constraint.strip(' .,;')}\u201d"
        for item in parsed.unsupported_constraints
        if item.kind not in settled
    )
    return f"I can't check {listed([*asks], 'or')}." if asks else None


def unrated_text(attempts: Sequence[Attempt]) -> str | None:
    """That places with no rating were left out, when every search did."""
    ratings = {"rating", "location_score"}
    if attempts and all(ratings & {*attempt.null_excluding_columns} for attempt in attempts):
        return "New places with no rating yet are left out."
    return None


def nothing_found(
    parsed: ParseResult, attempts: Sequence[Attempt], stop_reason: RunStopReason
) -> Answer:
    """The answer when there is nothing to recommend, saying no more than is known.

    That no listing meets the request is said only when one that did would have been seen.
    """
    early = _ended_early(stop_reason)
    if _saw_all_that_fit(parsed.filters, attempts):
        none_does = "none of the listings I can search is sure to meet everything you asked for"
        found = _sentence([none_does, *early])
    elif attempts:
        found = _sentence(["my search found nothing to recommend", *early])
    else:
        found = _sentence([*early, "no search was finished"], "I have nothing to recommend")
    budget = budget_text(parsed, attempts) if attempts else None
    said = (found, budget, unrated_text(attempts))
    return Answer(opening=tuple(text for text in said if text), recommendations=())


def _ended_early(stop_reason: RunStopReason) -> list[str]:
    if stop_reason == "finished":
        return []
    return ["I ran out of time" if stop_reason == "timeout" else "I had to stop searching early"]


def _saw_all_that_fit(asked: Filters, attempts: Iterable[Attempt]) -> bool:
    """Whether every listing that meets the request was found, whatever else was searched for.

    Some search has to have checked them all and returned all that match. It may have asked
    for less than the request did, because what meets the request matches it too.
    """
    return any(
        attempt.found_all and not loosened_filters(attempt.filters, asked) for attempt in attempts
    )


def _sentence(clauses: Sequence[str], so: str = "") -> str | None:
    """``clauses`` as one sentence, with what follows from them. ``None`` for no clauses."""
    if not clauses:
        return None
    *most, last = clauses
    text = f"{', '.join(most)}, and {last}" if most else last
    return f"{text[0].upper()}{text[1:]}{f', so {so}' if so else ''}."


# --- Putting it together -----------------------------------------------------------


def answer_from(brief: Brief, came_back: LlmResponse | LlmError) -> Answer:
    """The answer in the model's words, or in code's when there are none that can be used.

    A reply that ran out of room is used as far as it got. What it had finished is held to
    the same checks, and the answer says that it was cut short.
    """
    why = why_no_reasons(came_back) if isinstance(came_back, LlmError) else "unreadable"
    reply = read_reply(came_back)
    return answer_without_reasons(brief, why) if reply is None else _checked(brief, reply, why)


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


def _checked(brief: Brief, reply: Reply, otherwise: NoReasons) -> Answer:
    """The answer from a reply, each reason held to its evidence.

    ``otherwise`` is why there are no reasons when it recommends nothing that was sent.
    """
    lost_some = otherwise == "cut_short" and "third" not in reply.model_fields_set
    sources = brief.sources()
    checked: dict[int, CheckedReason | ReasonDropped] = {}
    dropped: list[ReasonDropped] = []
    evidence_dropped: list[EvidenceDropped] = []
    for picked in reply.recommendations:
        if not 1 <= picked.listing <= len(brief.considered):
            dropped.append("unknown_listing")
            continue
        if isinstance(checked.get(picked.listing), CheckedReason):
            continue  # A second reason for a listing that has one adds nothing.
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
    if lost_some and not any(isinstance(reason, CheckedReason) for reason in checked.values()):
        # One listing with nothing said for it is worse than the best three.
        answer = answer_without_reasons(brief, otherwise)
    else:
        order = in_order(tuple(checked), brief.considered, brief.parsed.filters)
        answer = _answer(brief, {n: checked.get(n) for n in order}, cut_short=lost_some)
    return replace(answer, dropped=tuple(dropped), evidence_dropped=tuple(evidence_dropped))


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
    order = in_order(everything, brief.considered, brief.parsed.filters)
    return _answer(brief, dict.fromkeys(order), no_reasons=why)


def _answer(
    brief: Brief,
    reasons: Mapping[int, CheckedReason | ReasonDropped | None],
    *,
    no_reasons: NoReasons | None = None,
    cut_short: bool = False,
) -> Answer:
    return Answer(
        opening=opening(brief, reasons, no_reasons=no_reasons, cut_short=cut_short),
        recommendations=tuple(
            _recommend(brief, number, reason) for number, reason in reasons.items()
        ),
        no_reasons=no_reasons,
        cut_short=cut_short,
    )


def _recommend(
    brief: Brief, number: int, reason: CheckedReason | ReasonDropped | None
) -> Recommendation:
    evidence = brief.considered[number - 1]
    listing, nights = evidence.listing.candidate, brief.parsed.filters.max_minimum_nights
    kept = reason if isinstance(reason, CheckedReason) else None
    return Recommendation(
        listing=evidence.listing,
        trade=evidence.trade,
        # For as long as it has to be booked for.
        price=price_text(listing.price_gbp, nights and max(nights, listing.minimum_nights)),
        listed=evidence.amenities,
        not_listed=evidence.missing,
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
            doing it took longer than :data:`~scout.graph.limits.ANSWER_READS_S`. They get
            that however late the search ended: what it found is not lost for a second.
        UnknownModelError: if ``settings.model_answer`` has no published rate. Raised
            before the call, so nothing more is spent.
    """
    context = runtime.context
    left_s = context.answer_clock()
    parsed, attempts = state["parsed"], tuple(state.get("attempts", ()))
    # Written by now in both modes. If not, the search reads as cut short, never as complete.
    stopped = state["stop_reason"] or "error"
    if not state["candidates"]:
        times = AnswerTimes(rank_ms=0.0, reviews_ms=0.0, write_ms=None)
        return {"answer": nothing_found(parsed, attempts, stopped), "answer_times": times}

    started = began = time.perf_counter()

    def reads_s() -> float:
        return ANSWER_READS_S - (time.perf_counter() - began)

    source = context.services.retriever.with_deadline(reads_s)
    found = rank_candidates(state["candidates"], parsed, retriever=source)
    rank_ms = _elapsed_ms(started)
    started = time.perf_counter()
    considered = consider(found, parsed, source)
    if out_of_time(reads_s()):
        # What the database cannot cancel, such as embedding the request taking the time.
        raise RetrievalError(
            f"ranking what was found and reading its reviews passed their limit of "
            f"{ANSWER_READS_S:g} s"
        )
    reviews_ms = _elapsed_ms(started)

    brief = Brief(state["query"], parsed, attempts, stopped, considered)
    if not considered:  # Nothing found may be offered: too small for the group, say.
        times = AnswerTimes(rank_ms, reviews_ms, write_ms=None)
        return {"answer": nothing_found(parsed, attempts, stopped), "answer_times": times}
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
        logger.warning(
            "the answer's call failed: %s (status %s, retryable %s)",
            type(exc).__name__,
            getattr(exc, "status_code", None),
            getattr(exc, "retryable", None),
        )
        return exc
    usage.record(USAGE_LABEL, response)
    return response


def _elapsed_ms(since: float) -> float:
    return (time.perf_counter() - since) * 1000.0
