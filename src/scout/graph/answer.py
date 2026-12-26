"""The answer: up to three of the listings a run found, each with a reason it can back up.

Code decides everything but the reasons. It picks which listings the model may choose
from, writes every price, puts the listings in their final order, and holds each reason
the model wrote against the documents it was sent::

    ranked listings -> shortlist -> documents -> the model -> check each line -> Answer

What the model can get wrong is bounded by what comes back from it. Its reply is read as
one line for each listing, and a line can only name a listing that was sent. A line is
thrown away unless it cites that listing's own facts or reviews, and the quotations are
the API's copies of the reviews, never words the model typed. That matters because the
reviews are written by strangers, and one of them may be addressed to the model.

**A reason that could not be backed is dropped, not repaired**, and the listing stays
without one. When no reply can be used at all, or none was asked for, code writes the
answer with the same listings and facts and says why the reasons are missing.

**The model is not sent what it must not repeat.** Prices, ratings, review counts and
minimum stays are printed by code, so they are not among the facts. Titles are not
either: they are the host's advertising, and text a host could use to steer it. Listings
go by number, so no id leaves the process.

Everything here is pure: no database, no model, no clock.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from scout.data.parsers import OTHER_PROPERTY_TYPE
from scout.graph.evidence import Evidence
from scout.graph.parse import ROOM_TYPE_OF_HOME, ParseResult
from scout.graph.prompts.answer import SYSTEM_PROMPT, request_message
from scout.graph.state import (
    Answer,
    GuestQuote,
    NoReasons,
    ReasonDropped,
    Recommendation,
    loosened_filters,
)
from scout.llm.backend import (
    Citation,
    ContentBlock,
    DocumentBlock,
    Effort,
    LlmRequest,
    LlmResponse,
    Message,
    TextBlock,
    takes_effort,
)
from scout.retrieval.filters import Filters
from scout.retrieval.ranking import RankedListing
from scout.retrieval.search import Attempt, Candidate
from scout.tools.detail import ReviewExcerpt

#: The most listings the model may choose from, and the most it may recommend. Eight
#: with three reviews each is a few thousand tokens, which costs under a tenth of a cent.
CONSIDERED: Final = 8
RECOMMENDED: Final = 3

#: Of those considered, how many are whole places that meet the request, when that many
#: were found and the guest named no kind of place. A search by distance can fill the
#: list with rooms, and then there would be no whole place to put first.
WHOLE_PLACES_CONSIDERED: Final = 3

#: The room type of a place the guest has to themselves, as the source data spells it.
WHOLE_PLACE: Final = ROOM_TYPE_OF_HOME["flat_or_house"]

#: At `low`, Haiku 5.5 is documented as more likely to write its reasoning into the
#: reply. A constant, because the budget below is reasoned for it.
ANSWER_EFFORT: Final[Effort] = "medium"

#: The ceiling on the reply, thinking included. Three lines are about 200 tokens and the
#: rest is room to think. At the 200 tokens a second seen so far, all of it takes about
#: ten seconds, which fits the time an answer has. A larger one could be cut off by the
#: clock, which loses the reply and what it cost.
ANSWER_MAX_TOKENS: Final = 2048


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
    order = sorted(
        dict.fromkeys(picked[:RECOMMENDED]), key=lambda n: not considered[n - 1].meets_request
    )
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

    #: The listing's number, from 1, which is all the model knows it by.
    listing: int
    document: DocumentBlock
    #: The review it holds. ``None`` for a listing's facts.
    review: ReviewExcerpt | None


@dataclass(frozen=True)
class Brief:
    """Everything an answer is written from: the request, the run, and what may be cited."""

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
        """Every document that is sent, in order, so a citation's index finds its own."""
        return tuple(
            source
            for number, evidence in enumerate(self.considered, start=1)
            for source in _sources_of(number, evidence, wanted_amenities(self.parsed))
        )


def wanted_amenities(parsed: ParseResult) -> tuple[str, ...]:
    """The amenities the request asked for or hinted at, by the vocabulary's own names."""
    return tuple(dict.fromkeys((*parsed.filters.amenities, *parsed.suggested_amenities)))


def _sources_of(number: int, evidence: Evidence, wanted: Sequence[str]) -> list[Source]:
    about = f"Listing {number}"
    facts = DocumentBlock(title=f"{about}: facts", content=stored_facts(evidence, wanted))
    return [
        Source(listing=number, document=facts, review=None),
        *(
            Source(
                listing=number,
                document=DocumentBlock(
                    title=f"{about}: guest review {position}, {review.date:%B %Y}",
                    content=review.text,
                ),
                review=review,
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
    nothing the host wrote. A value the source does not publish is left out. A room's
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
    facts += [
        f"{'Listed' if name in evidence.amenities else 'Not listed'} among its amenities: {name}."
        for name in wanted
    ]
    return tuple(facts)


def _count(number: float, noun: str) -> str:
    return f"{number:g} {noun}{'' if number == 1 else 's'}"


def build_request(brief: Brief, *, model: str) -> LlmRequest:
    """The one call an answer makes. Everything about the query is in the user turn."""
    listings = brief.listings
    meeting = [n for n, listing in enumerate(listings, start=1) if listing.meets_request]
    question = request_message(
        brief.query,
        listings=len(listings),
        meeting=meeting,
        first=may_come_first(listings, brief.parsed.filters),
    )
    documents = (source.document for source in brief.sources())
    return LlmRequest(
        model=model,
        system=SYSTEM_PROMPT,
        messages=(Message(role="user", content=(*documents, TextBlock(question))),),
        max_tokens=ANSWER_MAX_TOKENS,
        effort=ANSWER_EFFORT if takes_effort(model) else None,
    )


# --- Reading the reply -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ReplyLine:
    """One line of the reply: the number it names, what it says, and what it cites."""

    listing: int
    text: str
    citations: tuple[Citation, ...]


# "2: reason", with the decoration a model adds to a list allowed for.
_NUMBERED_LINE: Final = re.compile(
    r"[\s*_#•-]*(?:listing\s+)?(?P<listing>\d{1,3})[\s*_]*:[\s*_]*(?P<text>.*?)[\s*_]*",
    re.IGNORECASE | re.DOTALL,
)


def read_reply(content: Iterable[ContentBlock]) -> tuple[ReplyLine, ...]:
    """The reply's lines that name a listing, in order. Any other line is passed over.

    A cited reply comes in blocks that break in the middle of lines, so the blocks are
    joined with nothing between them. Each one's citations go to every line whose reason
    holds some of its words. A block that only ends with the next line's number says
    nothing about the next listing.
    """
    lines: list[list[tuple[str, tuple[Citation, ...]]]] = [[]]
    for block in content:
        if not isinstance(block, TextBlock):
            continue
        for position, piece in enumerate(block.text.split("\n")):
            if position:
                lines.append([])
            lines[-1].append((piece, block.citations))
    return tuple(line for pieces in lines if (line := _read_line(pieces)) is not None)


def _read_line(pieces: Sequence[tuple[str, tuple[Citation, ...]]]) -> ReplyLine | None:
    whole = "".join(piece for piece, _ in pieces)
    match = _NUMBERED_LINE.fullmatch(whole)
    if match is None:
        return None
    start, end = match.span("text")
    cited: list[Citation] = []
    at = 0
    for piece, citations in pieces:
        if whole[max(at, start) : min(at + len(piece), end)].strip():
            cited += citations
        at += len(piece)
    return ReplyLine(
        listing=int(match["listing"]),
        text=" ".join(match["text"].split()),
        citations=tuple(dict.fromkeys(cited)),
    )


@dataclass(frozen=True, slots=True)
class CheckedReason:
    """A reason that may be shown, with what it rests on."""

    text: str
    quotes: tuple[GuestQuote, ...]
    facts: tuple[str, ...]


# An amount of money, with a sign or in words.
_PRICE: Final = re.compile(
    r"\d\s*(?:pounds?|quid|gbp|euros?|eur|dollars?|usd)\b|\b(?:gbp|eur|usd)\s*\d", re.IGNORECASE
)
# A link, an address or a phone number. Nothing an answer has to say needs one, and it is
# the one thing a planted review could have passed on that would do a reader harm, whether
# in the model's words or in the review's own.
_CONTACT: Final = re.compile(
    r"https?:|www\.|\S@\S|(?:\d[\s().-]?){10}"
    r"|\w\.(?:com|co|org|net|info|io|ly|app|link|site|shop|biz|uk|eu)\b",
    re.IGNORECASE,
)
_TYPED_QUOTE: Final = re.compile(r"[\"“”]([^\"“”]+)[\"“”]|\u2018(.+?)\u2019(?!\w)")


def check_line(
    line: ReplyLine, sources: Sequence[Source], *, query: str
) -> CheckedReason | ReasonDropped:
    """The line's reason with what backs it, or why it may not be shown.

    What this cannot check is whether the passage supports the claim. It shows the
    passage instead, so that the reader can.
    """
    if not line.citations:  # Nor has a line with no words, since a citation needs some.
        return "uncited"
    if _PRICE.search(line.text) or any(unicodedata.category(c) == "Sc" for c in line.text):
        return "price"
    if _CONTACT.search(line.text):
        return "contact"
    quotes: list[GuestQuote] = []
    facts: list[str] = []
    for citation in line.citations:
        if not 0 <= citation.document < len(sources):
            return "not_in_the_source"
        source = sources[citation.document]
        if source.listing != line.listing:
            return "another_listing"
        content = source.document.content
        if source.review is None:
            pieces = content[citation.start : citation.end] if citation.start >= 0 else ()
            if not pieces:
                return "not_in_the_source"
            facts += pieces
        else:
            passage = citation.quote.strip()
            if not passage or passage not in content:
                return "not_in_the_source"
            if _CONTACT.search(passage):
                return "contact"
            quotes.append(GuestQuote(text=passage, written=source.review.date))
    if not _quotes_only_what_was_sent(line, sources, query):
        return "not_in_the_source"
    return CheckedReason(
        text=line.text, quotes=tuple(dict.fromkeys(quotes)), facts=tuple(dict.fromkeys(facts))
    )


def _quotes_only_what_was_sent(line: ReplyLine, sources: Sequence[Source], query: str) -> bool:
    """Whether words the model put in quotation marks are the guest's or the listing's own.

    It is told not to quote at all. If it does, the marks say somebody else wrote it.
    """
    sent = [query]
    for source in sources:
        if source.listing == line.listing:
            content = source.document.content
            sent += [content] if isinstance(content, str) else content
    haystack = _plain("\n".join(sent))
    typed = (match[1] or match[2] for match in _TYPED_QUOTE.finditer(line.text))
    return all(_plain(words).strip(" .,;:!?…") in haystack for words in typed)


def _plain(text: str) -> str:
    """``text`` without what copying it may change: case, spacing and curly apostrophes."""
    return " ".join(text.casefold().replace("\u2019", "'").split())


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
    only what is true either way. "Searched" holds only while every search kept to it.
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
        total = _total_of_a_rounded_price(asked.max_price, nights)
        spent += f", which is {'at most ' if asked.min_price else ''}{total} for {nights} nights"
    if any({"min_price", "max_price"} & {*loosened_filters(asked, a.filters)} for a in attempts):
        return f"I read your budget as {spent}. Some searches went outside it."
    return f"I searched {spent}."


def _total_of_a_rounded_price(nightly: float, nights: int) -> str:
    """The nights' total, as the whole pounds it was divided from when it nearly is one.

    "£500 for 3 nights" reaches the filters as 166.67, which three times over is £500.01.
    """
    total = nightly * nights
    if abs(total - round(total)) <= 0.01 * nights:
        total = round(total)
    return _pounds(total)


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


def answer_from(brief: Brief, response: LlmResponse) -> Answer:
    """The answer in the model's words, or in code's when its reply cannot be used."""
    if not response.finished:
        return answer_without_reasons(brief, "cut_short")
    checked: dict[int, CheckedReason | ReasonDropped] = {}
    dropped: list[ReasonDropped] = []
    sources = brief.sources()
    for line in read_reply(response.content):
        if not 1 <= line.listing <= len(brief.considered):
            dropped.append("unknown_listing")
        elif line.listing not in checked:  # A second line about one listing adds nothing.
            reason = check_line(line, sources, query=brief.query)
            checked[line.listing] = reason
            if not isinstance(reason, CheckedReason):
                dropped.append(reason)
    if not checked:
        return answer_without_reasons(brief, "unreadable")
    order = in_order(tuple(checked), brief.listings, brief.parsed.filters)
    return _answer(brief, {n: checked.get(n) for n in order}, dropped=tuple(dropped))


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
    dropped: tuple[ReasonDropped, ...] = (),
) -> Answer:
    asked = brief.parsed.filters
    budget = budget_text(asked, brief.attempts)
    meeting = meeting_text(brief.found)
    recommended = [brief.listings[number - 1] for number in reasons]
    return Answer(
        opening=(
            *([budget] if budget else []),
            found_text(brief.found, recommended, asked),
            *([meeting] if meeting else []),
        ),
        recommendations=tuple(
            _recommend(brief.considered[number - 1], reason, asked)
            for number, reason in reasons.items()
        ),
        no_reasons=no_reasons,
        dropped=dropped,
    )


def _recommend(
    evidence: Evidence, reason: CheckedReason | ReasonDropped | None, asked: Filters
) -> Recommendation:
    kept = reason if isinstance(reason, CheckedReason) else None
    return Recommendation(
        listing=evidence.listing,
        price=price_text(evidence.listing.candidate.price_gbp, asked.max_minimum_nights),
        reason=None if kept is None else kept.text,
        quotes=() if kept is None else kept.quotes,
        facts=() if kept is None else kept.facts,
        dropped=None if isinstance(reason, CheckedReason) else reason,
        has_reviews=bool(evidence.reviews),
    )
