"""One labelling session: which listings to judge, how each is shown, what an answer does.

The candidates come from exact search over the query's expected filters, so a
person judges what is really in the corpus rather than what an index happened
to return. Two things keep the judgement independent of the ranking it will
score: listings are shown in an order unrelated to their rank, and neither rank
nor distance is shown.

A listing is shown from what `get_listing` and `get_reviews` give the agent:
review text scrubbed, no description, no Airbnb id, no coordinates
(``docs/DATA.md`` § 4). Nothing here talks to a terminal or a database; the
command passes in what does.
"""

from __future__ import annotations

import hashlib
import textwrap
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Final, Literal

from scout.evaluation.labels import QueryLabels
from scout.evaluation.queries import EvalQuery
from scout.retrieval.search import Candidate
from scout.tools.detail import ListingDetail, ReviewsResult

#: Listings judged per query, nearest first by exact search. Precision is
#: reported over a method's first five, and a method that finds most of the true
#: ten nearest draws its five from these. One that reorders by something else, or
#: loosens a filter, can return others, which are judged later from its own runs.
DEFAULT_DEPTH: Final = 10

WIDTH: Final = 88

Answer = Literal["relevant", "not_relevant", "skip", "undo", "next_query", "quit"]

#: The key for each answer, and how the prompt describes it.
KEYS: Final[dict[str, tuple[Answer, str]]] = {
    "y": ("relevant", "relevant"),
    "n": ("not_relevant", "not relevant"),
    "s": ("skip", "skip"),
    "u": ("undo", "undo"),
    "x": ("next_query", "next query"),
    "q": ("quit", "quit"),
}

#: What can be answered about a listing, and once a query's last one is answered.
#: The second is a stop on purpose: without it the last answer to every query
#: would be on disk before it could be taken back.
ABOUT_A_LISTING: Final[tuple[Answer, ...]] = tuple(answer for answer, _ in KEYS.values())
AFTER_THE_LAST: Final[tuple[Answer, ...]] = ("undo", "next_query", "quit")


def judging_order(slug: str, candidates: Sequence[Candidate]) -> tuple[Candidate, ...]:
    """The candidates in an order fixed for the query and unrelated to their rank.

    Fixed, so a session resumed tomorrow carries on through the same list.
    """

    def key(candidate: Candidate) -> str:
        return hashlib.sha256(f"{slug}:{candidate.source_listing_id}".encode()).hexdigest()

    return tuple(sorted(candidates, key=key))


def judge_query(
    query: EvalQuery,
    labels: QueryLabels,
    candidates: Sequence[Candidate],
    *,
    show: Callable[[Candidate, int, int], None],
    ask: Callable[[tuple[Answer, ...]], Answer],
    save: Callable[[QueryLabels], None],
    now: Callable[[], datetime],
) -> tuple[QueryLabels, bool]:
    """Ask about every candidate not judged yet, saving after each answer.

    Every answer is recorded as a person's: a session reads keys from a terminal.
    A listing Claude has judged is not asked about, so its judgement is never
    replaced unnoticed.

    Returns the labels as they now stand, and whether to go on to the next
    query. ``ask`` is given the answers that make sense at that point. Undo
    steps back through this session's answers to this query, the last one
    included; ``show`` is given each listing's position among the ones this
    session set out to judge.
    """
    pending = [
        candidate
        for candidate in judging_order(query.slug, candidates)
        if candidate.source_listing_id not in labels.judged
    ]
    position = 0
    while pending:
        if position < len(pending):
            show(pending[position], position + 1, len(pending))
            answer = ask(ABOUT_A_LISTING)
        else:
            answer = ask(AFTER_THE_LAST)

        if answer in ("next_query", "quit"):
            return labels, answer == "next_query"
        if answer == "undo":
            position = max(0, position - 1)
            undone = labels.without(pending[position].source_listing_id)
            if undone != labels:
                labels = undone
                save(labels)
            continue
        if answer != "skip":
            listing = pending[position].source_listing_id
            labels = labels.judge(listing, relevant=answer == "relevant", by="person", at=now())
            save(labels)
        position += 1
    return labels, True


# --- What a listing looks like --------------------------------------------------


def _printable(text: str) -> str:
    """Host- and guest-written text without the characters a terminal acts on.

    `isprintable` is false for control characters and for the bidirectional
    overrides that redraw the rest of a line.
    """
    return "".join(char for char in text if char.isprintable())


def _plural(count: float, noun: str) -> str:
    return f"{count:g} {noun}{'' if count == 1 else 's'}"


def _wrapped(text: str, *, first: str = "", rest: str = "  ") -> str:
    return textwrap.fill(
        text, width=WIDTH, initial_indent=first, subsequent_indent=rest, break_on_hyphens=False
    )


def _facts(listing: ListingDetail) -> str:
    facts = [
        "no price published" if listing.price_gbp is None else f"£{listing.price_gbp:,.0f} a night",
        f"sleeps {listing.accommodates}",
        *(
            f"{noun}s unknown" if count is None else _plural(count, noun)
            for count, noun in (
                (listing.bedrooms, "bedroom"),
                (listing.beds, "bed"),
                (listing.bathrooms, "bathroom"),
            )
        ),
        f"minimum {_plural(listing.minimum_nights, 'night')}",
    ]
    return " · ".join(facts)


def _standing(listing: ListingDetail) -> str:
    if listing.rating is None:
        standing = ["no rating"]
    else:
        standing = [f"rated {listing.rating:g}"]
        for score, what in (
            (listing.location_score, "location"),
            (listing.cleanliness_score, "cleanliness"),
        ):
            if score is not None:
                standing.append(f"{what} {score:g}")
    standing.append(_plural(listing.number_of_reviews, "review"))
    if listing.host_is_superhost:
        standing.append("superhost")
    return " · ".join(standing)


def render_listing(listing: ListingDetail, reviews: ReviewsResult) -> str:
    """Everything a judge is shown about one listing. Pure."""
    lines = [
        _wrapped(_printable(listing.name)),
        _printable(f"{listing.property_type} ({listing.room_type}) in {listing.neighbourhood}"),
        _facts(listing),
        _standing(listing),
        _wrapped(_printable(", ".join(listing.amenities)) or "none listed", first="Amenities: "),
    ]
    if not reviews.reviews:
        lines.append("No review text.")
    lines += [
        _wrapped(_printable(review.text), first=f"{review.date:%b %Y}: ")
        for review in reviews.reviews
    ]
    return "\n".join(lines)
