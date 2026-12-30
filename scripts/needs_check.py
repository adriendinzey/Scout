"""Are places looked for by what a guest needs better ones? It calls no model and costs nothing.

It answers one question before anything is built: if Scout understood perfectly what a guest
needs, would the places it chooses from be better? The needs are written by hand, in a TOML file,
before anything is searched for. Run it as a module from the repository root, against a database
`scout data index` built. It needs the `embed` extra (`uv sync --extra embed`).

    uv run python -m scripts.needs_check search requests.toml --out <folder>
    uv run python -m scripts.needs_check score <folder>

**`search`** works out two shortlists of eight for each request.

- *Today's* is what the fixed path finds, through the real graph. The parse is the file's, and
  the answer's model is a stand-in that declines, so code writes the answer. The agent is not
  covered: what it would search for cannot be known without paying for it.
- *With needs* adds one search: the request's filters in full and everything the needs look for,
  ranked by the request's phrase and the needs' together. If nothing matches, the least important
  wish is dropped and it searches again. It returns no more than the fixed path's searches do, so
  that what differs is what was looked for and not how deep it went.

  **Today's eight are the start.** A place *fits* when it meets the request, has everything looked
  for, and no guest of it is heard to complain. When `ENOUGH` of the eight fit, all eight stay.
  Otherwise places the extra search found make up the number, each in place of one that has less
  of what was looked for, or no more and a complaint. None comes in that guests complain of. The
  eight are then put in the order of what they have.

A complaint is one of a list of plain words in the reviews the database holds, such as "dirty" and
"did not work", or a poor rating. It is a crude test, and reads English only. That is enough for
what rests on it: a false alarm keeps out one new place, or lets one that has as much of what was
looked for take the place of one of today's.

It writes a sheet for each request with the listings of both, shuffled and lettered, to be read
and graded without knowing which shortlist each is from, and a key, not to be opened until then.
**The sheets hold listing titles and reviews**, so they go under `data/` or outside the repository.

**`score`** reads `grades.json`: for each request, by number, each letter's grade and why. A
listing is graded for this guest, on what its facts and its guests say. A host's own praise is
not evidence.

    3  I would gladly recommend it. It meets the request, the main need is shown to be met, and
       nothing read speaks against the trip.
    2  It would do. The main need is likely and not shown, or a lesser one is not met.
    1  Poor. The main need is shown not to be met, or something read speaks against the trip.
    0  It should not be offered: it breaks the request badly, or could not work for them.

An answer recommends three at most, so a shortlist is worth its best three grades added up.

- *worse*: the best three add up to less, or the mean of the eight falls by `LOSS` or more.
- *clearly better*: otherwise, and the best three gain `CLEAR_GAIN` or more.
- *a little better*: otherwise, and the best three gain anything, or the mean gains `SLIGHT_GAIN`.
- *the same*: the rest.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import string
import sys
import tomllib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean
from typing import Any, Final

import psycopg
from scripts.answer_check import CheckError, folder_for, say

from scout.config import get_settings
from scout.data.document import review_display_text
from scout.graph.build import open_services, run_query
from scout.graph.evidence import rank_candidates
from scout.graph.offers import (
    CONSIDERED,
    RECOMMENDED,
    STATED,
    TERRIBLE_REVIEWS,
    WHOLE_PLACES_CONSIDERED,
    Offer,
    is_whole,
    names_a_kind,
    offers,
    shortlist,
)
from scout.graph.parse import Grounding
from scout.graph.prompts.answer import SYSTEM_PROMPT as ANSWER_PROMPT
from scout.graph.state import RunResult, Services
from scout.llm.backend import LlmRequest
from scout.llm.fake_backend import FakeBackend, FakeTurn, json_turn, refusal_turn
from scout.retrieval.filters import Filters
from scout.retrieval.ranking import RankedListing
from scout.retrieval.search import Candidate, Retriever, SearchResult
from scout.retrieval.vocabulary import NamedFilters, resolve_names
from scout.tools.detail import fetch_listing
from scout.tools.search import MAX_SEARCH_LIMIT

#: How many of the eight should fit what the guest needs. Half: enough to fill all three
#: recommendations with a choice left over, and a wrong guess still leaves today's best.
ENOUGH: Final = 4

#: See the module docstring.
CLEAR_GAIN: Final = 2
SLIGHT_GAIN: Final = 0.5
LOSS: Final = 0.25

#: Whether a listing has what was looked for. Not stated is not no.
YES, NOT_STATED, NO = 2, 1, 0

#: What guests say of a listing, as far as it can be told without a model.
NO_COMPLAINT, NO_REVIEWS, COMPLAINT = 2, 1, 0

#: Rated under this by at least `TERRIBLE_REVIEWS` guests counts as a complaint. One in forty of
#: London's listings with that many is.
POOR_RATING: Final = 4.0

#: What guests write of a stay that went badly. Of London's listings with five reviews or more, it
#: finds one in 69% of those rated under 4.0, 21% of those at 4.6 to 4.8, and 5% from 4.9 up.
COMPLAINTS: Final = re.compile(
    r"\b(?:"
    r"dirty|filthy|unclean|grubby|grimy|stained(?! glass)|mou?ldy?|cockroach(?:es)?|bed ?bugs?"
    r"|mice|rats?|smelly|stank|stinks?|stinky|broken|faulty|out of order|leak(?:s|ing|ed)?"
    r"|no hot water|(?:did|does|do)(?: not|n'?t) work|(?:not|n'?t) working"
    r"|noisy|(?:very|so|too|extremely|really) loud|(?:could|can)(?: ?not|n'?t) sleep"
    r"|kept (?:us|me) (?:up|awake)|not as (?:advertised|described|pictured|shown)|misleading"
    r"|nothing like the (?:photos|pictures)|uncomfortable|horrible|terrible|awful|disgusting"
    r"|worst|disappoint(?:ed|ing|ment)|unsafe|rude|scam|run[- ]?down|refund"
    r"|(?:not|n'?t) (?:very |so |that |really )?clean"
    r"|(?:would|do|wo)(?: not|n'?t) recommend"
    r")\b",
    re.IGNORECASE,
)

#: A word up to three before a complaint, in the same clause, that turns it round: "never dirty".
TURNED_ROUND: Final = re.compile(
    r"(?:\b(?:no|not|never|without|nor|nothing|hardly|zero)\b|n'?t\b)(?:\W+\w+){0,3}\W*$",
    re.IGNORECASE,
)


# --- What is asked ----------------------------------------------------------------------


@dataclass(frozen=True)
class Need:
    need: str
    because: str
    phrase: str
    #: The one thing in the data that shows it. ``None`` when nothing does.
    look_for: Filters | None


@dataclass(frozen=True)
class Request:
    text: str
    trip: str
    #: What Parse would have replied.
    parse: Mapping[str, Any]
    #: The most important first.
    needs: tuple[Need, ...]

    @property
    def wishes(self) -> tuple[Filters, ...]:
        return tuple(need.look_for for need in self.needs if need.look_for is not None)

    @property
    def phrase(self) -> str:
        """What the extra search ranks by: the request's phrase, and then each need's."""
        return "; ".join([self.parse["semantic_query"], *(need.phrase for need in self.needs)])


def requests_in(path: Path, grounding: Grounding) -> list[Request]:
    """The file's requests, refusing a need whose reason is not in the request's own words."""
    with path.open("rb") as file:
        written = tomllib.load(file)["request"]
    return [_request(entry, grounding) for entry in written]


def _request(entry: Mapping[str, Any], grounding: Grounding) -> Request:
    needs = []
    for need in entry["needs"]:
        if need["because"] not in entry["text"]:
            raise CheckError(f"{need['because']!r} is not in the request {entry['text']!r}")
        wish = None
        if "look_for" in need:
            named = resolve_names(NamedFilters.model_validate(need["look_for"]), grounding)
            if named.unknown or named.filters.is_empty():
                raise CheckError(f"nothing in the data is called {need['look_for']}")
            wish = named.filters
        needs.append(Need(need["need"], need["because"], need["phrase"], wish))
    parse = {
        **entry["filters"],
        "semantic_query": entry["semantic_query"],
        "unsupported_constraints": [],
    }
    return Request(entry["text"], entry["trip"], parse, tuple(needs))


# --- The search and the shortlist ----------------------------------------------------------


def with_wishes(asked: Filters, wishes: Sequence[Filters]) -> Filters:
    """The request's filters, each held at least as strictly, and what the needs look for."""
    held = asked.model_dump()
    for wish in wishes:
        for name, wanted in wish.model_dump(exclude_defaults=True).items():
            if name == "amenities":
                held[name] = (*held[name], *wanted)
            else:
                held[name] = max(held[name] or 0, wanted)
    return Filters.model_validate(held)


def extra_search(
    request: Request, asked: Filters, retriever: Retriever
) -> tuple[SearchResult, tuple[Filters, ...]]:
    """The one search the needs add, and the wishes it was made with."""
    wishes = request.wishes
    while True:
        found = retriever.search(with_wishes(asked, wishes), request.phrase, limit=MAX_SEARCH_LIMIT)
        if found.candidates or not wishes:
            return found, wishes
        wishes = wishes[:-1]


def has_it(listing: Candidate, wish: Filters, missed: Sequence[str]) -> int:
    """Whether ``listing`` has what ``wish`` looks for, given what of it the listing breaks.

    A room's bedroom count is often the whole home's, so for a room it settles nothing.
    """
    if not missed:
        return NOT_STATED if wish.min_bedrooms and not is_whole(listing) else YES
    fields = [STATED[name][0] for name in missed if name in STATED]
    return NOT_STATED if any(getattr(listing, field) is None for field in fields) else NO


def complains(review: str) -> bool:
    """Whether a guest says that something was wrong. See :data:`COMPLAINTS`."""
    review = review.replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")
    return any(
        not TURNED_ROUND.search(re.split(r"[.!?;,\n]", review[: found.start()])[-1])
        for found in COMPLAINTS.finditer(review)
    )


def heard_from_guests(listing: Candidate, reviews: Sequence[str]) -> int:
    rated_poorly = (
        listing.rating is not None
        and listing.rating < POOR_RATING
        and listing.number_of_reviews >= TERRIBLE_REVIEWS
    )
    if rated_poorly or any(map(complains, reviews)):
        return COMPLAINT
    return NO_COMPLAINT if reviews else NO_REVIEWS


def shortlist_for(
    today: Sequence[Offer],
    ranked: Sequence[RankedListing],
    asked: Filters,
    has: Mapping[int, Sequence[int]],
    guests: Mapping[int, int],
    by_need: Sequence[int],
) -> tuple[Offer, ...]:
    """``today``, made up to :data:`ENOUGH` places that fit the needs. See the module docstring.

    ``ranked`` is everything found, by the extra search too. ``has`` is what each listing has of
    each wish, ``guests`` what guests say of it, and ``by_need`` the ids as they rank against the
    needs' own words. Only a main pick comes in, unless there is none, so a need never puts a
    place that breaks the request ahead of one that does not.
    """
    place = {listing_id: position for position, listing_id in enumerate(by_need)}
    offered = offers(ranked, asked)
    any_main = any(offer.trade is None for offer in offered)

    def standing(offer: Offer) -> tuple[tuple[int, ...], bool]:
        listing_id = _id(offer)
        return tuple(has[listing_id]), guests[listing_id] != COMPLAINT

    def for_the_needs(offer: Offer) -> tuple[list[int], int, int]:
        listing_id = _id(offer)
        return [-each for each in has[listing_id]], -guests[listing_id], place[listing_id]

    def could_help(offer: Offer) -> bool:
        wanted, unfaulted = standing(offer)
        return unfaulted and YES in wanted and (offer.trade is None or not any_main)

    def fits(offer: Offer) -> bool:
        return could_help(offer) and set(has[_id(offer)]) == {YES}

    def in_order(chosen: Sequence[Offer]) -> tuple[Offer, ...]:
        first = sorted(filter(could_help, chosen), key=for_the_needs)
        return (*first, *(offer for offer in chosen if offer not in first))

    already = {_id(offer) for offer in today}
    # Read again beside what the extra search found: a whole place that meets the request makes
    # a backup of a room that was a main pick without it.
    chosen = [offer for offer in offered if _id(offer) in already]
    short = ENOUGH - sum(map(fits, chosen))
    new = [offer for offer in offered if could_help(offer) and _id(offer) not in already]
    came_in = 0
    for offer in sorted(new, key=for_the_needs):
        if came_in >= short:
            break
        if len(chosen) >= CONSIDERED:
            gives_way = [
                other
                for other in chosen
                if standing(other) < standing(offer)
                and _whole_places_left(chosen, other, offer, asked)
            ]
            if not gives_way:
                continue
            # The last ranked of those with the least of what was looked for.
            chosen.remove(min(reversed(gives_way), key=standing))
        chosen.append(offer)
        came_in += 1
    if not came_in:
        return in_order(today)
    rank = {_id(offer): position for position, offer in enumerate(offered)}
    return in_order(sorted(chosen, key=lambda offer: rank[_id(offer)]))


def _whole_places_left(
    chosen: Sequence[Offer], leaves: Offer, comes: Offer, asked: Filters
) -> bool:
    """Whether whole places still have their share of the eight after the exchange."""
    if names_a_kind(asked) or is_whole(comes.listing.candidate):
        return True
    if not is_whole(leaves.listing.candidate):
        return True
    whole = sum(is_whole(offer.listing.candidate) for offer in chosen)
    return whole > WHOLE_PLACES_CONSIDERED


def _id(offer: Offer) -> int:
    return offer.listing.candidate.id


def shown_first(considered: Sequence[Offer]) -> list[int]:
    """The three an answer that code writes would show: main picks, then backups, in order."""
    in_turn = sorted(considered, key=lambda offer: offer.trade is not None)
    return [_id(offer) for offer in in_turn[:RECOMMENDED]]


# --- Running it ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Compared:
    """Both shortlists for one request."""

    today: tuple[Offer, ...]
    with_needs: tuple[Offer, ...]
    run: RunResult
    extra: SearchResult
    #: The wishes the extra search was made with.
    looked_for: tuple[Filters, ...]
    #: What each listing on either shortlist has of each of the request's wishes.
    has: Mapping[int, tuple[int, ...]]
    #: What guests say of each.
    guests: Mapping[int, int]

    @property
    def listings(self) -> dict[int, RankedListing]:
        both = (*self.today, *self.with_needs)
        return {_id(offer): offer.listing for offer in both}


def compare(request: Request, services: Services) -> Compared:
    def reply(asked_for: LlmRequest) -> FakeTurn:
        return refusal_turn() if asked_for.system == ANSWER_PROMPT else json_turn(request.parse)

    retriever = services.retriever
    if not isinstance(retriever, Retriever):  # pragma: no cover - open_services' contract
        raise TypeError(type(retriever).__name__)
    run = run_query(request.text, replace(services, backend=FakeBackend(router=reply)))
    asked = run.parsed.filters
    today = shortlist(rank_candidates(run.candidates, run.parsed, retriever=retriever), asked)

    extra, looked_for = extra_search(request, asked, retriever)
    found = {item.id: item for item in (*run.candidates, *extra.candidates)}
    ranked = rank_candidates(found.values(), run.parsed, retriever=retriever)
    in_needs_words = replace(run.parsed, semantic_query=request.phrase)
    by_need = rank_candidates(found.values(), in_needs_words, retriever=retriever)
    each_wish = [retriever.measure(list(found), wish, request.phrase) for wish in request.wishes]
    has = {
        listing_id: tuple(
            has_it(listing, wish, measured[listing_id].missed)
            for wish, measured in zip(request.wishes, each_wish, strict=True)
        )
        for listing_id, listing in found.items()
    }
    reviews = _reviews_of(found, retriever)
    guests = {each: heard_from_guests(listing, reviews[each]) for each, listing in found.items()}
    needs_order = [item.candidate.id for item in by_need]
    with_needs = shortlist_for(today, ranked, asked, has, guests, needs_order)
    return Compared(today, with_needs, run, extra, looked_for, has, guests)


def _reviews_of(listings: Iterable[int], retriever: Retriever) -> Mapping[int, list[str]]:
    reviews: defaultdict[int, list[str]] = defaultdict(list)
    with retriever.read_transaction() as conn:
        for listing_id, comments in conn.execute(
            "SELECT listing_id, comments FROM reviews WHERE listing_id = ANY(%s)", (list(listings),)
        ):
            reviews[listing_id].append(comments)
    return reviews


def sheet(request: Request, lettered: Mapping[str, RankedListing], retriever: Retriever) -> str:
    """Everything there is to read about each listing, and not which shortlist it is from."""
    needs = [f"  {n}. {need.need} ({need.because!r})" for n, need in enumerate(request.needs, 1)]
    head = [f"REQUEST: {request.text}", f"TRIP: {request.trip}", "NEEDS:", *needs]
    return "\n".join([*head, *(_entry(*item, retriever) for item in lettered.items())]) + "\n"


def _entry(letter: str, item: RankedListing, retriever: Retriever) -> str:
    listing = item.candidate
    detail = fetch_listing(listing.id, retriever)
    with retriever.read_transaction() as conn:
        (described,) = conn.execute(
            "SELECT description FROM listings WHERE id = %s", (listing.id,)
        ).fetchone() or (None,)
        reviews = conn.execute(
            "SELECT date, comments FROM reviews WHERE listing_id = %s ORDER BY date DESC, id DESC",
            (listing.id,),
        ).fetchall()
    if detail is None:
        raise CheckError("a listing that was found is gone; the data was reloaded")
    return "\n".join(
        [
            f"\n=== {letter} === {listing.name}",
            f"{listing.room_type} | {listing.property_type} | {listing.neighbourhood} | "
            f"£{listing.price_gbp} | sleeps {listing.accommodates} | bedrooms {listing.bedrooms} | "
            f"beds {listing.beds} | baths {listing.bathrooms} | min nights "
            f"{listing.minimum_nights} | {listing.rating} from {listing.number_of_reviews}",
            f"breaks: {', '.join(item.missed) or 'nothing'}",
            f"HOST: {review_display_text(described or '')}",
            f"AMENITIES: {', '.join(detail.amenities)}",
            *(f"GUEST {written}: {review_display_text(text)}" for written, text in reviews),
        ]
    )


def search(requests_file: Path, out: Path) -> None:
    settings = get_settings().model_copy(update={"mode": "fixed"})
    if settings.llm_backend != "fake":
        raise CheckError("this calls no model; unset SCOUT_LLM_BACKEND")
    out = folder_for(out)
    key: dict[str, Any] = {}
    with open_services(settings, FakeBackend()) as services:
        requests = requests_in(requests_file, services.grounding)
        for number, request in enumerate(requests, start=1):
            compared = compare(request, services)
            ids = sorted(compared.listings)
            random.Random(number).shuffle(ids)  # noqa: S311 - an order, not a secret
            letters = dict(zip(string.ascii_uppercase, ids, strict=False))
            lettered = {letter: compared.listings[each] for letter, each in letters.items()}
            assert isinstance(services.retriever, Retriever)  # noqa: S101 - compare() checked
            text = sheet(request, lettered, services.retriever)
            (out / f"{number:02}.txt").write_text(text, encoding="utf-8")
            key[str(number)] = _key(request, compared, letters)
            say(f"{number}: {len(ids)} listings to read")
    (out / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    say(f"Grade them in {out / 'grades.json'} before opening key.json")


def _key(request: Request, compared: Compared, letters: Mapping[str, int]) -> dict[str, Any]:
    named = {listing_id: letter for letter, listing_id in letters.items()}

    def lettered(offered: Sequence[Offer]) -> dict[str, list[str]]:
        return {
            "eight": [named[_id(offer)] for offer in offered],
            "backups": [named[_id(offer)] for offer in offered if offer.trade is not None],
            "first": [named[listing_id] for listing_id in shown_first(offered)],
        }

    return {
        "text": request.text,
        "wishes": [wish.model_dump(exclude_defaults=True) for wish in request.wishes],
        "ids": dict(letters),
        "has": {letter: compared.has[listing_id] for letter, listing_id in letters.items()},
        "guests": {letter: compared.guests[listing_id] for letter, listing_id in letters.items()},
        "today": lettered(compared.today),
        "with_needs": lettered(compared.with_needs),
        "searches_today": len(compared.run.attempts),
        "loosened_today": list(compared.run.unmet_filters),
        "wishes_dropped": len(request.wishes) - len(compared.looked_for),
        "extra_found": compared.extra.attempt.rows,
        "extra_found_all": compared.extra.attempt.found_all,
        "extra_ms": round(compared.extra.attempt.latency_ms, 1),
    }


# --- Scoring it --------------------------------------------------------------------------------


def best_three(grades: Sequence[int]) -> int:
    return sum(sorted(grades, reverse=True)[:RECOMMENDED])


def verdict(before: Sequence[int], after: Sequence[int]) -> str:
    """See the module docstring."""
    gain = best_three(after) - best_three(before)
    change = mean(after) - mean(before)
    if gain < 0 or change <= -LOSS:
        return "worse"
    if gain >= CLEAR_GAIN:
        return "clearly better"
    return "a little better" if gain > 0 or change >= SLIGHT_GAIN else "the same"


def score(folder: Path) -> None:
    key, graded = (
        json.loads((folder / name).read_text(encoding="utf-8"))
        for name in ("key.json", "grades.json")
    )
    verdicts: Counter[str] = Counter()
    for number, entry in key.items():
        grades = graded[number]
        if grades.keys() != entry["ids"].keys():
            raise CheckError(f"request {number}: every letter needs a grade, and only those")
        before, after = entry["today"], entry["with_needs"]
        old, new = ([grades[letter][0] for letter in one["eight"]] for one in (before, after))
        result = verdict(old, new)
        verdicts[result] += 1
        first = [sum(grades[letter][0] for letter in one["first"]) for one in (before, after)]
        say(f"\n{number}. {entry['text']}\n   {result.upper()}")
        say(
            f"   best three {best_three(old)} -> {best_three(new)}, "
            f"first three shown {first[0]} -> {first[1]}, mean {mean(old):.2f} -> {mean(new):.2f}, "
            f"graded 3: {old.count(3)} -> {new.count(3)}"
        )
        for position, wish in enumerate(entry["wishes"]):
            counts = [
                Counter(entry["has"][letter][position] for letter in one["eight"])
                for one in (before, after)
            ]
            told = " -> ".join(
                f"{c[YES]} have it, {c[NO]} do not, {c[NOT_STATED]} not stated" for c in counts
            )
            say(f"   {wish}: {told}")
        say(
            f"   extra search: {entry['extra_found']} found, {entry['wishes_dropped']} wishes "
            f"dropped, {entry['extra_ms']} ms; today: {entry['searches_today']} searches, loosened "
            f"{entry['loosened_today'] or 'nothing'}"
        )
        for title, one, other in (("lost", before, after), ("gained", after, before)):
            for letter in one["eight"]:
                if letter not in other["eight"]:
                    say(f"   {title} {letter}: {grades[letter][0]}, {grades[letter][1]}")
    say(f"\n{dict(verdicts)}")


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    searching = commands.add_parser("search", help="work out both shortlists, to be read")
    searching.add_argument("requests", type=Path)
    searching.add_argument("--out", type=Path, required=True)
    commands.add_parser("score", help="what the grades say").add_argument("folder", type=Path)
    chosen = parser.parse_args(arguments)
    try:
        if chosen.command == "search":
            search(chosen.requests, chosen.out)
        else:
            score(chosen.folder)
    except (RuntimeError, ValueError, KeyError, psycopg.Error, OSError) as exc:
        sys.stderr.write(f"stopped: {type(exc).__name__}: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
