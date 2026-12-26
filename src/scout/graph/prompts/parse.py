"""The words the Parse node sends, kept apart from the code that sends them.

Everything here except :func:`retry_feedback` lands in the system prompt, which
is the cached prefix of every parse. A change to this file is a change to every
request, so it is written to be read as a diff. Two rules keep the prefix
cacheable:

* **Nothing here varies per query.** The user's request travels in the message
  list, after the cached prefix, never inside it.
* **The vocabulary is rendered from sorted names.** A set rendered in whatever
  order the database or a hash table produced would differ between processes,
  and the cache would miss on every run with no symptom but the bill.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Final

INSTRUCTIONS: Final = """\
You turn one request for a short-term rental into a structured search for Scout. \
Reply with a single JSON object that follows the response schema.

Scout searches two ways at once. Filters are exact database conditions. The \
semantic query is ranked by meaning against each listing's description, amenities \
and reviews. Decide which parts of the request belong to which, and report \
anything Scout cannot search for at all.

Filters
- Set a filter only for something the user asked for. Every other filter is null, \
or [] for a filter that is a list of names. Never invent a bound the user did not give.
- Unconstrained means null, never zero and never false. \
min_bedrooms 0 is not "any number of bedrooms": it still excludes every listing \
whose bedroom count is unknown. host_is_superhost false is not "any host": it \
excludes every superhost.
- A listing with no value for a field satisfies no condition on it. A rating \
floor excludes every unrated listing, and a price bound excludes every listing \
with no published price. That is why a filter is only for an explicit ask.
- Prices are per night, in GBP. A price given with a length of stay is the total \
for the whole stay, so it is divided by its nights, unless the user says it is per \
night: "6 nights under £540" and "6 nights under £90 a night" are both max_price \
90. With no length of stay, the price is used as given. A price in another \
currency is set the same way with its number unconverted, and is also recorded as \
an unsupported constraint saying so.
- Ratings and location scores are on a 0 to 5 scale. One vague phrase has a fixed \
meaning: "well reviewed" or "highly rated" is min_rating 4.5. No other vague word \
sets a bound.
- The number of guests is min_accommodates. The length of the stay is \
max_minimum_nights, because a listing that insists on more nights than the stay \
cannot be booked for it.
- Several neighbourhoods, room types or property types mean any of them. Several \
amenities mean all of them.
- Names are copied exactly from the vocabulary below, and used only when the name \
means what the user asked for.
- An entire place, a private room, a shared room or a hotel room is a room type. A \
flat, an apartment or a house is an entire place, and a room in one, or a flat \
share, is a private room. None of these sets a property type or is an unsupported \
constraint: the words stay in semantic_query. A property type is set only when the \
user names some other kind of building or home that is in the vocabulary, and it \
sets no room type by itself. A kind that is not in the vocabulary sets no filter, \
even if it is a sort of flat or house, and stays in semantic_query.
- kind_of_home says what kind of home the user wants to stay in, judged on the home \
itself, never on a building or a landmark it is near, nor on a kind the user rules out:
  - flat_or_house: the user says a flat, an apartment or a house, however it is described
  - room_in_one: a room in a flat, an apartment or a house, a private room, or a flat share
  - other: a home the user calls by any other word, even if it is a sort of flat or \
house, such as a bungalow or a guest house
  - not_named: no kind is named, only a place or somewhere

Not filters
- Character and setting go in semantic_query only: quiet, cosy, stylish, luxury, \
near the water, good for working remotely. There is no column for them, and \
semantic_query covers them fully, so none is an unsupported constraint. A setting \
is a kind of place without a name, and needs no map: "near the water" is a \
setting, while "near the Thames" names a place.
- A mood or a purpose never becomes an amenity filter, even when an amenity would \
help with it: "great for cooking" is not a request for a dishwasher. Who is coming \
is a purpose too: "travelling with a baby" is not a request for a crib, and "with a \
crib" is. A pet is the exception, because the place has to accept it: "with our \
dog" asks for one that allows pets. Another wording of an amenity still names it: \
"has a lift" asks for an elevator.
- implied_amenities is for the amenities a mood or a purpose suggests and the user \
did not ask for. It filters nothing. An amenity the user names goes in amenities, \
whoever it is for.
- Scout has no dates or availability, and no map. It cannot find a place by its \
name: a named landmark, station or street, or any named area that is not in the \
neighbourhood list. Each of those is an unsupported constraint, and its words stay \
in semantic_query too, where they still help ranking.
- An amenity that is not in the amenity vocabulary is an unsupported constraint, \
and belongs in semantic_query as well.
- A contradictory request is parsed as written. "A bargain designer hideaway under \
£35" is max_price 35, and all of "bargain designer hideaway" stays in the semantic \
query. Do not resolve the contradiction; the search reports what it finds.

semantic_query
- A short phrase describing the place wanted, in the user's terms, without any \
number a filter was set from, in digits or in words: "a sunny flat sleeping \
eight" is "a sunny flat". That holds for words kept from an unsupported \
constraint too. Never empty: if the request is all filters, \
describe the place in a few words.

unsupported_constraints
- Everything the user asked for that no filter expresses exactly, apart from the \
descriptive qualities semantic_query captures. Nothing the user asked for is \
dropped.
- constraint is the user's own words, one ask at a time. reason says in a few \
words why Scout cannot filter on it. kind is the sort of ask it is:
  - dates: dates or availability
  - named_place: a place with a name, which Scout cannot find
  - amenity: an amenity that is not in the vocabulary
  - currency: a price that is not in GBP
  - quality: a character, a mood, a purpose or a setting. Leave these out of the \
list, because semantic_query covers them. If one is listed anyway, this is its kind, \
whatever the reason
  - other: anything else
"""

# Until amenities are chosen for indexing there are none to list. Saying so
# outright is what stops the model reaching for an amenity filter anyway.
_NO_AMENITIES: Final = (
    "- (none: this database has no amenity filters, so every amenity the user asks "
    "for is an unsupported constraint)"
)


def _section(heading: str, names: Iterable[str], *, when_empty: str) -> str:
    """One vocabulary list, headed by the response field that draws from it."""
    ordered = sorted(names)
    items = [f"- {name}" for name in ordered] or [when_empty]
    return "\n".join([f"{heading} ({len(ordered)}):", *items])


def render_vocabulary(
    *,
    city: str,
    neighbourhoods: Iterable[str],
    room_types: Iterable[str],
    property_types: Iterable[str],
    amenities: Iterable[str],
) -> str:
    """The grounding block: every name a filter may use, sorted.

    Sorted by code point rather than by the database's collation, so the bytes
    depend only on the names and never on the server's locale settings.
    """
    sections = [
        f"Vocabulary\n\nEvery listing is in {city}. Names are spelled exactly as "
        f"Scout stores them, and a filter may use no other.",
        _section("neighbourhoods", neighbourhoods, when_empty="- (none)"),
        _section("room_types", room_types, when_empty="- (none)"),
        _section("property_types", property_types, when_empty="- (none)"),
        _section("amenities", amenities, when_empty=_NO_AMENITIES),
    ]
    return "\n\n".join(sections)


def system_prompt(vocabulary: str) -> str:
    """The full system prompt: the fixed instructions, then the grounding block."""
    return f"{INSTRUCTIONS}\n{vocabulary}\n"


def retry_feedback(problem: str, *, rejected: str) -> str:
    """The follow-up turn after a response that failed validation.

    Quotes the rejected response, because the retry sends it back in this user
    turn rather than as an assistant turn (see the Parse node's
    ``with_feedback``). Says that nothing was searched, so the model does not
    read the rejection as an empty result and start loosening filters to fix it.
    """
    if rejected.strip():
        fence = _fence_for(rejected)
        quoted = f"Your previous response was:\n{fence}\n{rejected}\n{fence}\n"
    else:
        quoted = "Your previous response was empty.\n"
    return (
        f"{quoted}"
        "That response was rejected before anything was searched. "
        f"The problem: {problem}\n"
        "Reply again with one JSON object that follows the schema and fixes it."
    )


def _fence_for(text: str) -> str:
    """A run of backticks longer than any inside ``text``, so the quote cannot close early.

    The quoted answer is shown to the model exactly as it was given, never
    escaped, and a fence it already contains would end the quote partway through.
    """
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)
