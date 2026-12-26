"""The text Scout embeds for each listing, and the scrubber that runs first.

Retrieval quality is downstream of this module more than of anything else in
the project: the index can only find what the document says, and the embedding
model only reads the start of it.

**The model reads 256 word pieces and silently drops the rest.**
`all-MiniLM-L6-v2` truncates without a warning, so whatever a template puts
last may never be embedded at all. The order here is therefore a ranking of
what discriminates one listing from another: the listing's name, what kind of
place it is and where, then the host's description, then the amenities that
are not near-universal, then what guests said. Each section has a word budget
and the whole document has one, sized so the document fits the model rather
than the model quietly trimming the document -- `doc_text` is meant to be the
exact text that was embedded, and text past the model's limit would make it a
lie. `docs/ARCHITECTURE.md` section 6 records how often a real document still
runs past the limit, measured with the model's own tokenizer.

**Determinism is not pedantry.** The same listing must produce the same string,
byte for byte: amenities are sorted, reviews are ordered by date with a
tie-break that does not depend on the order they arrived in, and nothing reads
the clock. If the template drifts, every embedding is stale, and `doc_text` is
the only way to tell which.

**Names are removed before embedding, not just before display.** Guests write
the host's first name into roughly two reviews in five. `scrub_personal_names`
is the one function that removes them, and it is best-effort: a capitalization
heuristic with an exception vocabulary, measured against real review text in
`docs/DATA.md` section 4, with its error rates stated rather than hoped over.
Anything that shows review text to a user goes through the same function.

Everything above the database section is pure: no I/O, no clock, no settings.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from itertools import pairwise
from typing import Final

import psycopg
from psycopg import sql
from psycopg.rows import TupleRow

from scout.data.amenities import groups_for_spelling
from scout.data.name_vocabulary import (
    GERMAN_MARKERS,
    LOCATION_PREPOSITIONS,
    NAME_OR_PLACE,
    NOT_NAMES,
    PERSON_CUES,
    PERSON_FOLLOWERS,
    PLACE_PREFIXES,
    PLACE_SUFFIXES,
)

Connection = psycopg.Connection[TupleRow]

# ---------------------------------------------------------------- scrubbing --

#: What a removed name becomes. Visible on purpose: a reader of a scrubbed
#: review can see that something was taken out, and "[name] was a lovely host"
#: still reads as a sentence about the host.
NAME_PLACEHOLDER: Final = "[name]"

# A word: letters, optionally joined by an apostrophe or hyphen, so "Maria's",
# "O'Brien", "Jean-Luc" and "check-in" are each one token. Digits and
# underscores end a word.
_WORD: Final = re.compile(r"[^\W\d_]+(?:[-'\u2019][^\W\d_]+)*")
_POSSESSIVE: Final = re.compile(r"(?P<stem>.+?)(?P<suffix>['\u2019]s)?", re.DOTALL)
# Exactly what `plain_text` removes -- line breaks, real tags, entities -- and
# nothing more. A looser "anything between < and >" would hide the name in
# "I <3 it, Kwame was great -> 10/10" from the scrubber while `plain_text` kept
# it in the document.
_MARKUP: Final = re.compile(r"<br\s*/?>|</?[a-z][^>]*>|&#?\w+;", re.IGNORECASE)
_APOSTROPHE: Final = re.compile(r"['\u2019]")

# What ends a sentence or opens a clause, as seen in the gap before a word.
# Reviews arrive with `<br/>` for a line break, which ends a thought as surely
# as a full stop, and a colon or semicolon is followed by a capital as often as
# a full stop is ("Regarding the room", "Picture of the entrance").
_SENTENCE_BREAK: Final = re.compile(r"[.!?…:;\n]|<br\s*/?>", re.IGNORECASE)


# The lowercase words that still mark a place after a capitalized one --
# "Stamford bridge", "Victoria station". Narrower than PLACE_SUFFIXES on
# purpose: "Maria place" never occurs, but "Tom's place" constantly does, and
# a broad list here would keep the name in front of it.
_LOWERCASE_PLACE_SUFFIXES: Final = frozenset(
    {
        "bridge", "common", "gardens", "hill", "lane", "line", "market", "park",
        "road", "square", "station", "street", "tube",
    }
)  # fmt: skip

# Landmarks whose first word is also a first name, so neither the vocabulary
# nor the suffix rule can save them.
_NAMED_LANDMARKS: Final = frozenset({("big", "ben"), ("harry", "potter"), ("ally", "pally")})

# German capitalizes every noun, so in German text a capital letter is no
# evidence of a name. These prepositions are the exception: directly before a
# capitalized word that is itself followed by "war" or "ist", they mark a
# person -- "Kommunikation mit Maria war super".
_GERMAN_PERSON_PREPOSITIONS: Final = frozenset({"mit", "von", "bei", "an", "und", "für", "&"})
_GERMAN_MARKER_THRESHOLD: Final = 2

# What separates two names in a list: "Anna, Ben", "Anna / Ben", "Felix (5), Mia". A bare
# quote, bracket or dash does not, or the verb in 'Met "Natasha"' would open a list.
_LIST_SEPARATOR: Final = re.compile(r"[,/+]")

# A thanks a few words back turns "to Victoria" from a destination into a person.
_THANKS: Final = frozenset({"thanks", "thank", "merci", "danke", "gracias", "grazie", "obrigado"})


@dataclass(frozen=True, slots=True)
class _Word:
    start: int
    end: int
    text: str
    stem: str
    possessive: bool
    initial: bool

    @property
    def lower(self) -> str:
        return self.stem.lower()

    @property
    def capitalized(self) -> bool:
        """Starts with a capital and is not an acronym ("TV", "UK") or one letter."""
        stem = self.stem
        return (
            len(stem) > 1
            and stem[0].isupper()
            and any(character.islower() for character in stem[1:])
        )

    @property
    def known(self) -> bool:
        """A word the vocabulary says is not a person.

        Joined words need two rules, because a hyphen and an apostrophe join
        different things. A hyphenated name capitalizes every part ("Min-Ho",
        "Anne-Sophie"), so a word like that is known only when every part is --
        "Wi-Fi" is, "Min-Ho" is not, though Italian "ho" is a word. A compound
        with a lowercase tail ("Check-out", "En-suite", "Belsize-park") is
        judged by its head. An apostrophe joins a contraction or an elision
        ("Didn't", "I'm", "L'appartement"), so one known part is enough; a name
        like "O'Brien" has none.
        """
        if self.lower in NOT_NAMES:
            return True
        head, *tail = self.stem.split("-")
        if not tail:
            return _contraction_known(head)
        if all(part.islower() for part in tail):
            return _contraction_known(head)
        return all(_contraction_known(part) for part in (head, *tail))


def _contraction_known(part: str) -> bool:
    """`part` is vocabulary, or an apostrophe joins it to a piece that is."""
    if part.lower() in NOT_NAMES:
        return True
    pieces = _APOSTROPHE.split(part)
    return len(pieces) > 1 and any(piece.lower() in NOT_NAMES for piece in pieces)


def _words(text: str) -> list[_Word]:
    words: list[_Word] = []
    previous_end = 0
    # Words are read from a copy with markup blanked out, so the `br` in a
    # `<br/>` and the `amp` in `&amp;` are not words -- while the gaps are read
    # from the original, where a `<br/>` still ends a sentence.
    masked = _MARKUP.sub(lambda markup: " " * len(markup.group()), text)
    for match in _WORD.finditer(masked):
        token = match.group(0)
        split = _POSSESSIVE.fullmatch(token)
        stem = split.group("stem") if split else token
        gap = text[previous_end : match.start()]
        words.append(
            _Word(
                start=match.start(),
                end=match.end(),
                text=token,
                stem=stem,
                possessive=bool(split and split.group("suffix")),
                # Unescaped, or the semicolon of the `&amp;` in "Tom &amp; Sue" ends a sentence.
                initial=not words or bool(_SENTENCE_BREAK.search(html.unescape(gap))),
            )
        )
        previous_end = match.end()
    return words


def _only_space_between(text: str, left: _Word, right: _Word) -> bool:
    return not text[left.end : right.start].strip()


def _listed_together(text: str, left: _Word, right: _Word) -> bool:
    """Whether two words are neighbours in a list, in one sentence. A tag's slash is no list."""
    gap = _MARKUP.sub(" ", text[left.end : right.start])
    return not right.initial and bool(_LIST_SEPARATOR.search(gap))


def _place_words(text: str, words: Sequence[_Word]) -> set[int]:
    """Indexes of capitalized words that belong to a place name.

    A run of capitalized words separated only by spaces is one proper noun,
    possessives included ("King's Cross"). The run is a place when a word after
    its first is a place word ("Hyde Park", "Crystal Palace Park"), when its
    first word opens a place name ("St Pancras", "North Greenwich"), when a
    lowercase place word follows it directly ("Stamford bridge") -- unless the
    run ends in a possessive, because "Tom's place" is the host's flat -- or
    when it is a landmark that starts with a first name.
    """
    kept: set[int] = set()
    index = 0
    while index < len(words):
        if not words[index].capitalized:
            index += 1
            continue
        end = index
        while (
            end + 1 < len(words)
            and words[end + 1].capitalized
            and _only_space_between(text, words[end], words[end + 1])
        ):
            end += 1
        run = words[index : end + 1]
        lowered = tuple(word.lower for word in run)

        is_place = (
            any(word in PLACE_SUFFIXES for word in lowered[1:])
            or (len(run) == 1 and lowered[0] in PLACE_SUFFIXES)
            or (len(run) > 1 and lowered[0] in PLACE_PREFIXES)
        )
        following = words[end + 1] if end + 1 < len(words) else None
        if (
            following is not None
            and not run[-1].possessive
            and following.text in _LOWERCASE_PLACE_SUFFIXES
            and _only_space_between(text, run[-1], following)
        ):
            is_place = True
        if any(pair in _NAMED_LANDMARKS for pair in pairwise(lowered)):
            is_place = True

        if is_place:
            kept.update(range(index, end + 1))
        index = end + 1
    return kept


def _could_be_a_name(word: _Word) -> bool:
    return word.capitalized and not word.known


def _thanked(words: Sequence[_Word], index: int) -> bool:
    """Whether the sentence thanks someone before the preposition.

    "Thank you so much to Victoria" is a person however many words sit between
    the thanks and the name, so the whole sentence up to the preposition is
    read. Only this sentence: "Many thanks. Walk to Victoria" is the station.
    """
    for word in reversed(words[: max(0, index - 1)]):
        if word.text.lower() in _THANKS:
            return True
        if word.initial:
            return False
    return False


def _is_german(words: Sequence[_Word]) -> bool:
    hits = sum(1 for word in words if word.text.lower() in GERMAN_MARKERS)
    return hits >= _GERMAN_MARKER_THRESHOLD


def _name_indexes(text: str, words: Sequence[_Word]) -> set[int]:
    places = _place_words(text, words)
    german = _is_german(words)

    def candidate(index: int) -> bool:
        return _could_be_a_name(words[index]) and index not in places

    names: set[int] = set()
    for index, word in enumerate(words):
        if not candidate(index):
            continue
        before = words[index - 1].text.lower() if index > 0 else ""
        after = words[index + 1].text.lower() if index + 1 < len(words) else ""
        # "&" is not a word to the tokenizer, so look at the gap for it.
        gap_after = (
            html.unescape(text[word.end : words[index + 1].start]).strip()
            if index + 1 < len(words)
            else ""
        )
        if gap_after == "&":
            after = "&"
        followed_by_a_person_verb = after in PERSON_FOLLOWERS or word.possessive
        # A sign-off: the last word of a review, alone in its sentence
        # ("Thanks for having us! -Sarah", "Great flat. Paul.").
        if word.initial and index == len(words) - 1:
            followed_by_a_person_verb = True
        # "Maria, thank you!": a name addressed at the start of a sentence.
        if index + 1 < len(words) and gap_after == "," and after in _THANKS:
            followed_by_a_person_verb = True
        # "Maria Lopez was lovely": a first name followed by a surname. The
        # surname is mid-sentence and caught on its own; the first name is
        # caught as the start of the same proper noun when the pair is followed
        # the way a person is -- which "Met Anne-Marie at the door" is not.
        if (
            word.initial
            and index + 2 < len(words)
            and candidate(index + 1)
            and _only_space_between(text, word, words[index + 1])
            and (words[index + 2].text.lower() in PERSON_FOLLOWERS or words[index + 1].possessive)
        ):
            followed_by_a_person_verb = True

        if (
            word.lower in NAME_OR_PLACE
            and before in LOCATION_PREPOSITIONS
            and not _thanked(words, index)
        ):
            # "close to Victoria" is the station; "Victoria was lovely" and
            # "thanks to Victoria" are not.
            continue
        if before in PERSON_CUES:
            names.add(index)
        elif word.initial or german:
            # A capital that the sentence or the language explains. Only the
            # words around it can say it is a person.
            if followed_by_a_person_verb and (
                word.initial or before in _GERMAN_PERSON_PREPOSITIONS
            ):
                names.add(index)
        else:
            names.add(index)

    def repeated() -> set[int]:
        named = {words[index].stem for index in names}
        return {
            index for index, word in enumerate(words) if word.stem in named and candidate(index)
        }

    # A name found once is a name everywhere in the same text: "Natasha. ...
    # Natasha helped us" has one sentence-initial mention the rules above
    # cannot decide on their own.
    names |= repeated()
    # "Anna, Ben and Theo were lovely", "the kids: Felix (5), Mia": the first of a list
    # of names opens the sentence, so its capital says nothing, but the name after it
    # does. Two names that are also places are places: "Stations: Victoria, Angel".
    names |= {
        index
        for index, following in enumerate(words[1:])
        if words[index].initial
        and candidate(index)
        and index + 1 in names
        and not (words[index].lower in NAME_OR_PLACE and following.lower in NAME_OR_PLACE)
        and _listed_together(text, words[index], following)
    }
    return names | repeated()


_REPEATED_PLACEHOLDER: Final = re.compile(
    re.escape(NAME_PLACEHOLDER) + r"(?:\s+" + re.escape(NAME_PLACEHOLDER) + r")+"
)


def scrub_personal_names(text: str) -> str:
    """Replace probable personal names in review text with `NAME_PLACEHOLDER`.

    Best-effort, and documented as such in `docs/DATA.md` section 4. A
    capitalized word is taken for a name when it is not in the exception
    vocabulary, is not part of a place name, and either sits mid-sentence or,
    at the start of a sentence, is followed by a word people are followed by
    ("Natasha was", "Neo and", "Maria's") or by another name in a list ("Anna,
    Ben and Theo"). German text, which capitalizes every noun, needs a stronger
    cue: a word like "Gastgeberin" or "Danke" before it.

    It misses names written in lower case, names that are also everyday words
    or places ("June", "Chelsea" at the start of a sentence), and names in
    scripts without capital letters. It removes some things that are not names:
    a place or brand the vocabulary has not heard of. Both rates are measured.

    A possessive keeps its suffix ("[name]'s flat"), and a first name followed
    by a surname becomes one placeholder rather than two.
    """
    words = _words(text)
    names = _name_indexes(text, words)
    if not names:
        return text

    pieces: list[str] = []
    cursor = 0
    for index in sorted(names):
        word = words[index]
        pieces.append(text[cursor : word.start])
        pieces.append(NAME_PLACEHOLDER)
        cursor = word.start + len(word.stem)
    pieces.append(text[cursor:])
    return _REPEATED_PLACEHOLDER.sub(NAME_PLACEHOLDER, "".join(pieces))


# ----------------------------------------------------------------- template --

#: Amenities present in more than 30% of the listings of the 2026-06-19 London
#: snapshot -- smoke alarms, hangers, cooking basics. They say almost nothing
#: about *this* listing (wifi is in 93% of them), and in a document with a
#: 256-word-piece ceiling they would spend the space a distinctive amenity
#: ("Lake access", "Piano", "Private hot tub") needs. Not lost: they stay in
#: `listings.amenities`, and the ones guests filter on are filters.
#:
#: Five amenities above the line are deliberately kept, because they describe
#: the kind of stay a query asks about rather than the fittings: a dedicated
#: workspace, self check-in, a bathtub, a dishwasher, and long-term stays.
#: Snapshot-specific, like the indexed amenity columns: a new snapshot should
#: recount before trusting it.
UBIQUITOUS_AMENITIES: Final = frozenset(
    {
        "Bed linens", "Body soap", "Carbon monoxide alarm", "Cleaning products",
        "Cooking basics", "Dining table", "Dishes and silverware",
        "Drying rack for clothing", "Essentials", "Extra pillows and blankets",
        "Fire extinguisher", "First aid kit", "Freezer", "Hair dryer", "Hangers",
        "Heating", "Hot water", "Hot water kettle", "Iron", "Kitchen",
        "Microwave", "Oven", "Refrigerator", "Shampoo", "Shower gel",
        "Smoke alarm", "Stove", "Toaster", "TV", "Washer", "Wifi",
        "Wine glasses",
    }
)  # fmt: skip

#: `all-MiniLM-L6-v2` reads 256 word pieces, two of which are its own `[CLS]`
#: and `[SEP]` markers, and silently drops the rest.
MODEL_MAX_WORD_PIECES: Final = 256
#: What a document is built to fit, in *estimated* word pieces: the model's 254
#: usable pieces less a margin for the estimate running low. The estimate is
#: checked against the real tokenizer over the whole snapshot in
#: `docs/ARCHITECTURE.md` section 6.
MAX_DOCUMENT_PIECES: Final = 230
#: Per-section ceilings, applied before the document-wide budget. The review
#: excerpt's is the settled "about 150 words"; in practice the document budget
#: binds first unless the description is short.
MAX_NAME_WORDS: Final = 25
MAX_DESCRIPTION_WORDS: Final = 100
MAX_AMENITY_PIECES: Final = 60
MAX_REVIEW_WORDS: Final = 150

# Distinct amenity spellings whose rank is remembered. One snapshot holds about
# 9,000, repeated across 92,000 listings, and ranking one runs every amenity
# group's pattern against it.
_AMENITY_CACHE: Final = 32_768

# A semicolon, because some amenities carry commas of their own ("Exercise
# equipment: free weights, yoga mat"), and a comma-joined line would read as
# more, smaller amenities than the listing has.
_AMENITY_SEPARATOR: Final = "; "

_TAG: Final = re.compile(r"<br\s*/?>|</?[a-z][^>]*>", re.IGNORECASE)

# The units BERT's basic tokenizer splits text into before word pieces: each
# CJK ideograph alone, runs of other letters, runs of digits, and every other
# visible character -- punctuation and symbols -- alone.
_CJK: Final = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_TOKENIZER_UNIT: Final = re.compile(
    rf"(?P<cjk>[{_CJK}])|(?P<letters>(?:(?![{_CJK}])[^\W\d_])+)|(?P<digits>\d+)|(?P<other>\S)"
)
# Word pieces per Latin-script word, by length. Fitted to the snapshot's own
# review and description text and then set a little above the mean, because
# the mean is pulled down by everyday English: the words that cost more are the
# ones a listing document is full of -- "dishwasher" is three pieces, "lockbox"
# and "workspace" two -- and reviews in French, German or Spanish split more
# than English does. Past the table the cost jumps to about one piece per 2.5
# letters, and the jump is in the data rather than the fit: measured means are
# 2.75 pieces at 15 letters and 5.1 at 16, because a word that long in a review
# is mostly run-together text, a compound or a URL rather than a dictionary
# word. Charging it high is the safe direction for a budget.
_LATIN_PIECES_BY_LENGTH: Final = (
    1.0, 1.0, 1.0, 1.0, 1.1, 1.3, 1.4, 1.5, 1.5, 1.7, 1.9, 1.9, 2.2, 2.2, 2.5,
)  # fmt: skip
# A Latin word with an accented letter is almost never an English word, and
# outside English the vocabulary splits words further.
_ACCENTED_WORD_EXTRA: Final = 0.5
_LATIN_SCRIPT_END: Final = 0x0250  # Basic Latin through Latin Extended-B
# The uncased tokenizer decomposes each Hangul syllable into its two or three
# letters before matching word pieces, so Korean costs far more per character
# than its length suggests. Other scripts run at about a piece per letter.
_HANGUL: Final = re.compile("[\uac00-\ud7af]")
# Scripts written without spaces between words, where a whitespace "word" can
# run to a whole review: CJK ideographs and Japanese kana.
_UNSPACED_SCRIPT: Final = re.compile(f"[{_CJK}\u3040-\u30ff]")
_HANGUL_PIECES_PER_SYLLABLE: Final = 2.5
_OTHER_SCRIPT_PIECES_PER_LETTER: Final = 1.0


def estimate_word_pieces(text: str) -> float:
    """How many word pieces `all-MiniLM-L6-v2` will cut `text` into, estimated.

    Pure on purpose: the tokenizer lives behind the optional embed extra, and
    the template that has to fit it runs everywhere, CI included. The estimate
    follows the tokenizer's own first pass -- punctuation and CJK characters
    are a piece each, digits split every few, letter runs split by length --
    and was fitted to the snapshot's text rather than guessed. It is an
    estimate, so the document budget leaves a margin under the real limit.
    """
    total = 0.0
    for unit in _TOKENIZER_UNIT.finditer(text):
        kind = unit.lastgroup
        piece = unit.group()
        if kind == "letters":
            if all(ord(character) < _LATIN_SCRIPT_END for character in piece):
                length = len(piece)
                total += (
                    _LATIN_PIECES_BY_LENGTH[length - 1]
                    if length <= len(_LATIN_PIECES_BY_LENGTH)
                    else length / 2.5
                )
                if not piece.isascii():
                    total += _ACCENTED_WORD_EXTRA
            else:
                hangul = len(_HANGUL.findall(piece))
                total += max(
                    1.0,
                    hangul * _HANGUL_PIECES_PER_SYLLABLE
                    + (len(piece) - hangul) * _OTHER_SCRIPT_PIECES_PER_LETTER,
                )
        elif kind == "digits":
            total += max(1.0, len(piece) / 2)
        else:
            total += 1.0
    return total


@dataclass(frozen=True, slots=True)
class ListingText:
    """The listing fields a document is built from, as stored."""

    name: str
    description: str | None
    neighbourhood: str
    room_type: str
    property_type: str
    amenities: Sequence[str]


@dataclass(frozen=True, slots=True)
class ReviewText:
    """One stored review: when, and what the guest wrote."""

    date: date
    comments: str


def plain_text(text: str) -> str:
    """Markup and entities out, whitespace collapsed to single spaces.

    The snapshot writes line breaks as `<br />` and the occasional `&amp;`.
    Neither is content, and a tag spends word pieces the model would otherwise
    spend on words.
    """
    return " ".join(html.unescape(_TAG.sub(" ", text)).split())


def review_display_text(comments: str) -> str:
    """A stored review as anything outside the database may see it: names out, markup out.

    The one path review text takes to the embedding and to a reader alike, so
    the text a tool shows a model is scrubbed exactly as the embedded text was.
    Scrubbed before the markup goes, so a `<br/>` still ends a sentence for the
    scrubber, which is how its error rates were measured (`docs/DATA.md` § 4).
    """
    return plain_text(scrub_personal_names(comments))


@dataclass(slots=True)
class _Budget:
    """Estimated word pieces left in the document."""

    remaining: float

    def take_words(self, text: str, *, max_words: int) -> str:
        """The words of `text` that fit, in order, stopping at the first that does not.

        Stopping rather than skipping: a later short word squeezed in after a
        dropped long one would make a sentence that was never written.
        """
        kept: list[str] = []
        for word in text.split()[:max_words]:
            cost = estimate_word_pieces(word)
            if cost > self.remaining:
                # Chinese and Japanese are written without spaces, so one
                # "word" can be a whole review. Cut it by character instead of
                # losing it outright; a Latin word is never cut in half.
                if _UNSPACED_SCRIPT.search(word):
                    kept.append(self._prefix(word))
                break
            kept.append(word)
            self.remaining -= cost
        return " ".join(piece for piece in kept if piece)

    def _prefix(self, word: str) -> str:
        """The longest run of `word`'s tokenizer units that fits."""
        end = 0
        for unit in _TOKENIZER_UNIT.finditer(word):
            cost = estimate_word_pieces(unit.group())
            if cost > self.remaining:
                break
            self.remaining -= cost
            end = unit.end()
        return word[:end]

    def take(self, text: str) -> bool:
        """Spend the whole of `text` if it fits; otherwise spend nothing."""
        cost = estimate_word_pieces(text)
        if cost > self.remaining:
            return False
        self.remaining -= cost
        return True


@lru_cache(maxsize=_AMENITY_CACHE)
def _amenity_rank(amenity: str) -> tuple[bool, int, str, str]:
    """Where an amenity sits in the line: a total order, so the line is deterministic.

    The line has a ceiling, and 29% of the London snapshot's listings have more distinctive
    amenities than fit, so the order decides which survive. Amenities guests
    ask for by name come first -- any spelling a group in `scout.data.amenities`
    claims, from a hot tub to a dedicated workspace -- then the rest, shortest
    first: a long entry is usually a host's own description or a detailed
    variant of something shorter ("55 inch HDTV with Netflix"), and the short
    ones are the amenity itself. Ties fall to case-insensitive, then exact,
    alphabetical order. Alphabetical alone would decide by first letter, so a
    "Private hot tub" would lose its place to anything starting with A.
    """
    asked_for = bool(groups_for_spelling(amenity))
    return (not asked_for, len(amenity), amenity.casefold(), amenity)


@lru_cache(maxsize=_AMENITY_CACHE)
def _ubiquitous(amenity: str) -> bool:
    """Near-universal, by name or as a spelling of a near-universal amenity.

    "Fast wifi - 300 Mbps" and "55 inch HDTV with Netflix" say what "Wifi" and
    "TV" say -- this listing has the thing nearly every listing has -- so they
    go with them rather than taking the front of the line.
    """
    return amenity in UBIQUITOUS_AMENITIES or any(
        group.name in UBIQUITOUS_AMENITIES for group in groups_for_spelling(amenity)
    )


def _distinctive_amenities(amenities: Iterable[str]) -> list[str]:
    """Deduplicated, without the near-universal ones, in `_amenity_rank` order."""
    kept = {plain_text(amenity) for amenity in amenities}
    return sorted(
        (amenity for amenity in kept if amenity and not _ubiquitous(amenity)), key=_amenity_rank
    )


def _amenity_line(amenities: Sequence[str], budget: _Budget) -> str:
    """Whole amenities in sorted order, until the next would not fit.

    Never part of one: "Free parking on" is a different claim from "Free
    parking on premises".
    """
    section = _Budget(min(MAX_AMENITY_PIECES, budget.remaining))
    chosen: list[str] = []
    for amenity in amenities:
        # The separator is a word piece too.
        if not section.take(amenity + _AMENITY_SEPARATOR.strip()):
            break
        chosen.append(amenity)
    budget.remaining -= min(MAX_AMENITY_PIECES, budget.remaining) - section.remaining
    return _AMENITY_SEPARATOR.join(chosen)


def _review_excerpts(reviews: Iterable[ReviewText], budget: _Budget) -> list[str]:
    """Scrubbed review text, newest first, until the budget or the word cap runs out.

    Newest first because a listing changes hands and gets refurbished, and a
    three-year-old review describes a place that may no longer exist. Ties on
    date are broken on the text itself, so the order never depends on the
    order the rows arrived in. The review that crosses the budget is cut at a
    word boundary, and the ones after it are dropped.
    """
    ordered = sorted(reviews, key=lambda review: (review.date, review.comments), reverse=True)
    excerpts: list[str] = []
    words_left = MAX_REVIEW_WORDS
    for review in ordered:
        text = review_display_text(review.comments)
        if not text:
            continue
        excerpt = budget.take_words(text, max_words=words_left)
        if not excerpt:
            break
        excerpts.append(excerpt)
        words_left -= len(excerpt.split())
        if words_left <= 0 or len(excerpt) < len(text):
            break
    return excerpts


_REVIEW_HEADING: Final = "Guest reviews:"


def build_doc_text(listing: ListingText, reviews: Iterable[ReviewText]) -> str:
    """The exact text embedded for `listing`. Pure and deterministic.

    Shape, in priority order -- the order is what survives a tight budget:

        <name>
        <property type> (<room type>) in <neighbourhood>.
        <description>
        Amenities: <distinctive amenities, most asked-for first>.
        Guest reviews:
        <newest review>
        <next review>

    Each section takes what it needs from one budget of `MAX_DOCUMENT_PIECES`
    estimated word pieces, in that order, so a long description leaves less
    room for reviews rather than pushing them past the model's limit. Every
    line is plain text with whitespace collapsed. A section with nothing to say
    is left out rather than printed empty. Review text is scrubbed of names
    here, before it can reach the embedding.
    """
    budget = _Budget(MAX_DOCUMENT_PIECES)
    lines = [budget.take_words(plain_text(listing.name), max_words=MAX_NAME_WORDS)]
    kind = f"{listing.property_type} ({listing.room_type}) in {listing.neighbourhood}."
    lines.append(budget.take_words(kind, max_words=len(kind.split())))
    lines.append(
        budget.take_words(plain_text(listing.description or ""), max_words=MAX_DESCRIPTION_WORDS)
    )

    # "Amenities:" and the closing full stop are spent before the list, so the
    # heading is only paid for when something fits under it.
    heading = _Budget(budget.remaining)
    if heading.take("Amenities: ."):
        amenities = _amenity_line(_distinctive_amenities(listing.amenities), heading)
        if amenities:
            lines.append(f"Amenities: {amenities}.")
            budget.remaining = heading.remaining

    heading = _Budget(budget.remaining)
    if heading.take(_REVIEW_HEADING):
        excerpts = _review_excerpts(reviews, heading)
        if excerpts:
            lines.append(_REVIEW_HEADING)
            lines.extend(excerpts)
            budget.remaining = heading.remaining
    return "\n".join(line for line in lines if line)


# ----------------------------------------------------------------- database --
# The two functions below are the only ones in this module that touch a
# database: one writes every listing's document, one reads a single listing's
# inputs for `scout data show-doc`.


class DocumentError(RuntimeError):
    """The documents could not be built or written."""


# One row per listing with everything its document needs. Reviews are
# aggregated in date order, but the template re-sorts them itself, so the
# document never depends on the order SQL returned them in.
_READ_DOCUMENT_INPUTS = sql.SQL("""
SELECT
    l.id,
    l.name,
    l.description,
    n.name,
    rt.name,
    pt.name,
    l.amenities,
    coalesce(
        array_agg(r.date ORDER BY r.date DESC, r.id DESC) FILTER (WHERE r.id IS NOT NULL),
        ARRAY[]::date[]
    ),
    coalesce(
        array_agg(r.comments ORDER BY r.date DESC, r.id DESC) FILTER (WHERE r.id IS NOT NULL),
        ARRAY[]::text[]
    ),
    l.doc_text
FROM listings l
JOIN neighbourhoods n ON n.id = l.neighbourhood_id
JOIN room_types rt ON rt.id = l.room_type_id
JOIN property_types pt ON pt.id = l.property_type_id
LEFT JOIN reviews r ON r.listing_id = l.id
{where}
GROUP BY l.id, n.name, rt.name, pt.name
ORDER BY l.id
""")
_ALL_LISTINGS: Final = sql.SQL("")
_ONE_LISTING: Final = sql.SQL("WHERE l.id = {}").format(sql.Placeholder())

# Written only where the text changed, and the embedding goes with it: an
# embedding of a document that no longer exists is worse than none, because
# nothing downstream can tell it is stale, while a NULL is exactly what the
# embed step looks for. This is also what makes a reload with new reviews
# re-embed the listings whose excerpt changed.
_WRITE_DOCUMENTS = """
UPDATE listings AS l
SET doc_text = d.doc_text, embedding = NULL
FROM unnest(%s::int4[], %s::text[]) AS d (id, doc_text)
WHERE l.id = d.id AND l.doc_text IS DISTINCT FROM d.doc_text
"""

_WRITE_BATCH: Final = 5_000


@dataclass(frozen=True, slots=True)
class StoredDocument:
    """A listing's inputs as stored, its document as built now, and as stored."""

    listing_id: int
    listing: ListingText
    reviews: tuple[ReviewText, ...]
    built: str
    stored: str | None


@dataclass(frozen=True, slots=True)
class DocumentReport:
    """What `write_documents` did."""

    listings: int
    changed: int
    without_reviews: int
    without_description: int
    longest_words: int


def _stored_document(row: TupleRow) -> StoredDocument:
    (
        listing_id,
        name,
        description,
        neighbourhood,
        room_type,
        property_type,
        amenities,
        review_dates,
        review_comments,
        stored,
    ) = row
    listing = ListingText(
        name=str(name),
        description=None if description is None else str(description),
        neighbourhood=str(neighbourhood),
        room_type=str(room_type),
        property_type=str(property_type),
        amenities=tuple(str(amenity) for amenity in (amenities or ())),
    )
    reviews = tuple(
        ReviewText(date=review_date, comments=str(comments))
        for review_date, comments in zip(review_dates, review_comments, strict=True)
    )
    return StoredDocument(
        listing_id=int(listing_id),
        listing=listing,
        reviews=reviews,
        built=build_doc_text(listing, reviews),
        stored=None if stored is None else str(stored),
    )


def write_documents(conn: Connection) -> DocumentReport:
    """Build every listing's document and store it in `listings.doc_text`.

    Runs in the caller's transaction when there is one, so a load can make the
    documents part of the same all-or-nothing write as the rows they describe,
    and in its own when there is not. Only changed
    documents are written, and each one written loses its embedding, so a
    second run is a no-op and the embed step finds exactly the listings whose
    text moved.

    Raises:
        DocumentError: if the database refuses the read or the write.
    """
    listings = changed = without_reviews = without_description = longest = 0
    ids: list[int] = []
    texts: list[str] = []

    def flush() -> int:
        if not ids:
            return 0
        with conn.cursor() as writer:
            writer.execute(_WRITE_DOCUMENTS, (ids, texts))
            written = writer.rowcount
        ids.clear()
        texts.clear()
        return written

    try:
        # A named cursor reads in batches on the server, so the writes can
        # interleave with the read instead of holding every document in memory.
        # It only exists inside a transaction: on an autocommit connection this
        # opens one, and inside the caller's it is a savepoint, so a failure
        # halfway leaves no half-written set of documents either way.
        with conn.transaction():
            with conn.cursor(name="scout_document_inputs") as reader:
                reader.itersize = _WRITE_BATCH
                reader.execute(_READ_DOCUMENT_INPUTS.format(where=_ALL_LISTINGS))
                for row in reader:
                    document = _stored_document(row)
                    listings += 1
                    without_reviews += not document.reviews
                    without_description += not document.listing.description
                    longest = max(longest, len(document.built.split()))
                    if document.built != document.stored:
                        ids.append(document.listing_id)
                        texts.append(document.built)
                    if len(ids) >= _WRITE_BATCH:
                        changed += flush()
            # Inside the transaction, or the last batch -- every row, on a
            # database with fewer changes than one batch -- would commit alone.
            changed += flush()
    except psycopg.Error as exc:
        raise DocumentError(f"writing listing documents failed: {exc}") from exc

    return DocumentReport(
        listings=listings,
        changed=changed,
        without_reviews=without_reviews,
        without_description=without_description,
        longest_words=longest,
    )


def read_document(conn: Connection, listing_id: int) -> StoredDocument | None:
    """One listing's document, built from its stored inputs, beside the stored one.

    None when no listing has that id.

    Raises:
        DocumentError: if the database refuses the read.
    """
    try:
        row = conn.execute(
            _READ_DOCUMENT_INPUTS.format(where=_ONE_LISTING), (listing_id,)
        ).fetchone()
    except psycopg.Error as exc:
        raise DocumentError(f"reading listing {listing_id} failed: {exc}") from exc
    return None if row is None else _stored_document(row)
