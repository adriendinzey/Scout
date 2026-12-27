"""Finding copied words in the text they were copied from.

A model asked to copy a passage sometimes tidies it: a straight apostrophe for a curly
one, a capital letter, one space for two, a full stop at the end. None of that changes
what was said, so none of it counts here. A word changed or left out does, and so do
passages joined across a gap: the words have to be there as one unbroken run.

What a caller gets is a place in the original, so what is shown is the original's own
characters and never the copy. Pure.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from typing import Final

#: Where a passage starts and stops in a text, the stop not included.
Span = tuple[int, int]

# What a copy may write differently, each as the plainest form of it.
_SAME: Final = str.maketrans(
    {
        **dict.fromkeys("\u2018\u2019\u201a\u201b\u02bc`\u00b4\u2032", "'"),
        **dict.fromkeys("\u201c\u201d\u201e\u201f\u00ab\u00bb\u2033", '"'),
        **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"),
        "\u2026": "...",
    }
)
# What a copy may add or leave out at either end.
_ENDS: Final = " .,;:!?-'\"()"

# Where a sentence may end: its marks, any that close it, and then a space or nothing. Or
# the full-width marks, which are followed by neither.
_STOP: Final = re.compile(
    r"(?P<marks>[.!?\u2026]+)[\"'\u201d\u2019)\]]*(?=\s|$)"
    r"|[\u3002\uff01\uff1f]+"
)
# What may stand between a stop and the first letter after it.
_BEFORE_A_WORD: Final = " \n\t([\"'\u2018\u201c\u201e\u00ab-\u2013\u2014"
# What ends in a full stop without ending a sentence: an initial, or a word cut short.
_CUT_SHORT: Final = re.compile(
    r"(?<!\w)(?:[^\W\d]|st|mr|mrs|ms|dr|no|nr|vs|etc|approx|min|mins|hr|hrs|rd|ave|sq|apt|incl)$",
    re.IGNORECASE,
)


def sentence_ends(text: str) -> list[int]:
    """Where each sentence of ``text`` stops.

    Nothing does with a small letter after it ("not... quiet", "NOT (!) clean", "not esp.
    quiet"), and nor does a full stop after an initial or a word cut short: a passage cut
    there could lose the "no" from "no A.C. or heating". Shown a little too much, a reader
    is not misled.
    """
    return [stop.end() for stop in _STOP.finditer(text) if not _goes_on(text, stop)]


def _goes_on(text: str, stop: re.Match[str]) -> bool:
    if text[stop.end() :].lstrip(_BEFORE_A_WORD)[:1].islower():
        return True
    return stop["marks"] == "." and _CUT_SHORT.search(text[: stop.start()]) is not None


def line_ends(text: str) -> list[int]:
    """Where each line of ``text`` stops, the break included."""
    return [match.end() for match in re.finditer(r"\n", text)]


def loosened(text: str) -> str:
    """``text`` without what a careful copy may change. Two texts that agree say the same."""
    return _loosen(text)[0].strip(_ENDS)


def places(words: str, text: str) -> Iterator[Span]:
    """Everywhere ``words`` are in ``text``, as one unbroken run, from the start.

    Whole words only: "1 bed" is not in "1 bedroom", nor "sleeps 2" in "sleeps 20".
    """
    wanted = loosened(words)
    if not wanted:
        return
    loose, origin = _loosen(text)
    at = loose.find(wanted)
    while at != -1:
        after = at + len(wanted)
        if not (_inside_a_word(loose, at) or _inside_a_word(loose, after)):
            yield origin[at], _past_accents(text, origin[after - 1] + 1)
        at = loose.find(wanted, at + 1)


def _inside_a_word(text: str, at: int) -> bool:
    """Whether a cut at ``at`` would split a word.

    Never between letters without capitals, such as Chinese, which runs its words
    together: there is no telling where one ends.
    """
    return 0 < at < len(text) and all(
        char.isdigit() or char.upper() != char for char in text[at - 1 : at + 1]
    )


def _loosen(text: str) -> tuple[str, list[int]]:
    """``text`` in its plainest form, and which character of it each one came from."""
    plain: list[str] = []
    origin: list[int] = []
    for position, char in enumerate(text):
        if unicodedata.combining(char) and plain:
            # An accent stored apart from its letter, which a copy writes as one character.
            joined = unicodedata.normalize("NFC", plain[-1] + char)
            if len(joined) == 1:
                plain[-1] = joined
                continue
        same = " " if char.isspace() else char.translate(_SAME).lower()
        if same == " " and plain and plain[-1] == " ":
            continue
        # One character can become several: an ellipsis, or a letter with a dotted form.
        plain += same
        origin += [position] * len(same)
    return "".join(plain), origin


def _past_accents(text: str, at: int) -> int:
    while at < len(text) and unicodedata.combining(text[at]):
        at += 1
    return at


def widened(span: Span, text: str, ends: Sequence[int]) -> Span:
    """``span`` out to the ``ends`` around it: whole sentences, or whole lines.

    A passage cut mid-sentence can say the opposite of the sentence: "quiet at all", from
    "not quiet at all".
    """
    start, stop = span
    before, after = 0, len(text)
    for end in ends:
        if end <= start:
            before = end
        elif end >= stop:
            after = end
            break
    while text[before].isspace():
        before += 1
    return before, after


def merged(spans: Iterable[Span], text: str) -> list[str]:
    """The passages at ``spans``, in the text's own order, none of it twice.

    Passages with only a space between them are one passage.
    """
    joined: list[Span] = []
    for start, stop in sorted(spans):
        if joined and not text[joined[-1][1] : start].strip():
            joined[-1] = joined[-1][0], max(joined[-1][1], stop)
        else:
            joined.append((start, stop))
    return [text[start:stop].strip() for start, stop in joined]
