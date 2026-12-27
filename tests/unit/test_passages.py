"""Finding copied words again: what a copy may change, and what makes it something else."""

from __future__ import annotations

import pytest

from scout.graph.passages import (
    Span,
    line_ends,
    loosened,
    merged,
    places,
    sentence_ends,
    widened,
)

REVIEW = (
    "Lovely host. It\u2019s not quiet at all\u2026  we slept well-ish! "
    "A 1.5 mile walk (\u201cflat\u201d) to the park. Bye"
)


def first_place(words: str, text: str) -> Span | None:
    return next(places(words, text), None)


@pytest.mark.parametrize(
    ("copied", "original"),
    [
        ("It\u2019s not quiet at all", "It\u2019s not quiet at all"),
        ("it's not quiet at all.", "It\u2019s not quiet at all"),
        ("quiet at all... we slept", "quiet at all\u2026  we slept"),
        ("  we   slept\nwell\u2013ish ", "we slept well-ish"),
        ('mile walk ("flat") to the park', "mile walk (\u201cflat\u201d) to the park"),
        ('"Lovely host."', "Lovely host"),
    ],
    ids=["exact", "tidied", "an ellipsis", "spaces and a dash", "quotation marks", "in quotes"],
)
def test_a_tidied_copy_is_found_and_the_original_is_what_comes_back(
    copied: str, original: str
) -> None:
    place = first_place(copied, REVIEW)
    assert place is not None
    assert REVIEW[place[0] : place[1]] == original


@pytest.mark.parametrize(
    "copied",
    ["It's quiet at all", "Lovely host. We slept", "not very quiet", "", "...", " \u201c\u201d "],
    ids=["a word left out", "joined across a gap", "a word added", "nothing", "marks", "quotes"],
)
def test_words_that_are_not_there_as_one_run_are_not_found(copied: str) -> None:
    assert first_place(copied, REVIEW) is None


@pytest.mark.parametrize(
    ("words", "found"),
    [
        ("1 bed", "1 bed"),
        ("leeps 2 guests", None),
        ("sleeps 2", "Sleeps 2"),
        ("bedroom", "bedroom"),
    ],
)
def test_part_of_a_word_is_not_a_match(words: str, found: str | None) -> None:
    text = "Sleeps 20 people. 11 bedrooms, 1 bedroom, 1 bed. Sleeps 2 guests."
    place = first_place(words, text)
    assert (place and text[place[0] : place[1]]) == found


def test_the_first_of_several_places_is_the_one_found() -> None:
    assert list(places("a bed", "A bed. A bed.")) == [(0, 5), (7, 12)]


def test_a_letter_that_becomes_two_in_lower_case_does_not_shift_the_place() -> None:
    text = "\u0130stanbul grill nearby"
    place = first_place("grill nearby", text)
    assert place is not None
    assert text[place[0] : place[1]] == "grill nearby"


@pytest.mark.parametrize("words", ["the caf\u00e9", "the cafe\u0301", "CAF\u00c9"])
def test_an_accent_stored_apart_from_its_letter_is_the_same_letter(words: str) -> None:
    for text in ("Near the caf\u00e9 bar", "Near the cafe\u0301 bar"):
        place = first_place(words, text)
        assert place is not None
        assert text[place[1] :] == " bar", "the accent is part of the passage"


def test_two_copies_that_say_the_same_read_the_same() -> None:
    assert loosened("  \u201cIt\u2019s  Fine!\u201d ") == loosened("it's fine") == "it's fine"


def widen(words: str, text: str) -> str:
    place = first_place(words, text)
    assert place is not None
    start, stop = widened(place, text, sentence_ends(text))
    return text[start:stop]


def test_a_clipped_copy_is_shown_with_the_rest_of_its_sentence() -> None:
    """ "Quiet at all" by itself would say the opposite of what the guest wrote."""
    assert (
        widen("quiet at all", "Nice. It\u2019s not quiet at all. Ok")
        == "It\u2019s not quiet at all."
    )


@pytest.mark.parametrize(
    ("words", "sentence"),
    [
        ("or heating in the room", "There is no A.C. or heating in the room."),
        ("is very quiet", "I would not say St. Pancras is very quiet."),
        ("quiet at all in the flat", "It was not... quiet at all in the flat."),
        ("quiet at all in the flat", "It was not\u2026 quiet at all in the flat."),
        ("minutes from the tube", "It is not approx. 10 minutes from the tube."),
    ],
    ids=["initials", "a saint", "a pause", "a pause in one character", "a word cut short"],
)
def test_a_stop_that_may_not_end_a_sentence_does_not_cut_one(words: str, sentence: str) -> None:
    """Each of these would lose its "no" or its "not"."""
    assert widen(words, f"Lovely host. {sentence} Thanks!") == sentence


@pytest.mark.parametrize(
    ("words", "shown"),
    [
        ("lovely host", "Lovely host."),
        ("1.5 mile walk", "A 1.5 mile walk (\u201cflat\u201d) to the park."),
        ("at all... we slept", "It\u2019s not quiet at all\u2026  we slept well-ish!"),
        ("bye", "Bye"),
    ],
    ids=["the first", "a point inside a number", "over two", "the last, with no full stop"],
)
def test_a_passage_is_widened_to_whole_sentences(words: str, shown: str) -> None:
    assert widen(words, REVIEW) == shown


@pytest.mark.parametrize(
    "text",
    [
        "The street is not esp. quiet at night.",
        "It was NOT (!) quiet at night.",
        'It was not esp. "quiet at night" as promised.',
        "Would I call it quiet? not quiet at night!",
        "great place. it is never quiet at night. thanks",
    ],
)
def test_no_sentence_ends_before_a_small_letter(text: str) -> None:
    """What follows may be the rest of it, and the "not" is in what came before."""
    assert widen("quiet at night", text) == text


def test_a_sentence_in_chinese_ends_without_a_space() -> None:
    text = "\u5f88\u5e72\u51c0\u3002\u623f\u5b50\u5f88\u5b89\u9759\u3002\u63a8\u8350"
    assert widen("\u623f\u5b50\u5f88\u5b89", text) == "\u623f\u5b50\u5f88\u5b89\u9759\u3002"


def test_a_stored_fact_is_widened_to_its_own_line() -> None:
    text = "Sleeps 2 guests.\n1.5 bathrooms.\nListed: St. Pancras view."
    place = first_place("Pancras", text)
    assert place is not None
    start, stop = widened(place, text, line_ends(text))
    assert text[start:stop].strip() == "Listed: St. Pancras view."


def test_passages_come_back_in_order_and_none_of_it_twice() -> None:
    text = "One. Two. Three. Four."
    assert merged([(10, 16), (0, 4)], text) == ["One.", "Three."]
    assert merged([(5, 9), (0, 9)], text) == ["One. Two."]
    assert merged([(5, 9), (0, 4)], text) == ["One. Two."]
    assert merged([(5, 9), (5, 9)], text) == ["Two."]
    assert merged([(0, 16), (5, 9)], text) == ["One. Two. Three."]
