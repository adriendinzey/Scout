"""The name scrubber, against hand-written text shaped like real reviews.

Every review here is invented. The shapes are not: each case is a pattern read
in the London snapshot's review text while measuring the scrubber -- the host's
name at the start of a sentence, a surname after it, a possessive, a place that
shares a word with a person, a German review where every noun is capitalized.
Real review text stays out of the repository, so the fixture is the pattern,
not the guest's words.

The scrubber is best-effort and its error rates are published in
`docs/DATA.md` section 4. The last class pins the misses that measurement found,
so that if one is ever fixed the documentation is corrected with it, and if a
change makes one worse, it shows.
"""

from __future__ import annotations

import pytest

from scout.data.document import NAME_PLACEHOLDER, scrub_personal_names

N = NAME_PLACEHOLDER


class TestTheHostsNameIsRemoved:
    """The case that matters: about two reviews in five name the host."""

    @pytest.mark.parametrize(
        ("review", "scrubbed"),
        [
            ("Natasha was a great host.", f"{N} was a great host."),
            ("Great flat, thanks Natasha!", f"Great flat, thanks {N}!"),
            (
                "The flat was spotless and Neo met us on arrival.",
                f"The flat was spotless and {N} met us on arrival.",
            ),
            ("Thank you Felipe for everything", f"Thank you {N} for everything"),
            ("Host: Dylan. Very responsive.", f"Host: {N}. Very responsive."),
        ],
    )
    def test_a_first_name(self, review: str, scrubbed: str) -> None:
        assert scrub_personal_names(review) == scrubbed

    def test_a_possessive_keeps_its_suffix(self) -> None:
        assert scrub_personal_names("We loved Tom's flat.") == f"We loved {N}'s flat."
        # The curly apostrophe, which is how most phones type one.
        assert scrub_personal_names("Rav\u2019s place") == f"{N}\u2019s place"

    def test_a_possessive_before_a_place_word_is_still_the_host(self) -> None:
        """'Tom's place' is the host's flat, not a place called Tom."""
        assert scrub_personal_names("A night at Tom's place.") == f"A night at {N}'s place."

    def test_a_first_name_and_surname_become_one_placeholder(self) -> None:
        assert scrub_personal_names("Maria Lopez was lovely.") == f"{N} was lovely."

    def test_two_hosts(self) -> None:
        assert scrub_personal_names("Mike & Sue were great.") == f"{N} & {N} were great."
        assert (
            scrub_personal_names("We stayed with Sam and Jakob.") == f"We stayed with {N} and {N}."
        )

    @pytest.mark.parametrize(
        ("review", "scrubbed"),
        [
            ("Anna, Ben and Theo were lovely.", f"{N}, {N} and {N} were lovely."),
            ("Great stay. Anna, Ben and Theo!", f"Great stay. {N}, {N} and {N}!"),
            ("The kids: Oliver, Felix and Theo.", f"The kids: {N}, {N} and {N}."),
            ("The kids : Oliver (5), Felix (3)", f"The kids : {N} (5), {N} (3)"),
            ("Great stay<br/>Anna / Ben", f"Great stay<br/>{N} / {N}"),
            ("Anna + Ben helped", f"{N} + {N} helped"),
            ("The kids: Oliver 5, Felix 3.", f"The kids: {N} 5, {N} 3."),
            ('"Anna", "Ben" and "Theo".', f'"{N}", "{N}" and "{N}".'),
            ("<b>Anna</b>, Ben helped", f"<b>{N}</b>, {N} helped"),
        ],
    )
    def test_the_first_name_of_a_list_that_opens_a_sentence(
        self, review: str, scrubbed: str
    ) -> None:
        """Its capital says nothing there. The name after it does."""
        assert scrub_personal_names(review) == scrubbed

    def test_the_first_name_of_a_list_is_removed_everywhere(self) -> None:
        assert scrub_personal_names("Anna, Ben helped. Lovely room. Anna. Ten out of ten.") == (
            f"{N}, {N} helped. Lovely room. {N}. Ten out of ten."
        )

    def test_a_list_that_opens_a_sentence_and_names_nobody(self) -> None:
        for review in (
            "Nearby: Hackney, Dalston and Shoreditch.",
            "Pros: Quiet, Clean, Cosy.",
            "Zorblat, near the garden.",
            "Die Wohnung war sauber und ruhig. Betten, Handtücher und Geschirr waren gut.",
        ):
            assert scrub_personal_names(review) == review

    def test_what_comes_before_a_name_and_a_comma_is_not_always_a_name(self) -> None:
        for opener in ("Lovely", "Luckily", "Fortunately", "Hey", "Superhost", "Regards"):
            assert scrub_personal_names(f"{opener}, Natasha helped.") == f"{opener}, {N} helped."
        assert scrub_personal_names("Close to Victoria, Natasha said.") == (
            f"Close to Victoria, {N} said."
        )

    def test_a_german_noun_before_a_comma_and_a_name_is_kept(self) -> None:
        """German capitalizes it, so in the middle of a sentence it is no list of names."""
        review = "Danke Natasha! Die Wohnung war ruhig und es gab Zorblat, Natasha war super."
        assert scrub_personal_names(review) == review.replace("Natasha", N)

    def test_places_that_are_also_names_make_a_list_of_places(self) -> None:
        for review in ("Stations: Victoria, Angel.", "Victoria, Chelsea and Hackney are close."):
            assert scrub_personal_names(review).startswith(review.split(",")[0])
        assert scrub_personal_names("Victoria, Ben and Theo were lovely.") == (
            f"{N}, {N} and {N} were lovely."
        )

    def test_the_words_of_a_german_list_are_kept(self) -> None:
        review = "Bettwäsche, Geschirr und Töpfe waren gut. Die Wohnung war sauber und ruhig."
        assert scrub_personal_names(review) == review

    def test_a_name_found_elsewhere_can_be_the_second_of_a_list(self) -> None:
        review = "Anna, Ben kam. Gastgeber Ben. Die Lage ist sehr gut und die Wohnung."
        assert scrub_personal_names(review) == review.replace("Anna", N).replace("Ben", N)

    def test_an_escaped_ampersand_does_not_end_a_sentence(self) -> None:
        assert scrub_personal_names("Thanks Tom &amp; Sue for the stay.") == (
            f"Thanks {N} &amp; {N} for the stay."
        )
        assert scrub_personal_names("Anna, Ben &amp; Theo for a week.") == (
            f"{N}, {N} &amp; {N} for a week."
        )
        assert scrub_personal_names("Great&#33; Zorblat vibes") == "Great&#33; Zorblat vibes"

    @pytest.mark.parametrize(
        "between", [". ", ": ", "; ", ' "', " (", " - ", "</b> ", " (it was late!), "]
    )
    def test_only_what_separates_a_list_makes_one(self, between: str) -> None:
        assert scrub_personal_names(f"Zorblat{between}Natasha helped") == (
            f"Zorblat{between}{N} helped"
        )

    def test_a_name_found_once_is_removed_everywhere(self) -> None:
        """A bare sentence-initial name is decided by the other mention."""
        review = "Lovely room. Thanks again Ashok! Ashok. What a host."
        assert scrub_personal_names(review) == f"Lovely room. Thanks again {N}! {N}. What a host."

    def test_a_line_break_ends_a_sentence(self) -> None:
        """The snapshot writes line breaks as `<br/>`, and the word after one starts afresh.

        "Lovely" mid-sentence would not be a name anyway, so the probe is a word
        the vocabulary has never heard of: only the sentence rule keeps it.
        """
        assert scrub_personal_names("Great stay<br/>Zorblat vibes") == (
            "Great stay<br/>Zorblat vibes"
        )
        assert scrub_personal_names("Great stay, Zorblat vibes") == f"Great stay, {N} vibes"

    def test_markup_is_not_a_word(self) -> None:
        assert scrub_personal_names("Thanks for having us!!<br/>-Sarah") == (
            f"Thanks for having us!!<br/>-{N}"
        )
        assert scrub_personal_names("Tom &amp; Sue were great") == f"{N} &amp; {N} were great"

    def test_angle_brackets_that_are_not_markup_hide_nothing(self) -> None:
        """A heart or an arrow is text: what plain_text keeps, the scrubber must read."""
        assert scrub_personal_names("I <3 this flat, Kwame was great -> 10/10") == (
            f"I <3 this flat, {N} was great -> 10/10"
        )
        assert scrub_personal_names("Loved it <3 Kwame helped us. Rating > 9") == (
            f"Loved it <3 {N} helped us. Rating > 9"
        )

    def test_a_name_addressed_at_the_start_of_a_sentence(self) -> None:
        assert scrub_personal_names("Maria, thank you!") == f"{N}, thank you!"

    def test_a_hyphenated_name(self) -> None:
        assert scrub_personal_names("Thanks Jean-Luc!") == f"Thanks {N}!"

    def test_an_apostrophe_inside_a_name(self) -> None:
        assert scrub_personal_names("Thanks to O'Brien for the tips") == (
            f"Thanks to {N} for the tips"
        )

    def test_a_hyphenated_name_with_one_part_that_is_a_word(self) -> None:
        """ "Ho" is Italian for "I have"; "Min-Ho" is still a person."""
        assert scrub_personal_names("Thanks Min-Ho!") == f"Thanks {N}!"
        assert scrub_personal_names("We met Anna-April there.") == f"We met {N} there."

    def test_thanks_to_a_name_that_is_also_a_place(self) -> None:
        assert scrub_personal_names("Thanks to Victoria for everything.") == (
            f"Thanks to {N} for everything."
        )
        assert scrub_personal_names("A big thank you to Elizabeth!") == f"A big thank you to {N}!"
        assert scrub_personal_names("Thanks so much to Victoria for everything.") == (
            f"Thanks so much to {N} for everything."
        )

    def test_a_thanks_in_the_previous_sentence_does_not_make_a_place_a_person(self) -> None:
        review = "Many thanks. Walk to Victoria in five minutes."
        assert scrub_personal_names(review) == review

    def test_a_sentence_initial_verb_before_a_name_is_kept(self) -> None:
        assert scrub_personal_names("Met Anne-Marie at the door.") == f"Met {N} at the door."

    def test_a_name_in_another_language(self) -> None:
        assert scrub_personal_names("Logement parfait, merci Marco !") == (
            f"Logement parfait, merci {N} !"
        )
        assert scrub_personal_names("Paul a été très réactif.") == f"{N} a été très réactif."


class TestWhatIsNotANameSurvives:
    """Every word replaced that was not a name is signal the embedding loses."""

    @pytest.mark.parametrize(
        "review",
        [
            "Location was perfect.",
            "Everything was spotless and the bed was comfy.",
            "Close to Hyde Park and the Tube.",
            "Five minutes from King's Cross and St Pancras.",
            "Ten minutes walk to Victoria station.",
            "We walked to Stamford bridge.",
            "Shepherd's Bush market is around the corner.",
            "Near Notting Hill, Camden and Shoreditch.",
            "Easy to get to Heathrow on the Elizabeth line.",
            "Tesco and Sainsbury are nearby, Airbnb was easy.",
            "We stayed in June for the Christmas markets.",
            "Big Ben is a short walk away.",
            "Lovely London flat with Netflix and fast WiFi.",
            "Check-in was easy and the Wi-Fi was fast.",
            "Didn't expect much. I'm glad we came. Couldn't fault it.",
            "L'appartement est parfait. En-suite was clean, Check-out was easy.",
            "The TV and AC worked well in the UK heat.",
            "Crystal Palace Park is lovely in the morning.",
        ],
    )
    def test_places_brands_and_ordinary_words(self, review: str) -> None:
        assert scrub_personal_names(review) == review

    def test_a_name_that_is_also_a_place_is_kept_after_a_location_preposition(self) -> None:
        """'close to Victoria' is the station; 'Victoria was' is the host."""
        assert scrub_personal_names("Ten minutes to Victoria.") == "Ten minutes to Victoria."
        assert scrub_personal_names("Victoria was so welcoming.") == f"{N} was so welcoming."

    def test_german_nouns_are_not_names(self) -> None:
        review = "Die Wohnung war sehr sauber und die Lage ist perfekt. Wir kommen gerne wieder."
        assert scrub_personal_names(review) == review

    def test_a_name_in_a_german_review_needs_a_cue(self) -> None:
        review = "Die Gastgeberin Anna war sehr nett und die Wohnung ist sauber."
        assert scrub_personal_names(review) == (
            f"Die Gastgeberin {N} war sehr nett und die Wohnung ist sauber."
        )
        review = "Die Kommunikation mit Anna war super und die Lage ist toll."
        assert scrub_personal_names(review) == (
            f"Die Kommunikation mit {N} war super und die Lage ist toll."
        )

    def test_text_without_letters_is_returned_unchanged(self) -> None:
        for text in ("", "   ", "10/10 !!! 😊", "离地铁站比较近"):
            assert scrub_personal_names(text) == text


class TestTheScrubberIsSafeToRunTwice:
    """Display re-scrubs text the document already scrubbed: one call path."""

    @pytest.mark.parametrize(
        "review",
        [
            "Natasha was a great host. Thanks Natasha!",
            "Maria Lopez and Tom's flat near Hyde Park.",
            "Location was perfect.",
        ],
    )
    def test_scrubbing_is_idempotent(self, review: str) -> None:
        once = scrub_personal_names(review)
        assert scrub_personal_names(once) == once

    def test_the_placeholder_is_never_mistaken_for_a_name(self) -> None:
        assert scrub_personal_names(f"{N} was lovely") == f"{N} was lovely"


class TestKnownMisses:
    """The limitations `docs/DATA.md` section 4 states, pinned.

    These are not wishes. Each is a miss the measurement on real review text
    found and the scrubber deliberately does not chase, because the fix costs
    more in false positives than it saves. If one starts passing the other way,
    update the documented limitations in the same change.
    """

    def test_a_name_written_in_lower_case_is_missed(self) -> None:
        assert scrub_personal_names("thanks maria, great stay") == "thanks maria, great stay"

    def test_a_name_in_capitals_is_missed(self) -> None:
        """It reads as an acronym, and most words in capitals are shouted praise."""
        assert scrub_personal_names("Thank you MARIA for all.") == "Thank you MARIA for all."

    def test_a_name_that_is_also_a_month_is_missed(self) -> None:
        assert scrub_personal_names("June was a great host.") == "June was a great host."

    @pytest.mark.parametrize(
        ("review", "scrubbed"),
        [
            ("Anna Smith, Ben Jones and Theo.", f"Anna {N}, {N} and {N}."),
            ("Anna, June and Theo were lovely.", f"Anna, June and {N} were lovely."),
            ("Anna,<br/>Ben,<br/>Theo", f"Anna,<br/>Ben,<br/>{N}"),
            ("Anna (host), Ben (guest).", f"Anna (host), {N} (guest)."),
            ("Anna - Ben - Theo.", f"Anna - {N} - {N}."),
        ],
    )
    def test_the_first_name_of_some_lists_is_missed(self, review: str, scrubbed: str) -> None:
        """A word, a dash or a line break comes between it and the next name."""
        assert scrub_personal_names(review) == scrubbed

    def test_an_unfamiliar_word_before_a_comma_and_a_name_is_removed(self) -> None:
        """The false positive of the list rule: "Anna, Ben" and this look the same."""
        assert scrub_personal_names("Croissants, Natasha made them.") == f"{N}, {N} made them."

    def test_a_name_in_a_script_without_capitals_is_missed(self) -> None:
        assert scrub_personal_names("房东李明很热情") == "房东李明很热情"

    def test_a_capitalized_noun_mid_sentence_is_removed(self) -> None:
        """The false positive: an unfamiliar proper noun reads as a person."""
        assert scrub_personal_names("Breakfast at Folklore was great.") == (
            f"Breakfast at {N} was great."
        )
