"""The document template: what gets embedded, in what order, within what budget.

Three properties carry the weight, and each fails silently in production:

- **Determinism.** The same listing must give the same string, byte for byte,
  or embeddings cannot be regenerated and `doc_text` cannot say which are stale.
- **The budget.** `all-MiniLM-L6-v2` reads 256 word pieces and drops the rest
  without a warning. The tests that build oversized listings are the guarantee
  that the template, not the model, decides what is cut -- remove the budget and
  they fail.
- **The order.** What comes first survives; reviews come last because they are
  what a tight budget should cut.

All listings and reviews here are invented.
"""

from __future__ import annotations

from datetime import date

import pytest

from scout.data.document import (
    MAX_AMENITY_PIECES,
    MAX_DESCRIPTION_WORDS,
    MAX_DOCUMENT_PIECES,
    MAX_NAME_WORDS,
    MAX_REVIEW_WORDS,
    MODEL_MAX_WORD_PIECES,
    NAME_PLACEHOLDER,
    UBIQUITOUS_AMENITIES,
    ListingText,
    ReviewText,
    build_doc_text,
    estimate_word_pieces,
    plain_text,
    scrub_personal_names,
)


def listing(**overrides: object) -> ListingText:
    fields: dict[str, object] = {
        "name": "Canalside studio with a view",
        "description": "Quiet studio, two minutes from the water. A desk by the window.",
        "neighbourhood": "Hackney",
        "room_type": "Entire home/apt",
        "property_type": "Entire rental unit",
        "amenities": ("Wifi", "Kitchen", "Dedicated workspace", "Canal view", "Bathtub"),
    }
    fields.update(overrides)
    return ListingText(**fields)  # type: ignore[arg-type]


def review(day: str, comments: str) -> ReviewText:
    return ReviewText(date=date.fromisoformat(day), comments=comments)


REVIEWS = (
    review("2025-03-01", "Lovely and quiet, great for working remotely."),
    review("2025-06-01", "Natasha was a wonderful host. Spotless flat."),
    review("2024-11-15", "Good location, a bit small."),
)


class TestTheShape:
    def test_the_sections_come_in_priority_order(self) -> None:
        lines = build_doc_text(listing(), REVIEWS).split("\n")
        assert lines[0] == "Canalside studio with a view"
        assert lines[1] == "Entire rental unit (Entire home/apt) in Hackney."
        assert lines[2].startswith("Quiet studio")
        assert lines[3].startswith("Amenities: ")
        assert lines[4] == "Guest reviews:"
        assert len(lines) == 8

    def test_the_most_recent_review_comes_first(self) -> None:
        lines = build_doc_text(listing(), REVIEWS).split("\n")
        assert lines[5].endswith("Spotless flat.")
        assert lines[6].startswith("Lovely and quiet")
        assert lines[7] == "Good location, a bit small."

    def test_review_text_is_scrubbed_before_it_is_embedded(self) -> None:
        document = build_doc_text(listing(), REVIEWS)
        assert "Natasha" not in document
        assert f"{NAME_PLACEHOLDER} was a wonderful host." in document

    def test_amenities_are_deduplicated_and_distinctive(self) -> None:
        amenities = ("Wifi", "Canal view", "Bathtub", "Smoke alarm", "Canal view", "Bathtub")
        document = build_doc_text(listing(amenities=amenities), ())
        assert "Amenities: Bathtub; Canal view." in document

    def test_amenities_guests_ask_for_come_first_then_the_shortest(self) -> None:
        """Not alphabetical: the first letter must not decide what survives the cap."""
        amenities = ("Arcade games", "Hot tub", "Board games", "Pets allowed", "Piano")
        document = build_doc_text(listing(amenities=amenities), ())
        assert "Amenities: Hot tub; Pets allowed; Piano; Board games; Arcade games." in document

    def test_a_crowded_amenity_line_keeps_what_guests_ask_for(self) -> None:
        filler = tuple(f"Amenity filler number {n}" for n in range(40))
        document = build_doc_text(listing(amenities=(*filler, "Private hot tub", "Gym")), ())
        line = next(line for line in document.split("\n") if line.startswith("Amenities: "))
        assert line.startswith("Amenities: Gym; Private hot tub; ")
        assert "Amenity filler number 39" not in line

    def test_a_variant_of_a_ubiquitous_amenity_is_left_out_with_it(self) -> None:
        """'Fast wifi' says what 'Wifi' says: this listing has what nearly all have."""
        amenities = ("Fast wifi \u2013 300 Mbps", "55 inch HDTV with Netflix", "Piano")
        document = build_doc_text(listing(amenities=amenities), ())
        assert "Amenities: Piano." in document

    def test_an_amenity_with_commas_of_its_own_stays_one_amenity(self) -> None:
        amenities = ("Exercise equipment: free weights, yoga mat", "Piano")
        document = build_doc_text(listing(amenities=amenities), ())
        assert "Amenities: Exercise equipment: free weights, yoga mat; Piano." in document

    def test_every_ubiquitous_amenity_is_left_out(self) -> None:
        document = build_doc_text(listing(amenities=tuple(UBIQUITOUS_AMENITIES)), ())
        assert "Amenities" not in document

    def test_the_amenities_a_query_asks_about_are_kept(self) -> None:
        """Common, but they describe the kind of stay rather than the fittings."""
        kept = ("Dedicated workspace", "Self check-in", "Long term stays allowed")
        assert not set(kept) & UBIQUITOUS_AMENITIES
        document = build_doc_text(listing(amenities=kept), ())
        assert "Amenities: Self check-in; Dedicated workspace; Long term stays allowed." in document

    def test_an_empty_section_is_left_out_rather_than_printed_empty(self) -> None:
        document = build_doc_text(listing(description=None, amenities=("Wifi",)), ())
        assert document == (
            "Canalside studio with a view\nEntire rental unit (Entire home/apt) in Hackney."
        )

    def test_a_review_with_nothing_in_it_is_skipped(self) -> None:
        document = build_doc_text(listing(), (review("2025-01-01", "<br/> "),))
        assert "Guest reviews" not in document

    def test_markup_and_entities_are_removed(self) -> None:
        document = build_doc_text(
            listing(description="Bright &amp; airy.<br /><br />Close to the canal."),
            (review("2025-01-01", "Great<br/>stay"),),
        )
        assert "Bright & airy. Close to the canal." in document
        assert "Great stay" in document
        assert "<br" not in document


def test_the_embedded_excerpt_is_the_displayed_text_with_markup_removed() -> None:
    """One call path: the document scrubs raw text, as display will, then strips markup."""
    raw = "Thanks for having us!!<br/>-Sarah"
    document = build_doc_text(listing(), (review("2025-01-01", raw),))
    assert document.endswith(plain_text(scrub_personal_names(raw)))
    assert "Sarah" not in document


class TestDeterminism:
    """Same listing in, same string out -- whatever order the inputs arrived in."""

    def test_the_same_input_gives_the_same_document(self) -> None:
        assert build_doc_text(listing(), REVIEWS) == build_doc_text(listing(), REVIEWS)

    def test_amenity_order_does_not_matter(self) -> None:
        amenities = ("Canal view", "Bathtub", "Piano", "Workspace", "BBQ grill", "bbq grill")
        expected = build_doc_text(listing(amenities=amenities), ())
        for reordered in (amenities[::-1], amenities[3:] + amenities[:3]):
            assert build_doc_text(listing(amenities=reordered), ()) == expected

    def test_review_order_does_not_matter_even_on_the_same_day(self) -> None:
        same_day = (
            review("2025-06-01", "First of two on the same day."),
            review("2025-06-01", "Second of two on the same day."),
            *REVIEWS,
        )
        assert build_doc_text(listing(), same_day) == build_doc_text(
            listing(), tuple(reversed(same_day))
        )


LONG_WORDS = "Wonderfully spacious accommodation, beautifully decorated, conveniently located."


class TestTheBudget:
    """The model's limit, enforced by the template rather than discovered by it."""

    def oversized(self) -> tuple[ListingText, tuple[ReviewText, ...]]:
        big = listing(
            name=" ".join(["Enormous"] * 60),
            description=" ".join([LONG_WORDS] * 40),
            amenities=tuple(f"Distinctive amenity number {n}" for n in range(80)),
        )
        reviews = tuple(review(f"2025-01-{day:02d}", LONG_WORDS * 20) for day in range(1, 29))
        return big, reviews

    def test_a_document_never_exceeds_its_piece_budget(self) -> None:
        document = build_doc_text(*self.oversized())
        assert estimate_word_pieces(document) <= MAX_DOCUMENT_PIECES

    def test_an_oversized_listing_still_fits_the_model(self) -> None:
        """Against the model's limit, not the constant, so raising it cannot pass."""
        document = build_doc_text(*self.oversized())
        assert estimate_word_pieces(document) <= MODEL_MAX_WORD_PIECES - 2

    def test_the_budget_leaves_room_for_the_models_own_markers(self) -> None:
        """[CLS] and [SEP] take two of the model's 256 pieces."""
        assert MAX_DOCUMENT_PIECES <= MODEL_MAX_WORD_PIECES - 2

    def test_the_name_and_description_are_capped_in_words(self) -> None:
        lines = build_doc_text(*self.oversized()).split("\n")
        assert len(lines[0].split()) == MAX_NAME_WORDS
        assert len(lines[2].split()) <= MAX_DESCRIPTION_WORDS

    def test_the_amenity_line_has_its_own_ceiling(self) -> None:
        amenities = tuple(f"Distinctive amenity number {n}" for n in range(80))
        document = build_doc_text(listing(description=None, amenities=amenities), ())
        line = next(line for line in document.split("\n") if line.startswith("Amenities: "))
        assert estimate_word_pieces(line) <= MAX_AMENITY_PIECES + estimate_word_pieces(
            "Amenities: ."
        )

    def test_an_amenity_is_never_cut_in_half(self) -> None:
        amenities = tuple(f"Free driveway parking on premises number {n}" for n in range(30))
        document = build_doc_text(listing(amenities=amenities), ())
        line = next(line for line in document.split("\n") if line.startswith("Amenities: "))
        for item in line.removeprefix("Amenities: ").removesuffix(".").split("; "):
            assert item in amenities

    def test_the_review_excerpt_is_capped_in_words_even_with_room_to_spare(self) -> None:
        """Short words, no description: the word cap binds before the budget."""
        reviews = tuple(review(f"2025-02-{day:02d}", "ok " * 60) for day in range(1, 10))
        document = build_doc_text(listing(description=None, amenities=()), reviews)
        excerpt = document.split("Guest reviews:\n", 1)[1]
        assert len(excerpt.split()) == MAX_REVIEW_WORDS

    def test_reviews_are_what_a_tight_budget_cuts(self) -> None:
        """The description survives whole; the review excerpt gives way."""
        description = " ".join(["Quiet canal studio with a desk."] * 14)
        reviews = tuple(review(f"2025-03-{day:02d}", LONG_WORDS * 5) for day in range(1, 6))
        document = build_doc_text(listing(description=description), reviews)
        assert plain_text(description) in document
        excerpt = document.split("Guest reviews:\n", 1)[1]
        assert 0 < len(excerpt.split()) < MAX_REVIEW_WORDS

    def test_a_review_cut_short_is_the_last_one(self) -> None:
        """Nothing older is squeezed in after a cut: the excerpt stays newest-first."""
        reviews = (
            review("2025-06-01", LONG_WORDS * 30),
            review("2025-01-01", "Short and older."),
        )
        document = build_doc_text(listing(), reviews)
        assert "Short and older." not in document

    def test_a_long_review_without_spaces_is_cut_by_character_not_dropped(self) -> None:
        """A Chinese review is one whitespace "word"; losing it whole would lose them all."""
        reviews = (
            review("2025-06-01", "房子温馨干净安静离地铁很近" * 40),
            review("2025-05-01", "Great place, very clean."),
        )
        document = build_doc_text(listing(), reviews)
        excerpt = document.split("Guest reviews:\n", 1)[1]
        assert excerpt.startswith("房子温馨干净安静")
        assert estimate_word_pieces(document) <= MAX_DOCUMENT_PIECES

    def test_a_long_review_in_a_script_without_spaces_is_still_budgeted(self) -> None:
        """One whitespace 'word' of Chinese is dozens of word pieces."""
        reviews = (review("2025-01-01", "房子温馨干净安静离地铁很近" * 40),)
        document = build_doc_text(listing(), reviews)
        assert estimate_word_pieces(document) <= MODEL_MAX_WORD_PIECES - 2


class TestTheWordPieceEstimate:
    """The estimate mirrors the tokenizer's first pass; the fit is measured elsewhere."""

    @pytest.mark.parametrize(
        ("text", "pieces"),
        [
            ("", 0.0),
            ("the flat", 2.0),
            ("cosy!", 2.0),
            ("10/10", 3.0),
            ("离地铁", 3.0),
            ("2025", 2.0),
        ],
    )
    def test_simple_cases(self, text: str, pieces: float) -> None:
        assert estimate_word_pieces(text) == pieces

    def test_longer_words_cost_more(self) -> None:
        assert estimate_word_pieces("accommodation") > estimate_word_pieces("flat")
        assert estimate_word_pieces("supercalifragilistic") > 5

    def test_hangul_costs_more_than_its_length(self) -> None:
        """The uncased tokenizer splits each syllable into its letters."""
        assert estimate_word_pieces("공원") > 2

    def test_an_accented_word_costs_more_than_its_unaccented_twin(self) -> None:
        assert estimate_word_pieces("séjour") > estimate_word_pieces("sejour")
