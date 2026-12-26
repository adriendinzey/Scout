"""The eval set: the committed one can be scored, and one that cannot is refused.

Whether its names exist in the loaded snapshot needs the database, so that is
``scout eval check``'s, tested in ``tests/integration/test_evaluation.py``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Final

import pytest

from scout.evaluation.queries import (
    DEFAULT_QUERIES,
    EvalQuery,
    EvalSetError,
    count_kinds,
    load_eval_set,
)
from scout.graph.prompts.parse import INSTRUCTIONS
from scout.retrieval.vocabulary import NamedFilters

REPO_ROOT: Final = Path(__file__).resolve().parents[2]
REGRESSION_CASES: Final = REPO_ROOT / "tests" / "fixtures" / "parse" / "cases.json"

DEFINED_PHRASES: Final = {"well reviewed", "highly rated"}

#: Words whose mapping to a filter the prompt gives away in an example too short
#: to look for whole: "has a lift" asks for an elevator. Not "dog": that a pet
#: needs a place that allows pets is a rule of Scout's, and the set tests it as one.
GIVEN_AWAY: Final = ("lift",)

QUANTITY: Final = re.compile(
    r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    r"|couple|weekend|week|fortnight)\b(?!-star)",
    re.IGNORECASE,
)


@pytest.fixture(scope="module")
def eval_set() -> tuple[EvalQuery, ...]:
    return load_eval_set(REPO_ROOT / DEFAULT_QUERIES)


def plain(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9£$€]+", text.casefold()))


class TestTheCommittedSet:
    def test_it_is_the_size_the_method_promises(self, eval_set: tuple[EvalQuery, ...]) -> None:
        assert 50 <= len(eval_set) <= 100

    def test_every_kind_has_enough_queries_to_say_something(
        self, eval_set: tuple[EvalQuery, ...]
    ) -> None:
        counts = count_kinds(eval_set)
        thin = {kind: count for kind, count in counts.items() if count < 4}
        assert thin == {}

    def test_no_query_is_one_parse_was_already_adjusted_on(
        self, eval_set: tuple[EvalQuery, ...]
    ) -> None:
        """A regression query, or one the prompt answers by example, scores the prompt's memory."""
        cases = json.loads(REGRESSION_CASES.read_text(encoding="utf-8"))["cases"]
        seen = {plain(case["query"]) for case in cases}
        assert seen, "the regression queries were not read"
        assert [query.slug for query in eval_set if plain(query.text) in seen] == []

        # Every quotation, then the long ones: skipping the short in the pattern
        # would pair the closing quote of one with the opening quote of the next.
        quoted = {plain(text) for text in re.findall(r'"([^"]*)"', INSTRUCTIONS) if len(text) >= 12}
        # The two phrases the prompt gives a fixed meaning. They are Scout's
        # vocabulary rather than examples, and a set without them tests less.
        assert quoted >= DEFINED_PHRASES
        examples = quoted - DEFINED_PHRASES
        assert examples, "the prompt's examples were not found"
        repeated = [
            (query.slug, example)
            for query in eval_set
            for example in sorted(examples)
            if example in plain(query.text)
        ]
        assert repeated == []

        for word in GIVEN_AWAY:
            assert word in INSTRUCTIONS, f"the prompt no longer mentions {word!r}"
            assert [q.slug for q in eval_set if word in plain(q.text).split()] == []

    def test_the_reference_text_repeats_no_quantity_a_filter_carries(
        self, eval_set: tuple[EvalQuery, ...]
    ) -> None:
        offenders = [query.slug for query in eval_set if QUANTITY.search(query.semantic_query)]
        assert offenders == []

    def test_a_query_tagged_with_a_kind_has_what_the_kind_is_about(
        self, eval_set: tuple[EvalQuery, ...]
    ) -> None:
        """The tags select rows in a report, so a wrong one misfiles a result."""
        for query in eval_set:
            filters = query.filters
            if "unsupported" in query.kinds:
                assert query.unsupported, query.slug
            if "amenities" in query.kinds:
                assert filters.amenities, query.slug
            if "character_with_filters" in query.kinds:
                assert filters != NamedFilters(), query.slug
            if "character" in query.kinds:
                assert filters == NamedFilters(), query.slug
                assert query.unsupported == (), query.slug
            if "disjunction" in query.kinds:
                several = (filters.neighbourhoods, filters.room_types, filters.property_types)
                assert len(query.unsupported) > 1 or any(len(names) > 1 for names in several), (
                    query.slug
                )

    def test_a_flat_or_a_house_is_an_entire_place_unless_a_room_in_it_is_asked_for(
        self, eval_set: tuple[EvalQuery, ...]
    ) -> None:
        """Decided by the owner. Real requests say "flat" far more than "entire place"."""
        named = [q for q in eval_set if re.search(r"\b(flat|apartment|house)\b", q.text, re.I)]
        assert len(named) >= 5
        for query in named:
            asks_for_a_room = "room in" in query.text
            expected = "Private room" if asks_for_a_room else "Entire home/apt"
            assert query.filters.room_types == (expected,), query.slug
            assert query.filters.property_types == (), query.slug

    def test_every_disjunction_is_tagged(self, eval_set: tuple[EvalQuery, ...]) -> None:
        for query in eval_set:
            filters = query.filters
            if any(
                len(names) > 1
                for names in (filters.neighbourhoods, filters.room_types, filters.property_types)
            ):
                assert "disjunction" in query.kinds, query.slug


VALID: Final = """
[[query]]
slug = "a-query"
text = "Somewhere quiet for two in June"
kinds = ["unsupported"]
semantic_query = "somewhere quiet"
filters = { min_accommodates = 2 }
unsupported = ["in June"]
"""


def write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "queries.toml"
    path.write_text(body, encoding="utf-8")
    return path


class TestASetThatCannotBeScoredIsRefused:
    def test_a_valid_one_loads(self, tmp_path: Path) -> None:
        (query,) = load_eval_set(write(tmp_path, VALID))
        assert query.filters == NamedFilters(min_accommodates=2)
        assert query.unsupported == ("in June",)
        assert query.may_be_unsupported == ()

    @pytest.mark.parametrize(
        ("old", "new", "named"),
        [
            ("min_accommodates = 2", "min_guests = 2", "min_guests"),
            ("min_accommodates = 2", "min_rating = 7", "min_rating"),
            ("unsupported = [", "unsuported = [", "unsuported"),
            ("min_accommodates = 2", "min_price = 90, max_price = 40", "exceeds max_price"),
            ('["in June"]', '["in July"]', "in July"),
            ('["in June"]', '[" "]', "own words"),
            ('["unsupported"]', '["tricky"]', "kinds"),
            ('["unsupported"]', "[]", "kinds"),
            ('"a-query"', '"../a-query"', "slug"),
            ('"somewhere quiet"', '""', "must not be blank"),
            ('"somewhere quiet"', '"  "', "must not be blank"),
        ],
    )
    def test_a_mistake_in_a_query_is_named(
        self, tmp_path: Path, old: str, new: str, named: str
    ) -> None:
        assert old in VALID
        with pytest.raises(EvalSetError, match=re.escape(named)):
            load_eval_set(write(tmp_path, VALID.replace(old, new)))

    def test_a_repeated_slug_is_refused(self, tmp_path: Path) -> None:
        other = VALID.replace("Somewhere quiet", "Anywhere quiet")
        with pytest.raises(EvalSetError, match="repeats a slug: a-query"):
            load_eval_set(write(tmp_path, VALID + other))

    def test_a_query_repeated_under_another_slug_is_refused(self, tmp_path: Path) -> None:
        """It would count twice in every average."""
        other = VALID.replace("a-query", "b-query").replace("Somewhere quiet", "SOMEWHERE  quiet")
        with pytest.raises(EvalSetError, match="repeats a query"):
            load_eval_set(write(tmp_path, VALID + other))

    @pytest.mark.parametrize("body", ["", "[[query]\n", "query = []\n"])
    def test_an_empty_or_broken_file_is_refused(self, tmp_path: Path, body: str) -> None:
        with pytest.raises(EvalSetError):
            load_eval_set(write(tmp_path, body))

    def test_a_missing_file_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(EvalSetError, match="could not read"):
            load_eval_set(tmp_path / "nowhere.toml")
