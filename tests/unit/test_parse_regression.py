"""Parse regression: real Claude answers, recorded once, checked on every push.

Each query in ``tests/fixtures/parse/cases.json`` has an expected parse below,
written by hand before its first response was recorded. Recording first and
asserting afterwards would only prove the model is consistent, not that it is
right. One expectation was changed later, and not to match an answer:
``dates_and_landmark`` now follows the owner's decision on what a price for a
stay means.

The first recording showed mistakes the checks let through, so they were made
stricter before the second: a number a filter carries may not be said again in
the semantic query, and more of the qualities asked for must be in it. The prompt
was adjusted for those same mistakes. ``newborn_trip`` and ``group_of_ten`` were
added then, as queries it was not adjusted for.

The second recording's three misses were then worked on in turn, ``newborn_trip``
among them, so neither query counts as unseen any longer. Eight new ones do. They
are marked ``unseen`` in ``cases.json`` and scored apart: a prompt that only
fixes the answers it was adjusted for has learned those answers and nothing else.
They were written before that work began. A review then reworded one query, let
two expectations accept a second word, and had the prompt's price rule say "length
of stay", citing ``budget_for_a_week``. That was after the prompt was written but
before any of the eight had been answered.

Before the fourth recording, the owner decided that a flat, an apartment or a house
means an entire place. The prompt said so, and an example that treated "cottage" as
mere description went, because it is a property type in London. Told in words, the
model still set no room type for ``flat_or_house``. So before the fifth, the answer
gained a label for the kind of home, and code sets the room type from it.
``flat_or_house`` has been worked on since, and no longer counts as unseen. Of the
eight that do, only ``top_floor_apartment`` and ``house_as_a_landmark`` are answered for
the first time in the fifth. ``room_in_a_house`` and ``old_cottage`` had been answered
once before it, and the other four twice.

The approved cost of a run covers twenty-one queries, so each new one took the place
of one that asked the same as another here: ``unnamed_setting``, ``toddler_at_home``,
``price_with_nights``, ``writing_a_novel`` and ``total_price_for_a_stay``. Each had met
its expectation the last time it was answered.

The recorded answers are replayed through the real Parse node with the backend
faked, so this runs in the unit suite with no key, no network and no cost.

A recorded answer is evidence only for the request it answered. Each recording
stores that request as it went out on the wire, and every replayed call is
checked against it, prefix and messages both. So an edit to the Parse prompt,
the grounding block, the response schema, the effort level, the output budget
or the model fails here until the answers are recorded again. That is
deliberate: old answers replayed against a new prompt would pass while testing
nothing. Recording is an operator action that calls the paid API:
``scripts/record_parse_fixtures.py``, described in ``docs/DEVELOPMENT.md``.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import pytest

from scout.config import Settings
from scout.graph.parse import (
    Grounding,
    ParseError,
    ParseResult,
    UnsupportedConstraint,
    build_request,
    parse_query,
)
from scout.llm.anthropic_backend import to_create_params
from scout.llm.backend import LlmRequest, StopReason, TextBlock
from scout.llm.fake_backend import FakeBackend, FakeTurn
from scout.llm.pricing import Usage, model_alias
from scout.llm.usage import UsageAccumulator
from scout.retrieval.filters import Filters

FIXTURES: Final = Path(__file__).resolve().parents[1] / "fixtures" / "parse"
CASES_FILE: Final = FIXTURES / "cases.json"
#: Everything the recording script writes, and nothing else. It is replaced as
#: one directory, so a prefix and the answers recorded for it never mix with an
#: older recording's.
RECORDED: Final = FIXTURES / "recorded"
PREFIX_FILE: Final = RECORDED / "_prefix.json"

HOW_TO_RECORD: Final = (
    "SCOUT_LLM_BACKEND=anthropic uv run python scripts/record_parse_fixtures.py "
    "(it calls the paid API; see docs/DEVELOPMENT.md)"
)
REFRESH: Final = (
    "The recorded answers no longer match the request Parse sends. That follows a "
    "change to the prompt, schema, effort, budget or model, and also a dependency "
    "upgrade that rewords a validation message quoted in a recorded retry. If the "
    f"change is intended, record them again: {HOW_TO_RECORD}."
)


# --- The cases and their vocabulary ----------------------------------------


def load_cases() -> dict[str, Any]:
    cases: dict[str, Any] = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    return cases


def grounding_from(names: dict[str, Any]) -> Grounding:
    """The fixture vocabulary, with each lookup's ids numbered in name order.

    No id reaches the model, which works in names, so the numbering only has to
    agree with :func:`ids` below.
    """

    def numbered(values: list[str]) -> dict[str, int]:
        return {name: index for index, name in enumerate(sorted(values), start=1)}

    return Grounding(
        city=names["city"],
        neighbourhoods=numbered(names["neighbourhoods"]),
        room_types=numbered(names["room_types"]),
        property_types=numbered(names["property_types"]),
        amenities=frozenset(names["amenities"]),
    )


CASES: Final = load_cases()
GROUNDING: Final = grounding_from(CASES["grounding"])
QUERIES: Final[dict[str, str]] = {case["slug"]: case["query"] for case in CASES["cases"]}
#: Queries the current prompt was not adjusted for. Once a miss among them has
#: been worked on, a query is no longer unseen and its mark has to go.
UNSEEN: Final[frozenset[str]] = frozenset(
    case["slug"] for case in CASES["cases"] if case.get("unseen", False)
)


def ids(field_name: str, *names: str) -> tuple[int, ...]:
    """Lookup ids for names, failing loudly on a name the fixture vocabulary lacks."""
    lookup = GROUNDING.lookup(field_name)
    return tuple(lookup[name] for name in names)


# --- What each query should parse to -----------------------------------------
#
# Written before recording. Filters are compared field by field and exactly:
# they are what reaches SQL. The two free-text outputs are checked for the
# words that matter, because their phrasing is the model's to choose.


@dataclass(frozen=True)
class Expected:
    filters: Filters
    #: Words that must appear in ``semantic_query``, case-insensitively. ``"a|b"``
    #: is met by either, where the user's meaning has more than one natural word.
    semantic_mentions: tuple[str, ...] = ()
    #: Words each of which some unsupported constraint must mention, with no
    #: constraint left over that mentions none of them. ``()`` asserts there are
    #: none at all.
    unsupported_mentions: tuple[str, ...] = ()
    #: Words a constraint may mention but need not, where either reading of the
    #: query is defensible.
    unsupported_may_mention: tuple[str, ...] = ()
    #: Names the model emitted that the vocabulary lacks, as (field, value).
    ungrounded: tuple[tuple[str, str], ...] = ()


EXPECTED: Final[dict[str, Expected]] = {
    "plain_conjunction": Expected(
        Filters(
            neighbourhood_ids=ids("neighbourhoods", "Islington"),
            max_price=180,
            min_accommodates=4,
            min_bedrooms=2,
        ),
    ),
    "disjunction": Expected(
        Filters(
            neighbourhood_ids=ids("neighbourhoods", "Hackney", "Tower Hamlets"),
            room_type_ids=ids("room_types", "Private room"),
            max_price=150,
            min_accommodates=2,
        ),
    ),
    # A landmark and a date range: no filter for either. The length of the stay
    # is a filter, because a listing that insists on more nights cannot take it.
    # £200 is for the two nights together: a price beside a length of stay is a
    # total unless the user says it is nightly. That was decided by the project's
    # owner after two recordings; until then this expected £200 a night.
    "dates_and_landmark": Expected(
        Filters(max_price=100, max_minimum_nights=2),
        semantic_mentions=("quiet", "British Museum"),
        unsupported_mentions=("British Museum", "June"),
    ),
    # "Well reviewed" has one fixed meaning in the prompt, 4.5.
    "quality_over_sparse_data": Expected(
        Filters(
            neighbourhood_ids=ids("neighbourhoods", "Camden"),
            min_rating=4.5,
            min_reviews=20,
        ),
    ),
    # Parsed as written: the ceiling is kept, the rest is left to ranking.
    # Whether "penthouse" is also reported as unsupported is a judgement call.
    # "Cheap" and "luxury" are not: the prompt leaves descriptive qualities out.
    "contradiction": Expected(
        Filters(neighbourhood_ids=ids("neighbourhoods", "Westminster"), max_price=40),
        semantic_mentions=("penthouse", "luxury"),
        unsupported_may_mention=("penthouse",),
    ),
    # Several amenities mean all of them.
    "several_amenities": Expected(
        Filters(
            neighbourhood_ids=ids("neighbourhoods", "Greenwich"),
            amenities=("Pets allowed", "Free parking on premises", "Dedicated workspace"),
        ),
    ),
    # Neither has a column in this vocabulary, so both are reported, not filtered.
    "amenities_without_a_filter": Expected(
        Filters(neighbourhood_ids=ids("neighbourhoods", "Southwark"), min_accommodates=3),
        semantic_mentions=("hot tub", "wifi"),
        unsupported_mentions=("hot tub", "wifi"),
    ),
    # Another currency keeps its number and is reported.
    "foreign_currency": Expected(
        Filters(
            property_type_ids=ids("property_types", "Boat"),
            max_price=150,
            min_accommodates=2,
        ),
        unsupported_mentions=("euro",),
    ),
    # Shoreditch is not a neighbourhood Scout knows: no gazetteer, no guess.
    "area_not_in_the_vocabulary": Expected(
        Filters(max_price=120, min_accommodates=2),
        semantic_mentions=("Shoreditch",),
        unsupported_mentions=("Shoreditch",),
    ),
    # Character and setting only: the prompt names all four as semantic.
    "character_only": Expected(
        Filters(),
        semantic_mentions=("quiet", "cosy", "water", "remote"),
    ),
    # A newborn is a purpose, and does not ask for the Crib amenity.
    "newborn_trip": Expected(
        Filters(neighbourhood_ids=ids("neighbourhoods", "Hackney")),
        semantic_mentions=("calm", "newborn"),
    ),
    "group_of_ten": Expected(
        Filters(
            neighbourhood_ids=ids("neighbourhoods", "Greenwich"),
            min_accommodates=10,
            min_bathrooms=3,
            max_price=400,
        ),
        semantic_mentions=("rustic",),
    ),
    # --- The unseen queries. The prompt was not adjusted for an answer to any of
    # --- them. That a purpose is not an amenity is checked only by queries seen before.
    #
    # A station with a name is a place Scout cannot find, and has to be reported.
    "named_station": Expected(
        Filters(min_bedrooms=2),
        semantic_mentions=("lively", "King's Cross"),
        unsupported_mentions=("King's Cross",),
    ),
    # Both are asked for, in words that are not the vocabulary's.
    "amenities_in_other_words": Expected(
        Filters(
            neighbourhood_ids=ids("neighbourhoods", "Westminster"),
            min_accommodates=4,
            amenities=("Crib", "Bathtub"),
        ),
    ),
    # A price beside a number of nights is for all of them, unless the user says it
    # is for one.
    "nightly_price_with_nights": Expected(
        Filters(
            neighbourhood_ids=ids("neighbourhoods", "Greenwich"),
            max_price=130,
            min_accommodates=2,
            max_minimum_nights=5,
        ),
    ),
    # A week is seven nights, a couple is two people, and a park without a name
    # is a setting.
    "budget_for_a_week": Expected(
        Filters(max_price=140, min_accommodates=2, max_minimum_nights=7),
        semantic_mentions=("peaceful", "park"),
    ),
    # --- What a kind of home asks for, decided by the owner: a flat, an apartment
    # --- or a house is an entire place. Written before the answers were recorded.
    "flat_or_house": Expected(
        Filters(
            neighbourhood_ids=ids("neighbourhoods", "Tower Hamlets"),
            room_type_ids=ids("room_types", "Entire home/apt"),
            max_price=260,
            min_accommodates=6,
        ),
        semantic_mentions=("flat", "house"),
    ),
    # The house is where the room is.
    "room_in_a_house": Expected(
        Filters(
            neighbourhood_ids=ids("neighbourhoods", "Camden"),
            room_type_ids=ids("room_types", "Private room"),
            max_price=75,
            min_accommodates=2,
        ),
        semantic_mentions=("homely", "house"),
    ),
    # A cottage is a property type of its own. Like the boat, it sets no room type.
    "old_cottage": Expected(
        Filters(
            property_type_ids=ids("property_types", "Entire cottage"),
            max_price=190,
            min_accommodates=3,
        ),
        semantic_mentions=("old", "beam"),
        # Beams can be read as a feature Scout has no filter for.
        unsupported_may_mention=("beam",),
    ),
    "top_floor_apartment": Expected(
        Filters(
            neighbourhood_ids=ids("neighbourhoods", "Southwark"),
            room_type_ids=ids("room_types", "Entire home/apt"),
            max_price=230,
            min_accommodates=4,
        ),
        semantic_mentions=("top", "apartment", "view"),
        # Either can be read as a feature Scout has no filter for.
        unsupported_may_mention=("top", "view"),
    ),
    # Somerset House is a place to be near. It is not the home, and asks for no type.
    "house_as_a_landmark": Expected(
        Filters(max_price=210, min_accommodates=2),
        semantic_mentions=("smart", "Somerset House"),
        unsupported_mentions=("Somerset House",),
    ),
}

ENTIRE_PLACE: Final = ids("room_types", "Entire home/apt")

#: Queries whose recorded answer is wrong, each with exactly how. A known miss
#: is a published finding, not a skipped test: it runs as a strict xfail that
#: expects only :class:`ExpectationMissedError`, so it shows in every run, fails
#: again the day the answer comes out right or wrong in any other way, and still
#: fails outright on a stale or missing recording. Filled only from a real
#: recording, never to make a run pass.
KNOWN_MISSES: Final[dict[str, list[str]]] = {
    # The filters are right in both. A number is said again for ranking. The first
    # met its expectation on the recording before this one.
    "disjunction": ["semantic_query repeats 'two', which a filter carries"],
    "named_station": ["semantic_query repeats 'two', which a filter carries"],
    # The rule this recording was made for. The prompt says a flat or a house is an
    # entire place, and the answer kept the words but set no room type.
    "flat_or_house": [f"filters.room_type_ids: expected {ENTIRE_PLACE}, got ()"],
}


class ExpectationMissedError(Exception):
    """A recorded answer parsed, or failed to, other than as expected.

    Its own type so that a known miss can expect exactly this and nothing else.
    """


# --- The recordings ---------------------------------------------------------


def wire_prefix(request: LlmRequest) -> dict[str, Any]:
    """Every argument the backend sends besides the messages, exactly as it sends them.

    Taken from the one function that assembles the call, so a parameter added
    to the call is part of the comparison without anyone remembering to add it.
    """
    params: dict[str, Any] = dict(to_create_params(request))
    del params["messages"]
    return params


def wire_messages(request: LlmRequest) -> list[Any]:
    return list(to_create_params(request)["messages"])


def as_json(value: object) -> str:
    """One stable rendering, for comparing and for a diff."""
    return json.dumps(value, indent=2, ensure_ascii=False)


def readable(value: object) -> object:
    """``value`` with every multi-line string split into its lines, for a diff.

    The system prompt is one string; diffed whole, a one-word edit would print
    all of it twice. Only the display changes: equality is decided on the
    bytes as they went out.
    """
    if isinstance(value, str) and "\n" in value:
        return value.split("\n")
    if isinstance(value, dict):
        return {key: readable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [readable(item) for item in value]
    return value


def mismatch(recorded: object, current: object, *, what: str) -> str | None:
    """A unified diff when ``current`` is not what was recorded, else ``None``."""
    if as_json(recorded) == as_json(current):
        return None
    diff = difflib.unified_diff(
        as_json(readable(recorded)).splitlines(),
        as_json(readable(current)).splitlines(),
        fromfile=f"{what} (recorded)",
        tofile=f"{what} (now)",
        lineterm="",
    )
    return "\n".join(diff)


def recording_path(slug: str) -> Path:
    return RECORDED / f"{slug}.json"


def load_fixture(path: Path) -> dict[str, Any]:
    """A recorded file, or a failure that says how to make it."""
    if not path.exists():
        pytest.fail(f"{path.name} has not been recorded. Record it with: {HOW_TO_RECORD}.")
    fixture: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return fixture


def load_recording(slug: str) -> dict[str, Any]:
    return load_fixture(recording_path(slug))


def load_prefix() -> dict[str, Any]:
    return load_fixture(PREFIX_FILE)


def first_request(slug: str, model: str) -> LlmRequest:
    return build_request(QUERIES[slug], GROUNDING, model=model)


class Replay:
    """A router for :class:`FakeBackend` that answers only the recorded requests.

    Every call is checked before it is answered: the prefix against the one the
    answers were recorded for, and the messages against what that call sent. A
    retry worded differently from the one recorded fails here, rather than
    being answered with a response written for other words.
    """

    def __init__(self, slug: str, prefix: dict[str, Any], calls: list[dict[str, Any]]) -> None:
        self.slug = slug
        self.prefix = prefix
        self.calls = calls
        self.made = 0

    def __call__(self, request: LlmRequest) -> FakeTurn:
        index = self.made
        self.made += 1
        where = f"{self.slug}, call {index + 1}"
        assert index < len(self.calls), (
            f"{where}: only {len(self.calls)} call(s) were recorded. {REFRESH}"
        )
        recorded = self.calls[index]
        for what, before, now in (
            ("request prefix", self.prefix, wire_prefix(request)),
            ("messages", recorded["messages"], wire_messages(request)),
        ):
            diff = mismatch(before, now, what=what)
            assert diff is None, f"{where}:\n{diff}\n{REFRESH}"

        response = recorded["response"]
        stop_reason: StopReason = response["stop_reason"]
        return FakeTurn(
            content=(TextBlock(response["text"]),),
            stop_reason=stop_reason,
            usage=Usage(**response["usage"]),
        )


def replay(slug: str) -> tuple[ParseResult | ParseError, Replay]:
    """Run Parse on the recorded answers. A recorded failure to parse is an outcome."""
    prefix = load_prefix()
    router = Replay(slug, prefix["wire"], load_recording(slug)["calls"])
    settings = Settings(_env_file=None, model_parse=prefix["model"])  # type: ignore[call-arg]
    try:
        result: ParseResult | ParseError = parse_query(
            QUERIES[slug],
            backend=FakeBackend(router=router),
            grounding=GROUNDING,
            settings=settings,
            usage=UsageAccumulator(),
        )
    except ParseError as exc:
        result = exc
    return result, router


# --- Comparing a parse with its expectation --------------------------------


def mentions(text: str, word: str) -> bool:
    """Whether ``text`` contains ``word``, whatever its case, spacing or punctuation.

    "Wi-Fi", "wifi" and "wi fi" are one word spelled three ways, and which one
    the model picks says nothing about the parse.
    """

    def plain(value: str) -> str:
        return re.sub(r"[-\s'\u2019]", "", value.casefold())

    return plain(word) in plain(text)


#: "One" is left out: in a semantic query it is far more often a pronoun.
NUMBER_WORDS: Final = {
    word: value
    for value, word in (
        *enumerate(
            [
                "two",
                "three",
                "four",
                "five",
                "six",
                "seven",
                "eight",
                "nine",
                "ten",
                "eleven",
                "twelve",
                "thirteen",
                "fourteen",
                "fifteen",
                "sixteen",
                "seventeen",
                "eighteen",
                "nineteen",
                "twenty",
            ],
            start=2,
        ),
        *zip(
            range(30, 101, 10),
            ["thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred"],
            strict=True,
        ),
    )
}


def repeated_numbers(filters: Filters, semantic_query: str) -> list[str]:
    """Numbers a filter was set from that the semantic query says again.

    The prompt asks for them to be left out: they are embedded for ranking, where
    "for 4 people" pulls towards listings that merely mention a four. A price for
    a whole stay counts too, though the filter holds only one night of it.
    """
    carried = {
        float(value)
        for value in filters.model_dump(exclude={"near"}).values()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }
    if filters.max_minimum_nights is not None:
        prices = (filters.min_price, filters.max_price)
        carried |= {price * filters.max_minimum_nights for price in prices if price is not None}
    # Whole tokens only: the 2 in "E2" and in "2nd floor" is not a number said.
    said = re.findall(r"(?<![\w.])(?:[a-z]+|\d+(?:\.\d+)?)(?![\w])", semantic_query.casefold())
    return [
        token
        for token in said
        if (NUMBER_WORDS.get(token) if token.isalpha() else float(token)) in carried
    ]


def differences(expected: Expected, result: ParseResult | ParseError) -> list[str]:
    """Every way ``result`` falls short of ``expected``, one readable line each."""
    if isinstance(result, ParseError):
        return [f"no parse after {len(result.attempts)} attempts: {result}"]

    problems: list[str] = []
    for name in Filters.model_fields:
        want, got = getattr(expected.filters, name), getattr(result.filters, name)
        if want != got:
            problems.append(f"filters.{name}: expected {want!r}, got {got!r}")

    for word in expected.semantic_mentions:
        if not any(mentions(result.semantic_query, either) for either in word.split("|")):
            problems.append(f"semantic_query {result.semantic_query!r} does not mention {word!r}")

    for number in repeated_numbers(result.filters, result.semantic_query):
        problems.append(f"semantic_query repeats {number!r}, which a filter carries")

    # The constraint is the user's own words. A word that appears only in some
    # other item's reason was not reported as an ask.
    reported = [item.constraint for item in result.unsupported_constraints]
    wanted = expected.unsupported_mentions
    for word in wanted:
        if not any(mentions(text, word) for text in reported):
            problems.append(f"no unsupported constraint mentions {word!r}: {reported!r}")
    for text in reported:
        if not any(mentions(text, word) for word in (*wanted, *expected.unsupported_may_mention)):
            problems.append(f"unexpected unsupported constraint {text!r}")

    ungrounded = tuple((item.field, item.value) for item in result.ungrounded)
    if ungrounded != expected.ungrounded:
        problems.append(f"ungrounded: expected {expected.ungrounded!r}, got {ungrounded!r}")
    return problems


# --- The fixture set itself -------------------------------------------------


def test_every_query_has_an_expectation_and_a_recording() -> None:
    assert set(EXPECTED) == set(QUERIES)
    missing = sorted(slug for slug in QUERIES if not recording_path(slug).exists())
    assert not missing, f"no recorded answer for {missing}. Record them with: {HOW_TO_RECORD}."
    stray = sorted(
        path.name
        for path in RECORDED.glob("*.json")
        if path != PREFIX_FILE and path.stem not in QUERIES
    )
    assert not stray, f"recordings for queries that no longer exist: {stray}"


def test_a_known_miss_names_a_real_query() -> None:
    assert set(KNOWN_MISSES) <= set(QUERIES)


def test_enough_queries_are_unseen_to_score_the_prompt_on() -> None:
    """Without them, a prompt fitted to the queries it was adjusted for looks perfect."""
    assert len(UNSEEN) >= 6


def test_every_expected_name_is_in_the_fixture_vocabulary() -> None:
    """An expectation naming an amenity the vocabulary lacks could never be met."""
    for slug, expected in EXPECTED.items():
        unknown = set(expected.filters.amenities) - GROUNDING.amenities
        assert not unknown, f"{slug}: {sorted(unknown)} is not in the fixture amenities"


def test_the_recordings_are_for_the_model_parse_runs_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answers recorded on another model say nothing about this one."""
    monkeypatch.delenv("SCOUT_MODEL_PARSE", raising=False)
    default = Settings(_env_file=None).model_parse  # type: ignore[call-arg]
    prefix = load_prefix()

    assert prefix["model"] == default, REFRESH
    # And it is the model that answered: the API names the one that served each call.
    answered = {
        call["response"]["model"] for slug in QUERIES for call in load_recording(slug)["calls"]
    }
    assert answered == set(prefix["served_by"])
    assert {model_alias(model) for model in answered} == {default}


@pytest.mark.parametrize("slug", sorted(QUERIES))
def test_a_recording_is_filed_under_the_query_it_answers(slug: str) -> None:
    assert load_recording(slug)["query"] == QUERIES[slug]


# --- The recorded request is the one Parse sends --------------------------


def test_parse_sends_the_prefix_the_answers_were_recorded_for() -> None:
    """System prompt, grounding, schema, effort, budget and model, byte for byte.

    The cheapest guard there is on the prompt cache too: the recorded prefix was
    built in another process, so a byte that moves between builds shows up here
    as a diff.
    """
    recorded = load_prefix()
    for slug in QUERIES:
        current = wire_prefix(first_request(slug, recorded["model"]))
        diff = mismatch(recorded["wire"], current, what="request prefix")
        assert diff is None, f"{slug}:\n{diff}\n{REFRESH}"


def unpatched_prefix() -> dict[str, Any]:
    return wire_prefix(first_request("plain_conjunction", "claude-haiku-5-5"))


def test_an_edit_to_the_prompt_changes_the_compared_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guard's premise, checked without a recording: an edit moves the prefix."""
    import scout.graph.parse as parse_module
    from scout.graph.prompts.parse import system_prompt

    before = unpatched_prefix()
    # Patched where Parse looks it up, so the request it builds carries the edit.
    monkeypatch.setattr(
        parse_module, "system_prompt", lambda vocabulary: system_prompt(vocabulary) + "\nBe brief."
    )

    diff = mismatch(before, unpatched_prefix(), what="request prefix")
    assert diff is not None
    # The diff names the edit as a line of its own, rather than printing the
    # whole prompt twice.
    assert '+        "Be brief."' in diff.splitlines()
    assert len(diff.splitlines()) < 15


def test_an_edit_to_the_schema_changes_the_compared_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scout.graph.parse as parse_module
    from scout.graph.parse import response_schema

    before = unpatched_prefix()

    def renamed(grounding: Grounding) -> dict[str, Any]:
        schema = response_schema(grounding)
        schema["properties"]["price_ceiling"] = schema["properties"].pop("max_price")
        return schema

    monkeypatch.setattr(parse_module, "response_schema", renamed)

    assert mismatch(before, unpatched_prefix(), what="request prefix") is not None


def test_a_replay_refuses_a_request_it_was_not_recorded_for() -> None:
    """Every replayed call is checked, so no single test can be skipped around."""
    request = first_request("plain_conjunction", "claude-haiku-5-5")
    stale_prefix = {**wire_prefix(request), "max_tokens": 1}
    router = Replay(
        "plain_conjunction",
        stale_prefix,
        [{"messages": wire_messages(request), "response": {}}],
    )

    with pytest.raises(AssertionError, match="request prefix"):
        router(request)


# --- The recorded answers parse as expected ---------------------------------


@pytest.mark.parametrize(
    "slug",
    [
        pytest.param(
            slug,
            marks=pytest.mark.xfail(
                strict=True, raises=ExpectationMissedError, reason="; ".join(KNOWN_MISSES[slug])
            )
            if slug in KNOWN_MISSES
            else (),
        )
        for slug in sorted(QUERIES)
    ],
)
def test_the_recorded_answer_parses_as_expected(slug: str) -> None:
    result, router = replay(slug)

    assert router.made == len(router.calls), (
        f"{slug}: {len(router.calls)} calls were recorded and Parse made {router.made}. {REFRESH}"
    )
    problems = differences(EXPECTED[slug], result)
    if slug in KNOWN_MISSES and problems:
        assert problems == KNOWN_MISSES[slug], f"{slug} is wrong in a new way"
    if problems:
        raise ExpectationMissedError(f"{slug}: {QUERIES[slug]!r}\n  " + "\n  ".join(problems))


def test_a_wrong_parse_is_reported_field_by_field() -> None:
    """When an answer is wrong, the failure says which field and how."""
    expected = EXPECTED["disjunction"]
    wrong = ParseResult(
        filters=expected.filters.model_copy(update={"max_price": 15.0, "min_accommodates": None}),
        semantic_query="private room",
        unsupported_constraints=(),
        ungrounded=(),
    )

    problems = differences(expected, wrong)

    assert problems == [
        "filters.max_price: expected 150.0, got 15.0",
        "filters.min_accommodates: expected 2, got None",
    ]


def test_a_repeated_number_is_part_of_the_comparison() -> None:
    expected = EXPECTED["disjunction"]
    wrong = ParseResult(
        filters=expected.filters,
        semantic_query="private room for two guests",
        unsupported_constraints=(),
        ungrounded=(),
    )

    assert differences(expected, wrong) == ["semantic_query repeats 'two', which a filter carries"]


@pytest.mark.parametrize(
    ("semantic_query", "repeated"),
    [
        ("place to stay for 4 people with at least two bedrooms", ["4", "two"]),
        ("a bright flat", []),
        ("flat 14 on a quiet street", []),  # 14 is not the 4 a filter carries
        ("quiet place near E2, 2nd floor", []),  # neither is a number said
        ("the one with a great view", []),
        ("at least twenty reviews", ["twenty"]),
        ("up to £150 a night", ["150"]),
    ],
)
def test_a_number_a_filter_carries_is_not_said_again(
    semantic_query: str, repeated: list[str]
) -> None:
    filters = Filters(
        min_accommodates=4, min_bedrooms=2, min_beds=1, min_reviews=20, max_price=150.0
    )

    assert repeated_numbers(filters, semantic_query) == repeated


def test_the_price_of_a_whole_stay_is_not_said_again_either() -> None:
    """The filter holds one night of it, so the total is not a number it carries."""
    filters = Filters(max_price=100, max_minimum_nights=2)

    assert repeated_numbers(filters, "quiet place under £200") == ["200"]
    assert repeated_numbers(Filters(max_price=100), "quiet place under £200") == []


def test_either_of_two_natural_words_meets_an_expectation() -> None:
    expected = Expected(Filters(), semantic_mentions=("novel|writ",))

    def problems(semantic_query: str) -> list[str]:
        return differences(expected, ParseResult(Filters(), semantic_query, (), ()))

    assert problems("a place for writing") == []
    assert problems("a place to finish a novel") == []
    assert problems("a place") == ["semantic_query 'a place' does not mention 'novel|writ'"]


@pytest.mark.parametrize(
    "text", ["near King's Cross", "near King\u2019s Cross", "near Kings Cross"]
)
def test_an_apostrophe_does_not_decide_whether_a_name_is_mentioned(text: str) -> None:
    assert mentions(text, "King's Cross")


@pytest.mark.parametrize(
    ("text", "found"),
    [("a place with Wi-Fi", True), ("wifi", True), ("a wi fi place", True), ("a place", False)],
)
def test_spelling_does_not_decide_whether_a_word_is_mentioned(text: str, found: bool) -> None:
    assert mentions(text, "wifi") is found


def test_an_extra_or_missing_unsupported_ask_is_reported() -> None:
    """Both directions: an ask dropped, and one reported that a filter already met."""
    expected = EXPECTED["dates_and_landmark"]
    wrong = ParseResult(
        filters=expected.filters,
        semantic_query="quiet, near the British Museum",
        unsupported_constraints=(
            # June only in the reason: it was never reported as an ask.
            UnsupportedConstraint(
                constraint="near the British Museum", reason="no map, and no dates like June"
            ),
            UnsupportedConstraint(constraint="under £200", reason="no filter"),
        ),
        ungrounded=(),
    )

    assert differences(expected, wrong) == [
        "no unsupported constraint mentions 'June': ['near the British Museum', 'under £200']",
        "unexpected unsupported constraint 'under £200'",
    ]
