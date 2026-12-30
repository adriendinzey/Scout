"""The Parse node, driven end to end by a scripted fake. No network, no database.

The vocabulary is a handful of made-up lookups rather than a snapshot's worth:
what is under test is that every name is checked against *some* vocabulary, not
which names London happens to have.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from typing import Any, get_args

import pytest
from anthropic import transform_schema
from pydantic import ValidationError

from scout.config import Settings
from scout.graph.parse import (
    MAX_ATTEMPTS,
    PARSE_EFFORT,
    PARSE_MAX_TOKENS,
    USAGE_LABEL,
    Grounding,
    KindOfHome,
    ParseError,
    ParseOutput,
    ParseResult,
    ReportedConstraint,
    UngroundedValue,
    UnsupportedConstraint,
    UnsupportedKind,
    build_request,
    describe_validation_error,
    ground,
    parse_query,
    response_schema,
    with_feedback,
)
from scout.graph.prompts.parse import INSTRUCTIONS, render_vocabulary, retry_feedback
from scout.llm.anthropic_backend import to_output_config, to_system_blocks
from scout.llm.backend import (
    ContentBlock,
    LlmApiError,
    LlmRefusalError,
    LlmRequest,
    LlmResponse,
    LlmResponseError,
    LlmSchemaError,
    Message,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
)
from scout.llm.fake_backend import (
    DEFAULT_FAKE_USAGE,
    FakeBackend,
    FakeTurn,
    empty_turn,
    error_turn,
    json_turn,
    refusal_turn,
)
from scout.llm.usage import UsageAccumulator
from scout.retrieval.filters import Filters
from scout.retrieval.query import where_clause
from scout.retrieval.vocabulary import PASSTHROUGH_FIELDS

HACKNEY, ISLINGTON, CAMDEN = 7, 9, 3
ENTIRE_HOME = 1
RENTAL_UNIT = 4

GROUNDING = Grounding(
    city="London",
    neighbourhoods={"Hackney": HACKNEY, "Islington": ISLINGTON, "Camden": CAMDEN},
    room_types={"Entire home/apt": ENTIRE_HOME, "Private room": 2},
    property_types={"Entire rental unit": RENTAL_UNIT, "Private room in home": 5},
    amenities=frozenset({"Wifi", "Dedicated workspace"}),
)

# The column each indexed amenity would have, as the query builder is told it.
INDEXED_AMENITY_COLUMNS = {"Wifi": "has_wifi", "Dedicated workspace": "has_workspace"}

PARSE_MODEL = "claude-haiku-5-5"
SETTINGS = Settings(_env_file=None, model_parse=PARSE_MODEL)  # type: ignore[call-arg]

QUERY = "quiet flat for two in Hackney under 150 a night with wifi"


def body(**fields: Any) -> dict[str, Any]:
    """A response body with the required fields filled in and nothing constrained."""
    return {"semantic_query": "quiet flat", "unsupported_constraints": [], **fields}


def run(
    *turns: FakeTurn, query: str = QUERY, grounding: Grounding = GROUNDING
) -> tuple[ParseResult, FakeBackend, UsageAccumulator]:
    backend = FakeBackend(turns)
    usage = UsageAccumulator()
    result = parse_query(
        query, backend=backend, grounding=grounding, settings=SETTINGS, usage=usage
    )
    return result, backend, usage


def failing(*turns: FakeTurn) -> tuple[ParseError, FakeBackend, UsageAccumulator]:
    backend = FakeBackend(turns)
    usage = UsageAccumulator()
    with pytest.raises(ParseError) as caught:
        parse_query(QUERY, backend=backend, grounding=GROUNDING, settings=SETTINGS, usage=usage)
    return caught.value, backend, usage


# --- A good response -------------------------------------------------------


class TestAValidResponse:
    def test_becomes_filters_a_semantic_query_and_unsupported_constraints(self) -> None:
        result, _, _ = run(
            json_turn(
                body(
                    neighbourhoods=["Hackney"],
                    max_price=150,
                    min_accommodates=2,
                    amenities=["Wifi"],
                    semantic_query="quiet flat",
                    unsupported_constraints=[
                        {"constraint": "free in June", "reason": "dates are not searchable"}
                    ],
                )
            )
        )

        assert result.filters == Filters(
            neighbourhood_ids=(HACKNEY,),
            max_price=150,
            min_accommodates=2,
            amenities=("Wifi",),
        )
        assert result.semantic_query == "quiet flat"
        assert result.unsupported_constraints == (
            UnsupportedConstraint(constraint="free in June", reason="dates are not searchable"),
        )
        assert result.ungrounded == ()

    def test_names_become_ids_and_several_mean_any_of_them(self) -> None:
        result, _, _ = run(
            json_turn(
                body(
                    neighbourhoods=["Islington", "Hackney"],
                    room_types=["Entire home/apt"],
                    property_types=["Entire rental unit"],
                )
            )
        )

        assert result.filters.neighbourhood_ids == (HACKNEY, ISLINGTON)
        assert result.filters.room_type_ids == (ENTIRE_HOME,)
        assert result.filters.property_type_ids == (RENTAL_UNIT,)

    def test_a_filter_the_model_left_out_is_unconstrained(self) -> None:
        result, _, _ = run(json_turn(body()))

        assert result.filters.is_empty()
        assert result.filters.min_bedrooms is None

    def test_makes_exactly_one_call_and_prices_it(self) -> None:
        result, backend, usage = run(json_turn(body()))

        assert len(backend.calls) == 1
        assert [record.label for record in usage.calls] == [USAGE_LABEL]
        assert usage.total_cost_usd > 0
        assert len(result.attempts) == 1
        assert result.attempts[0].error is None

    def test_records_what_the_model_actually_said(self) -> None:
        payload = body(max_price=90)
        result, _, _ = run(json_turn(payload))

        assert json.loads(result.attempts[-1].raw_output) == payload

    def test_the_semantic_query_is_trimmed(self) -> None:
        result, _, _ = run(json_turn(body(semantic_query="  quiet flat \n")))

        assert result.semantic_query == "quiet flat"


class TestTheRequest:
    def test_uses_the_parse_model_from_settings(self) -> None:
        custom = Settings(_env_file=None, model_parse="claude-sonnet-5")  # type: ignore[call-arg]
        backend = FakeBackend([json_turn(body())])

        parse_query(
            QUERY,
            backend=backend,
            grounding=GROUNDING,
            settings=custom,
            usage=UsageAccumulator(),
        )

        assert backend.calls[0].model == "claude-sonnet-5"

    def test_asks_haiku_5_5_for_low_effort(self) -> None:
        _, backend, _ = run(json_turn(body()))

        assert PARSE_EFFORT == "low"
        assert backend.calls[0].effort == "low"

    @pytest.mark.parametrize(
        ("model", "effort"),
        [
            ("claude-sonnet-5", "low"),
            # Rejects the field with a 400, and does not think unless asked.
            ("claude-haiku-4-5", None),
            ("claude-haiku-4-5-20251001", None),
        ],
    )
    def test_sends_effort_only_to_a_model_that_takes_it(
        self, model: str, effort: str | None
    ) -> None:
        custom = Settings(_env_file=None, model_parse=model)  # type: ignore[call-arg]
        backend = FakeBackend([json_turn(body())])

        parse_query(
            QUERY, backend=backend, grounding=GROUNDING, settings=custom, usage=UsageAccumulator()
        )

        assert backend.calls[0].effort == effort

    def test_carries_the_parse_output_budget(self) -> None:
        _, backend, _ = run(json_turn(body()))

        assert backend.calls[0].max_tokens == PARSE_MAX_TOKENS

    def test_is_one_user_turn_with_a_schema_and_no_tools(self) -> None:
        _, backend, _ = run(json_turn(body()))
        request = backend.calls[0]

        assert request.messages == (Message.user(QUERY),)
        assert request.tools == ()
        assert request.response_schema is not None
        assert request.cache_prefix

    def test_the_query_never_enters_the_cached_prefix(self) -> None:
        _, backend, _ = run(json_turn(body()))

        assert QUERY not in backend.calls[0].system

    def test_the_system_prompt_carries_every_name_in_the_vocabulary(self) -> None:
        system = build_request(QUERY, GROUNDING, model=PARSE_MODEL).system

        for names in GROUNDING.vocabularies().values():
            for name in names:
                assert f"- {name}\n" in system

    def test_a_blank_query_is_refused_before_anything_is_spent(self) -> None:
        backend = FakeBackend([json_turn(body())])

        with pytest.raises(ValueError, match="empty"):
            parse_query(
                "   ",
                backend=backend,
                grounding=GROUNDING,
                settings=SETTINGS,
                usage=UsageAccumulator(),
            )
        assert backend.calls == []


class TestTheGroundingIsReadOnly:
    """One instance serves every parse in the process; none may change it for the rest."""

    def test_its_mappings_cannot_be_edited_in_place(self) -> None:
        with pytest.raises(TypeError):
            GROUNDING.neighbourhoods["Atlantis"] = 99  # type: ignore[index]

    def test_editing_the_dict_it_was_built_from_changes_nothing(self) -> None:
        source = {"Hackney": HACKNEY}
        grounding = Grounding(
            city="London",
            neighbourhoods=source,
            room_types={},
            property_types={},
            amenities=frozenset(),
        )
        source["Atlantis"] = 99

        assert dict(grounding.neighbourhoods) == {"Hackney": HACKNEY}


# --- The cacheable prefix --------------------------------------------------


def shuffled_grounding() -> Grounding:
    """The same vocabulary as GROUNDING, every collection built in another order."""
    return Grounding(
        city="London",
        neighbourhoods=dict(reversed(GROUNDING.neighbourhoods.items())),
        room_types=dict(reversed(GROUNDING.room_types.items())),
        property_types=dict(reversed(GROUNDING.property_types.items())),
        amenities=frozenset(sorted(GROUNDING.amenities, reverse=True)),
    )


def prefix(request: LlmRequest) -> tuple[str, str, str]:
    """Everything a request sends ahead of its messages, as the bytes on the wire.

    The output config carries the schema and the effort level, and the API
    renders both into the prompt, so it is compared as the backend would send it.
    """
    return (
        json.dumps(to_system_blocks(request.system, cache=request.cache_prefix)),
        json.dumps(request.response_schema),
        json.dumps(to_output_config(request.response_schema, effort=request.effort)),
    )


class TestThePrefixIsByteStable:
    """Any byte that moves here silently empties the prompt cache."""

    def test_two_builds_of_the_grounding_render_identically(self) -> None:
        assert list(GROUNDING.neighbourhoods) != list(shuffled_grounding().neighbourhoods)

        assert GROUNDING.render().encode() == shuffled_grounding().render().encode()

    def test_two_builds_of_the_request_send_an_identical_prefix(self) -> None:
        first = build_request(QUERY, GROUNDING, model=PARSE_MODEL)
        second = build_request(QUERY, shuffled_grounding(), model=PARSE_MODEL)

        assert prefix(first) == prefix(second)

    def test_two_queries_share_one_prefix_effort_included(self) -> None:
        first = build_request(QUERY, GROUNDING, model=PARSE_MODEL)
        second = build_request("a loft in Camden", GROUNDING, model=PARSE_MODEL)

        assert prefix(first) == prefix(second)
        assert '"effort": "low"' in prefix(first)[2]
        assert first.messages != second.messages

    def test_every_parse_in_a_process_sends_the_same_prefix(self) -> None:
        """Through the node, not the builder, so a level chosen per call would show."""
        _, first, _ = run(json_turn(body()), query=QUERY)
        _, second, _ = run(json_turn(body()), query="a loft in Camden")

        assert prefix(first.calls[0]) == prefix(second.calls[0])

    def test_names_are_rendered_in_sorted_order(self) -> None:
        rendered = GROUNDING.render()
        positions = [rendered.index(f"- {name}\n") for name in ("Camden", "Hackney", "Islington")]

        assert positions == sorted(positions)

    def test_the_renderer_sorts_whatever_order_it_is_handed(self) -> None:
        """It is public, so it cannot rely on a caller having sorted first."""
        forwards = render_vocabulary(
            city="London",
            neighbourhoods=["Camden", "Hackney"],
            room_types=["Private room", "Entire home/apt"],
            property_types=["Entire rental unit"],
            amenities=["Wifi", "Dedicated workspace"],
        )
        backwards = render_vocabulary(
            city="London",
            neighbourhoods=["Hackney", "Camden"],
            room_types=["Entire home/apt", "Private room"],
            property_types=["Entire rental unit"],
            amenities=["Dedicated workspace", "Wifi"],
        )

        assert forwards == backwards

    def test_the_prefix_is_byte_identical_under_different_hash_seeds(self) -> None:
        """Python randomises string hashing per process, and with it set order.

        In-process tests cannot see that; fresh interpreters with different
        seeds can. A vocabulary rendered in set order would differ between them,
        and every run would silently miss the cache.
        """
        program = (
            "import json\n"
            "from scout.graph.parse import Grounding, build_request\n"
            "from scout.llm.anthropic_backend import to_output_config, to_system_blocks\n"
            "names = ['Wifi', 'Dedicated workspace', 'Crib', 'Bathtub', 'Gym', 'Elevator']\n"
            "grounding = Grounding(city='London',\n"
            "    neighbourhoods={n: i for i, n in enumerate(['Hackney', 'Camden', 'Islington'])},\n"
            "    room_types={'Private room': 1, 'Entire home/apt': 2},\n"
            "    property_types={'Boat': 1, 'Entire loft': 2}, amenities=frozenset(names))\n"
            "r = build_request('a quiet flat', grounding, model='claude-haiku-5-5')\n"
            "print(json.dumps([to_system_blocks(r.system, cache=True),\n"
            "    to_output_config(r.response_schema, effort=r.effort)]))\n"
        )
        outputs = set()
        for seed in ("1", "2", "3"):
            # This interpreter, running a constant program: nothing untrusted
            # reaches the command line.
            done = subprocess.run(  # noqa: S603
                [sys.executable, "-c", program],
                env={**os.environ, "PYTHONHASHSEED": seed},
                capture_output=True,
                text=True,
                check=False,
            )
            assert done.returncode == 0, done.stderr
            outputs.add(done.stdout)

        assert len(outputs) == 1

    def test_a_retry_reuses_the_first_calls_prefix(self) -> None:
        _, backend, _ = run(json_turn("not json"), json_turn(body()))

        assert prefix(backend.calls[0]) == prefix(backend.calls[1])


# --- The response schema ---------------------------------------------------


class TestTheResponseSchema:
    def test_every_name_field_is_restricted_to_its_vocabulary(self) -> None:
        properties = response_schema(GROUNDING)["properties"]

        for field, names in GROUNDING.vocabularies().items():
            assert properties[field]["items"]["enum"] == names

    def test_offers_no_area_filter(self) -> None:
        """Coordinates the model recalled for a landmark would be a guess."""
        assert "near" not in response_schema(GROUNDING)["properties"]

    def test_an_empty_vocabulary_drops_its_field(self) -> None:
        """An empty enum is a schema nothing satisfies, so the field goes instead."""
        no_amenities = Grounding(
            city="London",
            neighbourhoods=GROUNDING.neighbourhoods,
            room_types=GROUNDING.room_types,
            property_types=GROUNDING.property_types,
            amenities=frozenset(),
        )

        assert "amenities" not in response_schema(no_amenities)["properties"]
        assert "implied_amenities" not in response_schema(no_amenities)["properties"]
        assert "amenities (0):\n- (none" in no_amenities.render()

    def test_every_field_is_required_so_the_api_can_compile_the_schema(self) -> None:
        """The API's schema compiler roughly doubles its work per optional field.

        With the sixteen filters optional it refused every request: "Schema is
        too complex." No scripted answer could show that. Its documented limit
        on fields with a choice of types is 16, and each nullable filter is one.
        """
        sent = transform_schema(response_schema(GROUNDING))

        assert set(sent["required"]) == set(sent["properties"])
        ask = sent["$defs"]["ReportedConstraint"]
        assert set(ask["required"]) == set(ask["properties"])
        choices = [name for name, field in sent["properties"].items() if "anyOf" in field]
        assert len(choices) <= 16

    def test_every_filter_can_be_left_unconstrained(self) -> None:
        """Required must not mean constrained: each filter takes null, or no names."""
        properties = response_schema(GROUNDING)["properties"]

        for name, field in properties.items():
            if name in {"semantic_query", "unsupported_constraints"}:
                continue
            if name == "kind_of_home":
                assert "not_named" in field["enum"]
                continue
            is_list = field.get("type") == "array" and "minItems" not in field
            assert is_list or {"type": "null"} in field["anyOf"], name

    def test_an_answer_of_nulls_constrains_nothing(self) -> None:
        nulls = {
            name: [] if field.get("type") == "array" else None
            for name, field in response_schema(GROUNDING)["properties"].items()
        }
        unset = {**nulls, "kind_of_home": "not_named"}
        result, _, _ = run(json_turn({**unset, "semantic_query": "quiet place"}))

        assert result.filters == Filters()

    def test_an_answer_that_leaves_a_filter_out_is_still_accepted(self) -> None:
        """Parse reads a missing filter as unconstrained, as it always has."""
        result, _, _ = run(json_turn(body(min_rating=4.5)))

        assert result.filters == Filters(min_rating=4.5)

    def test_sends_no_docstring_to_the_model(self) -> None:
        """A docstring edit must not move the cached prefix."""
        schema = response_schema(GROUNDING)

        assert "description" not in schema
        assert "description" not in schema["$defs"]["ReportedConstraint"]

    def test_sends_no_python_names_to_the_model(self) -> None:
        """Nor must renaming a class or a field's title."""
        assert '"title"' not in json.dumps(response_schema(GROUNDING))

    def test_sends_no_python_defaults_to_the_model(self) -> None:
        """The SDK folds a leftover `default` into the description as `{default: None}`."""
        transformed = json.dumps(transform_schema(response_schema(GROUNDING)))

        assert "default" not in transformed

    def test_survives_the_sdk_transform_the_real_backend_applies(self) -> None:
        transformed = transform_schema(response_schema(GROUNDING))

        assert transformed["additionalProperties"] is False
        assert transformed["properties"]["neighbourhoods"]["items"]["enum"] == sorted(
            GROUNDING.neighbourhoods
        )

    def test_a_suggested_amenity_is_written_before_the_ones_asked_for(self) -> None:
        """The model writes fields in schema order, so the order is part of the design.

        Checked on what the SDK sends, which is where an order could be lost.
        """
        sent = transform_schema(response_schema(GROUNDING))["properties"]
        order = list(sent)

        assert order.index("implied_amenities") == order.index("amenities") - 1
        assert sent["implied_amenities"] == sent["amenities"]

    def test_the_kind_of_home_is_labelled_before_the_room_type_is_chosen(self) -> None:
        sent = transform_schema(response_schema(GROUNDING))["properties"]
        order = list(sent)

        assert order.index("kind_of_home") == order.index("room_types") - 1
        assert sent["kind_of_home"]["enum"] == list(get_args(KindOfHome))

    def test_the_kind_of_home_is_not_asked_for_where_there_are_no_room_types(self) -> None:
        none = dataclasses.replace(GROUNDING, room_types={})

        assert "kind_of_home" not in response_schema(none)["properties"]

    def test_an_unsupported_ask_is_labelled_before_it_is_explained(self) -> None:
        sent = transform_schema(response_schema(GROUNDING))["$defs"]["ReportedConstraint"]

        assert list(sent["properties"]) == ["constraint", "kind", "reason"]
        assert sent["properties"]["kind"]["enum"] == list(get_args(UnsupportedKind))

    def test_mirrors_the_filters_model(self) -> None:
        """A new filter has to be either offered to the model or excluded on purpose."""
        translated = {"neighbourhood_ids", "room_type_ids", "property_type_ids", "amenities"}
        not_offered = {"near", "stay_nights"}

        assert set(Filters.model_fields) == PASSTHROUGH_FIELDS | translated | not_offered
        for field in PASSTHROUGH_FIELDS:
            assert (
                ParseOutput.model_fields[field].annotation == Filters.model_fields[field].annotation
            )


# --- Grounding -------------------------------------------------------------


class TestAHallucinatedName:
    def test_neighbourhood_never_reaches_sql(self) -> None:
        result, _, _ = run(json_turn(body(neighbourhoods=["Hackney", "Atlantis"])))
        where = where_clause(result.filters, indexed_amenities=INDEXED_AMENITY_COLUMNS)

        assert result.filters.neighbourhood_ids == (HACKNEY,)
        assert where.params == (HACKNEY,)
        assert UngroundedValue("neighbourhoods", "Atlantis") in result.ungrounded

    def test_neighbourhood_is_reported_rather_than_dropped(self) -> None:
        result, _, _ = run(json_turn(body(neighbourhoods=["Atlantis"])))

        assert result.filters.neighbourhood_ids == ()
        assert result.unsupported_constraints == (
            UnsupportedConstraint(
                constraint="Atlantis",
                reason="not a neighbourhood Scout knows",
                kind="named_place",
            ),
        )

    def test_amenity_without_a_filter_never_reaches_sql(self) -> None:
        result, _, _ = run(json_turn(body(amenities=["Wifi", "Hot tub"])))
        where = where_clause(result.filters, indexed_amenities=INDEXED_AMENITY_COLUMNS)

        assert result.filters.amenities == ("Wifi",)
        assert where.post_filter_columns == ()
        assert "Hot tub" not in repr(where.params)
        assert result.unsupported_constraints == (
            UnsupportedConstraint(
                constraint="Hot tub", reason="Scout has no filter for this amenity", kind="amenity"
            ),
        )

    def test_room_and_property_types_are_checked_too(self) -> None:
        result, _, _ = run(json_turn(body(room_types=["Yurt"], property_types=["Penthouse"])))

        assert result.filters.is_empty()
        assert result.ungrounded == (
            UngroundedValue("room_types", "Yurt"),
            UngroundedValue("property_types", "Penthouse"),
        )

    def test_a_name_must_match_exactly(self) -> None:
        """The schema enumerates exact spellings; a near miss is not one of them."""
        result, _, _ = run(json_turn(body(neighbourhoods=["hackney"])))

        assert result.filters.neighbourhood_ids == ()
        assert result.ungrounded == (UngroundedValue("neighbourhoods", "hackney"),)

    def test_is_not_reported_twice_when_the_model_already_flagged_it(self) -> None:
        flagged = {"constraint": "Hot tub", "reason": "no hot tub filter"}
        result, _, _ = run(
            json_turn(body(amenities=["Hot tub"], unsupported_constraints=[flagged]))
        )

        assert result.unsupported_constraints == (UnsupportedConstraint(**flagged),)
        assert result.ungrounded == (UngroundedValue("amenities", "Hot tub"),)

    def test_is_not_reported_twice_when_the_model_flagged_it_in_the_users_words(self) -> None:
        flagged = {"constraint": "somewhere in atlantis", "reason": "not a London area"}
        result, _, _ = run(
            json_turn(body(neighbourhoods=["Atlantis"], unsupported_constraints=[flagged]))
        )

        assert result.unsupported_constraints == (UnsupportedConstraint(**flagged),)

    def test_a_name_inside_another_word_does_not_count_as_reported(self) -> None:
        """'ac' is inside 'space'; treating that as covered would drop the ask entirely."""
        flagged = {"constraint": "a parking space for my car", "reason": "no parking filter"}
        result, _, _ = run(json_turn(body(amenities=["AC"], unsupported_constraints=[flagged])))

        assert [item.constraint for item in result.unsupported_constraints] == [
            "a parking space for my car",
            "AC",
        ]

    def test_a_name_ending_in_punctuation_is_still_recognised(self) -> None:
        """Both a word-boundary match and an unescaped pattern would miss this one."""
        flagged = {"constraint": "a TV (cable) in the bedroom", "reason": "no TV filter"}
        result, _, _ = run(
            json_turn(body(amenities=["TV (cable)"], unsupported_constraints=[flagged]))
        )

        assert result.unsupported_constraints == (UnsupportedConstraint(**flagged),)

    def test_a_repeated_name_is_one_hallucination(self) -> None:
        """The evaluation counts these, so a repeat must not count double."""
        result, _, _ = run(json_turn(body(neighbourhoods=["Atlantis", "Hackney", "Atlantis"])))

        assert result.ungrounded == (UngroundedValue("neighbourhoods", "Atlantis"),)
        assert [item.constraint for item in result.unsupported_constraints] == ["Atlantis"]

    def test_is_not_a_validation_error_so_costs_no_retry(self) -> None:
        result, backend, _ = run(json_turn(body(neighbourhoods=["Atlantis"])))

        assert len(backend.calls) == 1
        assert len(result.attempts) == 1


class TestUnsupportedAsks:
    def test_the_models_own_list_survives_in_order_with_rejected_names_after_it(self) -> None:
        asked = [
            {"constraint": "free from 3 to 7 June", "reason": "dates are not searchable"},
            {"constraint": "near the British Museum", "reason": "landmarks cannot be located"},
            {"constraint": "a sauna", "reason": "no filter for this amenity"},
        ]
        result, _, _ = run(
            json_turn(body(unsupported_constraints=asked, neighbourhoods=["Bloomsbury"]))
        )

        assert [item.constraint for item in result.unsupported_constraints] == [
            "free from 3 to 7 June",
            "near the British Museum",
            "a sauna",
            "Bloomsbury",
        ]

    @pytest.mark.parametrize(
        ("home", "kinds"),
        [
            ({"kind_of_home": "other"}, ["kind_of_place", "dates"]),
            (
                {"kind_of_home": "other", "property_types": ["Entire rental unit"]},
                ["other", "dates"],
            ),
            ({"kind_of_home": "flat_or_house"}, ["other", "dates"]),
        ],
        ids=["no filter has it", "one does", "a flat"],
    )
    def test_a_kind_of_place_no_filter_has_is_told_from_other_asks(
        self, home: dict[str, Any], kinds: list[str]
    ) -> None:
        """The model calls "a castle" an ask of no sort, and says apart that the home is none."""
        asked = [
            {"constraint": "a castle", "kind": "other", "reason": "no such property type"},
            {"constraint": "free in June", "kind": "dates", "reason": "no dates"},
        ]
        result, _, _ = run(json_turn(body(unsupported_constraints=asked, **home)))

        assert [item.kind for item in result.unsupported_constraints] == kinds

    @pytest.mark.parametrize("reported", [True, False])
    def test_a_property_type_the_database_does_not_hold_is_a_kind_of_place(
        self, reported: bool
    ) -> None:
        """Whether or not the model lists it among its own unsupported asks as well."""
        ask = {"constraint": "a castle", "kind": "other", "reason": "no such property type"}
        result, _, _ = run(
            json_turn(
                body(
                    kind_of_home="other",
                    property_types=["Castle"],
                    unsupported_constraints=[ask] if reported else [],
                )
            )
        )

        (item,) = result.unsupported_constraints
        assert item.kind == "kind_of_place"

    def test_a_quality_is_ranked_on_and_not_reported(self) -> None:
        """Reporting it would say Scout ignored something it searched on."""
        asked = [
            {"constraint": "free in June", "kind": "dates", "reason": "no dates"},
            {"constraint": "near the water", "kind": "quality", "reason": "no map"},
            {"constraint": "a sauna", "kind": "amenity", "reason": "no filter"},
        ]
        result, _, _ = run(
            json_turn(body(semantic_query="flat near the Water", unsupported_constraints=asked))
        )

        assert result.unsupported_constraints == (
            UnsupportedConstraint(constraint="free in June", reason="no dates", kind="dates"),
            UnsupportedConstraint(constraint="a sauna", reason="no filter", kind="amenity"),
        )
        assert result.semantic_query == "flat near the Water"

    @pytest.mark.parametrize(
        ("constraint", "semantic_query"),
        [
            ("Calm, grown-up place", "calm flat"),
            # A date inside a quality: dropping it would hide that dates are ignored.
            ("cosy and free in June", "cosy flat"),
        ],
    )
    def test_a_quality_the_semantic_query_does_not_say_is_reported(
        self, constraint: str, semantic_query: str
    ) -> None:
        """The label alone never hides an ask: it would vanish without a word."""
        asked = [{"constraint": constraint, "kind": "quality", "reason": "a mood"}]
        result, _, _ = run(
            json_turn(body(semantic_query=semantic_query, unsupported_constraints=asked))
        )

        assert [item.constraint for item in result.unsupported_constraints] == [constraint]
        assert result.semantic_query == semantic_query

    def test_filler_words_do_not_make_a_quality_look_missing(self) -> None:
        asked = [{"constraint": "Somewhere calm, with a grown-up feel", "kind": "quality"}]
        asked[0]["reason"] = "a mood"
        result, _, _ = run(
            json_turn(body(semantic_query="calm, grown-up feel", unsupported_constraints=asked))
        )

        assert result.unsupported_constraints == ()

    @pytest.mark.parametrize(
        "label",
        [{}, *({"kind": kind} for kind in get_args(UnsupportedKind) if kind != "quality")],
        ids=lambda label: label.get("kind", "no label"),
    )
    def test_only_an_ask_labelled_a_quality_is_left_out(self, label: dict[str, str]) -> None:
        """The semantic query says this one too, so only the label can keep it."""
        asked = [{"constraint": "with a hot tub", "reason": "no filter", **label}]
        result, _, _ = run(
            json_turn(body(semantic_query="flat with a hot tub", unsupported_constraints=asked))
        )

        assert [item.constraint for item in result.unsupported_constraints] == ["with a hot tub"]

    def test_a_named_place_is_reported_even_when_labelled_a_quality(self) -> None:
        """The prompt keeps its words in the semantic query, so that check cannot see it."""
        asked = [{"constraint": "near the Thames", "kind": "quality", "reason": "a setting"}]
        result, _, _ = run(
            json_turn(body(semantic_query="flat near the Thames", unsupported_constraints=asked))
        )

        assert [item.constraint for item in result.unsupported_constraints] == ["near the Thames"]

    def test_a_label_the_schema_does_not_offer_is_fed_back(self) -> None:
        asked = [{"constraint": "near the water", "kind": "vibe", "reason": "no map"}]
        result, backend, _ = run(json_turn(body(unsupported_constraints=asked)), json_turn(body()))

        assert len(backend.calls) == 2
        assert "unsupported_constraints.0.kind" in (result.attempts[0].error or "")

    def test_a_rejected_name_is_reported_though_a_quality_mentioned_it(self) -> None:
        """The quality is no longer reported, so it cannot stand in for the name."""
        asked = [{"constraint": "calm like atlantis", "kind": "quality", "reason": "a mood"}]
        answer = body(
            semantic_query="flat, calm like atlantis",
            neighbourhoods=["Atlantis"],
            unsupported_constraints=asked,
        )
        result, _, _ = run(json_turn(answer))

        assert [item.constraint for item in result.unsupported_constraints] == ["Atlantis"]

    def test_ground_is_pure_and_usable_without_a_backend(self) -> None:
        result = ground(body(neighbourhoods=["Camden"]), GROUNDING)

        assert result.filters.neighbourhood_ids == (CAMDEN,)
        assert result.attempts == ()


class TestAnImpliedAmenity:
    def test_filters_nothing(self) -> None:
        result, _, _ = run(json_turn(body(implied_amenities=["Dedicated workspace"])))

        assert result.filters == Filters()
        assert result.unsupported_constraints == ()
        assert result.suggested_amenities == ("Dedicated workspace",)

    def test_does_not_cancel_the_same_amenity_when_it_was_asked_for(self) -> None:
        """Dropping it would lose an explicit ask, and tell nobody."""
        result, _, _ = run(json_turn(body(implied_amenities=["Wifi"], amenities=["Wifi"])))

        assert result.filters.amenities == ("Wifi",)
        assert result.suggested_amenities == (), "it filters, so it is more than suggested"

    def test_outside_the_vocabulary_is_not_counted_as_an_invented_filter(self) -> None:
        """It was never going to be a filter, so nothing was kept out of one."""
        result, _, _ = run(json_turn(body(implied_amenities=["Crib"])))

        assert result.suggested_amenities == (), "no filter could use it"
        assert result.ungrounded == ()
        assert result.unsupported_constraints == ()


class TestAKindOfHome:
    """The owner's rule: a flat, an apartment or a house is an entire place.

    Told in words, the model kept the word and set no room type. So it labels
    the home, and code sets the room type where the model left it out.
    """

    @pytest.mark.parametrize(
        ("kind", "room_type"),
        [("flat_or_house", "Entire home/apt"), ("room_in_one", "Private room")],
    )
    def test_sets_the_room_type_the_model_left_out(self, kind: str, room_type: str) -> None:
        result, _, _ = run(json_turn(body(kind_of_home=kind, max_price=150)))

        assert result.filters == Filters(
            room_type_ids=(GROUNDING.room_types[room_type],), max_price=150
        )
        assert result.ungrounded == ()

    @pytest.mark.parametrize(
        "answer", [{}, {"kind_of_home": "other"}, {"kind_of_home": "not_named"}]
    )
    def test_sets_nothing_for_any_other_kind_or_an_answer_without_one(
        self, answer: dict[str, str]
    ) -> None:
        result, _, _ = run(json_turn(body(**answer)))

        assert result.filters == Filters()

    def test_never_overrides_a_room_type_the_model_set(self) -> None:
        """ "A flat or a private room" names two, and one label cannot hold both."""
        asked = ["Private room", "Entire home/apt"]
        result, _, _ = run(json_turn(body(kind_of_home="flat_or_house", room_types=asked)))
        assert set(result.filters.room_type_ids) == {GROUNDING.room_types[n] for n in asked}

        result, _, _ = run(
            json_turn(body(kind_of_home="flat_or_house", room_types=["Private room"]))
        )
        assert result.filters.room_type_ids == (GROUNDING.room_types["Private room"],)

    def test_adds_no_room_type_to_a_property_type(self) -> None:
        name = next(iter(GROUNDING.property_types))
        result, _, _ = run(json_turn(body(kind_of_home="flat_or_house", property_types=[name])))

        assert result.filters == Filters(property_type_ids=(GROUNDING.property_types[name],))

    def test_a_room_type_the_database_lacks_is_not_blamed_on_the_model(self) -> None:
        """Filled in, it would be counted as a name the model invented."""
        other = dataclasses.replace(GROUNDING, room_types={"Whole place": 1})
        result = ground(body(kind_of_home="flat_or_house"), other)

        assert result.filters == Filters()
        assert result.ungrounded == ()

    def test_an_unknown_label_is_refused_and_retried(self) -> None:
        _, backend, _ = run(
            json_turn(body(kind_of_home="castle")), json_turn(body(kind_of_home="other"))
        )

        assert len(backend.calls) == 2


# --- Retry once ------------------------------------------------------------


class TestInvalidThenValid:
    def test_malformed_json_is_retried_and_the_second_answer_used(self) -> None:
        result, backend, _ = run(json_turn("{not json"), json_turn(body(max_price=120)))

        assert len(backend.calls) == 2
        assert result.filters.max_price == 120
        assert result.attempts[0].raw_output == "{not json"
        assert "not valid JSON" in (result.attempts[0].error or "")
        assert result.attempts[1].error is None

    def test_the_retry_shows_the_model_its_answer_and_what_was_wrong(self) -> None:
        bad = json.dumps(body(min_rating=7))
        _, backend, _ = run(json_turn(bad), json_turn(body(min_rating=4.5)))
        retry = backend.calls[1].messages

        assert retry[0] == Message.user(QUERY)
        assert [message.role for message in retry] == ["user", "user"]
        feedback = retry[1].content[0]
        assert isinstance(feedback, TextBlock)
        assert bad in feedback.text
        assert "min_rating" in feedback.text
        assert "before anything was searched" in feedback.text

    def test_a_bound_filters_enforces_is_fed_back(self) -> None:
        """Bounds live on Filters, so a violation surfaces after the shape check."""
        result, backend, _ = run(
            json_turn(body(min_price=300, max_price=100)), json_turn(body(max_price=100))
        )

        assert "exceeds max_price" in (result.attempts[0].error or "")
        assert len(backend.calls) == 2

    def test_an_invented_field_is_fed_back(self) -> None:
        result, _, _ = run(json_turn(body(max_distance_km=2)), json_turn(body()))

        assert "max_distance_km" in (result.attempts[0].error or "")

    def test_a_blank_semantic_query_is_fed_back(self) -> None:
        result, _, _ = run(json_turn(body(semantic_query="  ")), json_turn(body()))

        assert "semantic_query" in (result.attempts[0].error or "")

    def test_a_blank_answer_is_not_replayed_as_an_empty_turn(self) -> None:
        """The API refuses an empty text block, so the retry would fail outright."""
        _, backend, _ = run(json_turn("   "), json_turn(body()))
        retry = backend.calls[1].messages

        assert [message.role for message in retry] == ["user", "user"]
        feedback = retry[1].content[0]
        assert isinstance(feedback, TextBlock)
        assert "previous response was empty" in feedback.text

    def test_both_calls_are_priced(self) -> None:
        """A rejected answer was billed, and the cost ceiling has to see it."""
        _, _, usage = run(json_turn("{not json"), json_turn(body()))

        assert [record.label for record in usage.calls] == [USAGE_LABEL, USAGE_LABEL]


def thinking_then(text: str, *thinking: ContentBlock) -> FakeTurn:
    """A turn from a model that thinks first, as Haiku 5.5 does unless told not to."""
    blocks = thinking or (ThinkingBlock(thinking="", signature="sig-omitted"),)
    return FakeTurn(content=(*blocks, TextBlock(text)))


THOUGHT = ThinkingBlock(thinking="", signature="sig-omitted")
REDACTED = RedactedThinkingBlock(data="opaque-ciphertext")


class TestARetryAfterThinking:
    """A rejected answer that came with thinking blocks is quoted, never replayed.

    Thinking blocks stay valid only beside the exact turn they came with, and an
    assistant turn replayed without them is the text alone, reasoning lost. The
    retry sends neither: no assistant turn at all.
    """

    @pytest.mark.parametrize(
        "rejected",
        [
            json.dumps(body(min_rating=7)),  # parses, then fails validation
            "{not json",  # never parses: only the raw text survives
        ],
    )
    @pytest.mark.parametrize("thinking", [(THOUGHT,), (THOUGHT, REDACTED)])
    def test_no_assistant_turn_and_no_thinking_block_is_sent_back(
        self, rejected: str, thinking: tuple[ContentBlock, ...]
    ) -> None:
        _, backend, _ = run(thinking_then(rejected, *thinking), json_turn(body()))
        retry = backend.calls[1]

        assert [message.role for message in retry.messages] == ["user", "user"]
        assert retry.messages[0] == backend.calls[0].messages[0]
        sent = [block for message in retry.messages for block in message.content]
        assert all(isinstance(block, TextBlock) for block in sent)
        feedback = sent[-1]
        assert isinstance(feedback, TextBlock)
        assert rejected in feedback.text

    def test_with_feedback_appends_exactly_one_user_turn(self) -> None:
        first = build_request(QUERY, GROUNDING, model=PARSE_MODEL)

        retry = with_feedback(first, raw_output='{"min_rating": 7}', problem="min_rating: <= 5")

        assert retry.messages[:-1] == first.messages
        assert retry.messages[-1].role == "user"
        assert prefix(retry) == prefix(first)
        assert retry.max_tokens == first.max_tokens


@pytest.mark.parametrize(
    ("rejected", "fence"),
    [
        ('{"semantic_query": "loft"}', "```"),
        ('{"semantic_query": "a ```quoted``` loft"}', "````"),
        ('{"semantic_query": "````"}', "`````"),
    ],
)
def test_a_quoted_answer_cannot_close_its_own_quote(rejected: str, fence: str) -> None:
    """Quoted verbatim, inside a fence longer than any run of backticks it holds."""
    feedback = retry_feedback("min_rating: <= 5", rejected=rejected)

    assert f"\n{fence}\n{rejected}\n{fence}\n" in feedback
    assert f"{fence}`" not in feedback


class TestAnAnswerAfterThinking:
    """Thinking blocks ahead of the answer change nothing about how it is read."""

    def test_a_turn_with_no_blocks_at_all_is_retried_the_same_way(self) -> None:
        result, backend, _ = run(empty_turn(), json_turn(body(max_price=90)))

        assert result.filters.max_price == 90
        assert len(backend.calls) == 2

    def test_a_turn_of_thinking_alone_is_retried_as_an_empty_answer(self) -> None:
        """The model sometimes writes its whole answer in its thinking."""
        result, backend, usage = run(
            FakeTurn(content=(THOUGHT, REDACTED)), json_turn(body(max_price=90))
        )

        assert result.filters.max_price == 90
        feedback = backend.calls[1].messages[-1].content[0]
        assert isinstance(feedback, TextBlock)
        assert "previous response was empty" in feedback.text
        assert usage.call_count == 2

    @pytest.mark.parametrize("thinking", [(THOUGHT,), (REDACTED,), (THOUGHT, REDACTED)])
    def test_the_answer_is_read_from_its_text(self, thinking: tuple[ContentBlock, ...]) -> None:
        answer = json.dumps(body(max_price=120))

        result, _, _ = run(thinking_then(answer, *thinking))

        assert result.filters.max_price == 120
        assert result.attempts[-1].raw_output == answer


# --- The output budget -----------------------------------------------------

#: A pessimistic floor. Prose and JSON both run nearer three or four characters
#: a token, even on Haiku 5.5's tokenizer, which counts about 30% more than 4.5's.
CHARS_PER_TOKEN_FLOOR = 2

#: What `PARSE_MAX_TOKENS` promises to leave for thinking after the largest answer.
THINKING_ROOM = 2_000


def london_shaped_vocabulary(count: int, length: int, stem: str) -> list[str]:
    """``count`` distinct names averaging ``length`` characters, as London's do."""
    return [f"{stem}{i:02d}".ljust(length, "x") for i in range(count)]


def test_the_largest_answer_leaves_room_to_think() -> None:
    """Thinking draws on the same budget as the answer.

    The largest body worth planning for names every neighbourhood, room type,
    property type and amenity a London-sized vocabulary holds (33, 4, 25 and 13,
    at their mean lengths of 10, 12, 19 and 12 characters), sets every filter,
    and lists a dozen unsupported asks. A budget that leaves less than
    ``THINKING_ROOM`` beside it, even counted pessimistically, is one a
    reasoning model can spend before it starts answering.
    """
    largest = ParseOutput(
        neighbourhoods=tuple(london_shaped_vocabulary(33, 10, "n")),
        room_types=tuple(london_shaped_vocabulary(4, 12, "r")),
        property_types=tuple(london_shaped_vocabulary(25, 19, "p")),
        amenities=tuple(london_shaped_vocabulary(13, 12, "a")),
        implied_amenities=tuple(london_shaped_vocabulary(13, 12, "a")),
        min_price=80.0,
        max_price=200.0,
        min_accommodates=4,
        min_bedrooms=2,
        min_beds=2,
        min_bathrooms=1.5,
        max_minimum_nights=7,
        min_rating=4.5,
        min_location_score=4.5,
        min_reviews=10,
        instant_bookable=True,
        host_is_superhost=True,
        semantic_query=" ".join(["quiet"] * 60),
        unsupported_constraints=tuple(
            ReportedConstraint(
                constraint="within a ten minute walk of King's Cross St Pancras station",
                kind="named_place",
                reason="Scout has no map, so it cannot place a station or measure walking time",
            )
            for _ in range(12)
        ),
    )
    answer_tokens = len(json.dumps(largest.model_dump(mode="json"))) / CHARS_PER_TOKEN_FLOOR

    assert PARSE_MAX_TOKENS - answer_tokens >= THINKING_ROOM


class TestInvalidTwice:
    def test_raises_rather_than_returning_empty_filters(self) -> None:
        error, _, _ = failing(json_turn("{not json"), json_turn(body(min_rating=7)))

        assert QUERY in str(error)
        assert "min_rating" in str(error)

    def test_stops_after_exactly_one_retry(self) -> None:
        _, backend, _ = failing(*(json_turn("{not json") for _ in range(MAX_ATTEMPTS + 1)))

        assert MAX_ATTEMPTS == 2
        assert len(backend.calls) == MAX_ATTEMPTS
        assert backend.pending == 1

    def test_carries_every_raw_answer(self) -> None:
        error, _, _ = failing(json_turn("first"), json_turn("second"))

        assert error.query == QUERY
        assert [attempt.raw_output for attempt in error.attempts] == ["first", "second"]
        assert all(attempt.error for attempt in error.attempts)

    def test_both_failed_calls_are_priced(self) -> None:
        _, _, usage = failing(json_turn("first"), json_turn("second"))

        assert usage.call_count == MAX_ATTEMPTS


# --- Failures that are not the model's mistake ------------------------------


class ForgetsToDecode:
    """A backend that breaks its contract: a schema went out, no decoded body came back."""

    def __init__(self) -> None:
        self.calls: list[LlmRequest] = []

    def complete(self, request: LlmRequest) -> LlmResponse:
        self.calls.append(request)
        return LlmResponse(
            model=request.model,
            content=(TextBlock(json.dumps(body())),),
            stop_reason="end_turn",
            usage=DEFAULT_FAKE_USAGE,
            json_output=None,
        )


class TestFailuresThatAreNotRetried:
    def test_a_backend_that_returns_no_structured_output_is_not_blamed_on_the_model(
        self,
    ) -> None:
        """Feeding a backend bug back as the model's mistake would waste the retry."""
        backend = ForgetsToDecode()
        usage = UsageAccumulator()

        with pytest.raises(LlmResponseError, match="no structured output"):
            parse_query(QUERY, backend=backend, grounding=GROUNDING, settings=SETTINGS, usage=usage)
        assert len(backend.calls) == 1
        assert usage.call_count == 1

    def test_a_refusal_is_passed_on_and_priced(self) -> None:
        backend = FakeBackend([refusal_turn(), json_turn(body())])
        usage = UsageAccumulator()

        with pytest.raises(LlmRefusalError):
            parse_query(QUERY, backend=backend, grounding=GROUNDING, settings=SETTINGS, usage=usage)
        assert len(backend.calls) == 1
        assert usage.call_count == 1

    def test_a_body_cut_off_at_max_tokens_is_not_retried(self) -> None:
        """Asking again truncates in the same place."""
        truncated = FakeTurn(
            content=(TextBlock('{"semantic_query": "qu'),), stop_reason="max_tokens"
        )
        backend = FakeBackend([truncated, json_turn(body())])

        with pytest.raises(LlmResponseError, match="max_tokens"):
            parse_query(
                QUERY,
                backend=backend,
                grounding=GROUNDING,
                settings=SETTINGS,
                usage=UsageAccumulator(),
            )
        assert len(backend.calls) == 1

    @pytest.mark.parametrize("stop_reason", ["max_tokens", "model_context_window_exceeded"])
    def test_a_turn_cut_short_while_thinking_is_not_retried(self, stop_reason: str) -> None:
        """Out of room before any answer: asking again stops in the same place."""
        cut_short = FakeTurn(content=(THOUGHT,), stop_reason=stop_reason)  # type: ignore[arg-type]
        backend = FakeBackend([cut_short, json_turn(body())])
        usage = UsageAccumulator()

        with pytest.raises(LlmResponseError, match=stop_reason) as caught:
            parse_query(QUERY, backend=backend, grounding=GROUNDING, settings=SETTINGS, usage=usage)
        assert not isinstance(caught.value, LlmSchemaError)
        assert len(backend.calls) == 1
        assert usage.call_count == 1

    def test_a_transport_failure_is_passed_on_unretried(self) -> None:
        """The client has already applied its own retries; a second layer would
        multiply the wait against the query's wall clock."""
        backend = FakeBackend(
            [error_turn(LlmApiError("overloaded", retryable=True, status_code=529))]
        )
        usage = UsageAccumulator()

        with pytest.raises(LlmApiError):
            parse_query(QUERY, backend=backend, grounding=GROUNDING, settings=SETTINGS, usage=usage)
        assert len(backend.calls) == 1
        assert usage.call_count == 0

    def test_a_transport_failure_on_the_retry_is_passed_on_too(self) -> None:
        backend = FakeBackend(
            [json_turn("{not json"), error_turn(LlmApiError("reset", retryable=True))]
        )

        with pytest.raises(LlmApiError):
            parse_query(
                QUERY,
                backend=backend,
                grounding=GROUNDING,
                settings=SETTINGS,
                usage=UsageAccumulator(),
            )
        assert len(backend.calls) == 2


# --- The prompt ------------------------------------------------------------


class TestThePromptStates:
    """What the model must be told, so a rewrite cannot quietly drop it."""

    @pytest.mark.parametrize(
        "statement",
        [
            "Every other filter is null, or [] for a filter that is a list of names",
            "Unconstrained means null, never zero and never false",
            'host_is_superhost false is not "any host"',
            "A flat, an apartment or a house is an entire place",
            "a room in one, or a flat share, is a private room",
            "A property type is set only when the user names some other kind of building or home",
            "it sets no room type by itself",
            "kind_of_home says what kind of home the user wants to stay in",
            "never on a building or a landmark it is near, nor on a kind the user rules out",
            "even if it is a sort of flat or house, such as a bungalow",
            "A listing with no value for a field satisfies no condition on it",
            "Prices are per night, in GBP",
            "A price given with a length of stay is the total for the whole stay",
            "unless the user says it is per night",
            "With no length of stay, the price is used as given",
            "A price in another currency is set the same way with its number unconverted",
            "semantic_query covers them fully, so none is an unsupported constraint",
            "A setting is a kind of place without a name, and needs no map",
            "A mood or a purpose never becomes an amenity filter",
            "Who is coming is a purpose too",
            "A pet is the exception, because the place has to accept it",
            "implied_amenities is for the amenities a mood or a purpose suggests",
            "An amenity the user names goes in amenities, whoever it is for",
            "It cannot find a place by its name",
            "Another wording of an amenity still names it",
            "without any number a filter was set from, in digits or in words",
            "Scout has no dates or availability",
            "An amenity that is not in the amenity vocabulary is an unsupported constraint",
            "A contradictory request is parsed as written",
            "No other vague word sets a bound",
        ],
    )
    def test(self, statement: str) -> None:
        assert statement in " ".join(INSTRUCTIONS.split())

    def test_what_every_label_means(self) -> None:
        """A label the schema offers and the prompt does not explain is a guess."""
        for kind in (*get_args(KindOfHome), *get_args(UnsupportedKind)):
            assert f"\n  - {kind}: " in INSTRUCTIONS


def test_a_validation_error_is_described_without_links_or_noise() -> None:
    with pytest.raises(ValidationError) as caught:
        ParseOutput.model_validate({"semantic_query": "x", "min_price": "cheap"})

    described = describe_validation_error(caught.value)

    assert "min_price" in described
    assert "unsupported_constraints" in described
    assert "http" not in described
