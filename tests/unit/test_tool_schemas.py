"""The schema each tool offers and the validation it applies are the same contract.

A schema that drifts from its validator gets the model refused for obeying it --
and every refusal is a tool call spent. So these tests do not compare the schema
with a copy written out here; they drive the validator with what the schema
says: its own example, a value at every bound it declares and one just past it,
and every name it enumerates. And because the tool definitions sit in the
cached prefix of every agent turn, they must come out byte-identical every time.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from scout.graph.parse import Grounding, ParseOutput
from scout.retrieval.vocabulary import NAME_FIELDS, NamedFilters
from scout.tools import REGISTRY, TOOLS, call_tool, tool_specs
from scout.tools.base import Tool
from scout.tools.counts import STATS_COLUMNS
from tests.unit.tool_fakes import VOCABULARY, FakeListings, context

FILTER_TOOLS = ("search_listings", "count_matches", "field_stats")


def schema(name: str, vocabulary: Grounding = VOCABULARY) -> dict[str, Any]:
    return REGISTRY[name].input_schema(vocabulary)


def walk(node: Any, path: str = "") -> list[tuple[str, dict[str, Any]]]:
    """Every object in a schema, with where it sits."""
    found: list[tuple[str, dict[str, Any]]] = []
    if isinstance(node, dict):
        found.append((path, node))
        for key, value in node.items():
            found.extend(walk(value, f"{path}/{key}"))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found.extend(walk(value, f"{path}/{index}"))
    return found


def minimal_arguments(name: str) -> dict[str, Any]:
    """The smallest call each tool accepts, to vary one argument against."""
    return {
        "search_listings": {"semantic_query": "flat"},
        "count_matches": {},
        "field_stats": {"field": "price"},
        "get_listing": {"listing_id": 1},
        "get_reviews": {"listing_id": 1},
    }[name]


#: What the stand-in database answers an accepted call with. The listing tools
#: find no listing: an accepted call is then `not_found`, which is not a refusal
#: of the arguments.
_ANSWERS: dict[str, list[list[tuple[Any, ...]] | Exception]] = {
    "search_listings": [],
    "count_matches": [[(5,)]],
    "field_stats": [[(5, 4, 1.0, 2.0, 3.0)]],
    "get_listing": [[]],
    "get_reviews": [[]],
}


def validates(name: str, arguments: dict[str, Any]) -> bool:
    """Whether the tool accepts ``arguments``, through the same path the agent uses."""
    listings = FakeListings(reads=list(_ANSWERS[name]))
    outcome = call_tool(name, arguments, context(listings))
    return outcome.error is None or outcome.error.code == "not_found"


# --- Generated, not written ------------------------------------------------------


def test_the_tools_and_their_order_are_fixed() -> None:
    """The order is part of the cached prefix."""
    assert [tool.name for tool in TOOLS] == [
        "search_listings",
        "count_matches",
        "field_stats",
        "get_listing",
        "get_reviews",
    ]
    assert list(REGISTRY) == [tool.name for tool in TOOLS]


@pytest.mark.parametrize("tool", TOOLS, ids=lambda tool: tool.name)
def test_every_property_is_a_field_of_the_input_model_and_nothing_else(tool: Tool[Any]) -> None:
    generated = tool.input_schema(VOCABULARY)
    fields = tool.input_model.model_fields
    assert set(generated["properties"]) == set(fields)
    assert set(generated.get("required", [])) == {
        name for name, field in fields.items() if field.is_required()
    }
    assert generated["additionalProperties"] is False
    assert generated["type"] == "object"


@pytest.mark.parametrize("tool", TOOLS, ids=lambda tool: tool.name)
def test_no_python_name_or_maintainer_docstring_reaches_the_model(tool: Tool[Any]) -> None:
    """Renaming a class or editing a docstring must not move the cached prefix."""
    generated = tool.input_schema(VOCABULARY)
    assert "description" not in generated
    for path, node in walk(generated):
        assert "title" not in node, f"a title at {path or '/'}"


def test_the_filter_tools_take_parse_s_own_shape() -> None:
    """The agent speaks the vocabulary Parse does, so a filter set copied from
    Parse's output is a valid argument as it stands."""
    assert issubclass(ParseOutput, NamedFilters)
    for name in FILTER_TOOLS:
        model = REGISTRY[name].input_model
        assert issubclass(model, NamedFilters)
        assert set(NamedFilters.model_fields) <= set(model.model_fields)


@pytest.mark.parametrize("tool", TOOLS, ids=lambda tool: tool.name)
def test_every_tool_says_when_to_call_it(tool: Tool[Any]) -> None:
    assert tool.description.strip()
    assert "use " in tool.description.lower() or "call count_matches" in tool.description


# --- The schema and the validator agree ------------------------------------------


@pytest.mark.parametrize("name", list(REGISTRY))
def test_the_schema_s_own_examples_are_accepted(name: str) -> None:
    examples = schema(name)["examples"]
    assert examples, "each tool shows the model one call"
    for example in examples:
        assert validates(name, example), example


def _bounds(property_schema: dict[str, Any]) -> list[tuple[str, float, str]]:
    """(keyword, value, type) for every numeric bound a property declares."""
    found = []
    for _, node in walk(property_schema):
        for keyword in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
            if keyword in node:
                found.append((keyword, node[keyword], node.get("type", "number")))
    return found


def _bounded_properties() -> list[tuple[str, str, str, float, str]]:
    cases = []
    for name in REGISTRY:
        for field, property_schema in schema(name)["properties"].items():
            for keyword, value, kind in _bounds(property_schema):
                cases.append((name, field, keyword, value, kind))
    return cases


BOUNDED = _bounded_properties()


def test_the_filter_bounds_reach_the_schema() -> None:
    """Without them the model is told a rating of 7 is fine, then refused."""
    declared = {(name, field) for name, field, *_ in BOUNDED}
    for name in FILTER_TOOLS:
        assert (name, "min_rating") in declared
        assert (name, "min_accommodates") in declared
        assert (name, "max_price") in declared
    assert ("search_listings", "limit") in declared
    assert ("get_reviews", "limit") in declared


@pytest.mark.parametrize(
    ("name", "field", "keyword", "bound", "kind"),
    BOUNDED,
    ids=[f"{name}.{field}.{keyword}" for name, field, keyword, *_ in BOUNDED],
)
def test_a_value_on_a_declared_bound_is_accepted_and_one_past_it_is_refused(
    name: str, field: str, keyword: str, bound: float, kind: str
) -> None:
    step = 1 if kind == "integer" else 0.01
    exclusive = keyword.startswith("exclusive")
    upper = keyword.endswith("aximum")
    inside = bound + (-step if upper else step) if exclusive else bound
    outside = bound if exclusive else bound + (step if upper else -step)
    if kind == "integer":
        inside, outside = int(inside), int(outside)
    base = minimal_arguments(name)
    assert validates(name, {**base, field: inside}), f"{field}={inside} should be accepted"
    assert not validates(name, {**base, field: outside}), f"{field}={outside} should be refused"


@pytest.mark.parametrize("name", FILTER_TOOLS)
@pytest.mark.parametrize("field", NAME_FIELDS)
def test_every_name_the_schema_lists_is_accepted_and_no_other(name: str, field: str) -> None:
    listed = schema(name)["properties"][field]["items"]["enum"]
    expected = (
        sorted(VOCABULARY.amenities) if field == "amenities" else sorted(VOCABULARY.lookup(field))
    )
    assert listed == expected
    for value in listed:
        assert validates(name, {**minimal_arguments(name), field: [value]}), value
    assert not validates(name, {**minimal_arguments(name), field: ["Atlantis"]})


@pytest.mark.parametrize(
    ("name", "default", "maximum"), [("search_listings", 10, 20), ("get_reviews", 3, 5)]
)
def test_the_limits_are_the_documented_ones(name: str, default: int, maximum: int) -> None:
    """Written out, not read back from the code: each is a budget on context."""
    limit = schema(name)["properties"]["limit"]
    assert (limit["default"], limit["maximum"]) == (default, maximum)


def test_field_stats_lists_exactly_its_allowlist() -> None:
    assert schema("field_stats")["properties"]["field"]["enum"] == list(STATS_COLUMNS)
    for field in STATS_COLUMNS:
        assert validates("field_stats", {"field": field})
    assert not validates("field_stats", {"field": "price_gbp"})


def test_an_empty_vocabulary_drops_its_field_rather_than_offering_an_empty_enum() -> None:
    """An empty enum is a schema no value can satisfy."""
    bare = Grounding(
        city="London",
        neighbourhoods={"Hackney": 1},
        room_types={"Private room": 1},
        property_types={},
        amenities=frozenset(),
    )
    properties = schema("count_matches", bare)["properties"]
    assert "property_types" not in properties
    assert "amenities" not in properties
    assert "neighbourhoods" in properties


# --- Byte-stable -----------------------------------------------------------------


def _bytes(vocabulary: Grounding) -> str:
    return json.dumps(
        [
            {"name": spec.name, "description": spec.description, "input_schema": spec.input_schema}
            for spec in tool_specs(vocabulary)
        ]
    )


def test_the_tool_definitions_are_byte_identical_every_time() -> None:
    """A re-ordered dict or a set rendered in hash order silently kills the
    prompt cache; the only symptom is the bill."""
    assert _bytes(VOCABULARY) == _bytes(VOCABULARY)


def test_the_tool_definitions_do_not_depend_on_the_order_the_database_returned_names() -> None:
    reordered = Grounding(
        city=VOCABULARY.city,
        neighbourhoods=dict(reversed(list(VOCABULARY.neighbourhoods.items()))),
        room_types=dict(reversed(list(VOCABULARY.room_types.items()))),
        property_types=dict(reversed(list(VOCABULARY.property_types.items()))),
        amenities=frozenset(sorted(VOCABULARY.amenities, reverse=True)),
    )
    assert _bytes(reordered) == _bytes(VOCABULARY)
