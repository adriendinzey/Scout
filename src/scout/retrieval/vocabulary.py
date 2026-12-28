"""Filters as a model writes them: lookups and amenities by name, never by id.

A model never sees a lookup id. Ids are an artefact of load order; names are
what "Hackney" or "a lift" can be mapped onto, and a schema can enumerate them,
so a model working from the schema cannot invent one. Two callers speak to a
model in this shape -- the Parse node, once per query, and the agent's tools, on
every call -- and both turn it into :class:`~scout.retrieval.filters.Filters`
here, so a neighbourhood the database does not hold is caught the same way in
either.

What each caller does with an unknown name is its own business. Parse records
it as a constraint Scout cannot express and carries on; a tool refuses the call
so the model can correct it. Neither ever lets one reach SQL.

It lives in the retrieval layer rather than beside the Parse node because the
tools may depend on retrieval but never on the graph, and the graph's Parse
module imports the LLM boundary. Nothing here performs I/O.
"""

from __future__ import annotations

from collections.abc import Container, Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Protocol

from pydantic import BaseModel, ConfigDict

from scout.retrieval.filters import Filters


class Vocabulary(Protocol):
    """Every name a filter may use, as the database holds it.

    `scout.graph.parse.Grounding` is the real one, read from the lookup tables
    once per process. ``amenities`` holds only the amenities with an indexed
    boolean column: an amenity without one cannot be pushed into the index, and
    the full list runs to thousands of spellings.
    """

    @property
    def amenities(self) -> AbstractSet[str]: ...

    def lookup(self, field: str) -> Mapping[str, int]:
        """The name -> id map behind one of :data:`LOOKUP_FIELDS`."""
        ...


#: The name fields whose values are lookup names, and the `Filters` field their
#: ids go into. The one place they are listed, so a lookup cannot be added to
#: the shape and missed by the resolution or the schema.
LOOKUP_FIELDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "neighbourhoods": "neighbourhood_ids",
        "room_types": "room_type_ids",
        "property_types": "property_type_ids",
    }
)

#: Every field whose values are names from the vocabulary.
NAME_FIELDS: Final[tuple[str, ...]] = (*LOOKUP_FIELDS, "amenities")


class NamedFilters(BaseModel):
    """A filter set in names: :class:`Filters` field for field, lookups by name.

    No ``near``: Scout has no gazetteer, so coordinates a model offered for a
    named place would be its own recollection, and a radius drawn around a
    guess would quietly exclude real matches. No bounds either. They live on
    ``Filters`` alone and are applied by :func:`resolve_names`, so the two
    models cannot disagree about them. As in ``Filters``, an absent field is
    unconstrained.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    neighbourhoods: tuple[str, ...] = ()
    room_types: tuple[str, ...] = ()
    property_types: tuple[str, ...] = ()

    min_price: float | None = None
    max_price: float | None = None
    min_accommodates: int | None = None
    min_bedrooms: int | None = None
    min_beds: int | None = None
    min_bathrooms: float | None = None
    max_minimum_nights: int | None = None
    min_rating: float | None = None
    min_location_score: float | None = None
    min_reviews: int | None = None
    instant_bookable: bool | None = None
    host_is_superhost: bool | None = None

    amenities: tuple[str, ...] = ()


#: Copied to ``Filters`` as they are: same name, same meaning, and ``Filters``
#: applies their bounds.
PASSTHROUGH_FIELDS: Final[frozenset[str]] = (
    frozenset(NamedFilters.model_fields) & frozenset(Filters.model_fields)
) - {"amenities"}


def vocabulary_names(vocabulary: Vocabulary) -> dict[str, list[str]]:
    """Each name list, sorted, keyed by the :class:`NamedFilters` field that draws on it.

    Sorted so anything rendered from it -- a prompt, a schema -- is byte-stable,
    which is what lets it sit in a cached prefix.
    """
    names = {field: sorted(vocabulary.lookup(field)) for field in LOOKUP_FIELDS}
    return {**names, "amenities": sorted(vocabulary.amenities)}


def restrict_to_vocabulary(properties: dict[str, Any], vocabulary: Vocabulary) -> None:
    """Restrict each name field of a generated JSON schema to the names that exist.

    ``properties`` is the ``properties`` object of a schema generated from a
    model carrying the :class:`NamedFilters` fields; it is edited in place. A
    vocabulary that is empty drops its field altogether, because an empty enum
    is a schema no value can satisfy.
    """
    for field, names in vocabulary_names(vocabulary).items():
        if names:
            properties[field]["items"] = {"type": "string", "enum": names}
        else:
            del properties[field]


@dataclass(frozen=True, slots=True)
class UnknownName:
    """A name written into a filter that the vocabulary does not contain."""

    #: The :class:`NamedFilters` field it was written into.
    field: str
    value: str


@dataclass(frozen=True, slots=True)
class ResolvedFilters:
    """A named filter set as ids, and every name that could not be resolved."""

    #: The filters, without the unknown names.
    filters: Filters
    #: In the order they were written, each (field, name) once.
    unknown: tuple[UnknownName, ...]


def _partition(names: Iterable[str], known: Container[str]) -> tuple[list[str], list[str]]:
    kept: list[str] = []
    rejected: list[str] = []
    for name in names:
        (kept if name in known else rejected).append(name)
    return kept, rejected


def resolve_names(
    named: NamedFilters, vocabulary: Vocabulary, *, stay_nights: int | None = None
) -> ResolvedFilters:
    """Turn a named filter set into ``Filters`` of ids, setting unknown names aside.

    An unknown name is left out of the filters and reported, never passed on:
    what the caller does about it is the caller's decision. Pure.

    A length of stay is held to at both ends. ``stay_nights`` is how long the guest is
    staying, for a caller that knows it from the request. Otherwise ``named`` says.

    Raises:
        ValidationError: if a value breaks a bound ``Filters`` enforces -- a
            rating of 7, or a price floor above its ceiling.
    """
    # Keyed on (field, name) and insertion-ordered, so a name written twice is
    # one unknown name rather than two.
    unknown: dict[UnknownName, None] = {}
    lookups: dict[str, tuple[int, ...]] = {}
    for field, filters_field in LOOKUP_FIELDS.items():
        known = vocabulary.lookup(field)
        names: tuple[str, ...] = getattr(named, field)
        kept, rejected = _partition(names, known)
        lookups[filters_field] = tuple(known[name] for name in kept)
        unknown.update(dict.fromkeys(UnknownName(field, name) for name in rejected))
    amenities, rejected_amenities = _partition(named.amenities, vocabulary.amenities)
    unknown.update(dict.fromkeys(UnknownName("amenities", name) for name in rejected_amenities))

    filters = Filters.model_validate(
        {
            **named.model_dump(include=set(PASSTHROUGH_FIELDS)),
            **lookups,
            "amenities": tuple(amenities),
            "stay_nights": stay_nights or named.max_minimum_nights,
        }
    )
    return ResolvedFilters(filters=filters, unknown=tuple(unknown))
