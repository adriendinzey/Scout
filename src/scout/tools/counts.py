"""`count_matches` and `field_stats`: how strict a filter set is, before a search.

These are what make loosening a filter a decision rather than a reflex: "only
3 listings match at £150, and the median here is £180" is a reason to move the
ceiling, and a reason the trace can show. So both must describe exactly the
listings a search with the same filters would rank, or every relaxation built
on them is built on a wrong number:

* the predicate is `where_clause`, composed by the same code as the search's,
  so a `float4` bound rounds the same way and an amenity reaches the same
  column ("rating >= 4.7" once dropped every listing rated exactly 4.70);
* a listing with no embedding is left out, because a ranked scan never
  returns one.

A count is exact whichever conditions the index could have taken: it scans
rows, so it has no recall to lose. A search that comes back short scans them too, so
the two agree, unless that check is turned off or runs out of time.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Literal

import psycopg
from psycopg import sql
from pydantic import ConfigDict, Field

from scout.retrieval.filters import Filters
from scout.retrieval.query import WhereClause, where_clause
from scout.retrieval.search import RetrievalError
from scout.retrieval.vocabulary import NamedFilters
from scout.tools.base import (
    ListingSource,
    ResultSummary,
    Tool,
    ToolArguments,
    ToolContext,
    ToolError,
    filter_arguments,
    ground_filters,
)

_LISTINGS: Final = sql.Identifier("listings")

# Decimal places kept in a statistic: prices and scores are published to two.
_STAT_PLACES: Final = 2

#: The fields `field_stats` describes, by the name the model uses -- the same
#: words a search result's rows use.
StatsField = Literal[
    "price",
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "minimum_nights",
    "rating",
    "location_score",
    "reviews",
]

#: The allowlist: each field the model may name, and the one column it reads.
#: The only route from a model-supplied name to SQL.
STATS_COLUMNS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "price": "price_gbp",
        "accommodates": "accommodates",
        "bedrooms": "bedrooms",
        "beds": "beds",
        "bathrooms": "bathrooms",
        "minimum_nights": "minimum_nights",
        "rating": "rating",
        "location_score": "location_score",
        "reviews": "number_of_reviews",
    }
)


def stats_column(field: str) -> sql.Identifier:
    """The column ``field`` reads, composed as an identifier, never as text.

    Raises:
        ValueError: if ``field`` is not on the allowlist. Validation refuses
            such a field before this is reached; this refuses it again, so no
            path can put a model-supplied name into SQL.
    """
    column = STATS_COLUMNS.get(field)
    if column is None:
        raise ValueError(f"{field!r} is not a field field_stats describes")
    return sql.Identifier(column)


def _embedded_and(where: WhereClause) -> tuple[sql.Composable, tuple[object, ...]]:
    """The search's predicate, restricted to listings a ranked scan can return."""
    embedded = sql.SQL("{} IS NOT NULL").format(sql.Identifier("embedding"))
    if where.clause is None:
        return embedded, ()
    return sql.SQL("{} AND ({})").format(embedded, where.clause), where.params


def _where(
    filters: Filters, listings: ListingSource
) -> tuple[sql.Composable, tuple[object, ...], WhereClause]:
    where = where_clause(filters, indexed_amenities=listings.lookups.indexed_amenities)
    clause, params = _embedded_and(where)
    return clause, params, where


def _excludes_unknown(columns: tuple[str, ...], filters: Filters) -> dict[str, Any]:
    """The filters that left out listings not publishing a value, by argument name."""
    arguments = filter_arguments(columns, filters)
    return {"excludes_unknown": arguments} if arguments else {}


# --- count_matches ---------------------------------------------------------------


class CountMatchesInput(ToolArguments, NamedFilters):
    """The arguments to `count_matches`: a filter set."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"max_price": 150.0, "min_accommodates": 2, "min_rating": 4.5}]
        },
    )


@dataclass(frozen=True)
class CountResult:
    """An exact count of the listings a search with these filters would rank."""

    filters: Filters
    count: int
    #: Nullable columns a condition applied to: listings without the value are
    #: not counted.
    null_excluding_columns: tuple[str, ...]

    def to_json(self) -> dict[str, Any]:
        body: dict[str, Any] = {"count": self.count}
        return body | _excludes_unknown(self.null_excluding_columns, self.filters)

    def summary(self) -> ResultSummary:
        return {"count": self.count}


def count_listings(filters: Filters, listings: ListingSource) -> CountResult:
    """How many listings a search with ``filters`` would rank, exactly.

    Raises:
        RetrievalError: if the database could not count. Never a count of 0.
    """
    clause, params, where = _where(filters, listings)
    statement = sql.SQL("SELECT count(*) FROM {} WHERE {}").format(_LISTINGS, clause)
    try:
        with listings.read_transaction() as conn:
            row = conn.execute(statement, params).fetchone()
    except psycopg.Error as exc:
        raise RetrievalError(
            f"count_matches could not count listings for {filters}: {exc}"
        ) from exc
    if row is None:  # pragma: no cover - an aggregate always returns a row
        raise RetrievalError("count_matches got no row back from count(*)")
    return CountResult(
        filters=filters, count=int(row[0]), null_excluding_columns=where.null_excluding_columns
    )


class CountMatches(Tool[CountMatchesInput]):
    name = "count_matches"
    description = (
        "Count exactly how many listings match a filter set, without searching. Cheap and "
        "outside the search budget: use it before a search to check a filter set is not too "
        "strict, and to compare loosening one filter against another. Filters work as in "
        "search_listings."
    )
    input_model = CountMatchesInput

    def run(self, arguments: CountMatchesInput, context: ToolContext) -> CountResult | ToolError:
        """Raises: RetrievalError, if the database could not count."""
        filters = ground_filters(arguments, context)
        if isinstance(filters, ToolError):
            return filters
        return count_listings(filters, context.services.listings)


# --- field_stats -----------------------------------------------------------------


class FieldStatsInput(ToolArguments, NamedFilters):
    """The arguments to `field_stats`: which field, over which filter set."""

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"field": "price", "min_accommodates": 2}]}
    )

    field: StatsField = Field(description="The field to describe")


@dataclass(frozen=True)
class FieldStatsResult:
    """One field's distribution over the listings matching a filter set.

    The statistics ignore listings that do not publish the field, and say how
    many that left: ``non_null`` of ``matches``. With none left they are
    ``None``, not zero.
    """

    field: str
    filters: Filters
    matches: int
    non_null: int
    minimum: float | None
    median: float | None
    maximum: float | None
    null_excluding_columns: tuple[str, ...]

    def to_json(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "field": self.field,
            "matches": self.matches,
            "non_null": self.non_null,
            "min": self.minimum,
            "median": self.median,
            "max": self.maximum,
        }
        return body | _excludes_unknown(self.null_excluding_columns, self.filters)

    def summary(self) -> ResultSummary:
        """Everything but the field's name, which the call's arguments carry."""
        return {
            "matches": self.matches,
            "non_null": self.non_null,
            "min": self.minimum,
            "median": self.median,
            "max": self.maximum,
        }


def _stat(value: float | None) -> float | None:
    """A statistic as the source would write it.

    An integer column's minimum and maximum stay integers. Anything else is
    rounded to the two places the source publishes: a `float4` minimum comes
    back widened (4.7 as 4.69999981), and a median is a `float8` interpolation.
    """
    if value is None or isinstance(value, int):
        return value
    return round(value, _STAT_PLACES)


def describe_field(field: str, filters: Filters, listings: ListingSource) -> FieldStatsResult:
    """Min, median and max of ``field`` over the listings a search with ``filters`` would rank.

    The median is `percentile_cont(0.5)`, interpolated between the two middle
    values when their count is even. Like `min` and `max` it ignores NULLs, and
    ``non_null`` says how many values it was taken over.

    Raises:
        ValueError: if ``field`` is not on the allowlist.
        RetrievalError: if the database could not answer. Never empty stats.
    """
    column = stats_column(field)
    clause, params, where = _where(filters, listings)
    statement = sql.SQL(
        "SELECT count(*), count({column}), min({column}), "
        "percentile_cont(0.5) WITHIN GROUP (ORDER BY {column}), max({column}) "
        "FROM {table} WHERE {where}"
    ).format(column=column, table=_LISTINGS, where=clause)
    try:
        with listings.read_transaction() as conn:
            row = conn.execute(statement, params).fetchone()
    except psycopg.Error as exc:
        raise RetrievalError(
            f"field_stats could not describe {field} for {filters}: {exc}"
        ) from exc
    if row is None:  # pragma: no cover - an aggregate always returns a row
        raise RetrievalError("field_stats got no row back from its aggregate")
    matches, non_null, low, median, high = row
    return FieldStatsResult(
        field=field,
        filters=filters,
        matches=int(matches),
        non_null=int(non_null),
        minimum=_stat(low),
        median=_stat(median),
        maximum=_stat(high),
        null_excluding_columns=where.null_excluding_columns,
    )


class FieldStats(Tool[FieldStatsInput]):
    name = "field_stats"
    description = (
        "Minimum, median and maximum of one field across the listings that match a filter "
        "set, and how many of them publish it. Cheap and outside the search budget. Use it "
        "before moving a bound, so the move is grounded in the data: for example the median "
        "price in a neighbourhood before raising max_price. Filters work as in "
        "search_listings."
    )
    input_model = FieldStatsInput

    def run(self, arguments: FieldStatsInput, context: ToolContext) -> FieldStatsResult | ToolError:
        """Raises: RetrievalError, if the database could not answer."""
        filters = ground_filters(arguments, context)
        if isinstance(filters, ToolError):
            return filters
        return describe_field(arguments.field, filters, context.services.listings)
