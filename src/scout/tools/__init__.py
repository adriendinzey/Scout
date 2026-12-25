"""The five tools, and the registry the agent and the fixed baseline both read.

The agent offers :func:`tool_specs` to the model and runs whatever it asks for
through :func:`call_tool`; the fixed baseline calls the same tools through the
same function. One implementation, one result shape and one set of refusals, so
none of those can explain a difference between the two modes. Who decides is not
all that differs, though: `docs/ARCHITECTURE.md` § 2 lists the rest.

There is no ``relax`` tool. Loosening a filter is calling ``count_matches`` or
``search_listings`` with a different filter set, which is what makes it a
reasoned move instead of a blind bump.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final

from scout.retrieval.vocabulary import Vocabulary
from scout.tools.base import (
    UNEXPECTED_ARGUMENT,
    UNKNOWN_TOOL,
    ListingSource,
    ResultSummary,
    Tool,
    ToolContext,
    ToolError,
    ToolErrorCode,
    ToolOutcome,
    ToolResult,
    ToolServices,
    ToolSpec,
    check_guest_floor,
    quoted,
    refused,
)
from scout.tools.counts import CountMatches, CountResult, FieldStats, FieldStatsResult
from scout.tools.detail import GetListing, GetReviews, ListingDetail, ReviewsResult
from scout.tools.search import SearchListings, SearchListingsResult

#: Every tool, in the order it is offered. The order is part of the cached
#: prefix, so it is fixed here rather than derived from anything that could move.
TOOLS: Final[tuple[Tool[Any], ...]] = (
    SearchListings(),
    CountMatches(),
    FieldStats(),
    GetListing(),
    GetReviews(),
)

#: The tools by name.
REGISTRY: Final[Mapping[str, Tool[Any]]] = MappingProxyType({tool.name: tool for tool in TOOLS})


def tool_specs(vocabulary: Vocabulary) -> tuple[ToolSpec, ...]:
    """Every tool as it is offered to a model, in :data:`TOOLS` order.

    A pure function of the vocabulary, so a process building it once offers the
    same bytes on every turn of every query, and the prefix stays cached.
    """
    return tuple(tool.spec(vocabulary) for tool in TOOLS)


def call_tool(name: str, arguments: Mapping[str, Any], context: ToolContext) -> ToolOutcome:
    """Run the tool called ``name`` with the arguments the caller sent.

    A name that is not offered is refused like any other mistake the model can
    correct, never raised: the model asked for something, and the answer goes
    back to it. Its outcome records the tool as :data:`UNKNOWN_TOOL`, and only
    the message carries the name sent, which is the model's own text.

    Raises:
        RetrievalError: if the database could not answer.
    """
    tool = REGISTRY.get(name)
    if tool is None:
        error = ToolError(
            code="unknown_tool",
            message=(
                f"There is no tool called {quoted(name)}. The tools are: {', '.join(REGISTRY)}."
            ),
        )
        return refused(UNKNOWN_TOOL, error, time.perf_counter())
    return tool.call(arguments, context)


def canonical_call(
    name: str, arguments: Mapping[str, Any], context: ToolContext
) -> dict[str, Any] | None:
    """The arguments a call would be recorded with, without running it.

    Two calls that mean the same thing have the same canonical arguments,
    whatever order they were written in. ``None`` for a call that will be
    refused before it reaches the database: a tool that is not offered, or
    arguments it does not accept.
    """
    tool = REGISTRY.get(name)
    return None if tool is None else tool.canonical(arguments, context)


__all__ = [
    "REGISTRY",
    "TOOLS",
    "UNEXPECTED_ARGUMENT",
    "UNKNOWN_TOOL",
    "CountResult",
    "FieldStatsResult",
    "ListingDetail",
    "ListingSource",
    "ResultSummary",
    "ReviewsResult",
    "SearchListingsResult",
    "Tool",
    "ToolContext",
    "ToolError",
    "ToolErrorCode",
    "ToolOutcome",
    "ToolResult",
    "ToolServices",
    "ToolSpec",
    "call_tool",
    "canonical_call",
    "check_guest_floor",
    "tool_specs",
]
