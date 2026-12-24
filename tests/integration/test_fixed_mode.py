"""The fixed path against a real database: real counts, a real Brindle index, the whole loop.

The unit tests answer a search and a count from one list in memory. Here both are
SQL, and what the path says it did is checked against counts and rows read by
queries of the test's own. The corpus is the end-to-end graph test's, and Parse
runs as it does there, on a scripted answer. The wiring after it differs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph
from psycopg import sql
from psycopg.conninfo import make_conninfo

from scout.config import Settings, get_settings
from scout.graph.build import open_services, parse_node
from scout.graph.fixed import (
    FixedState,
    check_node,
    database_queries,
    next_step,
    search_node,
    without_relaxing,
)
from scout.graph.state import RunContext
from scout.llm.fake_backend import FakeBackend, json_turn
from scout.llm.usage import UsageAccumulator
from scout.tools.search import MAX_SEARCH_LIMIT
from tests.integration.test_graph_end_to_end import (
    CANDIDATE_POOL,
    DIMS,
    EF_SEARCH,
    NO_PRIVATE_ROOMS,
    NOTHING_MATCHES_BODY,
    NOTHING_MATCHES_QUERY,
    SCHEMA,
    Connection,
    _count_where,
    _not_matching,
    corpus,
    outbound_connections,
    stand_in_encoder,
)

#: Fixtures, named here because pytest finds them by name rather than by use.
__all__ = ["corpus", "outbound_connections", "stand_in_encoder"]

pytestmark = pytest.mark.integration

STRICT_QUERY = "a 4.9-rated place in Northside for four, under £60, with a desk"
STRICT_BODY: dict[str, Any] = {
    "neighbourhoods": ["Northside"],
    "max_price": 60,
    "min_accommodates": 4,
    "min_rating": 4.9,
    "amenities": ["Dedicated workspace"],
    "semantic_query": "a place to work",
    "unsupported_constraints": [],
}


@pytest.fixture(scope="module")
def config(corpus: Connection) -> Settings:
    """This sandbox's database, with every setting the path reads pinned to its default."""
    pinned = ("model_parse", "query_timeout_s", "thin_result_threshold", "max_relaxations")
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        database_url=make_conninfo(
            get_settings().database_url, options=f"-c search_path={SCHEMA},public"
        ),
        llm_backend="fake",
        embedding_dims=DIMS,
        ef_search=EF_SEARCH,
        candidate_pool=CANDIDATE_POOL,
        disjunction_fanout_cap=4,
        db_pool_size=2,
        **{name: Settings.model_fields[name].default for name in pinned},
    )


def run(config: Settings, query: str, body: Mapping[str, Any]) -> tuple[FixedState, int]:
    """One query down the fixed path, and how many model calls it made."""
    graph = StateGraph(FixedState, context_schema=RunContext)
    graph.add_node("parse", parse_node)
    graph.add_node("retrieve", search_node)
    graph.add_node("check", check_node)
    graph.add_edge(START, "parse")
    graph.add_edge("parse", "retrieve")
    graph.add_edge("retrieve", "check")
    graph.add_conditional_edges("check", next_step, {"relax": "retrieve", "answer": END})
    usage = UsageAccumulator()
    with open_services(config, FakeBackend([json_turn(body)])) as services:
        final = graph.compile().invoke(
            {"query": query}, context=RunContext(services=services, usage=usage)
        )
    return final, usage.call_count  # type: ignore[return-value]


def _matching(conn: Connection, filters: Any) -> int:
    """How many listings these filters match, by a query that shares no code with the tools."""
    condition, params = _strict_condition(filters)
    return _count_where(conn, condition, params)


def _strict_condition(filters: Any) -> tuple[sql.Composable, dict[str, Any]]:
    """The constraints `STRICT_BODY` sets, whichever of them are still held."""
    parts = [sql.SQL("accommodates >= %(guests)s")]
    if filters.neighbourhood_ids:
        parts.append(sql.SQL("neighbourhood_id = ANY(%(areas)s)"))
    if filters.max_price is not None:
        parts.append(sql.SQL("price_gbp <= %(price)s::float4"))
    if filters.min_rating is not None:
        parts.append(sql.SQL("rating >= %(rating)s::float4"))
    if filters.amenities:
        parts.append(sql.SQL("has_dedicated_workspace"))
    return sql.SQL(" AND ").join(parts), {
        "guests": filters.min_accommodates,
        "areas": list(filters.neighbourhood_ids),
        "price": filters.max_price,
        "rating": filters.min_rating,
    }


def test_a_strict_request_is_loosened_on_real_counts(corpus: Connection, config: Settings) -> None:
    final, model_calls = run(config, STRICT_QUERY, STRICT_BODY)

    parsed = final["parsed"].filters
    assert model_calls == 1, "Parse only: no model decides what to loosen"
    assert final["attempts"][0].filters == parsed
    assert final["attempts"][0].rows < 5, "the fixture must make this request thin"

    steps = final["relaxations"]
    assert 1 <= len(steps) <= 3
    assert len(final["attempts"]) == len(steps) + 1
    for step, attempt in zip(steps, final["attempts"][1:], strict=True):
        assert attempt.filters == step.filters
        assert attempt.filters.min_accommodates == 4
        assert step.matches_after == _matching(corpus, step.filters)
    assert steps[0].matches_before == _matching(corpus, parsed)

    # The area is given up only when nothing else would add a listing.
    assert steps[0].relaxation.constraint != "neighbourhood_ids"
    condition, params = _strict_condition(steps[-1].filters)
    found = [c.id for c in final["candidates"]]
    assert _not_matching(corpus, found, condition, params) == []
    assert len(set(found)) == len(found)


def test_two_filters_that_exclude_each_other_are_untangled(
    corpus: Connection, config: Settings
) -> None:
    """Private rooms exist and Harbour exists, but there is no private room in Harbour."""
    final, _ = run(config, NOTHING_MATCHES_QUERY, NOTHING_MATCHES_BODY)

    assert [attempt.rows for attempt in final["attempts"]] == [0, MAX_SEARCH_LIMIT]
    (step,) = final["relaxations"]
    private = sql.SQL("room_type_id = (SELECT id FROM {} WHERE name = 'Private room')").format(
        sql.Identifier(SCHEMA, "room_types")
    )
    assert step.matches_after == _count_where(corpus, private, {})
    assert step.reason == (
        f"dropped neighbourhoods [{NO_PRIVATE_ROOMS}] "
        f"(matching listings: 0 before, {step.matches_after:,} after)"
    )
    assert final["stop_reason"] == "finished"
    # Two scans; one count of the request as asked, and one for each filter.
    assert database_queries(final["attempts"], final["tool_calls"]) == 2 + 3


def test_without_relaxing_the_same_request_is_searched_once(
    corpus: Connection, config: Settings
) -> None:
    final, _ = run(without_relaxing(config), NOTHING_MATCHES_QUERY, NOTHING_MATCHES_BODY)

    assert [call.name for call in final["tool_calls"]] == ["search_listings"]
    assert len(final["attempts"]) == 1
    assert final["candidates"] == ()
    assert final["stop_reason"] == "search_budget"
    assert database_queries(final["attempts"], final["tool_calls"]) == 1
