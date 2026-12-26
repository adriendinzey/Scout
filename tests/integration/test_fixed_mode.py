"""The fixed path against a real database: real counts, a real Brindle index, the whole loop.

The unit tests answer a search and a count from one list in memory. Here both are
SQL, and what the path says it did is checked against counts and rows read by
queries of the test's own. The corpus is the end-to-end graph test's, and Parse
runs as it does there, on a scripted answer. The wiring after it differs.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import psycopg
import pytest
from langgraph.graph import END, START, StateGraph
from psycopg import sql
from psycopg.conninfo import make_conninfo

from scout.config import Settings, get_settings
from scout.graph.build import open_services, parse_node
from scout.graph.evidence import rank_candidates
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
from scout.retrieval.filters import Filters
from scout.retrieval.vocabulary import LOOKUP_FIELDS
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


def run(
    config: Settings,
    query: str,
    body: Mapping[str, Any],
    *,
    search: Callable[..., Any] = search_node,
) -> tuple[FixedState, int]:
    """One query down the fixed path, and how many model calls it made."""
    graph = StateGraph(FixedState, context_schema=RunContext)
    graph.add_node("parse", parse_node)
    graph.add_node("retrieve", search)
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

    # Whatever is not reported as unmet really is met by every listing found.
    unmet = final["unmet_filters"]
    assert unmet
    assert "min_accommodates" not in unmet
    loosened = [LOOKUP_FIELDS.get(name, name) for name in unmet]
    held = parsed.model_copy(update={f: Filters.model_fields[f].default for f in loosened})
    condition, params = _strict_condition(held)
    assert _not_matching(corpus, found, condition, params) == []


def test_after_loosening_the_listings_that_met_the_request_still_rank_first(
    corpus: Connection, config: Settings
) -> None:
    # Rated lower than `STRICT_QUERY` asks, because nothing in the corpus meets that.
    query = "a 4.5-rated place in Northside for four, under £60, with a desk"
    final, _ = run(config, query, {**STRICT_BODY, "min_rating": 4.5})
    parsed = final["parsed"]
    with open_services(config, FakeBackend([])) as services:
        ranked = rank_candidates(final["candidates"], parsed, retriever=services.retriever)

    met = [listing.candidate.id for listing in ranked if listing.meets_request]
    missed = [listing.candidate.id for listing in ranked if not listing.meets_request]
    assert met and missed, "the fixture must have both, or the order proves nothing"
    assert [listing.candidate.id for listing in ranked] == [*met, *missed]
    assert sorted([*met, *missed]) == sorted(c.id for c in final["candidates"])

    condition, params = _strict_condition(parsed.filters)
    rows = corpus.execute(
        sql.SQL("SELECT id FROM {} WHERE id = ANY(%(found)s) AND ({})").format(
            sql.Identifier(SCHEMA, "listings"), condition
        ),
        {**params, "found": [*met, *missed]},
    ).fetchall()
    assert {listing_id for (listing_id,) in rows} == set(met)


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
    assert final["unmet_filters"] == ("neighbourhoods", "room_types")
    assert database_queries(final["attempts"], final["tool_calls"]) == 1


@contextlib.contextmanager
def _everyone_waits(config: Settings) -> Iterator[None]:
    """Hold a lock no read of `listings` can get past, as a stuck migration would."""
    with psycopg.connect(config.database_url) as blocker:
        blocker.execute("LOCK TABLE listings IN ACCESS EXCLUSIVE MODE")
        yield
        blocker.rollback()


def test_a_database_that_stalls_ends_the_run_on_time_with_what_it_had(
    corpus: Connection, config: Settings
) -> None:
    """The first search returns, and the server cancels the count that follows it."""
    # Long enough for a cold first search on a slow machine: the clock covers it too.
    impatient = config.model_copy(update={"query_timeout_s": 5.0, "thin_result_threshold": 20})
    with contextlib.ExitStack() as held:

        def search_then_stall(state: Any, runtime: Any) -> Any:
            update = search_node(state, runtime)
            held.enter_context(_everyone_waits(config))
            return update

        started = time.monotonic()
        final, _ = run(
            impatient,
            "a 5-star place in Northside for four",
            {**STRICT_BODY, "min_rating": 5, "max_price": None, "amenities": []},
            search=search_then_stall,
        )

    assert time.monotonic() - started < 20
    assert final["stop_reason"] == "timeout"
    assert len(final["attempts"]) == 1
    assert 0 < len(final["candidates"]) == final["attempts"][0].rows < 20
    assert [call.name for call in final["tool_calls"]] == ["search_listings"]
    assert final["unmet_filters"] == ()
