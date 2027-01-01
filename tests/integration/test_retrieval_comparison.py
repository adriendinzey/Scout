"""`scout eval retrieval` against real indexes, on made-up listings.

The numbers it prints say nothing here, because the rows are invented. What is asserted is
what has to hold for them to mean anything on real ones: that each method ran the search its
name claims, that the exact ones are exact, that Scout's line is what Scout's search
returns, and that a run which could mislead stops.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo
from typer.testing import CliRunner, Result

from scout.cli import app
from scout.config import Settings
from scout.data import measure as measure_module
from scout.data.measure import LoadWatch, MeasurementError, OwnWork, new_backend
from scout.evaluation import cli as eval_cli
from scout.evaluation import retrieval
from scout.evaluation.labels import QueryLabels, Snapshot, load_labels, save_labels
from scout.evaluation.queries import EvalQuery, load_eval_set
from scout.evaluation.retrieval import (
    AFTERWARDS,
    ALONE,
    BRINDLE,
    BRINDLE_CHECKED,
    EXACT,
    FILTERS_INDEXED,
    ITERATIVE,
    METHODS,
    SWEPT,
    TRUTH_DEPTH,
    UNCAPPED,
    Case,
    Found,
    check_search,
    compose,
    filter_columns,
    filter_indexes,
    run_search,
)
from scout.retrieval.filters import Filters
from scout.retrieval.pool import open_pool
from scout.retrieval.search import Retriever
from tests.integration.graph_corpus import (
    LISTINGS,
    SCHEMA,
    Connection,
    TextEncoder,
    corpus,
    graph_settings,
    in_schema,
    lookup_ids,
)

#: A fixture, named here because pytest finds it by name rather than by use.
__all__ = ["corpus"]

pytestmark = pytest.mark.integration

SNAPSHOT = Snapshot(city="Synthetic City", released=date(2026, 1, 1))
TEXT = "somewhere calm"

#: What steers a whole session to the vector indexes, as a method's settings do one search.
STEERED = tuple(f"{name}={value}" for name, value in BRINDLE.settings.items())

#: What makes Postgres scan even the fixture's small table on several cores.
PARALLEL = ("parallel_setup_cost=0", "parallel_tuple_cost=0", "min_parallel_table_scan_size=0")

QUERIES = """
[[query]]
slug = "anywhere"
text = "Somewhere calm"
kinds = ["character"]
semantic_query = "somewhere calm"

[[query]]
slug = "two-areas"
text = "A place in Northside or Southside under £150"
kinds = ["disjunction"]
semantic_query = "place in Northside or Southside"
filters = { neighbourhoods = ["Northside", "Southside"], max_price = 150 }

[[query]]
slug = "nine-nights"
text = "Nine nights in Harbour"
kinds = ["stay_or_currency"]
semantic_query = "place in Harbour"
filters = { neighbourhoods = ["Harbour"], max_minimum_nights = 9 }

[[query]]
slug = "hard-to-find"
text = "A loft in Old Town for five under £60 with a workspace"
kinds = ["few_matches"]
semantic_query = "loft in Old Town"
filters = { neighbourhoods = ["Old Town"], property_types = ["Loft"], max_price = 60 }

[[query]]
slug = "nothing"
text = "A private room in Harbour"
kinds = ["contradiction"]
semantic_query = "private room"
filters = { neighbourhoods = ["Harbour"], room_types = ["Private room"] }
"""


@pytest.fixture(scope="module")
def settings(corpus: Connection) -> Settings:
    return graph_settings()


@pytest.fixture(scope="module")
def conn(settings: Settings) -> Iterator[Connection]:
    with new_backend(settings.database_url) as connection:
        yield connection


@pytest.fixture(scope="module")
def retriever(settings: Settings) -> Iterator[Retriever]:
    with open_pool(settings.database_url, max_size=1) as pool:
        yield Retriever.from_pool(pool, TextEncoder(), settings=settings)


@pytest.fixture
def workspace(
    tmp_path: Path, settings: Settings, retriever: Retriever, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """The repository's layout, with every listing the queries bring up judged."""
    (tmp_path / "eval" / "queries").mkdir(parents=True)
    (tmp_path / "eval" / "queries" / "queries.toml").write_text(QUERIES, encoding="utf-8")
    (tmp_path / "eval" / "labels").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(eval_cli, "get_settings", lambda: settings)
    monkeypatch.setattr(eval_cli, "load_encoder", lambda model, batch_size: TextEncoder())
    monkeypatch.setattr(measure_module, "QUIET_WINDOW_S", 0.05)
    for query in load_eval_set():
        judged = labels_for(query, retriever)
        if judged.judgements:
            save_labels(Path("eval/labels"), judged)
    return tmp_path


def labels_for(query: EvalQuery, retriever: Retriever) -> QueryLabels:
    labels = QueryLabels(
        slug=query.slug, text=query.text, city=SNAPSHOT.city, snapshot_date=SNAPSHOT.released
    )
    with eval_cli._open_corpus(eval_cli.get_settings()) as opened:
        filters = opened.filters_for(query)
    for rank, listing in enumerate(retriever.search_exact(filters, query.semantic_query, limit=10)):
        labels = labels.judge(
            listing.source_listing_id,
            relevant=rank % 2 == 0,
            by="person" if query.slug == "anywhere" else "claude",
            at=datetime(2026, 1, 1, tzinfo=UTC),
        )
    return labels


def _run(*options: str) -> Result:
    return CliRunner().invoke(
        app,
        ["eval", "retrieval", "--cold-rounds", "1", "--warm-rounds", "2", *options],
    )


def _with(settings: Settings, *options: str) -> str:
    """A connection string whose sessions start with these server settings."""
    given = " ".join(f"-c {option}" for option in (f"search_path={SCHEMA},public", *options))
    return make_conninfo(settings.database_url, options=given)


def _document(workspace: Path) -> dict[str, Any]:
    (path,) = (workspace / "eval" / "runs").glob("*.json")
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def _case(retriever: Retriever, filters: Filters, text: str = TEXT) -> Case:
    query = EvalQuery(slug="q", text=text, kinds=("character",), semantic_query=text)
    (vector,) = TextEncoder().encode([text])
    ranked = retriever.search_exact(filters, text, limit=TRUTH_DEPTH)
    return Case(
        query=query,
        filters=filters,
        vector=vector,
        matches=len(ranked),
        truth=[Found(listing.source_listing_id, listing.distance) for listing in ranked],
        labels=QueryLabels(slug="q", text=text, city="c", snapshot_date=SNAPSHOT.released),
    )


def _searches(retriever: Retriever, case: Case) -> dict[str, retrieval.Search]:
    return compose(
        case.filters,
        case.vector,
        indexed_amenities=retriever.lookups.indexed_amenities,
        fanout_cap=4,
    )


def _filter_sets(corpus: Connection) -> list[Filters]:
    areas = lookup_ids(corpus, "neighbourhoods")
    return [
        Filters(),
        Filters(neighbourhood_ids=(areas["Northside"], areas["Harbour"]), max_price=120),
        Filters(max_price=60, min_rating=4.5, min_accommodates=5),
        Filters(neighbourhood_ids=(areas["Harbour"],), max_minimum_nights=3, stay_nights=9),
        # Six areas are past the fan-out cap, so Scout filters on them after the scan.
        Filters(neighbourhood_ids=tuple(areas.values()), max_price=60, min_accommodates=5),
    ]


# ----------------------------------------------------------------- the whole run --


def test_one_command_measures_every_method_on_every_query_and_writes_one_file(
    workspace: Path, corpus: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    ran_on: dict[int, list[str]] = {}
    weighed: list[int] = []
    really, weigh = retrieval.run_search, retrieval.read_backend_memory

    def counted(url: str) -> Any:
        opened.append(url)
        return new_backend(url)

    def noted(conn: Connection, search: retrieval.Search, **options: Any) -> retrieval.Answer:
        """Every search really runs, and is said to take a second as a connection's first."""
        first = conn.info.backend_pid not in ran_on
        ran_on.setdefault(conn.info.backend_pid, []).append(search.method.name)
        return replace(really(conn, search, **options), ms=1000.0 if first else 1.0)

    def weighing(conn: Connection) -> Any:
        weighed.append(conn.info.backend_pid)
        return weigh(conn)

    monkeypatch.setattr(retrieval, "new_backend", counted)
    monkeypatch.setattr(retrieval, "run_search", noted)
    monkeypatch.setattr(retrieval, "read_backend_memory", weighing)
    indexes = "SELECT indexrelid::regclass::text FROM pg_index WHERE indrelid = %s::regclass"
    table = (in_schema("listings").as_string(corpus),)
    before = set(corpus.execute(indexes, table).fetchall())

    result = _run("--max-busy-cores", "99")
    assert result.exit_code == 0, result.output

    run = _document(workspace)
    assert run["nothing_matches"] == 1
    assert [query["slug"] for query in run["queries"]] == [
        "anywhere",
        "two-areas",
        "nine-nights",
        "hard-to-find",
    ]
    for query in run["queries"]:
        assert set(query["runs"]) == {method.name for method in METHODS}
        for method in METHODS:
            at = query["runs"][method.name]["100"]
            assert at["warm_ms"] == [1.0, 1.0]
            assert at["cold_ms"] == ([] if method.ordinary else [1000.0])
            assert len(at["connection_bytes"]) == len(at["cold_ms"])
        for method in SWEPT:
            assert set(query["runs"][method.name]) == {"40", "100", "200", "400", "1000"}
        for method in (EXACT, FILTERS_INDEXED):
            assert query["runs"][method.name]["100"]["recall"] == 1.0
    assert [query["either_or"] for query in run["queries"]] == [False, True, False, False]
    assert [query["has_stay"] for query in run["queries"]] == [False, False, True, False]
    assert [query["filtered"] for query in run["queries"]] == [False, True, True, True]
    assert [query["judged_by"] for query in run["queries"]] == ["person", *["claude"] * 3]

    # What the numbers belong to.
    assert run["snapshot"] == {"city": "Synthetic City", "date": "2026-01-01", "listings": LISTINGS}
    assert len(run["builds"]) == 2
    assert run["brindle_commit"] == run["versions"]["Brindle"]["commit"]
    assert run["versions"]["pgvector"]["version"] == run["extensions"]["vector"]
    # Eight dimensions are too few to be moved out of their row.
    assert run["vector_storage"]["outside_rows"] == 0
    assert set(run["extensions"]) == {"brindle", "vector"}
    assert {"embedding_model", "ef_search"} <= set(run["settings"])
    # Named by the command, because a search does not use the index unless it is asked for.
    assert run["settings"]["search_method"] == "brindle_index"
    assert "cores" in run["machine"]
    assert set(run["other_work_cores"]["during_at_least"]) == {
        "cold (round 1)",
        "warm (round 1)",
        "warm (round 2)",
    }
    # Everything it built is gone again.
    assert set(corpus.execute(indexes, table).fetchall()) == before

    # The ordinary indexes are on one connection, and only the methods that say so met them.
    ordinary = {method.name for method in METHODS if method.ordinary}
    (apart,) = [set(names) for names in ran_on.values() if FILTERS_INDEXED.name in names]
    assert apart == ordinary
    assert any(query["runs"][FILTERS_INDEXED.name]["100"]["chosen"] for query in run["queries"])
    # A search is cold once, so each one had a connection of its own, beside three others, and
    # what that connection holds was read before it ran anything else.
    each = 4 * len([method for method in METHODS if not method.ordinary])
    assert len(opened) == 3 + each
    assert len(set(weighed)) == len(weighed) == each
    assert all(set(ran_on[pid][1:]) <= {EXACT.name} for pid in weighed)

    assert "Synthetic City 2026-01-01, 3,000 listings." in result.stdout
    assert "1 more match nothing" in result.stdout


def test_no_listing_and_no_secret_is_printed_or_written(
    workspace: Path, settings: Settings
) -> None:
    result = _run("--max-busy-cores", "99")
    assert result.exit_code == 0, result.output
    written = json.dumps(_document(workspace))
    for text in (result.output, written):
        # Every made-up listing is called "Listing N", and has an Airbnb id of 900,000 or more.
        assert not re.search(r"Listing \d", text)
        assert not re.search(r"(?<![\d.])90[0-2]\d{3}(?![\d.])", text)
        assert settings.database_url not in text
    assert "database_url" not in written


def test_a_busy_machine_stops_it_before_anything_is_timed_or_written(workspace: Path) -> None:
    result = _run("--max-busy-cores", "-1")
    assert result.exit_code == 1
    assert "when the machine is idle" in result.stderr
    assert "reading the plans" not in result.stderr
    assert list((workspace / "eval" / "runs").iterdir()) == []


def test_an_exact_scan_on_several_cores_is_not_taken_for_other_work(
    workspace: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Postgres puts several processes on it on a real table, which would stop every run."""
    declared: list[OwnWork] = []

    class Recorded(LoadWatch):
        @contextmanager
        def during(self, phase: str) -> Iterator[OwnWork]:
            with super().during(phase) as own:
                yield own
            declared.append(own)

    eager = settings.model_copy(update={"database_url": _with(settings, *PARALLEL)})
    monkeypatch.setattr(eval_cli, "get_settings", lambda: eager)
    monkeypatch.setattr(retrieval, "LoadWatch", Recorded)
    result = _run("--max-busy-cores", "99")
    assert result.exit_code == 0, result.output
    exact = [query["runs"][EXACT.name]["100"] for query in _document(workspace)["queries"]]
    assert all(run["workers"] > 0 for run in exact)
    spent = sum(run["workers"] * ms / 1000 for run in exact for ms in run["warm_ms"])
    assert sum(own.extra_core_s for own in declared[1:]) >= spent > 0


def test_labels_for_another_snapshot_stop_it(workspace: Path) -> None:
    path = workspace / "eval" / "labels" / "two-areas.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(body | {"snapshot_date": "2025-06-01"}), encoding="utf-8")
    result = _run()
    assert result.exit_code == 1
    assert "2025-06-01 Synthetic City snapshot" in result.stderr


def test_labels_that_belong_to_no_query_stop_it(workspace: Path) -> None:
    """A renamed query would lose its labels, and its precision with them, unnoticed."""
    labels = workspace / "eval" / "labels"
    (labels / "two-areas.json").rename(labels / "three-areas.json")
    result = _run()
    assert result.exit_code == 1
    assert "three-areas.json belongs to no query" in result.stderr


def test_a_query_nobody_judged_stops_it(workspace: Path) -> None:
    (workspace / "eval" / "labels" / "two-areas.json").unlink()
    result = _run()
    assert result.exit_code == 1
    assert "two-areas matches listings, and eval/labels has none judged" in result.stderr


def test_an_index_over_other_listings_than_were_loaded_stops_it(
    workspace: Path, corpus: Connection
) -> None:
    grow = sql.SQL("UPDATE {} SET listing_count = listing_count + %s").format(
        in_schema("data_snapshot")
    )
    corpus.execute(grow, (1,))
    try:
        result = _run("--max-busy-cores", "99")
    finally:
        corpus.execute(grow, (-1,))
    assert result.exit_code == 1
    assert "the indexes were built over [3000, 3000]" in result.stderr


def test_a_missing_rival_stops_it(conn: Connection, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without its index pgvector is an exact scan, and its line would look perfect."""
    built = retrieval.read_build_records(conn)
    only = {name: record for name, record in built.items() if name == BRINDLE.index}
    monkeypatch.setattr(retrieval, "read_build_records", lambda _conn: only)
    with pytest.raises(MeasurementError, match="there is no listings_embedding_hnsw"):
        retrieval.read_builds(conn)


def test_data_loaded_again_during_the_run_spoils_it(
    workspace: Path, corpus: Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    really = eval_cli.measure_retrieval

    def reloaded(*args: Any, **options: Any) -> Any:
        measured = really(*args, **options)
        corpus.execute(
            sql.SQL("UPDATE {} SET loaded_at = loaded_at + interval '1 second'").format(
                in_schema("data_snapshot")
            )
        )
        return measured

    monkeypatch.setattr(eval_cli, "measure_retrieval", reloaded)
    result = _run("--max-busy-cores", "99")
    assert result.exit_code == 1
    assert "reloaded meanwhile" in result.stderr
    assert list((workspace / "eval" / "runs").iterdir()) == []


def test_an_answer_that_changes_during_the_run_stops_it(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A search timed after the plan was read may not be some other search."""
    really, calls = retrieval.run_search, 0

    def wavering(*args: Any, **options: Any) -> retrieval.Answer:
        nonlocal calls
        calls += 1
        answer = really(*args, **options)
        # Checking the four queries takes fewer calls than this, and timing them more.
        return replace(answer, found=answer.found[1:]) if calls > 150 else answer

    monkeypatch.setattr(retrieval, "run_search", wavering)
    result = _run("--max-busy-cores", "99")
    assert result.exit_code == 1
    assert "gave another answer" in result.stderr


# ------------------------------------------------------------------ each method --


def test_brindle_s_line_is_scouts_search_without_its_check_and_scouts_line_is_with_it(
    corpus: Connection, conn: Connection, retriever: Retriever, settings: Settings
) -> None:
    # One listing in seven says nothing of its longest stay, so few of the forty that a scan
    # returns can take one of 400 nights, and the search comes back short.
    long_stay = Filters(stay_nights=400)
    effort = {"search_method": "brindle_index", "ef_search": 40, "candidate_pool": 40}
    returned = {}
    # Both steered to the index, which a newer Brindle leaves to Postgres on so small a table.
    steered = replace(BRINDLE_CHECKED, settings=BRINDLE.settings)
    with open_pool(_with(settings, *STEERED), max_size=1) as pool:
        for method, checks in ((BRINDLE, False), (BRINDLE_CHECKED, True)):
            scouts = Retriever.from_pool(
                pool,
                TextEncoder(),
                settings=settings.model_copy(update={**effort, "exact_when_short": checks}),
            )
            for filters in (*_filter_sets(corpus), long_stay):
                search = _searches(retriever, _case(retriever, filters))[method.name]
                if method is BRINDLE_CHECKED:
                    search = replace(search, method=steered)
                answer = run_search(conn, search, ef_search=40)
                result = scouts.search(filters, TEXT, limit=10)
                expected = [candidate.source_listing_id for candidate in result.candidates]
                assert answer.listings == expected
                assert answer.fell_back == result.attempt.exact
                returned[method.name] = len(answer.found)
    assert returned[BRINDLE.name] < returned[BRINDLE_CHECKED.name] == 10


def test_the_exact_scan_s_line_is_scouts_search_as_it_runs_by_default(
    corpus: Connection, conn: Connection, retriever: Retriever, settings: Settings
) -> None:
    assert settings.search_method == "every_listing"
    for filters in (*_filter_sets(corpus), Filters(stay_nights=400)):
        search = _searches(retriever, _case(retriever, filters))[EXACT.name]
        found = retriever.search(filters, TEXT, limit=10).candidates
        assert found
        assert run_search(conn, search, ef_search=40).listings == [
            candidate.source_listing_id for candidate in found
        ]


def test_every_method_returns_only_listings_that_meet_the_filters(
    corpus: Connection, conn: Connection, retriever: Retriever
) -> None:
    for filters in _filter_sets(corpus):
        case = _case(retriever, filters)
        everything = retriever.search_exact(filters, TEXT, limit=LISTINGS)
        meets = {listing.source_listing_id for listing in everything}
        for name, search in _searches(retriever, case).items():
            answer = run_search(conn, search, ef_search=100)
            assert answer.found, name
            assert set(answer.listings) <= meets, name
            assert answer.ms > 0


def test_a_search_answered_some_other_way_is_caught_both_ways_round(
    conn: Connection, retriever: Retriever
) -> None:
    """On the plans Postgres really gives: an index method that read the whole table, whose
    perfect recall would be exact search's, and an exact method that was answered by an index."""
    case = _case(retriever, Filters(max_price=150))
    searches = _searches(retriever, case)
    for method in ALONE:
        _, held = check_search(conn, searches[method.name], case, ef_search=100)
        assert held.other_plan is None, method.name
        no_index = {**method.settings, "enable_seqscan": "on", "enable_indexscan": "off"}
        astray = replace(
            searches[method.name],
            method=replace(method, settings={**no_index, "enable_sort": "on"}),
        )
        _, run = check_search(conn, astray, case, ef_search=100)
        assert (run.other_plan, run.chosen, run.recall) == ("read every listing", False, 1.0)

    # Steered, pgvector's index serves a search that few listings pass. Left alone, Postgres
    # reads the table for it, and the run counts that.
    rare = _case(retriever, Filters(max_price=60, min_accommodates=5, min_rating=4.5))
    _, steered = check_search(conn, _searches(retriever, rare)[ITERATIVE.name], rare, ef_search=100)
    assert (steered.other_plan, steered.chosen) == (None, False)

    # With what keeps it off the vector indexes turned round.
    unguarded = replace(searches[EXACT.name], method=replace(EXACT, settings=BRINDLE.settings))
    with pytest.raises(MeasurementError, match="Exact scan used listings_embedding_brindle"):
        check_search(conn, unguarded, case, ef_search=100)


def test_brindle_testing_its_filter_after_the_scan_stops_the_run(
    conn: Connection, retriever: Retriever
) -> None:
    """Left out like a search it did not answer, its loss would be hidden."""
    case = _case(retriever, Filters(max_price=150))
    search = _searches(retriever, case)[BRINDLE.name]
    (query,) = search.queries
    # The same condition, written so that no index can test it.
    written = query.statement.as_string(conn).replace('"price_gbp" <=', '"price_gbp" + 0 <=')
    assert written != query.statement.as_string(conn)
    afterwards = replace(query, statement=sql.Composed([sql.SQL(written)]))  # type: ignore[arg-type]
    with pytest.raises(MeasurementError, match="Brindle tested price_gbp after the scan"):
        check_search(conn, replace(search, queries=(afterwards,)), case, ef_search=100)


def test_scout_s_exact_scan_is_counted_as_the_work_it_is_and_only_when_it_runs(
    settings: Settings, retriever: Retriever
) -> None:
    with new_backend(_with(settings, *PARALLEL)) as eager:
        for filters, short in ((Filters(), False), (Filters(stay_nights=400), True)):
            case = _case(retriever, filters)
            search = _searches(retriever, case)[BRINDLE_CHECKED.name]
            search = replace(search, method=replace(BRINDLE_CHECKED, settings=BRINDLE.settings))
            answer, run = check_search(eager, search, case, ef_search=40)
            assert (answer.fell_back, run.workers > 0) == (short, short)


def test_an_exact_method_that_misses_the_exact_answer_stops_the_run(
    conn: Connection, retriever: Retriever
) -> None:
    case = _case(retriever, Filters(max_price=150))
    moved = replace(case, truth=[case.truth[1], case.truth[0], *case.truth[2:]])
    search = _searches(retriever, case)[EXACT.name]
    with pytest.raises(MeasurementError, match="did not find what exact search ranks first"):
        check_search(conn, search, moved, ef_search=100)


@pytest.mark.parametrize("method", [BRINDLE, AFTERWARDS])
def test_both_indexes_search_as_hard_as_they_are_told_to(
    conn: Connection, retriever: Retriever, method: retrieval.Method
) -> None:
    """At an effort of five no index returns more than five, and that costs it recall."""
    case = _case(retriever, Filters())
    search = _searches(retriever, case)[method.name]
    answer, run = check_search(conn, search, case, ef_search=5)
    assert len(answer.found) == run.returned == 5
    assert run.recall <= 0.5
    assert run.other_plan is None


def test_an_iterative_scan_goes_on_where_filtering_afterwards_stops(
    corpus: Connection, conn: Connection, retriever: Retriever
) -> None:
    """Otherwise the two lines for pgvector are one method under two names."""
    rare = Filters(max_price=60, min_accommodates=5, min_rating=4.5)
    case = _case(retriever, rare)
    searches = _searches(retriever, case)
    afterwards, iterative = (
        run_search(conn, searches[method.name], ef_search=40).found
        for method in (AFTERWARDS, ITERATIVE)
    )
    assert len(afterwards) < len(iterative)


def test_one_method_s_settings_do_not_steer_the_next(
    conn: Connection, retriever: Retriever
) -> None:
    """Inside another transaction as well, which is where the ordinary indexes are."""
    searches = _searches(retriever, _case(retriever, Filters()))
    steering = ("enable_indexscan", "enable_seqscan", "hnsw.iterative_scan", "brindle.ef_search")

    def now() -> list[Any]:
        return [conn.execute("SELECT current_setting(%s)", (name,)).fetchone() for name in steering]

    with conn.transaction():
        before = now()
        for search in searches.values():
            run_search(conn, search, ef_search=77)
            assert now() == before, search.method.name


def test_the_settings_that_make_a_comparison_fair_are_in_force_whatever_the_defaults(
    settings: Settings,
) -> None:
    """pgvector 1.0 turned iterative scans on. A default is not a method, so each one says
    how its scan goes on, and the same code measures both versions."""
    wanted = {
        "jit": "off",
        "plan_cache_mode": "force_custom_plan",
        "brindle.ef_search": "77",
        "hnsw.ef_search": "77",
        "hnsw.iterative_scan": "off",
        "hnsw.max_scan_tuples": "20000",
        "hnsw.scan_mem_multiplier": "1",
    }
    unlike = "hnsw.iterative_scan=strict_order", "hnsw.max_scan_tuples=5", "jit=on"
    with new_backend(_with(settings, *unlike)) as conn:
        for method in METHODS:
            with retrieval._set_for(conn, method, 77):
                for name, value in (wanted | method.settings).items():
                    found = conn.execute("SELECT current_setting(%s)", (name,)).fetchone()
                    assert found == (value,), (method.name, name)
            assert conn.prepare_threshold is None
    goes_on = {method.name: method.settings.get("hnsw.iterative_scan") for method in ALONE}
    assert goes_on == {
        BRINDLE.name: None,
        AFTERWARDS.name: "off",
        ITERATIVE.name: "relaxed_order",
        UNCAPPED.name: "relaxed_order",
    }


def test_a_search_is_timed_over_all_of_its_statements(
    corpus: Connection, conn: Connection, retriever: Retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a clock that moves on by a second each time it is read, so a statement takes one."""
    clock = SimpleNamespace(perf_counter=itertools.count().__next__)
    monkeypatch.setattr(retrieval, "time", clock)
    areas = lookup_ids(corpus, "neighbourhoods")
    three = Filters(neighbourhood_ids=(areas["Northside"], areas["Harbour"], areas["Old Town"]))
    searches = _searches(retriever, _case(retriever, three))
    assert run_search(conn, searches[BRINDLE.name], ef_search=100).ms == 3000
    assert run_search(conn, searches[ITERATIVE.name], ef_search=100).ms == 1000
    # Scout pays for the search that came back short as well as for the exact scan after it.
    short = _searches(retriever, _case(retriever, Filters(stay_nights=400)))[BRINDLE_CHECKED.name]
    steered = replace(short, method=replace(BRINDLE_CHECKED, settings=BRINDLE.settings))
    answer = run_search(conn, steered, ef_search=40)
    assert (answer.fell_back, answer.ms) == (True, 2000)


def test_the_iterative_scan_without_its_cap_goes_on_past_it(
    conn: Connection, retriever: Retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fixture is smaller than the real cap, so this one is lowered."""
    monkeypatch.setattr(retrieval, "SCAN_CAP", 1)
    case = _case(retriever, Filters(max_price=60, min_accommodates=5, min_rating=4.5))
    searches = _searches(retriever, case)
    capped, uncapped = (
        run_search(conn, searches[method.name], ef_search=40).found
        for method in (ITERATIVE, UNCAPPED)
    )
    assert len(capped) < len(uncapped)


def test_the_iterative_scan_without_its_cap_goes_on_past_the_memory_it_is_given(
    settings: Settings, retriever: Retriever
) -> None:
    """It stops at `work_mem` as well as at a number of rows, so raising one is not enough."""
    case = _case(retriever, Filters(max_price=60, min_accommodates=5, min_rating=4.5))
    search = _searches(retriever, case)[UNCAPPED.name]
    frugal = {**UNCAPPED.settings, "hnsw.scan_mem_multiplier": "1"}
    rows_only = replace(search, method=replace(UNCAPPED, settings=frugal))
    with new_backend(_with(settings, "work_mem=64kB")) as conn:
        assert len(run_search(conn, rows_only, ef_search=40).found) < len(
            run_search(conn, search, ef_search=40).found
        )


def test_the_ordinary_indexes_serve_their_own_connection_and_are_gone_afterwards(
    corpus: Connection, settings: Settings, retriever: Retriever
) -> None:
    areas = lookup_ids(corpus, "neighbourhoods")
    case = _case(retriever, Filters(neighbourhood_ids=(areas["Harbour"],), max_price=45))
    searches = _searches(retriever, case)
    count = "SELECT count(*) FROM pg_indexes WHERE schemaname = %s AND tablename = 'listings'"

    def seen(by: Connection) -> int:
        (found,) = by.execute(count, (SCHEMA,)).fetchone() or (0,)
        return int(found)

    before = seen(corpus)
    with new_backend(settings.database_url) as apart:
        with filter_indexes(apart) as size:
            assert size > 0
            assert seen(apart) == before + len(filter_columns())
            assert seen(corpus) == before
            _, run = check_search(apart, searches[FILTERS_INDEXED.name], case, ef_search=100)
            assert (run.chosen, run.recall) == (True, 1.0)
            # The plain exact scan may not use them, even where they are.
            _, plain = check_search(apart, searches[EXACT.name], case, ef_search=100)
            assert (plain.chosen, plain.recall) == (False, 1.0)
            # The vector indexes are still there to be chosen.
            for method in ALONE:
                _, still = check_search(apart, searches[method.name], case, ef_search=100)
                assert still.other_plan is None
        assert seen(apart) == before


def test_building_the_ordinary_indexes_does_not_wait_for_ever(
    corpus: Connection, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer that never commits would hold it, and every writer after it, with no word.

    Here a second statement limit would end the wait, as another error, if this one did not."""
    monkeypatch.setattr(retrieval, "_LOCK_TIMEOUT", "100ms")
    hold = sql.SQL("LOCK TABLE {} IN ROW EXCLUSIVE MODE").format(in_schema("listings"))
    with (
        corpus.transaction(force_rollback=True),
        new_backend(_with(settings, "statement_timeout=2s")) as apart,
    ):
        corpus.execute(hold)
        with pytest.raises(psycopg.errors.LockNotAvailable), filter_indexes(apart):
            pass


def test_ordinary_indexes_that_postgres_ignores_stop_the_run(
    workspace: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It does so without a word, for one, while an old transaction is open elsewhere. Three
    lines of the page would then say what they found of a plain scan."""
    ignoring = settings.model_copy(
        update={"database_url": _with(settings, "enable_bitmapscan=off")}
    )
    monkeypatch.setattr(eval_cli, "get_settings", lambda: ignoring)
    result = _run("--max-busy-cores", "99")
    assert result.exit_code == 1
    assert "used none of the ordinary indexes" in result.stderr
    assert "cold, round" not in result.stderr


def test_where_the_vectors_are_stored_is_read_from_the_table(corpus: Connection) -> None:
    """Two of five are too wide for their row."""
    with corpus.transaction(force_rollback=True):
        corpus.execute("CREATE TEMP TABLE listings (embedding brindle_vector)")
        corpus.execute(
            "INSERT INTO listings SELECT array_fill(random()::real, ARRAY[w])::brindle_vector "
            "FROM unnest(ARRAY[8, 8, 8, 1000, 1000]) w"
        )
        stored = retrieval.read_storage(corpus)
    assert stored["outside_rows"] == 2
    assert stored["outside_bytes"] > 0
    assert stored["attstorage"] in ("e", "x")


def test_the_file_s_labels_are_the_ones_that_were_judged(
    workspace: Path, retriever: Retriever
) -> None:
    """Exact search returns the listings that were judged, so nothing of its first five is
    unjudged, and three of them (ranks 1, 3 and 5) were judged good."""
    assert _run("--max-busy-cores", "99").exit_code == 0
    query = next(q for q in load_eval_set() if q.slug == "anywhere")
    assert len(load_labels(Path("eval/labels"), query, SNAPSHOT).judged) == 10
    exact = _document(workspace)["queries"][0]["runs"][EXACT.name]["100"]
    assert (exact["relevant"], exact["unjudged"]) == (3, 0)
