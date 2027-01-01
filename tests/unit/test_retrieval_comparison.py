"""The scoring behind the comparison of search methods, worked out by hand.

The project's own index is one of the methods, so what is tested besides the arithmetic
is that nothing in it knows which one: a list that came back short pays for it whoever
returned it, a plan is held to its method's claim both ways round, and the page says the
same of two methods when their results are swapped.
"""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scout.data.index import BRINDLE_INDEX, PGVECTOR_INDEX
from scout.data.measure import MeasurementError
from scout.evaluation.cli import _scout_commit
from scout.evaluation.labels import QueryLabels
from scout.evaluation.queries import EvalQuery
from scout.evaluation.retrieval import (
    AFTERWARDS,
    BRINDLE,
    BRINDLE_DATES,
    BRINDLE_FREE,
    EF_SWEEP,
    EXACT,
    FILTERS_INDEXED,
    ITERATIVE,
    ITERATIVE_FREE,
    METHODS,
    PGVECTOR_RELEASES,
    SWEPT,
    TRUTH_DEPTH,
    UNCAPPED,
    Answer,
    Case,
    Found,
    Method,
    Run,
    Scored,
    compose,
    judged,
    late_filters,
    other_plan,
    read_versions,
    recall,
    turns,
)
from scout.evaluation.retrieval_report import (
    Difference,
    paired_difference,
    precision,
    report,
    summarize_run,
    verdict,
)
from scout.retrieval.filters import Filters

# ------------------------------------------------------------------- recall --

#: Twelve listings, 1 to 12, each a little farther away than the last.
TWELVE = [Found(listing, listing / 100) for listing in range(1, 13)]


@pytest.mark.parametrize(
    ("returned", "expected"),
    [
        ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 1.0),
        ([10, 9, 8, 7, 6, 5, 4, 3, 2, 1], 1.0),
        # Two of the true ten missed, and what came instead is right only for the eleventh.
        ([1, 2, 3, 4, 5, 6, 7, 8, 11, 12], 0.8),
        # Short: nothing false in it, and it still found only four of ten.
        ([1, 2, 3, 4], 0.4),
        ([1, 1, 1, 1, 2, 2], 0.2),
        ([], 0.0),
        # Past the tenth it does not count.
        ([20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 1, 2], 0.0),
    ],
)
def test_recall_is_the_share_of_the_true_ten_that_came_back(
    returned: list[int], expected: float
) -> None:
    assert recall(returned, TWELVE) == pytest.approx(expected)


def test_when_fewer_than_ten_match_recall_is_over_those() -> None:
    assert recall([1, 2, 3], TWELVE[:3]) == 1.0
    assert recall([3, 1], TWELVE[:3]) == pytest.approx(2 / 3)
    assert recall([], TWELVE[:3]) == 0.0


def test_listings_level_with_the_tenth_share_the_places_that_are_left() -> None:
    """Nine closer ones, then 10, 11 and 12 at one distance: any of the three is a tenth."""
    level = [*TWELVE[:9], *(Found(listing, 0.5) for listing in (10, 11, 12))]
    nine = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert recall([*nine, 10], level) == recall([*nine, 12], level) == 1.0
    # There is one such place, so two of them do not make up for a closer one that was missed.
    assert recall([*nine[:8], 11, 12], level) == 0.9
    assert recall(nine, level) == 0.9


@pytest.mark.parametrize(("apart", "expected"), [(5e-7, 1.0), (5e-6, 0.9)])
def test_level_means_the_same_at_single_precision(apart: float, expected: float) -> None:
    """Two extensions round in the seventh digit, and one of them computed this ranking."""
    nearly = [*TWELVE[:9], Found(10, 0.5), Found(11, 0.5 + apart)]
    assert recall([1, 2, 3, 4, 5, 6, 7, 8, 9, 11], nearly) == expected


def test_recall_of_nothing_is_refused_rather_than_given_a_number() -> None:
    with pytest.raises(ValueError, match="no listing matches"):
        recall([1], [])


@pytest.mark.parametrize(("last", "allowed"), [(0.5, False), (0.5 + 5e-7, False), (0.6, True)])
def test_a_truth_that_stops_among_the_listings_level_with_the_tenth_is_refused(
    last: float, allowed: bool
) -> None:
    """Were there one more, an index that returned it would be charged a miss for it."""
    read = [*TWELVE[:9], *(Found(listing, 0.5) for listing in range(10, TRUTH_DEPTH))]
    query = EvalQuery(slug="q", text="q", kinds=("character",), semantic_query="q")

    def case(truth: list[Found]) -> Case:
        return Case(query, Filters(), [1.0], len(truth), truth, labels(set(), set()))

    if allowed:
        case([*read, Found(TRUTH_DEPTH, last)])
    else:
        with pytest.raises(MeasurementError, match="which ten are the true ones is not known"):
            case([*read, Found(TRUTH_DEPTH, last)])
    # One fewer than was asked for is every listing that matches, so none was missed.
    case(read)


# ---------------------------------------------------------------- precision --


def labels(relevant: set[int], not_relevant: set[int]) -> QueryLabels:
    made = QueryLabels(slug="q", text="q", city="c", snapshot_date=date(2026, 1, 1))
    for listing in relevant | not_relevant:
        made = made.judge(
            listing, relevant=listing in relevant, by="claude", at=datetime(2026, 1, 1, tzinfo=UTC)
        )
    return made


def run(
    *,
    recall: float = 1.0,
    ms: float = 1.0,
    cold: float | None = None,
    returned: int = 10,
    relevant: int = 5,
    unjudged: int = 0,
    other_plan: str | None = None,
) -> Run:
    return Run(
        returned=returned,
        recall=recall,
        relevant=relevant,
        unjudged=unjudged,
        other_plan=other_plan,
        chosen=True,
        workers=0,
        warm_ms=[ms, ms * 3, ms * 2],
        cold_ms=[ms * 10 if cold is None else cold],
        connection_bytes=[4 * 1024 * 1024],
    )


def test_only_the_first_five_are_judged_and_the_unjudged_are_counted_apart() -> None:
    known = labels(relevant={1, 2, 6}, not_relevant={3})
    assert judged([1, 3, 4, 2, 5, 6], known) == (2, 2)
    assert judged([1, 3], known) == (1, 0)
    assert judged([], known) == (0, 0)


def test_precision_is_out_of_five_and_an_unjudged_listing_is_not_a_bad_one() -> None:
    assert precision(run(relevant=2, unjudged=1)) == (0.4, pytest.approx(0.6))
    assert precision(run(relevant=2, unjudged=0)) == (0.4, 0.4)
    # Three came back, and all three were good: two places were left empty.
    assert precision(run(returned=3, relevant=3)) == (0.6, 0.6)


# -------------------------------------------------------------- differences --


def test_a_difference_on_every_query_is_said_and_one_that_varies_is_not() -> None:
    always = paired_difference([0.9, 0.8, 0.7], [0.4, 0.3, 0.2])
    assert (always.mean, always.low, always.high) == pytest.approx((0.5, 0.5, 0.5))
    assert always.say("less", "more", scale=100) == "more +50.0 (+50.0 to +50.0)"
    # Two queries, better on one by a full point: drawn with replacement, one time in four
    # both draws are the query with no difference, so the interval reaches zero.
    half = paired_difference([1.0, 0.5], [0.0, 0.5])
    assert (half.mean, half.low, half.high) == (0.5, 0.0, 1.0)
    assert half.say("less", "more").startswith("unclear +0.5")


def test_the_interval_holds_ninety_five_in_a_hundred() -> None:
    """One query of ten differs, by a full point. The times it is drawn in ten follow the
    binomial with p = 0.1: at most twice in 93.0% of samples, and at most three in 98.7%.
    So the 97.5th percentile is three in ten, where the 90th would be two."""
    one_in_ten = paired_difference([1.0, *[0.5] * 9], [0.0, *[0.5] * 9])
    assert (one_in_ten.low, one_in_ten.high) == pytest.approx((0.0, 0.3))
    turned = paired_difference([0.0, *[0.5] * 9], [1.0, *[0.5] * 9])
    assert (turned.low, turned.high) == pytest.approx((-0.3, 0.0))


def test_an_average_comes_with_the_number_of_queries_behind_it() -> None:
    """One slow query can carry an average the other way from most of them."""
    difference = paired_difference([1.0, 1.0, 1.0, 2.0, 99.0], [3.0, 3.0, 3.0, 2.0, 9.0])
    assert difference.mean == pytest.approx(16.8)
    assert (difference.higher, difference.lower) == (1, 3)


@pytest.mark.parametrize(
    ("low", "high", "word"),
    [(0.1, 0.3, "more"), (-0.3, -0.1, "less"), (0.0, 0.3, "unclear"), (-0.3, 0.0, "unclear")],
)
def test_a_side_is_taken_only_when_the_interval_leaves_out_zero(
    low: float, high: float, word: str
) -> None:
    difference = Difference((low + high) / 2, low, high, higher=1, lower=1)
    assert difference.say("less", "more").split()[0] == word


def test_swapping_two_methods_turns_their_difference_round_and_nothing_else() -> None:
    ours, theirs = [0.9, 0.2, 0.5, 0.7], [0.3, 0.4, 0.5, 0.1]
    one, other = paired_difference(ours, theirs), paired_difference(theirs, ours)
    assert (one.mean, one.low, one.high) == pytest.approx((-other.mean, -other.high, -other.low))
    assert (one.higher, one.lower) == (other.lower, other.higher) == (2, 1)
    assert paired_difference(ours, theirs) == one


# -------------------------------------------------------------------- plans --


def scan(index: str, **details: Any) -> dict[str, Any]:
    return {
        "Node Type": "Limit",
        "Plans": [{"Node Type": "Index Scan", "Index Name": index, **details}],
    }


READ_IT_ALL = {"Node Type": "Sort", "Plans": [{"Node Type": "Seq Scan", "Filter": "(rating > 4)"}]}
ORDERED = {"Order By": ["(embedding <=> '[1]')"]}


@pytest.mark.parametrize(
    ("method", "mine", "rival"),
    [(BRINDLE, BRINDLE_INDEX, PGVECTOR_INDEX), (ITERATIVE, PGVECTOR_INDEX, BRINDLE_INDEX)],
)
def test_an_index_is_credited_only_with_an_order_that_came_from_it(
    method: Method, mine: str, rival: str
) -> None:
    assert other_plan(method, scan(mine, **ORDERED)) is None
    assert other_plan(method, READ_IT_ALL) == "read every listing"
    assert other_plan(method, scan(rival, **ORDERED)) == f"used {rival}"
    # Rows fetched through it and sorted afterwards are an exact scan's.
    assert other_plan(method, scan(mine)) == f"used {mine}"


@pytest.mark.parametrize("method", [EXACT, FILTERS_INDEXED])
@pytest.mark.parametrize("index", [BRINDLE_INDEX, PGVECTOR_INDEX])
def test_an_exact_method_may_not_be_answered_by_a_vector_index(method: Method, index: str) -> None:
    assert other_plan(method, READ_IT_ALL) is None
    assert other_plan(method, scan("listings_price_gbp_idx")) is None
    assert other_plan(method, scan(index, **ORDERED)) == f"used {index}"


def late(filter_after: str, asked: Filters | None = None, index: str = BRINDLE_INDEX) -> list[str]:
    searches = compose(asked or Filters(), [1.0], indexed_amenities={}, fanout_cap=1)
    (query,) = searches[BRINDLE.name].queries
    return late_filters(query, scan(index, **ORDERED, Filter=filter_after))


def test_brindle_is_held_to_testing_the_filter_in_the_index() -> None:
    """Afterwards it would return the same kind of rows, under a name that says otherwise."""
    assert late("((price_gbp <= '90'::real) AND (beds >= 2))") == ["beds", "price_gbp"]
    # It cannot do it for the longest stay, and Scout's own statement says so.
    assert late("((maximum_nights < 9) IS NOT TRUE)", Filters(stay_nights=9)) == []
    # Nor does it owe anything for the condition that says a listing has a vector.
    assert late("(embedding IS NOT NULL)") == []
    areas = "(neighbourhood_id = ANY ('{1,2}'::integer[]))"
    assert late(areas, Filters(neighbourhood_ids=(1, 2))) == ["neighbourhood_id"]
    # pgvector never claimed to.
    assert late("(price_gbp <= '90'::real)", index=PGVECTOR_INDEX) == []


def test_an_answer_is_the_same_when_it_is_as_long_and_as_near() -> None:
    """Which of two listings at one distance comes tenth is chance, under a parallel scan."""
    answer = Answer([Found(1, 0.1), Found(2, 0.2)], ms=1.0)
    assert answer.same_as(Answer([Found(1, 0.1), Found(3, 0.2)], ms=9.0))
    assert not answer.same_as(Answer([Found(1, 0.1), Found(3, 0.3)], ms=1.0))
    assert not answer.same_as(Answer([Found(1, 0.1)], ms=1.0))
    assert not Answer([], ms=1.0).same_as(answer)


def test_every_method_is_asked_the_same() -> None:
    """The same conditions with the same values, for as many listings, in the same columns."""
    filters = Filters(neighbourhood_ids=(4, 7), max_price=90, min_rating=4.7, stay_nights=9)
    searches = compose(filters, [0.6, 0.8], indexed_amenities={}, fanout_cap=4)
    asked = {}
    for name, search in searches.items():
        values = [value for query in search.queries for value in query.params]
        assert values.count([0.6, 0.8]) == 2 * len(search.queries)
        assert {query.params[-1] for query in search.queries} == {10}
        areas = [v for v in values if v in (4, 7)] or next(v for v in values if v == [4, 7])
        asked[name] = (areas, {v for v in values if isinstance(v, float)}, 9 in values)
    assert set(map(repr, asked.values())) == {repr(asked[BRINDLE.name])}
    assert len(searches[BRINDLE.name].queries) == 2
    assert {len(searches[m.name].queries) for m in (AFTERWARDS, ITERATIVE, EXACT)} == {1}


def test_methods_take_turns_and_none_always_follows_the_same_one() -> None:
    points = [(name, 100) for name in "abcd"]
    order = list(turns(np.random.default_rng(1), 40, points))
    assert sorted(order) == sorted((at, *point) for at in range(40) for point in points)
    # One query's methods run together, so that the machine is the same for all of them.
    each = [order[start : start + 4] for start in range(0, 160, 4)]
    assert all(len({at for at, _, _ in query}) == 1 for query in each)
    before_a = {
        query[place - 1][1] for query in each for place in range(1, 4) if query[place][1] == "a"
    }
    assert before_a == {"b", "c", "d"}
    assert {query[0][1] for query in each} == set("abcd")


# ----------------------------------------------------- the figures and the page --


def scored(slug: str = "q", *, matches: int = 500, **runs: Run) -> Scored:
    """One query, on which each method did as given, and the rest perfectly."""
    given = {method.name: runs.get(key, run()) for key, method in NAMED.items()}
    return Scored(
        slug=slug,
        kinds=("character",),
        matches=matches,
        judged_by="claude",
        relevant=6,
        either_or=False,
        has_stay=False,
        filtered=matches < 10_000,
        runs={
            method.name: {
                effort: replace(given.get(method.name, run()))
                for effort in (EF_SWEEP if method in SWEPT else (100,))
            }
            for method in METHODS
        },
    )


NAMED = {
    "brindle": BRINDLE,
    "iterative": ITERATIVE,
    "afterwards": AFTERWARDS,
    "uncapped": UNCAPPED,
}


OUTSIDE = {"outside_rows": 5_000, "outside_bytes": 2**21, "table_bytes": 2**20}


def document(queries: list[Scored], outside: dict[str, Any] = OUTSIDE) -> dict[str, Any]:
    build = {
        "build_seconds": 60.0,
        "size_bytes": 1024 * 1024,
        "key_columns": 1,
    }
    return {
        "snapshot": {"city": "Testville", "date": "2026-01-01", "listings": 6_000},
        "versions": {
            "Brindle": {"version": "1.2.3", "commit": "0123456789abcdef", "date": "2026-02-03"},
            "pgvector": {"version": "4.5.6", "commit": "fedcba9876543210", "date": "2026-04-05"},
        },
        "vector_storage": outside,
        "builds": {BRINDLE_INDEX: build, PGVECTOR_INDEX: build},
        "ordinary_indexes": {"number": 29, "size_bytes": 1024},
        "scout_commit": "89abcdef01234567",
        "ef_search": 100,
        "fanout_cap": 4,
        "rounds": {"cold": 2, "warm": 5},
        "nothing_matches": 4,
        "summary": summarize_run(queries, ef_search=100),
    }


def page(queries: list[Scored], **changed: Any) -> list[str]:
    return list(report(document(queries, **changed)))


def words(lines: list[str]) -> str:
    """The page as one line, so that a sentence can be looked for wherever it was wrapped."""
    return " ".join(" ".join(line.removeprefix("- ") for line in lines).split())


def test_a_list_that_came_back_short_is_counted_and_loses_recall_whoever_returned_it() -> None:
    short = run(returned=4, recall=0.4)
    for name in NAMED:
        summary = summarize_run([scored(matches=50, **{name: short})], ef_search=100)
        row = summary["methods"][NAMED[name].name]
        assert (row["short"], row["recall"]) == (1, 0.4)
    # Four listings match, and four came back: there was nothing more to return.
    everything = summarize_run([scored(matches=4, brindle=run(returned=4))], ef_search=100)
    assert everything["methods"][BRINDLE.name]["short"] == 0


@pytest.mark.parametrize("name", list(NAMED))
def test_a_query_one_index_did_not_answer_is_in_nobodys_figures_and_is_counted(name: str) -> None:
    kept = scored("kept", **{name: run(recall=0.5)})
    dropped = scored("dropped", **{name: run(other_plan="read every listing")})
    summary = summarize_run([kept, dropped], ef_search=100)
    assert (summary["queries"], summary["left_out"]) == (1, 1)
    assert summary["methods"][NAMED[name].name]["recall"] == 0.5
    printed = words(page([kept, dropped]))
    assert "Left out of every row: 1 of the searches" in printed
    assert f"from the index, for {NAMED[name].name} 1." in printed
    with pytest.raises(MeasurementError, match="nothing can be compared"):
        summarize_run([dropped], ef_search=100)


def test_queries_are_split_by_how_many_listings_match() -> None:
    queries = [
        scored(str(matches), matches=matches, brindle=run(recall=matches / 100_000))
        for matches in (9, 10, 99, 100, 10_000)
    ]
    bands = summarize_run(queries, ef_search=100)["by_matches"]
    assert {label: band["queries"] for label, band in bands.items()} == {
        "1-9": 1,
        "10-99": 2,
        "100-999": 1,
        "10,000+": 1,
    }
    assert bands["10-99"]["methods"][BRINDLE.name]["recall"] == pytest.approx(0.000545)


def test_labels_by_a_person_and_by_claude_are_never_averaged_together() -> None:
    mine = replace(scored("mine", brindle=run(relevant=5)), judged_by="person")
    claudes = scored("claudes", brindle=run(relevant=1))
    filters_only = replace(claudes, kinds=("amenities",))
    few_good = replace(claudes, relevant=2)
    judges = summarize_run([mine, claudes, filters_only, few_good], ef_search=100)["precision"]
    scores = {label: group["methods"][BRINDLE.name]["low"] for label, group in judges.items()}
    assert scores == pytest.approx({"a person": 1.0, "Claude": 0.2, "Claude, room to differ": 0.2})
    assert {label: group["queries"] for label, group in judges.items()} == {
        "a person": 1,
        "Claude": 3,
        "Claude, room to differ": 1,
    }
    # Two good answers exist for one of the three, so nobody could have scored full marks.
    assert judges["Claude"]["most_possible"] == pytest.approx((1 + 1 + 0.4) / 3)


GOOD = {"recall": 0.9, "ms": 2.0, "relevant": 4}
POOR = {"recall": 0.4, "ms": 7.0, "relevant": 2}


def differences(lines: list[str]) -> tuple[int, int]:
    """Where the table of differences starts and ends."""
    start = next(n for n, line in enumerate(lines) if "Brindle finds," in line)
    return start, lines.index("", start)


def rows(lines: list[str], name: str) -> list[list[str]]:
    """The cells of each line that is about a method, not those that compare Brindle with it."""
    start, end = differences(lines)
    about = [line for line in (*lines[:start], *lines[end:]) if line.startswith(f"  {name}  ")]
    found = [line.split(name, 1)[1] for line in about]
    return [re.split(r"\s{2,}", line.strip()) for line in found]


def three(brindle: dict[str, Any], iterative: dict[str, Any]) -> list[str]:
    return page([scored(str(n), brindle=run(**brindle), iterative=run(**iterative)) for n in "abc"])


def test_warm_and_cold_times_are_under_their_own_headings() -> None:
    """Timed at 2, 6 and 4 ms warm and 20 cold. Nothing on the page would show the two
    changed over."""
    lines = three(GOOD, POOR)
    heads = next(line for line in lines if "warm, ms" in line)
    assert heads.index("warm, ms") < heads.index("cold, ms")
    found, short, *times, held, chosen = rows(lines, BRINDLE.name)[0]
    assert (found, short, held, chosen) == ("90.0%", "0", "4.0 MiB", "3")
    assert times == ["4.0", "6.0", "20.0", "20.0"]


def test_the_page_says_of_one_index_what_it_would_say_of_the_other() -> None:
    """Swap what the two did, and their rows swap, the better one still comes first, and
    each word turns into its opposite. No figure and no sentence depends on whose it is."""
    ahead, behind = three(GOOD, POOR), three(POOR, GOOD)
    # In the headline, by matches, by effort, and in precision.
    assert rows(ahead, BRINDLE.name) == rows(behind, ITERATIVE.name)
    assert rows(ahead, ITERATIVE.name) == rows(behind, BRINDLE.name)
    assert len(rows(ahead, BRINDLE.name)) == 4
    for lines, winner, loser in (
        (ahead, BRINDLE.name, ITERATIVE.name),
        (behind, ITERATIVE.name, BRINDLE.name),
    ):
        start, end = differences(lines)
        kept = [line[2:] for line in (*lines[:start], *lines[end:])]
        first = [n for n, line in enumerate(kept) if line.startswith(f"{winner}  ")]
        second = [n for n, line in enumerate(kept) if line.startswith(f"{loser}  ")]
        assert all(one < two for one, two in zip(first, second, strict=True))

    # 2 ms is timed at 2, 6 and 4, and 7 ms at 7, 21 and 14: medians 10 ms apart. The cold
    # ones are 20 ms and 70 ms.
    def compared(lines: list[str]) -> list[str]:
        """The two lines on the iterative scan in the table of differences."""
        at = next(n for n in range(*differences(lines)) if f"  {ITERATIVE.name}  " in lines[n])
        return [" | ".join(re.split(r"\s{2,}", line.strip())) for line in lines[at : at + 2]]

    assert compared(ahead) == [
        f"{ITERATIVE.name} | more +50.0 (+50.0 to +50.0) | faster -10.0 (-10.0 to -10.0) "
        "| faster -50 (-50 to -50)",
        "more on 3, less on 0 | faster on 3 of 3 | faster on 3 of 3",
    ]
    assert compared(behind) == [
        f"{ITERATIVE.name} | less -50.0 (-50.0 to -50.0) | slower +10.0 (+10.0 to +10.0) "
        "| slower +50 (+50 to +50)",
        "more on 0, less on 3 | faster on 0 of 3 | faster on 0 of 3",
    ]
    notes = "Before quoting any of this"
    assert ahead[ahead.index(notes) :] == behind[behind.index(notes) :]


def test_the_page_gives_a_range_when_some_listings_were_never_judged() -> None:
    lines = page([scored(brindle=run(relevant=2, unjudged=1), iterative=run(relevant=2))])
    assert rows(lines, BRINDLE.name)[-1][0] == "40.0% to 60.0%"
    assert rows(lines, ITERATIVE.name)[-1][0] == "40.0%"


def test_the_page_opens_with_what_was_measured_and_whose_it_is() -> None:
    lines = page([scored("filtered"), scored("not", matches=10_000)])
    assert lines[:5] == [
        "Testville 2026-01-01, 6,000 listings. 2 searches for the ten nearest, 1 of them "
        "filtered. 4 more match nothing.",
        "Brindle 1.2.3 (01234567, 2026-02-03) and pgvector 4.5.6 (fedcba98, 2026-04-05), "
        "both at ef_search 100. Scout 89abcdef012345.",
        # Three figures against each of four rivals, two against the one with no cold time,
        # and one where Postgres chooses.
        "Brindle is the author's own project. At 95%, at least one interval in twenty would look "
        "clear by chance alone, and this page has 15.",
        "The main comparison, named before any run, is with pgvector, iterative scan, on what is "
        "found and on warm and cold time.",
        "Its result: unclear.",
    ]


MORE, LESS, SAME = (
    Difference(mean=at, low=at - 1, high=at + 1, higher=1, lower=1) for at in (5, -5, 0)
)


@pytest.mark.parametrize(
    ("found", "warm", "cold", "says"),
    [
        (MORE, LESS, LESS, "Brindle wins"),
        (MORE, SAME, SAME, "Brindle wins"),
        (SAME, LESS, SAME, "Brindle wins"),
        (LESS, MORE, MORE, "pgvector wins"),
        (LESS, SAME, SAME, "pgvector wins"),
        (SAME, SAME, MORE, "pgvector wins"),
        (MORE, MORE, SAME, "a trade-off"),
        (SAME, LESS, MORE, "a trade-off"),
        (LESS, LESS, SAME, "a trade-off"),
        (SAME, SAME, SAME, "unclear"),
    ],
)
def test_a_side_wins_only_when_it_is_clearly_worse_on_nothing(
    found: Difference, warm: Difference, cold: Difference, says: str
) -> None:
    assert verdict(found, warm, cold) == says


def test_the_verdict_on_the_page_is_about_the_iterative_scan() -> None:
    """Whatever Brindle did against filtering afterwards, which is the easier rival."""
    level = [scored(str(n), afterwards=run(**POOR)) for n in "abc"]
    assert "Its result: unclear." in page(level)
    assert "Its result: Brindle wins." in three(GOOD, POOR)
    assert "Its result: pgvector wins." in three(POOR, GOOD)
    slow_start = GOOD | {"cold": 500.0}
    assert "Its result: a trade-off." in three(slow_start, POOR)


def test_no_time_is_given_beside_another_where_only_pgvector_converts() -> None:
    lines = page([scored()])
    title = next(line for line in lines if line.startswith("Postgres choosing"))
    assert "pgvector's times run long: it converts each vector it compares" in title
    for name in (BRINDLE_FREE.name, ITERATIVE_FREE.name):
        assert rows(lines, name)[1] == ["100%", "-"]
    assert "-" not in rows(lines, BRINDLE.name)[1]


def test_the_page_says_which_of_the_methods_scout_searches_with() -> None:
    text = words(page([scored()]))
    assert "Scout set to search with Brindle's index, for a search of ten" in text
    assert "What Scout runs" not in text
    assert "Scout searches with the exact scan." in text


def test_the_page_does_not_let_index_used_pass_for_a_merit() -> None:
    assert "More is not better." in words(page([scored()]))


def test_the_page_says_when_the_table_slows_an_exact_scan() -> None:
    inside = {"outside_rows": 0, "outside_bytes": 0, "table_bytes": 2**20}
    outside = words(page([scored()]))
    assert "5,000 of the 6,000 vectors are stored outside their rows, in 2.0 MiB" in outside
    assert "That favours both vector indexes" in outside
    assert "stored in their rows" in words(page([scored()], outside=inside))


def test_each_version_is_named_by_its_commit_and_its_date() -> None:
    def named(brindle: str, commit: str, vector: str) -> dict[str, dict[str, str]]:
        return read_versions(
            {"brindle_commit": commit, "extensions": {"brindle": brindle, "vector": vector}}
        )

    pinned = "025b1315f40a1384695d81ff846bfc8c104c5aea"
    assert named("0.0.1", pinned, "0.8.0") == {
        "Brindle": {"version": "0.0.1", "commit": pinned, "date": "2026-09-17"},
        "pgvector": {
            "version": "0.8.0",
            "commit": "2627c5ff775ae6d7aef0c430121ccf857842d2f2",
            "date": "2024-10-30",
        },
    }
    newer = named("0.5.0", "bc83d275351216d86b55a592ac7d4806a51871b4", "1.0.0")
    assert [at["date"] for at in newer.values()] == ["2026-12-28", "2026-12-08"]
    # One nobody has looked up says so, and is not given another's date.
    assert named("9.9", "f" * 40, "9.9")["pgvector"]["date"] == "not recorded"


def test_the_pinned_versions_have_a_commit_and_a_date() -> None:
    """The page would say "not recorded" of the very versions this repository installs."""
    dockerfile = Path("docker/Dockerfile").read_text(encoding="utf-8")
    pins = dict(re.findall(r"^ARG (\w+)=(\S+)$", dockerfile, re.MULTILINE))
    assert pins["BRINDLE_REF"] in BRINDLE_DATES
    assert pins["PGVECTOR_REF"].removeprefix("v") in PGVECTOR_RELEASES


def test_the_run_says_which_commit_it_was_made_with() -> None:
    """Or that there is none to say, never one that the code differs from."""
    assert re.fullmatch(r"[0-9a-f]{40}|not committed|not recorded", _scout_commit())
