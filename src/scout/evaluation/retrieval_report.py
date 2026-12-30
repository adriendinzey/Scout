"""What a comparison of search methods says: its figures, and the page that prints them.

The page is printed from the run's document alone, so the two cannot differ. Within a group
the method that found the most comes first, whichever it is, and an interval picks the word
for a difference: the same words whichever way it falls.
"""

from __future__ import annotations

import textwrap
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Final

import numpy as np

from scout.data.index import BRINDLE_INDEX, PGVECTOR_INDEX, format_bytes
from scout.data.measure import MeasurementError, latency_of
from scout.evaluation.retrieval import (
    AFTERWARDS,
    AFTERWARDS_FREE,
    ALONE,
    BRINDLE,
    BRINDLE_FREE,
    EXACT,
    FILTERS_INDEXED,
    FIRST,
    GROUPS,
    ITERATIVE,
    ITERATIVE_FREE,
    METHODS,
    TOP,
    UNCAPPED,
    Run,
    Scored,
)

_RESAMPLES: Final = 10_000
_SEED: Final = 20_261_230
_WIDTH: Final = 100

#: What is compared, like with like: the index by itself against everything else that could
#: have answered, and then the two extensions with Postgres choosing.
_RIVALS: Final[Mapping[str, Sequence[str]]] = {
    BRINDLE.name: [
        ITERATIVE.name,
        UNCAPPED.name,
        AFTERWARDS.name,
        EXACT.name,
        FILTERS_INDEXED.name,
    ],
    BRINDLE_FREE.name: [ITERATIVE_FREE.name, AFTERWARDS_FREE.name],
}

Belongs = Callable[[Scored], bool]
Compare = Callable[[list[Run], list[Run]], "Difference"]

#: How many listings match, which is where the methods should differ. Set before any result.
_BANDS: Final[Mapping[str, Belongs]] = {
    "1-9": lambda query: query.matches < 10,
    "10-99": lambda query: 10 <= query.matches < 100,
    "100-999": lambda query: 100 <= query.matches < 1_000,
    "1,000-9,999": lambda query: 1_000 <= query.matches < 10_000,
    "10,000+": lambda query: query.matches >= 10_000,
    "any of several": lambda query: query.either_or,
}

#: Kinds of query that ask for something no filter holds. In the others every ask is a
#: filter, and whatever meets it is nearly always a fair answer.
_MORE_THAN_FILTERS: Final = {"character", "character_with_filters", "unsupported", "negation"}
_JUDGES: Final[Mapping[str, Belongs]] = {
    "a person": lambda query: query.judged_by == "person",
    "Claude": lambda query: query.judged_by == "claude",
    # Without the queries on which the labels can hardly tell methods apart.
    "Claude, room to differ": lambda query: (
        query.judged_by == "claude"
        and query.relevant >= FIRST
        and not _MORE_THAN_FILTERS.isdisjoint(query.kinds)
    ),
}


# ---------------------------------------------------------------- the figures --


@dataclass(frozen=True, slots=True)
class Difference:
    """Ours less theirs, on average over the same queries, with a 95% interval."""

    mean: float
    low: float
    high: float

    def say(self, less: str, more: str, *, scale: float = 100) -> str:
        """`less` or `more` only when the whole interval is on that side of zero."""
        word = more if self.low > 0 else less if self.high < 0 else "unclear"
        mean, low, high = (f"{value * scale:+.1f}" for value in (self.mean, self.low, self.high))
        return f"{word} {mean} ({low} to {high})"


def paired_difference(ours: Sequence[float], theirs: Sequence[float]) -> Difference:
    """Compare two methods query by query, with a percentile bootstrap over the queries.

    The seed is fixed, so the same scores always give the same interval.
    """
    each = np.subtract(ours, theirs)
    drawn = np.random.default_rng(_SEED).integers(0, len(each), (_RESAMPLES, len(each)))
    low, high = np.percentile(each[drawn].mean(axis=1), [2.5, 97.5])
    return Difference(mean=float(each.mean()), low=float(low), high=float(high))


def precision(run: Run) -> tuple[float, float]:
    """The share of the first five judged good answers: with those nobody judged counted as
    bad ones, and as good ones.

    Out of five however few came back, because an empty place helps nobody.
    """
    return run.relevant / FIRST, (run.relevant + run.unjudged) / FIRST


def precision_difference(ours: Sequence[Run], theirs: Sequence[Run]) -> Difference:
    """As wide as the interval gets, whatever the listings nobody judged turn out to be.

    Wider than it need be where both returned the same one, so this can miss a difference
    that is there. It cannot find one that is not.
    """
    (low, high), (their_low, their_high) = (
        [*zip(*map(precision, runs), strict=True)] for runs in (ours, theirs)
    )
    worst, best = paired_difference(low, their_high), paired_difference(high, their_low)
    return Difference((worst.mean + best.mean) / 2, worst.low, best.high)


def summarize_run(scored: Sequence[Scored], *, ef_search: int) -> dict[str, Any]:
    """Every figure the page prints, over the queries each vector index answered itself.

    Raises:
        MeasurementError: if there is none.
    """
    names = [method.name for method in METHODS]
    fair = _answered(scored, ef_search)
    if not fair:
        raise MeasurementError("no query was answered by every index, so nothing can be compared")

    def runs(name: str, queries: Sequence[Scored] = fair) -> list[Run]:
        return [query.runs[name][ef_search] for query in queries]

    def grouped(groups: Mapping[str, Belongs]) -> dict[str, list[Scored]]:
        inside = {label: [*filter(belongs, fair)] for label, belongs in groups.items()}
        return {label: queries for label, queries in inside.items() if queries}

    def against(compare: Compare, queries: Sequence[Scored] = fair) -> dict[str, Any]:
        return {
            ours: {
                theirs: asdict(compare(runs(ours, queries), runs(theirs, queries)))
                for theirs in rivals
            }
            for ours, rivals in _RIVALS.items()
        }

    def by(value: Callable[[Run], float]) -> Compare:
        return lambda ours, theirs: paired_difference([*map(value, ours)], [*map(value, theirs)])

    methods = {name: _row(runs(name), fair) for name in names}
    swept = {effort: _answered(scored, effort) for effort in sorted(fair[0].runs[BRINDLE.name])}
    return {
        "queries": len(fair),
        "left_out": len(scored) - len(fair),
        "answered_otherwise": Counter(
            method.name
            for query in scored
            for method in ALONE
            if query.runs[method.name][ef_search].other_plan is not None
        ),
        "either_or": sum(query.either_or for query in fair),
        "has_stay": sum(query.has_stay for query in fair),
        "groups": {
            title: sorted(
                (method.name for method in group),
                key=lambda name: (-methods[name]["recall"], methods[name]["warm"]["p50"]),
            )
            for title, group in GROUPS.items()
        },
        "methods": methods,
        "against": {
            "recall": against(by(lambda run: run.recall)),
            "warm_ms": against(by(lambda run: float(np.median(run.warm_ms)))),
        },
        "by_matches": {
            label: {
                "queries": len(queries),
                "methods": {name: _figures(runs(name, queries)) for name in names},
            }
            for label, queries in grouped(_BANDS).items()
        },
        "by_effort": {
            str(effort): {
                "queries": len(queries),
                "methods": {
                    method.name: _figures([query.runs[method.name][effort] for query in queries])
                    for method in ALONE
                    if queries and effort in fair[0].runs[method.name]
                },
            }
            for effort, queries in swept.items()
        },
        "precision": {
            label: {
                "queries": len(queries),
                "most_possible": _mean(min(FIRST, query.relevant) / FIRST for query in queries),
                "methods": {
                    name: {
                        "low": _mean(precision(run)[0] for run in runs(name, queries)),
                        "high": _mean(precision(run)[1] for run in runs(name, queries)),
                        "unjudged": sum(run.unjudged for run in runs(name, queries)),
                    }
                    for name in names
                },
                "against": against(precision_difference, queries),
            }
            for label, queries in grouped(_JUDGES).items()
        },
    }


def _answered(scored: Sequence[Scored], effort: int) -> list[Scored]:
    """The queries every vector index answered itself. One it did not is left out of every
    row, because rows over different queries do not compare."""
    return [
        query
        for query in scored
        if all(
            query.runs[method.name][effort].other_plan is None
            for method in ALONE
            if effort in query.runs[method.name]
        )
    ]


def _mean(values: Iterable[float]) -> float:
    return float(np.mean([*values]))


def _figures(runs: Sequence[Run]) -> dict[str, Any]:
    return {
        "recall": _mean(run.recall for run in runs),
        "warm": asdict(latency_of([ms for run in runs for ms in run.warm_ms])),
    }


def _row(runs: Sequence[Run], queries: Sequence[Scored]) -> dict[str, Any]:
    cold = [ms for run in runs for ms in run.cold_ms]
    held = [size for run in runs for size in run.connection_bytes]
    return {
        **_figures(runs),
        "cold": asdict(latency_of(cold)) if cold else None,
        # Fewer than asked for, though more match.
        "short": sum(r.returned < min(TOP, q.matches) for r, q in zip(runs, queries, strict=True)),
        "chosen": sum(run.chosen for run in runs),
        "workers": max(run.workers for run in runs),
        "connection_bytes": int(np.median(held)) if held else None,
    }


# ------------------------------------------------------------------- the page --

Row = str | Sequence[str]


def _table(rows: Iterable[Row]) -> Iterator[str]:
    """Names on the left and figures on the right, each column as wide as it needs.

    A row that is only a title takes no part in the widths.
    """
    rows = [*rows]
    cells = [row for row in rows if not isinstance(row, str)]
    first, *widths = (max(map(len, column)) for column in zip(*cells, strict=True))
    for row in rows:
        if isinstance(row, str):
            yield row
        else:
            figures = (cell.rjust(width) for cell, width in zip(row[1:], widths, strict=True))
            yield "  ".join([row[0].ljust(first), *figures]).rstrip()


def _titled(
    groups: Mapping[str, Iterable[str]],
    cells: Callable[[str, str], Iterable[str]],
    *,
    after: str = "",
) -> Iterator[Row]:
    """A row for each name, under its group's title. ``cells`` is given the title and the name."""
    for title, names in groups.items():
        yield title + after
        yield from ([f"  {name}", *cells(title, name)] for name in names)


def report(run: dict[str, Any]) -> Iterator[str]:
    """The run as a page of text, a line at a time."""
    summary, snapshot = run["summary"], run["snapshot"]
    groups, bands, efforts = summary["groups"], summary["by_matches"], summary["by_effort"]
    judges, against = summary["precision"], summary["against"]
    ours, theirs = run["builds"][BRINDLE_INDEX], run["builds"][PGVECTOR_INDEX]
    yield (
        f"{snapshot['city']} {snapshot['date']}, {snapshot['listings']:,} listings. "
        f"Brindle {ours['extension_version']} ({run['brindle_commit'][:8]}), "
        f"pgvector {theirs['extension_version']}, both at ef_search {run['ef_search']}."
    )
    yield (
        f"{summary['queries']} filtered searches, each for its {TOP} nearest listings. "
        f"{run['nothing_matches']} more match nothing."
    )

    def headline(_title: str, name: str) -> Iterator[str]:
        row = summary["methods"][name]
        yield f"{row['recall']:.1%}"
        yield str(row["short"])
        for ms in (row["warm"], row["cold"]):
            yield from (f"{ms[at]:.1f}" if ms else "-" for at in ("p50", "p95"))
        yield format_bytes(row["connection_bytes"]) if row["connection_bytes"] else "-"
        yield str(row["chosen"])

    def found_and_took(columns: Mapping[str, Any], name: str) -> Iterator[str]:
        for at in (column["methods"].get(name) for column in columns.values()):
            yield f"{at['recall']:.0%} {at['warm']['p50']:6.1f}" if at else "-"

    def score(_title: str, name: str) -> Iterator[str]:
        for scores in (group["methods"][name] for group in judges.values()):
            low, high = f"{scores['low']:.1%}", f"{scores['high']:.1%}"
            yield f"{low} to {high}" if scores["unjudged"] else low

    def counts(columns: Mapping[str, Any]) -> list[str]:
        return ["  queries", *(str(column["queries"]) for column in columns.values())]

    possible = [f"{group['most_possible']:.1%}" for group in judges.values()]
    tables: list[tuple[str, list[Row]]] = [
        (
            "",
            [
                [
                    "",
                    "found of",
                    "came back",
                    "warm, ms",
                    "",
                    "cold, ms",
                    "",
                    "memory per",
                    "index",
                ],
                ["", f"true {TOP}", "short", "p50", "p95", "p50", "p95", "connection", "chosen"],
                *_titled(groups, headline),
            ],
        ),
        (
            "The difference, query by query, with a 95% interval. "
            "Unclear: the interval holds zero.",
            [
                ["", "finds, in points", "takes, warm, in ms"],
                *_titled(
                    _RIVALS,
                    lambda name, rival: (
                        Difference(**against["recall"][name][rival]).say("less", "more"),
                        Difference(**against["warm_ms"][name][rival]).say(
                            "faster", "slower", scale=1
                        ),
                    ),
                    after=" against",
                ),
            ],
        ),
        (
            f"By how many listings match: found of the true {TOP}, and warm p50 in ms",
            [
                ["", *bands],
                counts(bands),
                *_titled(groups, lambda _, name: found_and_took(bands, name)),
            ],
        ),
        (
            "By search effort (ef_search): the same two figures",
            [
                ["", *efforts],
                counts(efforts),
                *_titled(
                    dict([*groups.items()][:1]),
                    lambda _, name: found_and_took(efforts, name),
                ),
            ],
        ),
        (
            f"Good answers among the first {FIRST} (precision@{FIRST}), by who judged them. "
            "A range: some were never judged",
            [
                ["", *judges],
                counts(judges),
                ["  the most any method could score", *possible],
                *_titled(groups, score),
                *_titled(
                    _RIVALS,
                    lambda name, rival: (
                        Difference(**group["against"][name][rival]).say("worse", "better")
                        for group in judges.values()
                    ),
                    after=" against, in points",
                ),
            ],
        ),
    ]
    for title, rows in tables:
        yield ""
        if title:
            yield title
        yield from _table(rows)
    yield ""
    yield "Before quoting any of this"
    for note in _notes(run):
        yield from textwrap.wrap(note, _WIDTH, initial_indent="- ", subsequent_indent="  ")


def _notes(run: dict[str, Any]) -> list[str]:
    """What a reader has to know to read the figures right, whichever method it speaks for."""
    summary, cap, ordinary = run["summary"], run["fanout_cap"], run["ordinary_indexes"]
    ours, theirs = run["builds"][BRINDLE_INDEX], run["builds"][PGVECTOR_INDEX]
    rows_scanned = int(run["server"]["hnsw.max_scan_tuples"])
    refused = ", ".join(f"{name} {n}" for name, n in summary["answered_otherwise"].items())
    left_out = (
        f"Left out of every row: {summary['left_out']} of the searches. Even when steered to it, "
        f"Postgres did not answer them from the index, for {refused}. The run's file says which."
    )
    return [
        *([left_out] if summary["left_out"] else []),
        "A search that fewer than ten listings match is scored on those. Came back short: it "
        "returned fewer than ten though more match. Index chosen: searches Postgres answers from "
        "an index when nothing steers it. To measure a vector index by itself it was steered "
        "there for the rest, which it would have answered some other way.",
        f"{summary['either_or']} searches ask for any of several areas or kinds. Brindle gets a "
        f"statement for each, as Scout sends them, up to {cap}. That is up to {cap} times the "
        "effort, and its time counts them all. pgvector gets one with a list, as somebody using "
        "it would write.",
        f"{summary['has_stay']} give a length of stay. The longest stay a listing takes is in no "
        "index, so Brindle and pgvector both test it on the rows they have found.",
        f"pgvector's iterative scan stops after {rows_scanned:,} rows, its default. The line "
        "without a cap has the most rows and memory that pgvector accepts.",
        f"The filters indexed: {ordinary['number']} ordinary indexes, one for each column in "
        f"Brindle's, {format_bytes(ordinary['size_bytes'])} together. They were built for this run "
        "in a transaction that was rolled back, so a new connection never has them, and there is "
        "no cold figure.",
        "The vectors are stored in Brindle's type. An exact scan compares them as they are, but "
        "pgvector converts each one it returns or compares outside its index. That slows it under "
        "any plan, where it may compare thousands.",
        "Scout's line is for a search of ten, the agent's default. Fixed mode asks for twenty, so "
        "it falls short, and pays for the exact scan, more often. That scan is Scout's own and not "
        "Brindle's, and would help pgvector too.",
        f"An exact scan used up to {1 + summary['methods'][EXACT.name]['workers']} "
        "processes at once, and a search of a vector index one.",
        "Cold is the first search on a new connection, to a server with the data already in "
        "memory. The methods took turns, so none had the processor's caches to itself.",
        f"Brindle's index took {ours['build_seconds']:.0f} s to build and "
        f"{format_bytes(ours['size_bytes'])}, with {ours['key_columns']} columns. pgvector's took "
        f"{theirs['build_seconds']:.0f} s and {format_bytes(theirs['size_bytes'])}, with one. Both "
        "had the same settings, and both were held to one core, though pgvector can use several.",
        "One city, one snapshot, one machine, and queries that Claude wrote. No person has checked "
        "the labels Claude made. Ten queries judged by a person are too few for a reliable "
        "interval.",
    ]
