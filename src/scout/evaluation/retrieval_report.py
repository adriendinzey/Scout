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
    ALONE,
    BRINDLE,
    BRINDLE_CHECKED,
    BRINDLE_FREE,
    EXACT,
    FILTERS_INDEXED,
    FIRST,
    ITERATIVE,
    ITERATIVE_FREE,
    METHODS,
    SCAN_CAP,
    TOP,
    UNCAPPED,
    Method,
    Run,
    Scored,
)

_RESAMPLES: Final = 10_000
_SEED: Final = 20_261_230
_WIDTH: Final = 100

#: The headline's groups, by what the page calls them.
_GROUPS: Final[Mapping[str, tuple[Method, ...]]] = {
    "Each vector index by itself": ALONE,
    "No vector index": (EXACT, FILTERS_INDEXED),
    "Postgres choosing, with the filters indexed as well (pgvector's times run long: it converts "
    "each vector it compares)": (BRINDLE_FREE, ITERATIVE_FREE),
    "Scout set to search with Brindle's index, for a search of ten": (BRINDLE_CHECKED,),
}

#: What Brindle is compared with: everything else that could have answered.
_RIVALS: Final = (ITERATIVE, UNCAPPED, AFTERWARDS, EXACT, FILTERS_INDEXED)
#: The one the verdict is about, named before any result (`docs/EVALUATION.md` § 3). It is
#: what pgvector offers for a filtered search, at its own defaults.
_MAIN_RIVAL: Final = ITERATIVE

Belongs = Callable[[Scored], bool]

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
#: filter, and every listing a method returns meets those (`docs/EVALUATION.md` § 2).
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
    """Ours less theirs over the same queries: the average, its 95% interval, and on how
    many queries ours was the higher or the lower."""

    mean: float
    low: float
    high: float
    higher: int
    lower: int

    def say(self, less: str, more: str, *, scale: float = 1, places: int = 1) -> str:
        """`less` or `more` only when the whole interval is on that side of zero."""
        word = more if self.low > 0 else less if self.high < 0 else "unclear"
        mean, low, high = (
            f"{value * scale:+.{places}f}" for value in (self.mean, self.low, self.high)
        )
        return f"{word} {mean} ({low} to {high})"


def paired_difference(ours: Sequence[float], theirs: Sequence[float]) -> Difference:
    """Compare two methods query by query, with a percentile bootstrap over the queries.

    The seed is fixed, so the same scores always give the same interval.
    """
    each = np.subtract(ours, theirs)
    drawn = np.random.default_rng(_SEED).integers(0, len(each), (_RESAMPLES, len(each)))
    low, high = np.percentile(each[drawn].mean(axis=1), [2.5, 97.5])
    return Difference(
        mean=float(each.mean()),
        low=float(low),
        high=float(high),
        higher=int((each > 0).sum()),
        lower=int((each < 0).sum()),
    )


def verdict(found: Difference, *times: Difference) -> str:
    """The main comparison in a word. One side wins only if it is clearly better on something
    and clearly worse on nothing. More found is better, and less time is."""
    better = found.low > 0 or any(time.high < 0 for time in times)
    worse = found.high < 0 or any(time.low > 0 for time in times)
    if better and worse:
        return "a trade-off"
    return "Brindle wins" if better else "pgvector wins" if worse else "unclear"


def precision(run: Run) -> tuple[float, float]:
    """The share of the first five judged good answers: with those nobody judged counted as
    bad ones, and as good ones.

    Out of five however few came back, because an empty place helps nobody.
    """
    return run.relevant / FIRST, (run.relevant + run.unjudged) / FIRST


#: What a pair of methods is compared on, for one query.
_COMPARED: Final[Mapping[str, Callable[[Run], float]]] = {
    "recall": lambda run: run.recall,
    "warm_ms": lambda run: float(np.median(run.warm_ms)),
    "cold_ms": lambda run: float(np.median(run.cold_ms)),
}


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

    def against(ours: Method, theirs: Method, measures: Iterable[str]) -> dict[str, Any]:
        return {
            measure: asdict(
                paired_difference(
                    *([*map(_COMPARED[measure], runs(method.name))] for method in (ours, theirs))
                )
            )
            for measure in measures
            # The ordinary indexes have no cold figure.
            if measure != "cold_ms" or not (ours.ordinary or theirs.ordinary)
        }

    methods = {name: _row(runs(name), fair) for name in names}
    swept = {effort: _answered(scored, effort) for effort in sorted(fair[0].runs[BRINDLE.name])}
    return {
        "queries": len(fair),
        "filtered": sum(query.filtered for query in fair),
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
            for title, group in _GROUPS.items()
        },
        "methods": methods,
        "brindle_against": {rival.name: against(BRINDLE, rival, _COMPARED) for rival in _RIVALS},
        # Not on time, which holds conversions that only pgvector has to make.
        "any_plan": against(BRINDLE_FREE, ITERATIVE_FREE, ["recall"]),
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


def _headline(summary: Mapping[str, Any]) -> Iterator[Row]:
    yield ["", "found of", "came back", "warm, ms", "", "cold, ms", "", "memory of", "index used"]
    yield ["", f"true {TOP}", "short", "p50", "p95", "p50", "p95", "connection", "unsteered"]
    for title, names in summary["groups"].items():
        yield title
        for name in names:
            row = summary["methods"][name]
            times = [
                f"{ms[at]:.1f}" if ms else "-"
                for ms in (row["warm"], row["cold"])
                for at in ("p50", "p95")
            ]
            held = format_bytes(row["connection_bytes"]) if row["connection_bytes"] else "-"
            yield [
                f"  {name}",
                f"{row['recall']:.1%}",
                str(row["short"]),
                *times,
                held,
                str(row["chosen"]) if name != EXACT.name else "-",
            ]


def _differences(summary: Mapping[str, Any]) -> Iterator[Row]:
    """Two lines for each rival: the average with its interval, and a count of queries."""
    count = summary["queries"]
    yield ["", "Brindle finds,", "Brindle takes, warm,", "Brindle takes, cold,"]
    yield ["", "points on average", "ms on average", "ms on average"]

    def rows(name: str, found: Mapping[str, Any]) -> Iterator[Row]:
        recall = Difference(**found["recall"])
        average = [f"  {name}", recall.say("less", "more", scale=100)]
        queries = ["", f"more on {recall.higher}, less on {recall.lower}"]
        for key, places in (("warm_ms", 1), ("cold_ms", 0)):
            time = Difference(**found[key]) if key in found else None
            average.append(time.say("faster", "slower", places=places) if time else "-")
            queries.append(f"faster on {time.lower} of {count}" if time else "")
        yield from (average, queries)

    for name, found in summary["brindle_against"].items():
        yield from rows(name, found)
    yield "With Postgres choosing for both (no word on time, for the reason above)"
    yield from rows(ITERATIVE_FREE.name, summary["any_plan"])


def _split(columns: Mapping[str, Any], names: Iterable[str]) -> Iterator[Row]:
    """Recall and warm p50, with a column for each set of queries. No time where Postgres
    chooses, because those hold conversions that only pgvector has to make."""
    untimed = {BRINDLE_FREE.name, ITERATIVE_FREE.name}
    yield ["", *columns]
    yield ["  queries", *(str(column["queries"]) for column in columns.values())]
    for name in names:
        figures = [column["methods"][name] for column in columns.values()]
        times = ["-" if name in untimed else f"{f['warm']['p50']:.1f}" for f in figures]
        yield [
            f"  {name}",
            *(f"{f['recall']:.0%} {ms:>6}" for f, ms in zip(figures, times, strict=True)),
        ]


def _judged(judges: Mapping[str, Any], names: Iterable[str]) -> Iterator[Row]:
    yield ["", *judges]
    yield ["  queries", *(str(group["queries"]) for group in judges.values())]
    most = (f"{group['most_possible']:.1%}" for group in judges.values())
    yield ["  the most any method could score", *most]
    for name in names:
        scores = [group["methods"][name] for group in judges.values()]
        yield [
            f"  {name}",
            *(
                f"{at['low']:.1%}" + (f" to {at['high']:.1%}" if at["unjudged"] else "")
                for at in scores
            ),
        ]


def report(run: dict[str, Any]) -> Iterator[str]:
    """The run as a page of text, a line at a time."""
    summary, snapshot = run["summary"], run["snapshot"]
    named = " and ".join(
        f"{name} {at['version']} ({at['commit'][:8]}, {at['date']})"
        for name, at in run["versions"].items()
    )
    compared = [*summary["brindle_against"].values(), summary["any_plan"]]
    order = [name for names in summary["groups"].values() for name in names]
    alone, *_ = summary["groups"].values()
    yield (
        f"{snapshot['city']} {snapshot['date']}, {snapshot['listings']:,} listings. "
        f"{summary['queries']} searches for the ten nearest, {summary['filtered']} of them "
        f"filtered. {run['nothing_matches']} more match nothing."
    )
    yield f"{named}, both at ef_search {run['ef_search']}. Scout {run['scout_commit'][:14]}."
    yield (
        "Brindle is the author's own project. At 95%, at least one interval in twenty would look "
        f"clear by chance alone, and this page has {sum(map(len, compared))}."
    )
    main = summary["brindle_against"][_MAIN_RIVAL.name]
    yield (
        f"The main comparison, named before any run, is with {_MAIN_RIVAL.name}, on what is found "
        "and on warm and cold time."
    )
    yield f"Its result: {verdict(*(Difference(**main[measure]) for measure in _COMPARED))}."
    tables = {
        "": _headline(summary),
        "Brindle against each of the others. Unclear: the 95% interval holds zero.": (
            _differences(summary)
        ),
        f"By how many listings match, warm only: found of the true {TOP}, and p50 in ms": (
            _split(summary["by_matches"], order)
        ),
        "By search effort (ef_search), warm only: the same two figures": (
            _split(summary["by_effort"], [name for name in alone if name != UNCAPPED.name])
        ),
        f"Good answers among the first {FIRST} (precision@{FIRST}), by who judged them. A range: "
        "some were never judged": _judged(
            summary["precision"], [*alone, EXACT.name, BRINDLE_CHECKED.name]
        ),
    }
    for title, rows in tables.items():
        yield ""
        if title:
            yield title
        yield from _table(rows)
    yield ""
    yield "Before quoting any of this"
    for note in _notes(run):
        yield from textwrap.wrap(note, _WIDTH, initial_indent="- ", subsequent_indent="  ")


def _notes(run: dict[str, Any]) -> Iterator[str]:
    """What a reader has to know to read the figures right, whichever method it speaks for."""
    summary, cap, ordinary = run["summary"], run["fanout_cap"], run["ordinary_indexes"]
    ours, theirs = run["builds"][BRINDLE_INDEX], run["builds"][PGVECTOR_INDEX]
    if summary["left_out"]:
        refused = ", ".join(f"{name} {n}" for name, n in summary["answered_otherwise"].items())
        yield (
            f"Left out of every row: {summary['left_out']} of the searches. Even when steered to "
            f"it, Postgres did not answer them from the index, for {refused}."
        )
    yield (
        "Found of the true ten: recall@10 against an exact scan. A search that fewer than ten "
        "listings match is scored on those. Came back short: returned fewer than ten though more "
        "match."
    )
    yield (
        "Index used, unsteered: how many searches Postgres answers from an index when left alone. "
        "To measure an index by itself it was steered there for the rest. More is not better. "
        "Before 0.4.0 Brindle prices a search without looking at ef_search or at how few listings "
        "match, so Postgres takes it nearly every time."
    )
    yield (
        f"{summary['either_or']} searches ask for any of several areas or kinds. Brindle gets a "
        f"statement for each, as Scout sends them to its index: up to {cap}, so up to {cap} times "
        "the effort, all of it timed. pgvector gets one with a list, as somebody using it would "
        "write."
    )
    yield (
        f"{summary['has_stay']} give a length of stay, which is in no index and is tested on what "
        "a scan returns. Brindle, and pgvector filtering afterwards, can fall short for it. An "
        "iterative scan goes on until ten pass."
    )
    yield _storage(run["vector_storage"], run["snapshot"]["listings"])
    yield (
        f"pgvector's iterative scan stops after {SCAN_CAP:,} rows, its default. With no cap it has "
        "the most rows and memory it accepts."
    )
    yield (
        f"The filters indexed: {ordinary['number']} ordinary indexes on the columns in Brindle's, "
        f"{format_bytes(ordinary['size_bytes'])} together, built for this run and rolled back. No "
        "new connection has them, so they have no cold figure."
    )
    yield (
        "Scout searches with the exact scan. Set to search with Brindle's index, it runs one only "
        "after a short search, which would help pgvector too. The agent asks for ten. Fixed mode "
        "asks for twenty, and so would pay for that scan more often."
    )
    yield (
        f"Each search was timed {run['rounds']['warm']} times warm and {run['rounds']['cold']} "
        "cold. Cold is the first on a new connection, to a server with the data in memory. An "
        f"exact scan used up to {1 + summary['methods'][EXACT.name]['workers']} processes at once, "
        "and a search of a vector index one."
    )
    yield (
        f"Brindle's index took {ours['build_seconds']:.0f} s to build and "
        f"{format_bytes(ours['size_bytes'])}, with {ours['key_columns']} columns. pgvector's took "
        f"{theirs['build_seconds']:.0f} s and {format_bytes(theirs['size_bytes'])}, with one. "
        "Both were held to one core. Each was built once, and another build of either could find "
        "slightly different listings."
    )
    yield (
        "One city, one snapshot, one machine, and queries that Claude wrote. No person has checked "
        "the labels Claude made."
    )


def _storage(vectors: Mapping[str, Any], listings: int) -> str:
    """What the exact scans pay to read a vector, which neither vector index does."""
    if not vectors["outside_rows"]:
        return "The vectors are stored in their rows, where an exact scan reads them fastest."
    return (
        f"{vectors['outside_rows']:,} of the {listings:,} vectors are stored outside their rows, "
        f"in {format_bytes(vectors['outside_bytes'])} beside a table of "
        f"{format_bytes(vectors['table_bytes'])}, and an exact scan fetches each one it compares "
        "from there. In their rows it would be faster. That favours both vector indexes, which "
        "hold copies of their own."
    )
