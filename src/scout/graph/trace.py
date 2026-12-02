"""A finished run, rendered two ways: a trace to read, and a JSON shape to rely on.

The trace is a first-class output, not debug logging. It answers, at a glance,
what was parsed, what could not be expressed, what was searched, how many rows
came back, and how long it all took -- and it says so whenever a result is
weaker than it looks: a condition applied after the scan, a capped fan-out,
listings excluded for a missing value.

The JSON is a **stable public shape**, not a dump of the state. The bug-report
template asks for it and the evaluation harness will read it, so it changes only
with :data:`SCHEMA_VERSION`, and ``docs/ARCHITECTURE.md`` documents it. It
names lookups rather than carrying their ids, and it leaves out each listing's
coordinates, which are an offset area rather than an address and have no place
in a pasted bug report. The template has reporters remove each candidate's
``name``, ``id`` and ``source_listing_id`` too (``docs/DATA.md`` § 4). The privacy
audit holds the candidate keys to an allowlist, so a candidate field added here
fails until it is classified: safe to post, or added to the template's
commands. The audit holds the top-level keys to an allowlist the same way, so
a new one, such as an answer that quotes titles, fails until it is classified
too.

Both are pure functions of a :class:`~scout.graph.state.RunResult`, so neither
needs a database or a model to test.
"""

from __future__ import annotations

import dataclasses
import textwrap
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from scout import __version__
from scout.graph.parse import Grounding
from scout.graph.state import RunResult
from scout.retrieval.filters import Filters
from scout.retrieval.search import Attempt, BranchRun, Candidate

#: Bumped whenever a key is removed, renamed, or changes meaning. Adding a key
#: is not a breaking change and does not bump it.
SCHEMA_VERSION: Final = 1

#: Candidates printed under the trace. ``--json`` carries every one.
SHOWN_CANDIDATES: Final = 10

#: Where the trace wraps. A long filter list or unsupported ask continues
#: under its label rather than running off a terminal.
WIDTH: Final = 100

#: Dropped from each candidate in the JSON. Inside Airbnb offsets coordinates so
#: a listing cannot be pinpointed; Scout uses them only as an area, never shows
#: them as an address, and a bug report is no place for them.
OMITTED_CANDIDATE_FIELDS: Final = frozenset({"latitude", "longitude"})

_LABEL_WIDTH: Final = 13
_PRICE_FIELDS: Final = frozenset({"min_price", "max_price"})


@dataclass(frozen=True, slots=True)
class _IdField:
    #: The key a filter set's names go under, as Parse's response spells it.
    names_key: str
    #: The key one disjunction branch's value goes under.
    branch_key: str


# A filter set carries lookup ids; everything shown to a person or a script
# carries names. Keyed by the Filters field holding the ids.
_ID_FIELDS: Final[Mapping[str, _IdField]] = {
    "neighbourhood_ids": _IdField("neighbourhoods", "neighbourhood"),
    "room_type_ids": _IdField("room_types", "room_type"),
    "property_type_ids": _IdField("property_types", "property_type"),
}


@dataclass(frozen=True)
class LookupNames:
    """Lookup ids back to the names the vocabulary gave them.

    Every id a filter carries came from :class:`~scout.graph.parse.Grounding`
    in the first place, so the grounding inverted is the whole map.
    """

    by_field: Mapping[str, Mapping[int, str]]

    @classmethod
    def from_grounding(cls, grounding: Grounding) -> LookupNames:
        return cls(
            by_field={
                id_field: {
                    lookup_id: name for name, lookup_id in grounding.lookup(spec.names_key).items()
                }
                for id_field, spec in _ID_FIELDS.items()
            }
        )

    def name(self, id_field: str, lookup_id: int) -> str:
        """The name for ``lookup_id``, or a placeholder that says it has none.

        An id outside the vocabulary means a filter was built from something
        other than a grounded parse. The trace still renders -- the search it
        describes already ran -- but it shows the gap instead of hiding it.
        """
        name = self.by_field.get(id_field, {}).get(lookup_id)
        return name if name is not None else f"<unknown id {lookup_id}>"

    def names(self, id_field: str, ids: Iterable[int]) -> list[str]:
        return [self.name(id_field, lookup_id) for lookup_id in ids]


# --- The human trace ---------------------------------------------------------


def render_trace(run: RunResult, names: LookupNames, *, startup_ms: float | None = None) -> str:
    """The run as a person reads it: what was asked, done, found, and spent.

    ``startup_ms`` is what the process spent before the run could start --
    loading the embedding model, opening the pool. It is reported apart from the
    run's own time, because a one-shot command pays it every time and a
    long-lived process pays it once, and folding it in would make neither
    figure true.
    """
    parsed = run.parsed
    lines = [
        *_labelled("Query:", run.query),
        *_labelled("Parsed:", describe_filters(parsed.filters, names)),
        *_labelled("Semantic:", parsed.semantic_query),
    ]
    for position, item in enumerate(parsed.unsupported_constraints):
        label = "Unsupported:" if position == 0 else ""
        lines += _labelled(label, f'"{item.constraint}" ({item.reason})')
    for position, rejected in enumerate(parsed.attempts[:-1], start=1):
        lines += _labelled(
            "Parse:", f"answer {position} was rejected and retried: {rejected.error}"
        )
    for number, attempt in enumerate(run.attempts, start=1):
        lines += _render_attempt(number, attempt, parsed.filters, names)
    lines += _render_results(run.candidates, run.attempts)
    lines += ["", _render_totals(run)]
    if startup_ms is not None:
        lines.append(
            f"Startup {_duration(startup_ms)} before that: the embedding model and the "
            f"connection pool, loaded once per process."
        )
    return "\n".join(_printable(line) for line in lines)


def describe_filters(filters: Filters, names: LookupNames) -> str:
    """Every constrained field, in the model's field order, named rather than numbered."""
    parts: list[str] = []
    for field in Filters.model_fields:
        value = getattr(filters, field)
        if value is None or value == ():
            continue
        if field in _ID_FIELDS:
            parts.append(f"{_ID_FIELDS[field].names_key}=[{', '.join(names.names(field, value))}]")
        elif field == "amenities":
            parts.append(f"amenities=[{', '.join(value)}]")
        elif field == "near":
            parts.append(
                f"near={value.latitude:.4f},{value.longitude:.4f} "
                f"within {_number(value.radius_km)} km"
            )
        else:
            parts.append(f"{field}={_scalar(field, value)}")
    return ", ".join(parts) if parts else "nothing constrained: every listing is a candidate"


def _render_attempt(
    number: int, attempt: Attempt, parsed: Filters, names: LookupNames
) -> list[str]:
    branches = len(attempt.branches)
    summary = (
        f"{_plural(branches, 'branch', 'branches')}, {_plural(attempt.rows, 'row')}, "
        f"{_duration(attempt.latency_ms)} (embedding {_duration(attempt.embed_ms)}"
        f"{'; cold: the first search on this connection' if attempt.cold else ''})"
    )
    lines = _labelled(f"Attempt {number}:", summary)
    if attempt.filters != parsed:
        lines += _labelled("", f"searched {describe_filters(attempt.filters, names)}")
    if branches > 1:
        for branch_run in attempt.branches:
            lines += _labelled(
                "",
                f"  {_describe_branch(branch_run, names)}: {_plural(branch_run.rows, 'row')} "
                f"in {_duration(branch_run.latency_ms)}",
            )
    if attempt.fanout_capped:
        lines += _labelled(
            "",
            f"fan-out capped: {attempt.requested_branches} branches were needed, so one "
            f"statement ran with the alternatives checked after the scan",
        )
    if attempt.post_filter_columns:
        lines += _labelled(
            "",
            f"checked after the scan: {', '.join(attempt.post_filter_columns)}. Only the "
            f"{attempt.ef_search} closest listings were checked, so a short result does "
            f"not mean fewer listings match",
        )
    if attempt.null_excluding_columns:
        lines += _labelled(
            "", f"excludes listings with no {', '.join(attempt.null_excluding_columns)}"
        )
    return lines


def _describe_branch(branch_run: BranchRun, names: LookupNames) -> str:
    return ", ".join(
        f"{_ID_FIELDS[field].branch_key}={names.name(field, lookup_id)}"
        for field, lookup_id in branch_run.branch.items()
    )


# The rank and distance columns; a listing's name starts after them, and its
# details line up under the name.
_RANK_WIDTH: Final = 4
_DISTANCE_WIDTH: Final = 6
_NAME_COLUMN: Final = _RANK_WIDTH + 2 + _DISTANCE_WIDTH + 2
_NO_BREAK: Final = "\u00a0"


def _render_results(candidates: Sequence[Candidate], attempts: Sequence[Attempt]) -> list[str]:
    last = attempts[-1] if attempts else None
    if not candidates:
        caveat = ""
        if last is not None and last.post_filtered:
            caveat = (
                ". Some conditions were checked after the scan, so listings meeting "
                "them may still exist beyond the closest ones searched"
            )
        # "Returned", not "matched": even a fully pushed-down filter can leave
        # the traversal a few matches short, so zero rows is not proof of none.
        return _labelled("Results:", f"the search returned no listings{caveat}")

    summary = f"{_plural(len(candidates), 'listing')}, closest first."
    if last is not None and len(candidates) >= last.limit:
        # A full pool is the search's ceiling, not a count of what matches.
        summary += f" {last.limit} is the most one search returns, so more may match."
    if len(candidates) > SHOWN_CANDIDATES:
        summary += f" Showing {SHOWN_CANDIDATES}; --json has all."
    lines = [*_labelled("Results:", summary), ""]
    for rank, candidate in enumerate(candidates[:SHOWN_CANDIDATES], start=1):
        lines += _render_candidate(rank, candidate)
    return lines


def _render_candidate(rank: int, candidate: Candidate) -> list[str]:
    """Two lines: rank, distance and name, then the fields a filter can test."""
    head = f"{rank:>{_RANK_WIDTH}}  {candidate.distance:>{_DISTANCE_WIDTH}.3f}  "
    details = [
        "no price" if candidate.price_gbp is None else f"£{candidate.price_gbp:,.0f}/night",
        f"sleeps {candidate.accommodates}",
    ]
    if candidate.bedrooms is not None:
        details.append(_plural(candidate.bedrooms, "bedroom"))
    reviews = _plural(candidate.number_of_reviews, "review")
    if candidate.rating is not None:
        details.append(f"{candidate.rating:.2f} from {reviews}")
    elif candidate.number_of_reviews:
        details.append(f"unrated, {reviews}")
    else:
        details.append("no reviews")
    details += [candidate.room_type, candidate.neighbourhood]
    # Wrapped between details, never inside one: a no-break space holds
    # "Richmond upon Thames" together, and goes back to a space once wrapped.
    wrapped = textwrap.wrap(
        " · ".join(detail.replace(" ", _NO_BREAK) for detail in details),
        width=WIDTH,
        initial_indent=" " * _NAME_COLUMN,
        subsequent_indent=" " * _NAME_COLUMN,
    )
    return [
        head + _fit(candidate.name, WIDTH - _NAME_COLUMN),
        *(line.replace(_NO_BREAK, " ") for line in wrapped),
    ]


def _render_totals(run: RunResult) -> str:
    calls = run.usage.call_count
    search_ms = sum(attempt.latency_ms for attempt in run.attempts)
    usage = run.usage.total_usage
    tokens = f"{usage.input_tokens:,} input + {usage.output_tokens:,} output tokens"
    if usage.cache_read_tokens:
        tokens += f" ({usage.cache_read_tokens:,} read from cache)"
    return (
        f"Took {_duration(run.elapsed_ms)}: parse {_duration(run.parse_ms)} in "
        f"{_plural(calls, 'call')}, search {_duration(search_ms)}. "
        f"{tokens}, ${run.usage.total_cost_usd:.4f}"
    )


# --- Formatting helpers ------------------------------------------------------


def _labelled(label: str, text: str) -> list[str]:
    """``text`` after a fixed-width label, wrapped to WIDTH and indented under it."""
    return textwrap.wrap(
        text,
        width=WIDTH,
        initial_indent=f"{label:<{_LABEL_WIDTH}}",
        subsequent_indent=" " * _LABEL_WIDTH,
        break_on_hyphens=False,
    ) or [label.rstrip()]


# Bidirectional overrides, embeddings and isolates. They are format characters,
# not controls, but they reorder how the rest of the line is drawn -- enough to
# show a listing beside a price it does not have.
_BIDI_CONTROLS: Final = frozenset(
    chr(code) for code in (*range(0x202A, 0x202F), *range(0x2066, 0x206A))
)


def _printable(text: str) -> str:
    """``text`` without control characters or bidirectional overrides.

    Listing names are written by hosts and unsupported asks are quoted by the
    model. An escape sequence in either would be acted on by the terminal --
    retitling it, clearing the screen -- rather than shown.
    """
    return "".join(
        char for char in text if unicodedata.category(char) != "Cc" and char not in _BIDI_CONTROLS
    )


def _scalar(field: str, value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"£{_number(value)}" if field in _PRICE_FIELDS else _number(value)
    return str(value)


def _number(value: float) -> str:
    """A float as written: 150 rather than 150.0, 4.7 rather than 4.7000000000000002."""
    return format(value, ".15g")


def _duration(ms: float) -> str:
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    return f"{count:,} {singular if count == 1 else (plural or singular + 's')}"


def _fit(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


# --- The JSON shape ----------------------------------------------------------


def run_to_json(run: RunResult, names: LookupNames) -> dict[str, Any]:
    """The run as the documented, versioned JSON shape. Every value is JSON-native."""
    parsed = run.parsed
    return {
        "schema_version": SCHEMA_VERSION,
        "scout_version": __version__,
        "query": run.query,
        "parse": {
            "filters": filters_to_json(parsed.filters, names),
            "semantic_query": parsed.semantic_query,
            "unsupported_constraints": [
                {"constraint": item.constraint, "reason": item.reason}
                for item in parsed.unsupported_constraints
            ],
            "ungrounded": [
                {"field": item.field, "value": item.value} for item in parsed.ungrounded
            ],
            "responses": [
                {"raw_output": attempt.raw_output, "error": attempt.error}
                for attempt in parsed.attempts
            ],
            "latency_ms": run.parse_ms,
        },
        "attempts": [_attempt_to_json(attempt, names) for attempt in run.attempts],
        "candidates": [_candidate_to_json(candidate) for candidate in run.candidates],
        "tool_calls": [
            {"name": call.name, "arguments": dict(call.arguments)} for call in run.tool_calls
        ],
        "stop_reason": run.stop_reason,
        "usage": _usage_to_json(run),
        "elapsed_ms": run.elapsed_ms,
    }


def filters_to_json(filters: Filters, names: LookupNames) -> dict[str, Any]:
    """Every filter field, constrained or not, with lookups as names.

    An unconstrained field is ``null`` or ``[]``, never absent, so a consumer
    reads the same keys from every run.
    """
    out: dict[str, Any] = {}
    for field in Filters.model_fields:
        value = getattr(filters, field)
        if field in _ID_FIELDS:
            out[_ID_FIELDS[field].names_key] = names.names(field, value)
        elif field == "amenities":
            out[field] = list(value)
        elif field == "near":
            out[field] = None if value is None else value.model_dump()
        else:
            out[field] = value
    return out


def _attempt_to_json(attempt: Attempt, names: LookupNames) -> dict[str, Any]:
    return {
        "filters": filters_to_json(attempt.filters, names),
        "semantic_query": attempt.semantic_query,
        "limit": attempt.limit,
        "ef_search": attempt.ef_search,
        "branches": [
            {
                "branch": {
                    _ID_FIELDS[field].branch_key: names.name(field, lookup_id)
                    for field, lookup_id in branch_run.branch.items()
                },
                "rows": branch_run.rows,
                "latency_ms": branch_run.latency_ms,
            }
            for branch_run in attempt.branches
        ],
        "requested_branches": attempt.requested_branches,
        "fanout_capped": attempt.fanout_capped,
        "post_filter_columns": list(attempt.post_filter_columns),
        "null_excluding_columns": list(attempt.null_excluding_columns),
        "rows": attempt.rows,
        "cold": attempt.cold,
        "embed_ms": attempt.embed_ms,
        "latency_ms": attempt.latency_ms,
    }


def _candidate_to_json(candidate: Candidate) -> dict[str, Any]:
    return {
        field.name: getattr(candidate, field.name)
        for field in dataclasses.fields(candidate)
        if field.name not in OMITTED_CANDIDATE_FIELDS
    }


def _usage_to_json(run: RunResult) -> dict[str, Any]:
    total = run.usage.total_usage
    return {
        "calls": [
            {
                "label": call.label,
                "model": call.model,
                **dataclasses.asdict(call.usage),
                "cost_usd": call.cost_usd,
            }
            for call in run.usage.calls
        ],
        **dataclasses.asdict(total),
        "cost_usd": run.usage.total_cost_usd,
    }
