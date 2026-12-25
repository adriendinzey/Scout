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
coordinates, which are an offset area rather than an address.

What is pasted in public goes through :func:`redact_for_posting` first
(``scout ask --redact``): listing names and ids out, built from allowlists so
that a field added here later is left out until someone classifies it.

Both are pure functions of a :class:`~scout.graph.state.RunResult`, so neither
needs a database or a model to test.
"""

from __future__ import annotations

import dataclasses
import textwrap
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

from scout import __version__
from scout.graph.parse import Grounding
from scout.graph.state import RunResult, ToolCall, searched_one_text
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

#: Shown in place of a listing's name in a redacted trace.
REDACTED_NAME: Final = "(name removed)"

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


def render_trace(
    run: RunResult,
    names: LookupNames,
    *,
    startup_ms: float | None = None,
    redact: bool = False,
) -> str:
    """The run as a person reads it: what was asked, done, found, and spent.

    ``redact`` leaves out each listing's name, for a trace pasted into a public
    issue or PR (``docs/DATA.md`` § 4). The trace shows no listing ids either
    way. Anything later added to it that quotes a listing has to honour this.

    ``startup_ms`` is what the process spent before the run could start --
    loading the embedding model, opening the pool. It is reported apart from the
    run's own time, because a one-shot command pays it every time and a
    long-lived process pays it once, and folding it in would make neither
    figure true.
    """
    parsed = run.parsed
    lines = [
        *_labelled("Query:", run.query),
        *_labelled("Parsed:", describe_filters(parsed.filters, names, redact=redact)),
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
        lines += _render_attempt(number, attempt, parsed.filters, names, redact=redact)
    lines += _render_results(run.candidates, run.attempts, redact=redact)
    lines += ["", _render_totals(run)]
    if startup_ms is not None:
        lines.append(
            f"Startup {_duration(startup_ms)} before that: the embedding model and the "
            f"connection pool, loaded once per process."
        )
    return "\n".join(_printable(line) for line in lines)


def describe_filters(filters: Filters, names: LookupNames, *, redact: bool = False) -> str:
    """Every constrained field, in the model's field order, named rather than numbered.

    ``redact`` leaves out a ``near`` filter's point, as the redacted JSON does:
    when the agent searches around a listing, it is that listing's point.
    """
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
            point = "(point removed)" if redact else f"{value.latitude:.4f},{value.longitude:.4f}"
            parts.append(f"near={point} within {_number(value.radius_km)} km")
        else:
            parts.append(f"{field}={_scalar(field, value)}")
    return ", ".join(parts) if parts else "nothing constrained: every listing is a candidate"


def _render_attempt(
    number: int, attempt: Attempt, parsed: Filters, names: LookupNames, *, redact: bool
) -> list[str]:
    branches = len(attempt.branches)
    summary = (
        f"{_plural(branches, 'branch', 'branches')}, {_plural(attempt.rows, 'row')}, "
        f"{_duration(attempt.latency_ms)} (embedding {_duration(attempt.embed_ms)}"
        f"{'; cold: the first search on this connection' if attempt.cold else ''})"
    )
    lines = _labelled(f"Attempt {number}:", summary)
    if attempt.filters != parsed:
        searched = describe_filters(attempt.filters, names, redact=redact)
        lines += _labelled("", f"searched {searched}")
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


def _render_results(
    candidates: Sequence[Candidate], attempts: Sequence[Attempt], *, redact: bool
) -> list[str]:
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

    order = "closest first" if searched_one_text(attempts) else "the latest search's first"
    summary = f"{_plural(len(candidates), 'listing')}, {order}."
    # Each search's own count, because the candidates may come from several. One
    # that filled its limit hit its ceiling, which is not a count of matches.
    ceiling = max(
        (attempt.limit for attempt in attempts if attempt.rows >= attempt.limit), default=0
    )
    if ceiling:
        summary += f" {ceiling} is the most one search returns, so more may match."
    if len(candidates) > SHOWN_CANDIDATES:
        everything = "--json --redact" if redact else "--json"
        summary += f" Showing {SHOWN_CANDIDATES}; {everything} has all."
    lines = [*_labelled("Results:", summary), ""]
    for rank, candidate in enumerate(candidates[:SHOWN_CANDIDATES], start=1):
        lines += _render_candidate(rank, candidate, redact=redact)
    return lines


def _render_candidate(rank: int, candidate: Candidate, *, redact: bool) -> list[str]:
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
        head + (REDACTED_NAME if redact else _fit(candidate.name, WIDTH - _NAME_COLUMN)),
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
        "redacted": False,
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
        "tool_calls": [_tool_call_to_json(call) for call in run.tool_calls],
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


def tool_arguments(filters: Filters, names: LookupNames) -> dict[str, Any]:
    """``filters`` as a tool takes them: by name, flat, and only what is set.

    A bound of zero is set: it still leaves out every listing with no value.

    Raises:
        ValueError: if ``near`` is set. Parse never sets one and no tool takes
            one, and leaving it out would search a wider area than was asked
            for without saying so.
    """
    if filters.near is not None:
        raise ValueError("no tool takes a `near` filter, so these filters cannot be searched")
    named = filters_to_json(filters, names)
    return {name: value for name, value in named.items() if value is not None and value != []}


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


def _tool_call_to_json(call: ToolCall) -> dict[str, Any]:
    """One call: what ran, or why it was refused. Every key is always present."""
    error = call.error
    return {
        "name": call.name,
        "arguments": None if call.arguments is None else dict(call.arguments),
        "result": None if call.result is None else dict(call.result),
        "error": None if error is None else {"code": error.code, "fields": list(error.fields)},
        "latency_ms": call.latency_ms,
        "repeated": call.repeated,
        "turn": call.turn,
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


# --- Redaction, for posting in public ------------------------------------------
#
# Listing titles are host-written, and some carry the host's first name; a
# listing id, Airbnb's or Scout's, leads back to the listing and its host
# (docs/DATA.md section 4). `redact_for_posting` builds what may be pasted into
# a public issue or PR from one allowlist over the whole document, rather than
# deleting the fields known to be risky: it fails closed. A key the JSON gains
# later, at any depth -- a tool call's listing id, an answer quoting titles, a
# per-attempt list of result ids -- is left out until someone decides it is
# safe to post and lists it here. So is a value of a shape the allowlist did not
# expect: a leaf must be a string, number, boolean or null.
#
# Search text in an attempt or a tool call is not kept: in the agent loop it is
# the agent's own words, written after it has read the titles. Every attempt's
# is left out, the first included, because the first is `parse.semantic_query`,
# which is kept: Parse never sees a listing. No coordinate is kept either.


#: A leaf the allowlist keeps as it is: a string, number, boolean or null.
SCALAR: Final = "scalar"
#: A leaf that is a list of those.
SCALARS: Final = "scalars"


@dataclass(frozen=True, slots=True)
class Each:
    """Every item of a list, each kept by ``spec``."""

    spec: Spec


Spec = Literal["scalar", "scalars"] | Mapping[str, "Spec"] | Each

#: A filter set, as `filters_to_json` writes it, listed by hand rather than
#: derived from `Filters`, so a filter added there is not posted until someone
#: classifies it here. `near` keeps its radius but not its centre: that is a
#: point, and when the agent searches around a listing, that listing's point.
_FILTERS: Final[Mapping[str, Spec]] = {
    "neighbourhoods": SCALARS,
    "room_types": SCALARS,
    "property_types": SCALARS,
    "min_price": SCALAR,
    "max_price": SCALAR,
    "min_accommodates": SCALAR,
    "min_bedrooms": SCALAR,
    "min_beds": SCALAR,
    "min_bathrooms": SCALAR,
    "max_minimum_nights": SCALAR,
    "min_rating": SCALAR,
    "min_location_score": SCALAR,
    "min_reviews": SCALAR,
    "instant_bookable": SCALAR,
    "host_is_superhost": SCALAR,
    "amenities": SCALARS,
    "near": {"radius_km": SCALAR},
}

#: The whole allowlist. A key it does not name, at any depth, is left out.
POSTABLE: Final[Mapping[str, Spec]] = {
    "schema_version": SCALAR,
    "scout_version": SCALAR,
    "redacted": SCALAR,
    "query": SCALAR,
    "parse": {
        "filters": _FILTERS,
        "semantic_query": SCALAR,
        "unsupported_constraints": Each({"constraint": SCALAR, "reason": SCALAR}),
        "ungrounded": Each({"field": SCALAR, "value": SCALAR}),
        "responses": Each({"raw_output": SCALAR, "error": SCALAR}),
        "latency_ms": SCALAR,
    },
    "attempts": Each(
        {
            "filters": _FILTERS,
            "limit": SCALAR,
            "ef_search": SCALAR,
            "branches": Each(
                {
                    "branch": {spec.branch_key: SCALAR for spec in _ID_FIELDS.values()},
                    "rows": SCALAR,
                    "latency_ms": SCALAR,
                }
            ),
            "requested_branches": SCALAR,
            "fanout_capped": SCALAR,
            "post_filter_columns": SCALARS,
            "null_excluding_columns": SCALARS,
            "rows": SCALAR,
            "cold": SCALAR,
            "embed_ms": SCALAR,
            "latency_ms": SCALAR,
        }
    ),
    # How close each listing ranked, and the fields a filter tests. Not its
    # name, not Scout's id, not Airbnb's.
    "candidates": Each(
        dict.fromkeys(
            (
                "distance",
                "neighbourhood",
                "room_type",
                "property_type",
                "price_gbp",
                "accommodates",
                "bedrooms",
                "beds",
                "bathrooms",
                "minimum_nights",
                "rating",
                "location_score",
                "number_of_reviews",
                "instant_bookable",
                "host_is_superhost",
            ),
            SCALAR,
        )
    ),
    # Which tool, the arguments that are filter vocabulary, the numbers that came
    # back, and the kind of any mistake. Not a listing id, whatever a tool calls
    # it, and not the agent's own search text. Keeping argument values as written
    # is safe only because a call records them grounded (`ToolCall.from_outcome`).
    "tool_calls": Each(
        {
            "name": SCALAR,
            "arguments": {**_FILTERS, "limit": SCALAR, "field": SCALAR},
            "result": dict.fromkeys(
                (
                    "returned",
                    "limit",
                    "count",
                    "matches",
                    "non_null",
                    "min",
                    "median",
                    "max",
                    "amenities",
                    "stored",
                ),
                SCALAR,
            ),
            "error": {"code": SCALAR, "fields": SCALARS},
            "latency_ms": SCALAR,
            "repeated": SCALAR,
            "turn": SCALAR,
        }
    ),
    "stop_reason": SCALAR,
    "usage": {
        "calls": Each(
            {
                "label": SCALAR,
                "model": SCALAR,
                "input_tokens": SCALAR,
                "output_tokens": SCALAR,
                "cache_read_tokens": SCALAR,
                "cache_write_tokens": SCALAR,
                "cost_usd": SCALAR,
            }
        ),
        "input_tokens": SCALAR,
        "output_tokens": SCALAR,
        "cache_read_tokens": SCALAR,
        "cache_write_tokens": SCALAR,
        "cost_usd": SCALAR,
    },
    "elapsed_ms": SCALAR,
}


class _Dropped:
    """A value the allowlist does not keep."""


_DROPPED: Final = _Dropped()


def redact_for_posting(document: Mapping[str, Any]) -> dict[str, Any]:
    """``document`` (from :func:`run_to_json`) cut down to what may be posted in public.

    Built from :data:`POSTABLE`, so it fails closed: a key it does not name, at
    any depth, is left out, and so is a value of a shape it did not expect. A
    list item left out stays as ``None``, so positions -- ranks -- hold.
    Marks the result ``"redacted": true``. A redacted document is the same
    shape *minus* what was left out, under the same ``schema_version``, so a
    consumer checks ``redacted`` before relying on a field. Pure: the result
    shares nothing with ``document``.
    """
    redacted = _redact(POSTABLE, document)
    kept: dict[str, Any] = {} if isinstance(redacted, _Dropped) else redacted
    kept["redacted"] = True
    return kept


# Any: JSON-shaped input of unknown structure is exactly what this checks.
def _redact(spec: Spec, value: Any) -> Any:
    if spec == SCALAR:
        return value if _is_scalar(value) else _DROPPED
    if spec == SCALARS:
        if isinstance(value, list) and all(_is_scalar(item) for item in value):
            return list(value)
        return _DROPPED
    if isinstance(spec, Each):
        if not isinstance(value, list):
            return _DROPPED
        # An item left out keeps its place as a null, so positions -- a
        # candidate's rank, an attempt's number -- stay true.
        items = (_redact(spec.spec, item) for item in value)
        return [None if isinstance(item, _Dropped) else item for item in items]
    if value is None:
        # An absent object, such as no `near` filter, says something a bug
        # report needs and carries nothing to leave out.
        return None
    if not isinstance(value, Mapping):
        return _DROPPED
    kept: dict[str, Any] = {}
    for key, item in value.items():
        if key in spec:
            redacted = _redact(spec[key], item)
            if not isinstance(redacted, _Dropped):
                kept[key] = redacted
    return kept


def _is_scalar(value: object) -> bool:
    return value is None or isinstance(value, str | int | float | bool)
