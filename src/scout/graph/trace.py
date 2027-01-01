"""A finished run, rendered two ways: an answer and a trace to read, and JSON to rely on.

The answer comes first, because it is what the guest asked for (:func:`render_run`). The
trace under it is a first-class output, not debug logging. It answers, at a glance,
what was parsed, what could not be expressed, every step the search took and what
each one changed from the request, why it stopped, and what it all cost in time
and money. It also says so whenever a result is weaker than it looks: a filter
the listings may not meet, a condition applied after the scan, listings excluded for
a missing value. And it says of each search whether every listing was checked.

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
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Final, Literal

from scout import __version__
from scout.config import SearchMode
from scout.graph.offers import STATED, is_whole, listed
from scout.graph.parse import Grounding
from scout.graph.state import (
    Answer,
    AnswerTimes,
    NoReasons,
    Recommendation,
    RunResult,
    ToolCall,
    ToolRefusal,
    is_thin,
    searched_one_text,
)
from scout.llm.usage import UsageAccumulator
from scout.retrieval.filters import Filters
from scout.retrieval.search import Attempt, BranchRun, Candidate
from scout.retrieval.vocabulary import NamedFilters
from scout.tools import ToolErrorCode
from scout.tools.base import filter_arguments

#: Bumped whenever a key is removed, renamed, or changes meaning. Adding a key
#: is not a breaking change and does not bump it.
SCHEMA_VERSION: Final = 3

#: Candidates printed under the trace. ``--json`` carries every one.
SHOWN_CANDIDATES: Final = 10

#: Where the trace wraps. A long filter list or unsupported ask continues
#: under its label rather than running off a terminal.
WIDTH: Final = 100

#: Dropped from each candidate in the JSON. Inside Airbnb offsets coordinates so
#: a listing cannot be pinpointed; Scout uses them only as an area, never shows
#: them as an address, and a bug report is no place for them.
OMITTED_CANDIDATE_FIELDS: Final = frozenset({"latitude", "longitude"})

#: What a redacted trace shows in place of a listing's name, of the closing
#: explanation, and of search text the agent wrote. The last two are written after
#: reading listing names, and can quote one.
REDACTED_NAME: Final = "(name removed)"
REDACTED_EXPLANATION: Final = "(explanation removed)"
REDACTED_SEARCH: Final = "(search text removed)"
#: What it shows in place of a reason and of a guest's words. A reason is the model's,
#: written after reading reviews, and a review is a stranger's.
REDACTED_REASON: Final = "(reason removed)"
REDACTED_QUOTE: Final = "(guests' words removed)"

_LABEL_WIDTH: Final = 13
_DOLLAR_PLACES: Final = 5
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

_WHO_CHOOSES: Final[Mapping[SearchMode, str]] = {
    "agent": "agent (Claude chooses each step)",
    "fixed": "fixed (hardcoded rules choose each step)",
}


def render_run(
    run: RunResult,
    names: LookupNames,
    *,
    startup_ms: float | None = None,
    redact: bool = False,
) -> str:
    """What `scout ask` prints: the answer, and then the trace of how it was reached."""
    return "\n".join(
        [
            render_answer(run.answer, redact=redact),
            "",
            "How it was found",
            "",
            render_trace(run, names, startup_ms=startup_ms, redact=redact),
        ]
    )


def render_trace(
    run: RunResult,
    names: LookupNames,
    *,
    startup_ms: float | None = None,
    redact: bool = False,
) -> str:
    """The run as a person reads it: what was asked, done, found, and spent.

    ``redact`` leaves out each listing's name, the closing explanation and any
    search text the agent wrote, for a trace pasted into a public issue or PR
    (``docs/DATA.md`` § 4). The trace shows no listing ids either way. Anything
    later added to it that quotes a listing has to honour this.

    ``startup_ms`` is what the process spent before the run could start --
    loading the embedding model, opening the pool. It is reported apart from the
    run's own time, because a one-shot command pays it every time and a
    long-lived process pays it once, and folding it in would make neither
    figure true.
    """
    parsed = run.parsed
    lines = [
        *_labelled("Query:", run.query),
        *_labelled("Mode:", _WHO_CHOOSES[run.mode]),
        *_labelled("Parsed:", describe_filters(parsed.filters, names, redact=redact)),
        # What Parse wrote. A step that ranked by other words says so itself.
        *_labelled("Search text:", f'"{parsed.semantic_query}"'),
    ]
    for position, item in enumerate(parsed.unsupported_constraints):
        label = "Unsupported:" if position == 0 else ""
        lines += _labelled(label, f'"{item.constraint}" ({item.reason})')
    if parsed.suggested_amenities:
        suggested = ", ".join(parsed.suggested_amenities)
        lines += _labelled(
            "Suggested:", f"{suggested}. Hinted at and not asked for, so not required"
        )
    for position, rejected in enumerate(parsed.attempts[:-1], start=1):
        lines += _labelled(
            "Parse:", f"answer {position} was rejected and retried: {rejected.error}"
        )
    lines += ["", *_render_steps(run, names, redact=redact), ""]
    lines += _labelled("Stopped:", f"{_why_it_stopped(run)} ({run.stop_reason})")
    lines += _render_searches(run, names, redact=redact)
    if run.answer.no_reasons is not None:
        lines += _labelled("No reasons:", _NO_REASONS[run.answer.no_reasons])
    elif run.answer.cut_short:
        lines += _labelled("Reasons:", "the model's reply was cut short, so there may be fewer")
    if run.explanation is not None:
        label = "Agent says:" if run.mode == "agent" else "In short:"
        lines += _labelled(label, REDACTED_EXPLANATION if redact else run.explanation)
    lines += _render_results(run, names, redact=redact)
    lines += ["", *_render_totals(run)]
    if startup_ms is not None:
        lines += _labelled(
            "Startup:",
            f"{_duration(startup_ms)} before that, loading the embedding model and connecting "
            f"to the database",
        )
    return "\n".join(_printable(line) for line in lines)


def describe_filters(filters: Filters, names: LookupNames, *, redact: bool = False) -> str:
    """Every constrained field, in the model's field order, named rather than numbered.

    ``redact`` leaves out a ``near`` filter's point, as the redacted JSON does:
    when the agent searches around a listing, it is that listing's point.
    """
    parts = _describe_each(filters, names, redact=redact).values()
    return ", ".join(parts) if parts else "nothing constrained: every listing is a candidate"


def _describe_each(filters: Filters, names: LookupNames, *, redact: bool) -> dict[str, str]:
    """Each constrained field as ``name=value``, keyed by the name it is shown under."""
    parts: dict[str, str] = {}
    for field, value in _constrained(filters, names, redact=redact).items():
        if isinstance(value, list):
            parts[field] = f"{field}=[{', '.join(value)}]"
        else:
            parts[field] = f"{field}={_scalar(field, value)}"
    return parts


def _constrained(filters: Filters, names: LookupNames, *, redact: bool) -> dict[str, Any]:
    """Every filter that is set, by name, a ``near`` as the text a person reads."""
    found = {
        field: value
        for field, value in filters_to_json(filters, names).items()
        if value is not None and value != []
    }
    if filters.near is not None:
        near = filters.near
        point = "(point removed)" if redact else f"{near.latitude:.4f},{near.longitude:.4f}"
        found["near"] = f"{point} within {_number(near.radius_km)} km"
    return found


# --- The answer ----------------------------------------------------------------

#: Why the answer has no reasons, for the trace. The answer only says what it means.
_NO_REASONS: Final[Mapping[NoReasons, str]] = {
    "cost_ceiling": "the query had reached the most it may cost",
    "no_time": "too little of the query's time was left",
    "timed_out": "the model did not answer in time",
    "refused": "the model declined to answer",
    "cut_short": "the model's reply was cut short",
    "unreadable": "the model's reply could not be read",
    "call_failed": "the call to the model failed",
}

_RANK_INDENT: Final = " " * 5


def render_answer(answer: Answer, *, redact: bool = False) -> str:
    """The answer as a guest reads it.

    ``redact`` leaves out listings' names, the reasons and guests' words, for the same
    reason :func:`render_trace` does. What is left is what code wrote and the stored facts.
    """
    lines = _labelled("Answer:", " ".join(answer.opening))
    under = None
    for number, item in enumerate(answer.recommendations, start=1):
        if item.trade is not None and item.trade != under:
            lines += ["", *textwrap.wrap(f"{item.trade}:", WIDTH, break_on_hyphens=False)]
        under = item.trade
        lines += ["", *_render_recommendation(number, item, answer, redact=redact)]
    return "\n".join(_printable(line) for line in lines)


def _render_recommendation(
    number: int, item: Recommendation, answer: Answer, *, redact: bool
) -> list[str]:
    """A listing's name, what code knows about it, and the reason with what backs it."""
    listing = item.listing.candidate
    name = REDACTED_NAME if redact else _fit(listing.name, WIDTH - len(_RANK_INDENT))
    lines = [f"{number:>3}  {name}", *_joined([item.price, *_about(listing)], _RANK_INDENT)]
    has = [
        f"{verb} {listed(list(names), word)}"
        for verb, names, word in (
            ("lists", item.listed, "and"),
            ("does not list", item.not_listed, "or"),
        )
        if names
    ]
    if has:
        lines += _indented(f"Amenities: {'; '.join(has)}.")
    if item.reason is not None:
        lines += _indented(REDACTED_REASON if redact else item.reason)
    elif item.dropped is not None:
        lines += _indented("No reason: the one written did not pass the checks.")
    elif answer.no_reasons is None:
        why = "first because it meets every filter in your request"
        if item.trade is not None:
            why = "here because it is a whole place"
        lines += _indented(f"No reason was written. It is {why}.")
    if item.quotes and redact:
        lines += _indented(REDACTED_QUOTE)
    for quote in () if redact else item.quotes:
        words = " ".join(f"“{said}”" for said in quote.passages)
        lines += _indented(f"Guest, {quote.written:%B %Y}: {words}", more="  ")
    if item.facts:
        lines += _indented(f"Stored facts: {' '.join(item.facts)}", more="  ")
    if not item.has_reviews:
        lines += _indented("It has no guest reviews to quote.")
    return lines


def _about(listing: Candidate) -> list[str]:
    """What a guest has to know before reading on, a phrase each.

    A minimum stay is always given above one night, because a trip shorter than it
    cannot be booked, and what kind of place it is comes first.
    """
    whole = is_whole(listing)
    about = [
        "whole place" if whole else f"{listing.room_type.lower()}, not the whole place",
        listing.neighbourhood,
        f"sleeps {listing.accommodates}",
    ]
    if listing.bedrooms is not None:
        # A room's count is often the whole home's, so it is only what the listing states.
        stated = " stated" if not whole and listing.bedrooms > 1 else ""
        about.append(_plural(listing.bedrooms, "bedroom") + stated)
    about.append(_rated(listing))
    if listing.minimum_nights > 1:
        about.append(f"minimum stay {listing.minimum_nights} nights")
    return about


def _indented(text: str, *, more: str = "") -> list[str]:
    return textwrap.wrap(
        text,
        width=WIDTH,
        initial_indent=_RANK_INDENT + more,
        subsequent_indent=_RANK_INDENT + more,
        break_on_hyphens=False,
    )


# --- The steps -----------------------------------------------------------------

_NUMBER_WIDTH: Final = 2
_TOOL_WIDTH: Final = 15
_RESULT_WIDTH: Final = 21
_TIME_WIDTH: Final = 7
_GAP: Final = "  "
_WHAT_WIDTH: Final = (
    WIDTH - _NUMBER_WIDTH - _TOOL_WIDTH - _RESULT_WIDTH - _TIME_WIDTH - 4 * len(_GAP)
)
#: Where a line under a step starts: below the filters it is about.
_NOTE_INDENT: Final = " " * (_NUMBER_WIDTH + _TOOL_WIDTH + 2 * len(_GAP))

#: What was wrong with a refused call. The tool's own message is not on the record.
_REFUSED: Final[Mapping[ToolErrorCode, str]] = {
    "invalid_argument": "an argument the tool does not accept",
    "unknown_name": "a name the database does not hold",
    "unknown_field": "a field there are no statistics for",
    "guest_floor": "room for fewer guests than the request",
    "not_found": "a listing that does not exist",
    "unknown_tool": "a tool that is not offered",
}


#: What a listing may not state, by its column, as "their ..." reads.
_UNSTATED: Final[Mapping[str, str]] = dict(STATED.values())


def _render_steps(run: RunResult, names: LookupNames, *, redact: bool) -> list[str]:
    """Every tool call in order: what it changed from the request, what came back, how long.

    Filters are compared with the request rather than with the step before, so
    each line says on its own how far the search had moved from what was asked.
    A search's are read from its attempt, which is what ran.
    """
    # A call the clock cut off leaves no record, so the table cannot show it.
    timed_out = run.stop_reason == "timeout"
    if not run.tool_calls:
        return ["No tool call finished." if timed_out else "No tool was called."]
    asked = _constrained(run.parsed.filters, names, redact=redact)
    ranks = {candidate.id: rank for rank, candidate in enumerate(run.candidates, start=1)}
    lines = _row("#", "Tool", "Filters, compared with the request", "Came back", "Took")
    searched = 0
    for number, call in enumerate(run.tool_calls, start=1):
        attempt = None
        if _ran_a_search(call) and searched < len(run.attempts):
            attempt = run.attempts[searched]
            if 0 < searched <= len(run.relaxations):
                lines += _note(f"loosened: {run.relaxations[searched - 1].reason}")
            searched += 1
        lines += _row(
            str(number),
            call.name,
            _what_it_asked(call, attempt, run, asked, ranks, names, redact=redact),
            _came_back(call),
            "repeat" if call.repeated else _duration(call.latency_ms),
        )
        if attempt is not None:
            notes = [*_caveats(attempt, names), *_missed(call, attempt, run.tool_calls)]
            lines += [line for note in notes for line in _note(note)]
    for unused in run.relaxations[run.relaxations_searched :]:
        lines += _note(f"chosen next, but time ran out before a search used it: {unused.reason}")
    if timed_out:
        lines += _note("time ran out here. A call that was cut off is not listed")
    return lines


def _render_searches(run: RunResult, names: LookupNames, *, redact: bool) -> list[str]:
    """What each search changed from the request and found, from the record.

    Said by code because the agent's own account of it cannot be relied on. A line
    each, because run together they read as one change on top of another.
    """
    asked = _constrained(run.parsed.filters, names, redact=redact)
    steps = [n for n, call in enumerate(run.tool_calls, start=1) if _ran_a_search(call)]
    told = []
    for position, attempt in enumerate(run.attempts):
        step = f"step {steps[position]}, " if position < len(steps) else ""
        changes = _changes(asked, _constrained(attempt.filters, names, redact=redact))
        changes += _ranked_by(attempt.semantic_query, run, redact=redact)
        limit = " (limit)" if attempt.rows >= attempt.limit else ""
        told.append(f"{step}{changes}: {_plural(attempt.rows, 'listing')}{limit}")
    if len(told) > 1:
        told.insert(0, "each compared with the request, not with the search before")
    return [
        line
        for position, text in enumerate(told)
        for line in _labelled("Searched:" if position == 0 else "", text)
    ]


def _ran_a_search(call: ToolCall) -> bool:
    """Whether the call added an attempt. A refused or repeated one searched nothing."""
    return call.name == "search_listings" and call.error is None and not call.repeated


def _what_it_asked(
    call: ToolCall,
    attempt: Attempt | None,
    run: RunResult,
    asked: Mapping[str, Any],
    ranks: Mapping[int, int],
    names: LookupNames,
    *,
    redact: bool,
) -> str:
    """The call in terms of the request: which filters it changed, or which listing it opened."""
    if call.error is not None:
        return _describe_refusal(call.error)
    arguments = call.arguments or {}
    if "listing_id" in arguments:
        # By its place in the results, never by its id.
        rank = ranks.get(arguments["listing_id"])
        return "a listing not in the results" if rank is None else f"listing {rank} in the results"
    if attempt is not None:
        used = _constrained(attempt.filters, names, redact=redact)
    else:
        used = _filters_in(call)
    changes = _changes(asked, used)
    if call.name == "field_stats":
        return f"{arguments.get('field')}: {changes}"
    text = attempt.semantic_query if attempt is not None else arguments.get("semantic_query")
    return changes + _ranked_by(text, run, redact=redact)


def _ranked_by(text: str | None, run: RunResult, *, redact: bool) -> str:
    """The words a search ranked by, if they are not the ones Parse wrote."""
    if text is None or text == run.parsed.semantic_query:
        return ""
    return f", ranked by {REDACTED_SEARCH if redact else f'"{text}"'}"


def _changes(asked: Mapping[str, Any], used: Mapping[str, Any]) -> str:
    """How the filters ``used`` differ from the ones ``asked`` for, short enough for a cell."""
    changed: list[str] = []
    given_up: list[str] = []
    for name in dict.fromkeys((*asked, *used)):
        before, after = _in_order(asked.get(name)), _in_order(used.get(name))
        if before == after:
            continue
        if after is None:
            given_up.append(name)
        elif name == "amenities" and set(after) < set(before or ()):
            # A listing must have them all, so each one is a filter of its own.
            given_up.append(f"{name} {_cell(name, sorted(set(before) - set(after)))}")
        elif before is None:
            changed.append(f"plus {name} {_cell(name, after)}")
        else:
            changed.append(f"{name} {_cell(name, before)} → {_cell(name, after)}")
    if given_up:
        changed.append(f"without {listed(given_up, 'and')}")
    return ", ".join(changed) if changed else "as asked"


# Any: a filter's value is a number, a boolean or a list of names, by its name.
def _in_order(value: Any) -> Any:
    """A list of names sorted, because the order they are written in means nothing."""
    return sorted(value) if isinstance(value, list) else value


def _cell(name: str, value: object) -> str:
    return f"[{', '.join(value)}]" if isinstance(value, list) else _scalar(name, value)


def _describe_refusal(refusal: ToolRefusal) -> str:
    at_fault = f" ({', '.join(refusal.fields)})" if refusal.fields else ""
    return f"{_REFUSED[refusal.code]}{at_fault}"


def _came_back(call: ToolCall) -> str:
    """What the call returned, in the numbers its record keeps."""
    result = call.result
    if result is None:
        return "refused"
    match call.name:
        case "search_listings":
            returned = _plural(int(result["returned"] or 0), "listing")
            return f"{returned} (limit)" if result["returned"] == result["limit"] else returned
        case "count_matches":
            return _plural(int(result["count"] or 0), "match", "matches")
        case "field_stats":
            stated, matches = int(result["non_null"] or 0), int(result["matches"] or 0)
            if result["median"] is None:
                return f"none of {matches:,} state it" if matches else "no listing matches"
            # As exact as the agent was given it, so a bound it chose can be recognised.
            unit = "£" if (call.arguments or {}).get("field") == "price" else ""
            low, middle, high = (
                f"{unit}{value or 0:,.15g}"
                for value in (result["min"], result["median"], result["max"])
            )
            covers = f", over {stated:,} of {matches:,} listings" if stated < matches else ""
            return f"median {middle}, from {low} to {high}{covers}"
        case "get_listing":
            return "its details"
        case "get_reviews":
            # Scout stores a few of a listing's reviews, so this is not its review count.
            return f"{result['returned']} of {_plural(int(result['stored'] or 0), 'stored review')}"
        case _:
            return "done"


def _caveats(attempt: Attempt, names: LookupNames) -> list[str]:
    """What the row of a search does not say, most of it a way the result is weak."""
    notes = []
    if len(attempt.branches) > 1:
        each = "; ".join(
            f"{_describe_branch(branch_run, names)}: {_plural(branch_run.rows, 'row')} "
            f"in {_duration(branch_run.latency_ms)}"
            f"{', without the index' if branch_run.from_index is False else ''}"
            for branch_run in attempt.branches
        )
        notes.append(f"{len(attempt.branches)} scans merged: {each}")
    if attempt.exact:
        notes.append(_describe_exact(attempt))
    elif attempt.rows < attempt.limit:
        notes += _describe_unchecked(attempt)
    elif attempt.post_filtered:
        notes.append(
            f"checked after the scan: {_checked_after(attempt)}, so a closer match may be missing"
        )
    if attempt.null_excluding_columns:
        unstated = [_UNSTATED.get(column, column) for column in attempt.null_excluding_columns]
        notes.append(f"leaves out listings that do not state their {listed(unstated, 'or')}")
    return notes


def _checked_after(attempt: Attempt) -> str:
    """The filters the index could not take, as the arguments a tool is called with."""
    columns = attempt.weakened_by
    return listed(filter_arguments(columns, attempt.filters) or list(columns), "and")


def _describe_unchecked(attempt: Attempt) -> list[str]:
    """Why more may match, when a search came back short and nothing else was read."""
    if not attempt.post_filtered:
        return ["not every listing was checked, and the index can miss some that match"]
    return [
        f"checked after the scan: {_checked_after(attempt)}. Only the "
        f"{attempt.ef_search} closest listings were checked, so a short result does "
        f"not mean fewer listings match"
    ]


def _describe_exact(attempt: Attempt) -> str:
    """That every searchable listing was checked, and what that proves.

    Of a search with Brindle's index, what that had missed as well. Where it answered only
    some of the branches, what it found is only its part, so nothing is said to have been missed.
    """
    how, so = "every searchable listing was checked", "these are the closest"
    if attempt.found_all:
        so = "no others match" if attempt.rows else "none matches"
    if attempt.ef_search is None:
        return f"{how}: {so}"
    by_index = attempt.index_rows
    answered = {branch_run.from_index for branch_run in attempt.branches}
    if by_index is not None and answered <= {True} and attempt.rows > by_index:
        found = f"all {attempt.rows}" if attempt.found_all else f"the closest {attempt.rows}"
        return (
            f"the index found only {by_index}, so every searchable listing was checked, "
            f"which found {found}"
        )
    if by_index is None and answered <= {False}:
        how += ", without the index"
    return f"{how}: {so}" if attempt.found_all else how


def _missed(call: ToolCall, attempt: Attempt, calls: Iterable[ToolCall]) -> list[str]:
    """That a search came back short of a count of the same filters, if the run made one.

    Read side by side, "1 match" and then "0 listings" look like a mistake in the
    trace. It is the search: the index is approximate, and a strict filter is where
    it misses most. A condition checked after the scan has a note of its own.
    """
    searched = _filters_in(call)
    matches = max(
        (
            int((other.result or {})["count"] or 0)
            for other in calls
            if other.name == "count_matches" and other.result and _filters_in(other) == searched
        ),
        default=0,
    )
    if attempt.rows >= min(matches, attempt.limit):
        return []
    if attempt.exact:
        why = ": the data changed between the two"
    else:
        why = "" if attempt.post_filtered else ": the index is approximate"
    return [
        f"{_plural(matches, 'listing matches', 'listings match')} by exact count, but this "
        f"search returned {attempt.rows}{why}"
    ]


def _filters_in(call: ToolCall) -> dict[str, Any]:
    """The filters among a call's arguments, which are in one canonical form."""
    arguments = call.arguments or {}
    return {name: arguments[name] for name in NamedFilters.model_fields if name in arguments}


def _describe_branch(branch_run: BranchRun, names: LookupNames) -> str:
    return ", ".join(
        f"{_ID_FIELDS[field].branch_key}={names.name(field, lookup_id)}"
        for field, lookup_id in branch_run.branch.items()
    )


def _row(number: str, tool: str, what: str, came_back: str, took: str) -> list[str]:
    """One step, its two long cells wrapped inside their own columns."""
    whats = textwrap.wrap(what, _WHAT_WIDTH, break_on_hyphens=False) or [""]
    results = textwrap.wrap(came_back, _RESULT_WIDTH) or [""]
    height = max(len(whats), len(results))
    columns = (
        ([number], f">{_NUMBER_WIDTH}"),
        ([tool], f"<{_TOOL_WIDTH}"),
        (whats, f"<{_WHAT_WIDTH}"),
        (results, f"<{_RESULT_WIDTH}"),
        ([took], f">{_TIME_WIDTH}"),
    )
    return [
        _GAP.join(
            format(cell[line] if line < len(cell) else "", spec) for cell, spec in columns
        ).rstrip()
        for line in range(height)
    ]


def _note(text: str) -> list[str]:
    return textwrap.wrap(
        text,
        width=WIDTH,
        initial_indent=_NOTE_INDENT,
        subsequent_indent=_NOTE_INDENT + "  ",
        break_on_hyphens=False,
    )


# --- How it ended ----------------------------------------------------------------


def _why_it_stopped(run: RunResult) -> str:
    """The stop reason in plain words, and what was used up where that is why."""
    agent = run.mode == "agent"
    # What the fixed path needed from its last search, as `is_thin` reckons it.
    enough = min(run.thin_threshold, run.attempts[-1].limit) if run.attempts else 0
    match run.stop_reason:
        case "finished" if agent:
            return "the agent decided it was done"
        case "finished":
            # The rules finish for one of two reasons, and look for enough first.
            if is_thin(run.attempts[-1], run.thin_threshold):
                return (
                    f"the last search found fewer than {enough}, and nothing was left that the "
                    f"rules may loosen"
                )
            return f"the last search found enough, meaning {enough} or more"
        case "tool_budget":
            used = _plural(len(run.tool_calls), "tool call")
            return f"the agent had used all {used} it may make"
        case "search_budget" if agent:
            used = _plural(len(run.attempts), "search", "searches")
            return f"the agent had used all {used} it may make"
        case "search_budget" if run.relaxations:
            used = _plural(len(run.relaxations), "time")
            return (
                f"the last search found fewer than {enough}, and the rules had loosened filters "
                f"{used}, the most they may"
            )
        case "search_budget":
            return f"the search found fewer than {enough}, and loosening filters was turned off"
        case "cost_ceiling":
            return "the query had reached the most it may cost"
        case "timeout":
            return "the time allowed for searching ran out"
        case "error":
            return "the agent's last answer could not be used: refused, empty or cut short"


# The rank and distance columns; a listing's name starts after them, and its
# details line up under the name.
_RANK_WIDTH: Final = 4
_DISTANCE_WIDTH: Final = 6
_NAME_COLUMN: Final = _RANK_WIDTH + 2 + _DISTANCE_WIDTH + 2
_NO_BREAK: Final = "\u00a0"
_LISTING_HEADER: Final = f"{'#':>{_RANK_WIDTH}}  Distance (lower is closer)"


def _render_results(run: RunResult, names: LookupNames, *, redact: bool) -> list[str]:
    """How many were found, which filters they may not meet, and the first few of them."""
    candidates, attempts = run.candidates, run.attempts
    unmet = _render_unmet(run, names, redact=redact)
    if not attempts:
        why = "no search finished" if run.stop_reason == "timeout" else "nothing was searched"
        return [*_labelled("Results:", f"none: {why}"), *unmet]
    if not candidates:
        if all(attempt.found_all for attempt in attempts):
            found = "none: every searchable listing was checked, and none matches these searches"
            return [*_labelled("Results:", found), *unmet]
        caveat = ""
        if any(attempt.post_filtered for attempt in attempts):
            caveat = (
                ". Some conditions were checked after the scan, so listings meeting "
                "them may still exist beyond the closest ones searched"
            )
        # "Returned", not "matched": the index's own zero is not proof of none.
        return [*_labelled("Results:", f"none: no search returned a listing{caveat}"), *unmet]

    order = "closest first" if searched_one_text(attempts) else "the most recently found first"
    summary = f"{_plural(len(candidates), 'listing')}, {order}."
    # Each search's own count, because the candidates may come from several. One
    # that filled its limit hit its ceiling, which is not a count of matches.
    ceiling = max(
        (attempt.limit for attempt in attempts if attempt.rows >= attempt.limit), default=0
    )
    if ceiling:
        summary += f" A search stopped at its limit of {ceiling}, so more may match."
    if len(candidates) > SHOWN_CANDIDATES:
        everything = "--json --redact" if redact else "--json"
        summary += f" Showing {SHOWN_CANDIDATES}; {everything} has all."
    lines = [*_labelled("Results:", summary), *unmet, "", _LISTING_HEADER]
    for rank, candidate in enumerate(candidates[:SHOWN_CANDIDATES], start=1):
        lines += _render_candidate(rank, candidate, redact=redact)
    return lines


def _render_unmet(run: RunResult, names: LookupNames, *, redact: bool) -> list[str]:
    """Which of the request's filters the listings may not meet, however the run ended.

    Said every time, because a run that ``finished`` may have done so by dropping
    half of what was asked. Nothing is said only when the request set no filter.
    """
    asked = _describe_each(run.parsed.filters, names, redact=redact)
    if not asked:
        return []
    if not run.unmet_filters:
        return _labelled("Filters met:", "every listing here meets every filter in the request")
    unmet = ", ".join(asked[name] for name in run.unmet_filters)
    if not run.candidates:
        return _labelled("Not met:", f"{unmet}. Nothing was found that meets the request")
    return _labelled(
        "Not met:", f"{unmet}. The search loosened these, so some listings here may not meet them"
    )


def _render_candidate(rank: int, candidate: Candidate, *, redact: bool) -> list[str]:
    """Two lines: rank, distance and name, then the fields a filter can test."""
    head = f"{rank:>{_RANK_WIDTH}}  {candidate.distance:>{_DISTANCE_WIDTH}.3f}  "
    details = [
        "no price" if candidate.price_gbp is None else f"£{candidate.price_gbp:,.0f}/night",
        f"sleeps {candidate.accommodates}",
    ]
    if candidate.bedrooms is not None:
        details.append(_plural(candidate.bedrooms, "bedroom"))
    details += [_rated(candidate), candidate.room_type, candidate.neighbourhood]
    return [
        head + (REDACTED_NAME if redact else _fit(candidate.name, WIDTH - _NAME_COLUMN)),
        *_joined(details, " " * _NAME_COLUMN),
    ]


def _rated(candidate: Candidate) -> str:
    reviews = _plural(candidate.number_of_reviews, "review")
    if candidate.rating is not None:
        return f"{candidate.rating:.2f} from {reviews}"
    return f"unrated, {reviews}" if candidate.number_of_reviews else "no reviews"


def _joined(details: list[str], indent: str) -> list[str]:
    """``details`` on as few lines as they fit, broken between them and never inside one.

    A no-break space holds "Richmond upon Thames" together, and goes back to a space
    once wrapped.
    """
    wrapped = textwrap.wrap(
        " · ".join(detail.replace(" ", _NO_BREAK) for detail in details),
        width=WIDTH,
        initial_indent=indent,
        subsequent_indent=indent,
    )
    return [line.replace(_NO_BREAK, " ") for line in wrapped]


def _render_totals(run: RunResult) -> list[str]:
    """What the run took and cost, with Parse's share, the agent's and the answer's apart."""
    calls, searches = len(run.tool_calls), len(run.attempts)
    tools_ms = sum(call.latency_ms for call in run.tool_calls)
    took = (
        f"{_duration(run.elapsed_ms)}: parse {_duration(run.parse_ms)}, "
        f"{_plural(calls, 'tool call')} {_duration(tools_ms)} "
        f"({searches} of them {'a search' if searches == 1 else 'searches'})"
    )
    took += f", the answer {_describe_answer_times(run.answer_times)}"
    if run.mode == "agent":
        took += ", and the rest waiting for the agent to choose"
    if run.stop_reason == "timeout":
        took += f"{', or' if run.mode == 'agent' else ', and the rest'} on a call that was cut off"
    # A call to the model that timed out or failed may have been billed, and never came
    # back to be priced.
    unpriced = run.answer.no_reasons in ("timed_out", "call_failed") or (
        run.mode == "agent" and run.stop_reason == "timeout"
    )
    at_least = "at least " if unpriced else ""
    usage = run.usage.total_usage
    tokens = [f"{usage.input_tokens:,} input"]
    if usage.cache_write_tokens:
        tokens.append(f"{usage.cache_write_tokens:,} written to the cache")
    if usage.cache_read_tokens:
        tokens.append(f"{usage.cache_read_tokens:,} read from the cache")
    tokens.append(f"{usage.output_tokens:,} output")
    return [
        *_labelled("Took:", took),
        *_labelled("Cost:", f"{at_least}{describe_spend(run.usage)}"),
        *_labelled("Tokens:", ", ".join(tokens)),
    ]


def _describe_answer_times(times: AnswerTimes) -> str:
    parts = [f"ranking {_duration(times.rank_ms)}", f"reviews {_duration(times.reviews_ms)}"]
    if times.write_ms is not None:
        parts.append(f"the model {_duration(times.write_ms)}")
    return f"{_duration(times.total_ms)} ({', '.join(parts)})"


def _who_called(label: str) -> str:
    """The part of a run behind a label its calls are priced under."""
    parts = {"parse": "to parse", "agent": "by the agent", "answer": "for the answer"}
    return parts.get(label, f"for {label}")


def describe_spend(usage: UsageAccumulator) -> str:
    """The dollars and the model calls, split by which part of the run made them."""
    total = f"{dollars(usage.total_cost_usd)} for {_plural(usage.call_count, 'model call')}"
    costs = _shares(usage.cost_by_label(), usage.total_cost_usd)
    if not costs:
        return total
    if len(costs) == 1:
        return f"{total}, {_who_called(*costs)}"
    counts = Counter(call.label for call in usage.calls)
    shares = [
        f"{counts[label]} {_who_called(label)} ({dollars(cost)})" for label, cost in costs.items()
    ]
    return f"{total}: {', '.join(shares)}"


def _shares(costs: Mapping[str, float], total: float) -> dict[str, float]:
    """``costs`` rounded as :func:`dollars` prints them, so that they add up to ``total``.

    Each is the running total so far less the one before it, both rounded. Rounded one
    by one, the parts of a bill often miss its total by a unit. The last running total
    is ``total`` itself: added up in another order the same calls can land a hair away,
    which is enough to round differently.
    """
    shares: dict[str, float] = {}
    so_far = printed = 0.0
    for position, (label, cost) in enumerate(costs.items(), start=1):
        so_far = total if position == len(costs) else so_far + cost
        shares[label] = round(so_far, _DOLLAR_PLACES) - printed
        printed = round(so_far, _DOLLAR_PLACES)
    return shares


def dollars(amount: float) -> str:
    """To a thousandth of a cent. A parse read from the cache costs about $0.00008."""
    return f"${amount:.{_DOLLAR_PLACES}f}"


def dollar_limit(amount: float) -> str:
    """A limit as it was set, to the cent or as much further as it goes: $0.10, $0.004."""
    whole, _, cents = format(Decimal(repr(amount)), "f").partition(".")
    return f"${whole}.{cents:0<2}"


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
    if isinstance(value, int | float):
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
        "mode": run.mode,
        "parse": {
            "filters": filters_to_json(parsed.filters, names),
            "semantic_query": parsed.semantic_query,
            "suggested_amenities": list(parsed.suggested_amenities),
            "unsupported_constraints": [
                {"constraint": item.constraint, "reason": item.reason, "kind": item.kind}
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
        "relaxations": [
            {
                "reason": step.reason,
                "filters": filters_to_json(step.filters, names),
                "matches_before": step.matches_before,
                "matches_after": step.matches_after,
                "searched": number <= run.relaxations_searched,
            }
            for number, step in enumerate(run.relaxations, start=1)
        ],
        "stop_reason": run.stop_reason,
        "explanation": run.explanation,
        "unmet_filters": list(run.unmet_filters),
        "answer": _answer_to_json(run),
        "usage": _usage_to_json(run),
        "elapsed_ms": run.elapsed_ms,
    }


def filters_to_json(filters: Filters, names: LookupNames) -> dict[str, Any]:
    """Every filter field, constrained or not, with lookups as names.

    An unconstrained field is ``null`` or ``[]``, never absent, so a consumer
    reads the same keys from every run. ``stay_nights`` is left out: it is the
    ``max_minimum_nights`` of the request, or of the search if the request had none.
    """
    out: dict[str, Any] = {}
    for field in Filters.model_fields:
        value = getattr(filters, field)
        if field == "stay_nights":
            continue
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
                "from_index": branch_run.from_index,
            }
            for branch_run in attempt.branches
        ],
        "post_filter_columns": list(attempt.post_filter_columns),
        "null_excluding_columns": list(attempt.null_excluding_columns),
        "index_rows": attempt.index_rows,
        "exact": attempt.exact,
        "rows": attempt.rows,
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


def _answer_to_json(run: RunResult) -> dict[str, Any]:
    """The answer, its listings named by their place in ``candidates``, from 1."""
    answer, times = run.answer, run.answer_times
    places = {candidate.id: place for place, candidate in enumerate(run.candidates, start=1)}
    return {
        "opening": list(answer.opening),
        "recommendations": [
            {
                "candidate": places[item.listing.candidate.id],
                "meets_request": item.listing.meets_request,
                "trade": item.trade,
                "price": item.price,
                "amenities_listed": list(item.listed),
                "amenities_not_listed": list(item.not_listed),
                "reason": item.reason,
                "quotes": [
                    {"passages": list(quote.passages), "written": quote.written.isoformat()}
                    for quote in item.quotes
                ],
                "facts": list(item.facts),
                "reason_dropped": item.dropped,
                "has_reviews": item.has_reviews,
            }
            for item in answer.recommendations
        ],
        "no_reasons": answer.no_reasons,
        "cut_short": answer.cut_short,
        "reasons_dropped": list(answer.dropped),
        "evidence_dropped": list(answer.evidence_dropped),
        "rank_ms": times.rank_ms,
        "reviews_ms": times.reviews_ms,
        "write_ms": times.write_ms,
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
    "mode": SCALAR,
    "parse": {
        "filters": _FILTERS,
        "semantic_query": SCALAR,
        "suggested_amenities": SCALARS,
        "unsupported_constraints": Each({"constraint": SCALAR, "reason": SCALAR, "kind": SCALAR}),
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
                    "from_index": SCALAR,
                }
            ),
            "post_filter_columns": SCALARS,
            "null_excluding_columns": SCALARS,
            "index_rows": SCALAR,
            "exact": SCALAR,
            "rows": SCALAR,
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
    # Only the fixed path has any, and it writes them itself, from Parse's filters
    # and the vocabulary's names. No model has read a listing by then.
    "relaxations": Each(
        {
            "reason": SCALAR,
            "filters": _FILTERS,
            "matches_before": SCALAR,
            "matches_after": SCALAR,
            "searched": SCALAR,
        }
    ),
    "stop_reason": SCALAR,
    # Filter names, worked out by code. `explanation` is left out, and has to stay
    # out: the agent writes it after reading listing titles. The fixed path's is
    # written by code, and goes with it, so that one rule covers both modes.
    "unmet_filters": SCALARS,
    # What code wrote: the opening, which can quote the guest's own request and no more,
    # which candidate by its place in the list, what taking it gives up and its price, both
    # from what is already given with the candidate, amenities and stored facts by our names
    # for them, and the kinds of anything thrown away. Not a reason, which the model writes
    # after reading reviews, and not a guest's words or the date they were written.
    "answer": {
        "opening": SCALARS,
        "recommendations": Each(
            {
                "candidate": SCALAR,
                "meets_request": SCALAR,
                "trade": SCALAR,
                "price": SCALAR,
                "amenities_listed": SCALARS,
                "amenities_not_listed": SCALARS,
                "facts": SCALARS,
                "reason_dropped": SCALAR,
                "has_reviews": SCALAR,
            }
        ),
        "no_reasons": SCALAR,
        "cut_short": SCALAR,
        "reasons_dropped": SCALARS,
        "evidence_dropped": SCALARS,
        "rank_ms": SCALAR,
        "reviews_ms": SCALAR,
        "write_ms": SCALAR,
    },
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
