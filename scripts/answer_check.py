"""Ask the real model for a few answers and keep all it said. With `--send`, this spends money.

Run it from the repository root when the answer's prompt, its documents, its effort level
or the answer model has changed, against a database `scout data index` built. It needs the
`embed` extra (`uv sync --extra embed`).

    uv run python scripts/answer_check.py --eval hackney-four-nights-total lambeth-for-three
    SCOUT_LLM_BACKEND=anthropic uv run python scripts/answer_check.py --send --eval ...

**Without `--send` it calls nothing.** It searches, builds the exact request each answer
would send, writes it down, and says what sending it would cost.

A request comes from one of two places, and neither is parsed again, so each costs one
call and the search behind it is the same every time:

- `--eval`: a query of the eval set, with the filters and reference text written there.
- `--run`: a file `scout ask --json` printed. Its searches are run again.

Each answer is checked by the code `scout ask` uses, not by a copy of it. For each request
a `.json` file keeps the request as sent, the response as it came, the tokens and the
cost, and a `.txt` file has the answer, the evidence thrown away and everything the model
read, for a person to judge. **Both hold listing titles and review text**, so they go
under `data/`, which git ignores, or outside the repository. What is printed names no
listing.

Two limits are checked before every call, and the run stops at the first one it reaches:
`--max-calls`, and `--max-usd`, which the money already spent and the most the next call
could cost must fit in together. A call that fails is not made again, and one that may
have been billed without an answer counts as the most it could have cost.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import anthropic
import psycopg
from pydantic import ValidationError

from scout.config import Settings, get_settings
from scout.evaluation.queries import DEFAULT_QUERIES, EvalSetError, load_eval_set
from scout.graph.answer import (
    Brief,
    Passage,
    Reply,
    answer_from,
    answer_without_reasons,
    build_request,
    check_evidence,
    shortlist,
    wanted_amenities,
    why_no_reasons,
)
from scout.graph.build import open_services
from scout.graph.evidence import fetch_evidence, rank_candidates
from scout.graph.limits import ANSWER_READS_S, answer_call_s
from scout.graph.parse import Grounding, ParseResult, UnsupportedConstraint
from scout.graph.state import Services, gather_candidates
from scout.graph.trace import SCHEMA_VERSION, render_answer
from scout.llm.anthropic_backend import DEFAULT_TIMEOUT_S, AnthropicBackend, to_create_params
from scout.llm.backend import (
    LlmApiError,
    LlmBackend,
    LlmRequest,
    LlmResponse,
    LlmResponseError,
)
from scout.llm.fake_backend import FakeBackend
from scout.llm.pricing import UnknownModelError, Usage, cost_usd, rate_for
from scout.retrieval.filters import Filters
from scout.retrieval.vocabulary import NamedFilters, resolve_names
from scout.tools.search import MAX_SEARCH_LIMIT

ROOT = Path(__file__).resolve().parents[1]

#: How many bytes of a request make a token. English is about four and Chinese about two,
#: and the names and brackets of JSON fewer, so the first is a fair guess and the second a
#: safe one.
LIKELY_BYTES_PER_TOKEN = 3
FEWEST_BYTES_PER_TOKEN = 2

#: What the API may add to a prompt to explain the schema. The documentation gives no
#: figure, only that it raises the input "slightly".
MOST_ADDED_TOKENS = 2_000

#: The mean of the first five real answers, thinking included, was 1,357. They thought at
#: `medium` and cited as prose. Thinking less and copying out evidence pull either way.
LIKELY_OUTPUT_TOKENS = 1_400


class CheckError(RuntimeError):
    """The check cannot run, or had to stop."""


def say(line: str = "") -> None:
    """One line of the report. Names no listing, so it can be pasted anywhere."""
    sys.stdout.write(line + "\n")


# --- What is asked ---------------------------------------------------------------


@dataclass(frozen=True)
class Ask:
    """One request, already parsed, and the searches that find listings for it."""

    name: str
    query: str
    parsed: ParseResult
    searches: tuple[tuple[Filters, str, int], ...]


def grounded(named: NamedFilters, grounding: Grounding, where: str) -> Filters:
    resolved = resolve_names(named, grounding)
    if resolved.unknown:
        names = ", ".join(item.value for item in resolved.unknown)
        raise CheckError(f"{where} uses names this database does not hold: {names}")
    return resolved.filters


def from_eval_set(slugs: Sequence[str], grounding: Grounding) -> list[Ask]:
    """Queries of the eval set, searched once as asked, the way fixed mode starts."""
    known = {query.slug: query for query in load_eval_set(ROOT / DEFAULT_QUERIES)}
    asks = []
    for slug in slugs:
        if slug not in known:
            raise CheckError(f"the eval set has no query {slug!r}")
        query = known[slug]
        filters = grounded(query.filters, grounding, slug)
        parsed = ParseResult(
            filters=filters,
            semantic_query=query.semantic_query,
            unsupported_constraints=tuple(
                UnsupportedConstraint(constraint=ask, reason="no filter expresses it")
                for ask in query.unsupported
            ),
            ungrounded=(),
        )
        asks.append(
            Ask(slug, query.text, parsed, ((filters, query.semantic_query, MAX_SEARCH_LIMIT),))
        )
    return asks


def from_saved_run(path: Path, grounding: Grounding) -> Ask:
    """A run `scout ask --json` printed, its searches ready to run again."""
    try:
        run = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckError(f"could not read the run at {path}: {exc}") from exc
    if run.get("schema_version") != SCHEMA_VERSION or run.get("redacted"):
        raise CheckError(
            f"{path} is not a run this can search again: it has to be the whole of what "
            f"`scout ask --json` prints at schema version {SCHEMA_VERSION}, without --redact"
        )

    def filters_of(saved: dict[str, Any]) -> Filters:
        named = {name: saved[name] for name in NamedFilters.model_fields}
        return grounded(NamedFilters.model_validate(named), grounding, str(path))

    parse = run["parse"]
    return Ask(
        name=f"run-{path.parent.name}-{path.stem}",
        query=run["query"],
        parsed=ParseResult(
            filters=filters_of(parse["filters"]),
            semantic_query=parse["semantic_query"],
            unsupported_constraints=tuple(
                UnsupportedConstraint(**item) for item in parse["unsupported_constraints"]
            ),
            ungrounded=(),
            suggested_amenities=tuple(parse["suggested_amenities"]),
        ),
        searches=tuple(
            (filters_of(attempt["filters"]), attempt["semantic_query"], attempt["limit"])
            for attempt in run["attempts"]
        ),
    )


def brief_for(ask: Ask, services: Services) -> Brief:
    """Everything between the searches and the model, as an answer goes through it."""
    source = services.retriever
    searches = [source.search(filters, text, limit=limit) for filters, text, limit in ask.searches]
    found = rank_candidates(gather_candidates(searches), ask.parsed, retriever=source)
    return Brief(
        query=ask.query,
        parsed=ask.parsed,
        attempts=tuple(search.attempt for search in searches),
        found=found,
        considered=fetch_evidence(
            shortlist(found, ask.parsed.filters),
            source=source,
            amenities=wanted_amenities(ask.parsed),
        ),
    )


# --- What it costs, and when to stop ----------------------------------------------


def prompt_bytes(request: LlmRequest) -> int:
    return len(json.dumps(to_create_params(request), ensure_ascii=False).encode())


def likely_cost(request: LlmRequest) -> float:
    prompt = prompt_bytes(request) // LIKELY_BYTES_PER_TOKEN
    return cost_usd(request.model, Usage(input_tokens=prompt, output_tokens=LIKELY_OUTPUT_TOKENS))


def most_it_could_cost(request: LlmRequest) -> float:
    """An upper bound: a dense prompt, all of it written to the cache, and a full reply."""
    prompt = prompt_bytes(request) // FEWEST_BYTES_PER_TOKEN + MOST_ADDED_TOKENS
    return cost_usd(
        request.model, Usage(cache_write_tokens=prompt, output_tokens=request.max_tokens)
    )


@dataclass
class Purse:
    """What may be spent, and what has been."""

    max_calls: int
    max_usd: float
    calls: int = 0
    spent_usd: float = 0.0

    def refusal(self, worst_usd: float) -> str | None:
        """Why the next call may not be made, or ``None`` if it may."""
        if self.calls >= self.max_calls:
            return f"--max-calls {self.max_calls} have been made"
        if self.spent_usd + worst_usd > self.max_usd:
            return (
                f"the next call could cost ${worst_usd:.5f}, which with the ${self.spent_usd:.5f} "
                f"spent would pass --max-usd {self.max_usd}"
            )
        return None


class Recorder:
    """The SDK's client, keeping each response as it came, before Scout reads it.

    So a reply Scout cannot read is still there to look at. It was paid for.
    """

    def __init__(self, client: anthropic.Anthropic) -> None:
        self._client = client
        self.response: dict[str, Any] | None = None

    @property
    def messages(self) -> Recorder:
        return self

    def create(self, **params: Any) -> Any:
        self.response = None
        message = self._client.messages.create(**params)
        self.response = message.to_dict()
        return message


# --- The check -----------------------------------------------------------------------


@dataclass(frozen=True)
class Sender:
    """What makes the calls: the model, the money, and a note of what came back."""

    backend: LlmBackend
    purse: Purse
    recorder: Recorder | None = None


def check(asks: Iterable[Ask], services: Services, out: Path, sender: Sender | None) -> bool:
    """Ask each request once, or with no ``sender`` only write down what would be sent.

    Returns whether every request was dealt with. ``False`` means a limit or a failed
    call stopped it. Everything already paid for has been written.
    """
    for number, ask in enumerate(asks, start=1):
        brief = brief_for(ask, services)
        if not brief.considered:
            say(f"{number} {ask.name}: nothing was found, so an answer would make no call")
            continue
        request = build_request(brief, model=services.settings.model_answer)
        reviews = sum(len(evidence.reviews) for evidence in brief.considered)
        say(
            f"{number} {ask.name}: {len(brief.considered)} listings of {len(brief.found)} found, "
            f"{reviews} reviews. About ${likely_cost(request):.5f}, at most "
            f"${most_it_could_cost(request):.5f}"
        )
        path = out / f"{number:02}-{ask.name}"
        record = {"name": ask.name, "query": ask.query, "request": to_create_params(request)}
        if sender is None:
            keep(path, record, "Not sent: a dry run.")
            continue
        refusal = sender.purse.refusal(most_it_could_cost(request))
        if refusal is not None:
            say(f"stopped before {ask.name}: {refusal}")
            return False
        if not send(request, brief, path, record, sender, services.settings):
            return False
    return True


def send(
    request: LlmRequest,
    brief: Brief,
    path: Path,
    record: dict[str, Any],
    sender: Sender,
    settings: Settings,
) -> bool:
    """Make the one call, and keep what came of it. ``False`` if the run should stop there."""
    record["sent_at"] = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    sender.purse.calls += 1
    started = time.perf_counter()
    came_back: LlmResponse | LlmApiError | LlmResponseError
    try:
        came_back = sender.backend.complete(request)
    except (LlmApiError, LlmResponseError) as exc:
        came_back = exc
    seconds = time.perf_counter() - started
    if isinstance(came_back, LlmApiError) or came_back.model is None or came_back.usage is None:
        # No answer came back to price, and it may have been billed. Count the most.
        usage, cost = None, most_it_could_cost(request)
    else:
        usage, cost = came_back.usage, cost_usd(came_back.model, came_back.usage)
    sender.purse.spent_usd += cost
    record |= {
        "response": None if sender.recorder is None else sender.recorder.response,
        "seconds": round(seconds, 2),
        "usage": None if usage is None else dataclasses.asdict(usage),
        "cost_usd": cost,
        "cost_is_a_ceiling": usage is None,
    }
    # Before anything reads it, so that no paid reply is lost to a bug in the reading.
    keep(path, record, "Answered, and not read yet.")
    allowed_s = answer_call_s(settings.answer_timeout_s - ANSWER_READS_S) or 0.0
    late = "" if seconds <= allowed_s else f" (a run may only have {allowed_s:g})"
    if not isinstance(came_back, LlmResponse):
        kind = type(came_back).__name__
        record["error"] = f"{kind}: {came_back}"
        answer = answer_without_reasons(brief, why_no_reasons(came_back))
        keep(path, record, f"{record['error']}\n\n{render_answer(answer)}")
        say(f"  {kind} after {seconds:.1f} s{late}, counted as ${cost:.5f}")
        # A reply that could not be used is a finding, and the next may be fine. A call
        # that failed would most likely fail again, and may be billed again.
        return isinstance(came_back, LlmResponseError)

    answer = answer_from(brief, came_back)
    evidence = check_each_piece(brief, came_back)
    kept = sum(item.reason is not None for item in answer.recommendations)
    record["read"] = {
        "evidence": evidence,
        "reasons_kept": kept,
        "reasons_dropped": list(answer.dropped),
        "no_reasons": answer.no_reasons,
    }
    bad = [piece for piece in evidence if piece["dropped"] is not None]
    page = [render_answer(answer), "", f"Evidence thrown away: {len(bad)} of {len(evidence)}"]
    page += [
        f"  {piece['dropped']}, for listing {piece['listing']}: {piece['document']}: "
        f"{piece['words']}"
        for piece in bad
    ]
    keep(path, record, "\n".join(page))
    unwritten = "" if answer.no_reasons is None else f"NO REASONS: {answer.no_reasons}. "
    say(
        f"  {seconds:.1f} s{late}. {unwritten}{kept} reasons kept, thrown away: "
        f"{', '.join(answer.dropped) or 'none'}. {len(evidence)} pieces of evidence, thrown "
        f"away: {', '.join(piece['dropped'] for piece in bad) or 'none'}. "
        f"{came_back.usage.input_tokens} tokens in, {came_back.usage.output_tokens} of "
        f"{request.max_tokens} out{thinking(sender.recorder)}, ${cost:.5f}"
    )
    return True


def check_each_piece(brief: Brief, response: LlmResponse) -> list[dict[str, Any]]:
    """Every piece of evidence in a reply, and why it was thrown away if it was."""
    try:
        reply = Reply.model_validate(response.json_output)
    except ValidationError:
        return []  # Nor could the answer read it, and that is what is reported.
    sources = brief.sources()
    return [
        {
            "listing": picked.listing,
            **piece.model_dump(),
            "dropped": None if isinstance(found, Passage) else found,
        }
        for picked in reply.recommendations
        for piece, found in zip(picked.evidence, check_evidence(picked, sources), strict=True)
    ]


def thinking(recorder: Recorder | None) -> str:
    """How much of the reply was thinking, if the API said."""
    usage = ((recorder and recorder.response) or {}).get("usage") or {}
    tokens = (usage.get("output_tokens_details") or {}).get("thinking_tokens")
    return "" if tokens is None else f" ({tokens} of them thinking)"


def keep(path: Path, record: dict[str, Any], answer: str) -> None:
    """The record for code, and beside it a page for a person to judge the answer from."""
    path.with_suffix(".json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    ((sent,),) = (message["content"] for message in cast(Any, record["request"])["messages"])
    page = [f"Request: {record['query']}", "", answer, "", "What the model read:", "", sent["text"]]
    path.with_suffix(".txt").write_text("\n".join(page) + "\n", encoding="utf-8")


# --- The command ------------------------------------------------------------------------


def folder_for(chosen: Path | None) -> Path:
    """Where the files go, refusing any place git would let them be committed from."""
    if chosen is None:
        stamp = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H%M%SZ")
        chosen = ROOT / "data" / "answer-check" / stamp
    folder = chosen.resolve()
    if folder.is_relative_to(ROOT) and not folder.is_relative_to(ROOT / "data"):
        raise CheckError(
            f"{chosen} is in the repository, and these files hold listing titles and reviews; "
            f"use a folder under data/, which is ignored, or one outside"
        )
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise CheckError(f"{chosen} already holds files, and a reply in it may have been paid for")
    return folder


def paid_sender(settings: Settings, purse: Purse) -> Sender:
    """The paid API, trying each call once, or a refusal unless it was chosen on purpose."""
    if settings.llm_backend != "anthropic":
        raise CheckError("--send calls the paid API, so it also needs SCOUT_LLM_BACKEND=anthropic")
    key = settings.require_anthropic_key()
    client = anthropic.Anthropic(
        api_key=key.get_secret_value(), timeout=DEFAULT_TIMEOUT_S, max_retries=0
    )
    recorder = Recorder(client)
    backend = AnthropicBackend(key, client=cast(anthropic.Anthropic, recorder))
    return Sender(backend, purse, recorder)


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--eval", nargs="+", default=[], metavar="SLUG", help="eval queries")
    parser.add_argument(
        "--run", nargs="+", default=[], type=Path, metavar="FILE", help="saved `--json` runs"
    )
    parser.add_argument("--send", action="store_true", help="make the calls. This spends money")
    parser.add_argument("--max-calls", type=int, default=5, help="the most calls to make (5)")
    parser.add_argument("--max-usd", type=float, default=0.02, help="the most to spend (0.02)")
    parser.add_argument("--out", type=Path, help="where to write (data/answer-check/<time>)")
    chosen = parser.parse_args(arguments)
    if not (chosen.eval or chosen.run):
        parser.error("nothing to ask: give --eval, --run or both")

    settings = get_settings()
    purse = Purse(max_calls=chosen.max_calls, max_usd=chosen.max_usd)
    done = False
    try:
        rate_for(settings.model_answer)
        sender = paid_sender(settings, purse) if chosen.send else None
        out = folder_for(chosen.out)
        say(f"writing to {out}")
        with open_services(settings, FakeBackend()) as services:
            asks = [
                *(from_saved_run(path, services.grounding) for path in chosen.run),
                *from_eval_set(chosen.eval, services.grounding),
            ]
            done = check(asks, services, out, sender)
    except (RuntimeError, EvalSetError, UnknownModelError, psycopg.Error, OSError) as exc:
        # Each error Scout raises for a database, an index or a model that is not there
        # is one of these. Anything else is a bug, and shows its traceback.
        sys.stderr.write(f"the check failed: {type(exc).__name__}: {exc}\n")
    say(f"{purse.calls} calls, ${purse.spent_usd:.5f}")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
