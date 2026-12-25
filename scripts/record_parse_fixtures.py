"""Record the Parse regression answers from the real API. This spends money.

Run it deliberately, from the repository root, when the Parse prompt, its
schema, its effort level, its output budget or the parse model has changed and
``tests/unit/test_parse_regression.py`` says the recordings are stale:

    SCOUT_LLM_BACKEND=anthropic uv run python scripts/record_parse_fixtures.py

``ANTHROPIC_API_KEY`` comes from the environment or ``.env``. A full run is
about two dozen calls on the default parse model; the script refuses to start if
the worst case would pass ``SCOUT_MAX_RUN_COST_USD``, and prints what it spent.

Before it records anything it makes two checks:

1. **A canary.** The first query is sent once. If the API refuses the request
   -- a 400 on the schema, the effort level, anything -- the script stops there
   instead of sending more requests that would fail the same way.
2. **A cache check.** The canary's exact request is sent again, and both calls'
   cache writes and reads are printed. A read on the second call is measured
   evidence that the prefix caches.

Then every query is parsed by the real Parse node, every call it makes is
captured, and the answers are compared with the expectations written in the
test. The queries the prompt was not adjusted for are counted apart. Each answer
is written to a staging directory as it arrives, and the recordings are replaced
only once every query has one, all at once, as one directory. A run that stops
-- an API error that outlasts one more try, a refusal, an answer from another
model, spend past the ceiling -- leaves the recordings untouched and keeps what
it paid for in the staging directory, whose path it prints. A query the model
parses wrongly is still recorded, and named, because a wrong answer is a finding
for the test to keep reporting, not something to re-roll until it passes.

Nothing here reads the database: the vocabulary is the fixture's own.
"""

from __future__ import annotations

import datetime
import json
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.unit.test_parse_regression import (  # noqa: E402
    EXPECTED,
    GROUNDING,
    PREFIX_FILE,
    QUERIES,
    RECORDED,
    UNSEEN,
    differences,
    first_request,
    recording_path,
    wire_messages,
    wire_prefix,
)

from scout.config import Settings, get_settings  # noqa: E402
from scout.graph.parse import ParseError, ParseResult, parse_query  # noqa: E402
from scout.llm.anthropic_backend import AnthropicBackend  # noqa: E402
from scout.llm.backend import (  # noqa: E402
    LlmApiError,
    LlmBackend,
    LlmError,
    LlmRefusalError,
    LlmRequest,
    LlmResponse,
    LlmResponseError,
    LlmSchemaError,
    RedactedThinkingBlock,
    ThinkingBlock,
)
from scout.llm.pricing import (  # noqa: E402
    UnknownModelError,
    Usage,
    cost_usd,
    model_alias,
)
from scout.llm.usage import UsageAccumulator  # noqa: E402

#: The most calls a run can ask for: canary, cache check, and two per query.
MAX_CALLS = 2 + 2 * len(QUERIES)

#: How many times one call can be attempted. A timed-out attempt may be billed.
ATTEMPTS_PER_CALL = 2

#: Long enough to hear why a schema was refused. The API spends up to three
#: minutes compiling one it has not seen before it answers "Schema is too
#: complex"; at the client's usual limit that reads as a network problem.
CALL_TIMEOUT_S = 300.0

#: The wait before trying a failed call again, so that the second try does not
#: meet the same overload.
RETRY_WAIT_S = 30.0

#: A generous worst case per call for the projection: a long prompt, and the
#: whole output budget spent.
WORST_CALL_INPUT_TOKENS = 8_000

CANARY = next(iter(QUERIES))
CANARY_FILE = "canary.unfinished.json"


def say(line: str) -> None:
    """One line of the run's report, on stdout."""
    sys.stdout.write(line + "\n")


class RecordingRefusedError(RuntimeError):
    """The run stopped. The committed recordings are unchanged."""


@dataclass
class Call:
    """One call as the fixture stores it: what went out and what came back."""

    messages: list[Any]
    model: str
    stop_reason: str
    text: str
    usage: Usage
    #: ``None`` where it could not be observed: a body that failed the schema
    #: comes back as an error carrying only its text, not its blocks.
    thinking_blocks: int | None
    #: Why there was no answer. Set only on the call that stopped a run, which
    #: is kept for reading and never becomes a recording.
    error: str | None = None

    def as_fixture(self) -> dict[str, Any]:
        stopped = {} if self.error is None else {"error": self.error}
        return {
            **stopped,
            "messages": self.messages,
            "response": {
                "model": self.model,
                "stop_reason": self.stop_reason,
                "text": self.text,
                "usage": {
                    "input_tokens": self.usage.input_tokens,
                    "output_tokens": self.usage.output_tokens,
                    "cache_read_tokens": self.usage.cache_read_tokens,
                    "cache_write_tokens": self.usage.cache_write_tokens,
                },
                # How many thinking blocks preceded the text. The blocks are not
                # kept: their signatures are opaque, bound to the account that
                # made them, and nothing in a replay can use them.
                "thinking_blocks": self.thinking_blocks,
            },
        }


def complete_with_one_retry(backend: LlmBackend, request: LlmRequest) -> LlmResponse:
    """One call, tried once more if the API failed in a way that may pass.

    The client's own retries are off, so this is the only one. Only the failed
    call is repeated, so nothing the model has already answered
    is ever asked again.
    """
    try:
        return backend.complete(request)
    except LlmApiError as exc:
        if not exc.retryable:
            raise
        say(f"  the API failed, trying the same call again in {RETRY_WAIT_S:.0f}s ({exc})")
    time.sleep(RETRY_WAIT_S)
    return backend.complete(request)


@dataclass
class Recorder:
    """Wraps the real backend. Keeps and prints every billed call as it happens."""

    inner: LlmBackend
    asked: str
    label: str
    spend: UsageAccumulator
    calls: list[Call] = field(default_factory=list)
    prefixes: list[dict[str, Any]] = field(default_factory=list)
    started: float = 0.0

    def complete(self, request: LlmRequest) -> LlmResponse:
        self.prefixes.append(wire_prefix(request))
        messages = wire_messages(request)
        self.started = time.perf_counter()
        try:
            response = complete_with_one_retry(self.inner, request)
        except LlmResponseError as exc:
            # Answered and billed, but not usable.
            if exc.model is None or exc.usage is None:
                # No call behind it, so nothing to keep. Parse might carry on to
                # its retry, and the recording would silently lose a call.
                raise RecordingRefusedError(
                    f"{type(exc).__name__} came back without the call behind it: {exc}"
                ) from exc
            if isinstance(exc, LlmSchemaError):
                # Parse feeds this back and asks once more, so it is part of the
                # recording. The boundary raises it only for a turn that
                # finished, and Scout sets no stop sequences: `end_turn`.
                self._keep(Call(messages, exc.model, "end_turn", exc.raw_output, exc.usage, None))
            else:
                stop = "refusal" if isinstance(exc, LlmRefusalError) else "unfinished"
                self._keep(Call(messages, exc.model, stop, "", exc.usage, None, error=str(exc)))
            raise
        thinking = sum(
            isinstance(block, (ThinkingBlock, RedactedThinkingBlock)) for block in response.content
        )
        self._keep(
            Call(
                messages,
                response.model,
                response.stop_reason,
                response.text,
                response.usage,
                thinking,
            )
        )
        return response

    def _keep(self, call: Call) -> None:
        """Kept and printed first, checked second: a paid call is never lost."""
        self.calls.append(call)
        say(describe(f"{self.label} #{len(self.calls)}", call.usage, call.model, call.stop_reason))
        thinking = "not observable" if call.thinking_blocks is None else call.thinking_blocks
        elapsed = time.perf_counter() - self.started
        say(f"  {'':<34} {elapsed:.1f}s, thinking blocks: {thinking}")
        if call.error is not None:
            say(f"  {'':<34} {call.error}")
        if model_alias(call.model) != self.asked:
            # Parse never sees this answer, so it is priced here instead.
            try:
                self.spend.record_usage("another model", call.model, call.usage)
            except UnknownModelError:
                say(f"  {'':<34} billed, but {call.model} has no known price")
            raise RecordingRefusedError(f"asked for {self.asked}, and {call.model} answered")


def refuse_unless_deliberate(settings: Settings) -> None:
    """The real backend, a key, the default model and a bounded cost, or nothing."""
    if settings.llm_backend != "anthropic":
        raise RecordingRefusedError(
            "SCOUT_LLM_BACKEND is not `anthropic`. Recording calls the paid API, so it "
            "runs only when that is chosen explicitly: "
            "SCOUT_LLM_BACKEND=anthropic uv run python scripts/record_parse_fixtures.py"
        )
    if settings.anthropic_api_key is None:
        raise RecordingRefusedError("ANTHROPIC_API_KEY is not set, in the environment or in .env")

    # The test accepts only recordings made on the model Parse runs by default,
    # so answers from an override would be paid for and then rejected.
    default = Settings.model_fields["model_parse"].default
    if settings.model_parse != default:
        raise RecordingRefusedError(
            f"SCOUT_MODEL_PARSE is {settings.model_parse}, not the default {default}; "
            f"the test accepts recordings from the default only. Unset it for this run."
        )

    worst = MAX_CALLS * ATTEMPTS_PER_CALL * worst_call_cost(settings)
    if worst > settings.max_run_cost_usd:
        raise RecordingRefusedError(
            f"a run could cost up to ${worst:.4f} on {settings.model_parse}, more than "
            f"SCOUT_MAX_RUN_COST_USD (${settings.max_run_cost_usd:.2f})"
        )
    say(
        f"recording on {settings.model_parse}: at most {MAX_CALLS} calls. With every retry "
        f"that could be billed, no more than ${worst:.4f}"
    )


def worst_call_cost(settings: Settings) -> float:
    """An upper bound on one call: a retry's prompt carries a whole rejected
    answer, and every prompt token is priced as a cache write, the dearest kind."""
    budget = first_request(CANARY, settings.model_parse).max_tokens
    return cost_usd(
        settings.model_parse,
        Usage(cache_write_tokens=WORST_CALL_INPUT_TOKENS + budget, output_tokens=budget),
    )


def recording_backend(settings: Settings) -> LlmBackend:
    """The real backend with a long wait. This script does its own retrying."""
    return AnthropicBackend(
        settings.require_anthropic_key(), timeout_s=CALL_TIMEOUT_S, max_retries=0
    )


def describe(label: str, usage: Usage, model: str, stop_reason: str) -> str:
    prompt = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
    return (
        f"  {label:<34} {stop_reason:<10} {model:<18} prompt {prompt:>5} "
        f"(input {usage.input_tokens:>4}, cache write {usage.cache_write_tokens:>5}, "
        f"cache read {usage.cache_read_tokens:>5})  output {usage.output_tokens:>5}"
    )


def canary_and_cache_check(
    backend: LlmBackend, settings: Settings, spend: UsageAccumulator, staging: Path
) -> dict[str, Any]:
    """One call that must be answered, then the same call again to see the cache.

    Returns the request's prefix as it was sent, which is what the recording is
    filed under. The run stops here on a refused request, a refusal, or a turn
    cut short, since each would recur on the query itself. An answer that fails
    the schema does not stop it: that is the model's answer, and Parse retries it.
    """
    request = first_request(CANARY, settings.model_parse)
    say(f"canary: {CANARY!r}")
    recorder = Recorder(backend, settings.model_parse, "canary, then the same again", spend)
    for label in ("canary", "cache check"):
        try:
            try:
                response = recorder.complete(request)
            finally:
                # Kept while the run lasts, so that a stop here loses nothing paid for.
                kept = {
                    "query": QUERIES[CANARY],
                    "calls": [call.as_fixture() for call in recorder.calls],
                }
                (staging / CANARY_FILE).write_text(dump(kept), encoding="utf-8")
        except LlmSchemaError as exc:
            spend.record_failure("canary", exc)
            say(f"  {label}: answered, but not in the schema ({exc})")
            continue
        except LlmError as exc:
            if isinstance(exc, LlmResponseError):
                spend.record_failure("canary", exc)
            raise RecordingRefusedError(
                f"the {label} call failed, so nothing was recorded: {type(exc).__name__}: {exc}"
            ) from exc
        spend.record("canary", response)

    first, second = (call.usage for call in recorder.calls)
    prompt = first.input_tokens + first.cache_read_tokens + first.cache_write_tokens
    say(f"  measured prompt on the first call: {prompt} tokens")
    if second.cache_read_tokens > 0:
        say(f"  the prefix cached: {second.cache_read_tokens} tokens read on the second call")
    else:
        say("  the prefix did NOT cache: the second call read 0 tokens from the cache")
    return wire_prefix(request)


def record_one(
    slug: str, recorder: Recorder, settings: Settings, spend: UsageAccumulator
) -> ParseResult | ParseError:
    """One query through the real Parse node. ``recorder`` holds every call it made."""
    try:
        outcome: ParseResult | ParseError = parse_query(
            QUERIES[slug], backend=recorder, grounding=GROUNDING, settings=settings, usage=spend
        )
    except ParseError as exc:
        # Two answers in a row failed validation. That is the model's answer to
        # this query, and the test should keep saying so.
        outcome = exc
    except LlmError as exc:
        raise RecordingRefusedError(
            f"{slug}: no answer to record: {type(exc).__name__}: {exc}"
        ) from exc
    if any(prefix != recorder.prefixes[0] for prefix in recorder.prefixes):
        raise RecordingRefusedError(f"{slug}: Parse's retry changed the request prefix")
    return outcome


def record_all(
    backend: LlmBackend, settings: Settings, spend: UsageAccumulator, staging: Path
) -> list[str]:
    """Every query, each written to ``staging`` the moment it is answered.

    Returns the models that answered. A run that stops partway leaves what it
    paid for in ``staging``, the unfinished query's calls included.
    """
    served: set[str] = set()
    met: set[str] = set()
    say("recording:")
    for slug in QUERIES:
        recorder = Recorder(backend, settings.model_parse, slug, spend)
        name = f"{slug}.unfinished.json"
        try:
            outcome = record_one(slug, recorder, settings, spend)
            name = recording_path(slug).name
        finally:
            if recorder.calls:
                fixture = {
                    "query": QUERIES[slug],
                    "calls": [call.as_fixture() for call in recorder.calls],
                }
                (staging / name).write_text(dump(fixture), encoding="utf-8")

        served.update(call.model for call in recorder.calls)
        if report(slug, outcome):
            met.add(slug)
        if spend.total_cost_usd > settings.max_run_cost_usd:
            raise RecordingRefusedError(
                f"spent ${spend.total_cost_usd:.4f}, past SCOUT_MAX_RUN_COST_USD"
            )

    seen = QUERIES.keys() - UNSEEN
    say(f"met their expectation: {len(met & seen)} of {len(seen)} queries seen before")
    say(f"met their expectation: {len(met & UNSEEN)} of {len(UNSEEN)} unseen queries")
    say(f"spent ${spend.total_cost_usd:.6f} on {spend.call_count} calls, canary included")
    return sorted(served)


def report(slug: str, outcome: ParseResult | ParseError) -> bool:
    """Say how the answer compares with its expectation, and whether it met it."""
    problems = differences(EXPECTED[slug], outcome)
    if not problems:
        say(f"  {slug}: as expected")
        return True
    say(f"  {slug}: DIFFERS FROM THE EXPECTATION")
    for problem in problems:
        say(f"    {problem}")
    return False


def retired_path() -> Path:
    return RECORDED.with_name(RECORDED.name + ".old")


def tidy_up_after_an_earlier_run() -> None:
    """Clear what an interrupted swap left, before anything is paid for.

    If the recordings themselves are missing, the set-aside copy *is* the
    recordings, and is put back rather than deleted.
    """
    retired = retired_path()
    if not retired.exists():
        return
    if RECORDED.exists():
        shutil.rmtree(retired)
    else:
        retired.rename(RECORDED)


def swap_in(staging: Path) -> None:
    """Replace the recordings with ``staging`` whole: the old aside, the new in.

    Two renames, so a reader sees one recording, never parts of two. If the
    second fails the old one is put back, and the caller keeps ``staging``.
    """
    retired = retired_path()
    # mkdtemp makes a directory only its owner can read.
    staging.chmod(0o755)
    if RECORDED.exists():
        RECORDED.rename(retired)
    try:
        staging.rename(RECORDED)
    except BaseException:  # Ctrl-C between the two renames included
        if retired.exists() and not RECORDED.exists():
            retired.rename(RECORDED)
        raise
    if retired.exists():
        try:
            shutil.rmtree(retired)
        except OSError as exc:
            # The new recordings are in place; only the tidying up failed.
            say(f"  warning: could not delete {retired}: {exc}")


def dump(value: object) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"


def report_stop(spend: UsageAccumulator, staging: Path | None) -> None:
    """What an unfinished run cost, and where the answers it paid for are."""
    if spend.call_count:
        sys.stderr.write(f"spent ${spend.total_cost_usd:.6f} on {spend.call_count} calls\n")
    if staging is not None and staging.exists() and spend.call_count:
        sys.stderr.write(
            f"the answers already paid for are kept in {staging}, for reading. "
            f"Delete it when done.\n"
        )
    if retired_path().exists() and not RECORDED.exists():
        sys.stderr.write(f"the previous recordings are in {retired_path()}; the next run\n")
        sys.stderr.write("puts them back before it does anything else.\n")


def record(settings: Settings, spend: UsageAccumulator) -> None:
    """The whole run. However it ends short of the swap, it says what it cost."""
    staging: Path | None = None
    finished = False
    try:
        refuse_unless_deliberate(settings)
        tidy_up_after_an_earlier_run()
        backend = recording_backend(settings)
        RECORDED.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".recording-", dir=RECORDED.parent))
        wire = canary_and_cache_check(backend, settings, spend, staging)
        served = record_all(backend, settings, spend, staging)
        prefix = {
            "recorded_on": datetime.date.today().isoformat(),
            "model": settings.model_parse,
            "served_by": served,
            "wire": wire,
        }
        (staging / PREFIX_FILE.name).write_text(dump(prefix), encoding="utf-8")
        (staging / CANARY_FILE).unlink()  # checks, not recordings
        swap_in(staging)
        finished = True
    finally:
        # Ctrl-C and unexpected errors included; they carry on after this.
        if not finished:
            report_stop(spend, staging)


def main() -> int:
    try:
        record(get_settings(), UsageAccumulator())
    except (RecordingRefusedError, OSError) as exc:
        sys.stderr.write(f"not recorded: {exc}\n")
        return 1
    say(f"wrote {len(QUERIES)} recordings and {PREFIX_FILE.name} under {RECORDED}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
