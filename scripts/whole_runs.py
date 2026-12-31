"""Ask Scout each request in `whole_runs.txt`, once. With `--send`, this spends money.

It is there to see whole runs end in an answer, before anyone is told that they do. Run it
as a module from the repository root, against a database whose listings are all embedded. It
needs the `embed` extra (`uv sync --extra embed`).

    uv run python -m scripts.whole_runs
    SCOUT_LLM_BACKEND=anthropic uv run python -m scripts.whole_runs --send

`--requests` takes another file. Once a batch has been read and something changed because of
it, its requests can show that the change works and not that answers are good. So each
round has new ones: `whole_runs_2.txt` is the second, and `whole_runs_3.txt` the third.

**Without `--send` it calls nothing.** Every request goes through the same code and leaves
the same files, with a stand-in for the model, whose choices mean nothing.

Each run is what `scout ask` does in agent mode with the settings in the environment: the
same calls to open the services, run the query and print it. The one difference is a lower
ceiling on what a run may spend (`--run-usd`).

**No request is asked twice**, whatever its answer is like. Two limits are checked before
each run, and the first one reached ends the batch: `--max-runs`, and `--max-usd`, which the
money already spent and the most the next run could cost, calls made again apart, must fit
in together. A call that
never came back, or was made again, may have been billed without saying so. Each counts as
the most a call could cost, and so does whatever ended a run that failed.

For each request, four files: the run as `scout ask --json` prints it and as `scout ask`
does, and both again with `--redact`. A run that failed leaves its error instead. **All but
the redacted two hold listing titles and review text**, so they go under `data/`, which git
ignores, or outside the repository. What is printed names no listing.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import psycopg
from scripts.answer_check import CheckError, Purse, folder_for, say

from scout.config import Settings, get_settings
from scout.graph.agent import AGENT_MAX_TOKENS
from scout.graph.build import open_services, run_query
from scout.graph.parse import ParseError
from scout.graph.prompts.answer import SYSTEM_PROMPT as ANSWER_PROMPT
from scout.graph.state import RunResult
from scout.graph.trace import LookupNames, redact_for_posting, render_run, run_to_json
from scout.llm import build_backend
from scout.llm.anthropic_backend import logger as backend_log
from scout.llm.backend import LlmBackend, LlmRequest, LlmResponseError, TextBlock
from scout.llm.fake_backend import FakeBackend, FakeTurn, json_turn, text_turn, tool_use_turn
from scout.llm.pricing import UnknownModelError, Usage, cost_usd, rate_for
from scout.llm.usage import UsageAccumulator

REQUESTS = Path(__file__).with_suffix(".txt")

#: The first ten came to $0.0016 on average before their answers, and an answer now to $0.0017.
LIKELY_RUN_USD = 0.0033

#: Nearly twice the longest prompt of the first twelve real runs, which was 10,674 tokens.
LONGEST_PROMPT_TOKENS = 20_000


def most_a_call_could_cost(settings: Settings) -> float:
    """At the agent's output limit, the largest of the three, and the dearest model's rate."""
    longest = Usage(cache_write_tokens=LONGEST_PROMPT_TOKENS, output_tokens=AGENT_MAX_TOKENS)
    models = (settings.model_parse, settings.model_agent, settings.model_answer)
    return max(cost_usd(model, longest) for model in models)


def most_a_run_could_cost(settings: Settings) -> float:
    """The ceiling, and two calls that never came back, which it cannot count.

    The agent's last, and then the answer's. A call made again is not in it, because there
    is no knowing how many there will be. It is counted once it has been.
    """
    return settings.max_query_cost_usd + 2 * most_a_call_could_cost(settings)


def stand_in(request: LlmRequest) -> FakeTurn:
    """A model for a dry run: no filters, one search, and the first listing recommended."""
    if request.system == ANSWER_PROMPT:
        (sent,) = (b.text for b in request.messages[0].content if isinstance(b, TextBlock))
        _, _, facts = sent.partition('<document id="listing 1 facts">\n')
        picked = {
            "evidence": [{"document": "listing 1 facts", "words": facts.splitlines()[0]}],
            "reason": "A stand-in for the model wrote this, in a dry run.",
            "listing": 1,
        }
        return json_turn({"first": picked, "second": None, "third": None})
    if request.response_schema is not None:
        return json_turn({"semantic_query": "a place to stay", "unsupported_constraints": []})
    if len(request.messages) == 1:
        return tool_use_turn("search_listings", {"semantic_query": "a place to stay"})
    return text_turn("A stand-in for the model wrote this, in a dry run.")


#: Why an answer has no reasons, when its call may have been billed and was not priced.
CUT_OFF = ("timed_out", "call_failed")


class CallsMadeAgain(logging.Handler):
    """Counts them, by the one warning the model's client gives."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.calls = 0

    def emit(self, record: logging.LogRecord) -> None:
        self.calls += 1


@dataclass(frozen=True)
class Batch:
    """What every run of the batch shares."""

    settings: Settings
    backend: LlmBackend
    purse: Purse
    out: Path
    paid: bool

    def run(self, number: int, query: str) -> None:
        """One request, once. Raises if the next would most likely fail the same way."""
        path = self.out / f"{number:02}"
        usage, again, started = UsageAccumulator(), CallsMadeAgain(), time.perf_counter()
        self.purse.calls += 1
        backend_log.addHandler(again)
        try:
            with open_services(self.settings, self.backend) as services:
                startup_ms = (time.perf_counter() - started) * 1000.0
                result = run_query(query, services, usage=usage)
        except (ParseError, LlmResponseError) as exc:
            # A reply Scout could not use says something about this request alone.
            self._failed(path, query, exc, self._pay(usage, again.calls))
            return
        except BaseException as exc:
            # The API, the database, a bug or Ctrl-C. What was spent is counted first, and
            # one call more, because any of them may have left one that never came back.
            self._failed(path, query, exc, self._pay(usage, again.calls + 1))
            if isinstance(exc, Exception):
                raise CheckError(f"run {number} failed, and its error file says why") from exc
            raise
        finally:
            backend_log.removeHandler(again)
        # The agent's last call and the answer's. A run can lose both.
        cut_off = (result.stop_reason == "timeout") + (result.answer.no_reasons in CUT_OFF)
        cost = self._pay(usage, again.calls + cut_off)
        keep(path, result, LookupNames.from_grounding(services.grounding), startup_ms)
        at_most = " at most" if again.calls or cut_off else ""
        say(f"{number} {summary(result)}, ${cost:.5f}{at_most}")

    def _pay(self, usage: UsageAccumulator, unpriced: int) -> float:
        """Count what a run cost, with ``unpriced`` calls that may have been billed too."""
        if not self.paid:
            return 0.0
        cost = usage.total_cost_usd + unpriced * most_a_call_could_cost(self.settings)
        self.purse.spent_usd += cost
        return cost

    def _failed(self, path: Path, query: str, exc: BaseException, cost: float) -> None:
        error = "".join(traceback.format_exception(exc))
        text = f"Request: {query}\nCounted as ${cost:.5f}\n\n{error}"
        path.with_suffix(".error.txt").write_text(text, encoding="utf-8")
        say(f"{int(path.name)} FAILED: {type(exc).__name__}, counted as ${cost:.5f}")


def keep(path: Path, result: RunResult, names: LookupNames, startup_ms: float) -> None:
    """The run in all four forms, the one the others could be made from first."""
    document = run_to_json(result, names)
    for name, shown in ((".json", document), (".redacted.json", redact_for_posting(document))):
        text = json.dumps(shown, indent=2, ensure_ascii=False)
        path.with_suffix(name).write_text(text + "\n", encoding="utf-8")
    for name, redact in ((".txt", False), (".redacted.txt", True)):
        text = render_run(result, names, startup_ms=startup_ms, redact=redact)
        path.with_suffix(name).write_text(text + "\n", encoding="utf-8")


def summary(result: RunResult) -> str:
    """How a run went, naming no listing and quoting nobody."""
    answer = result.answer
    reasons = sum(item.reason is not None for item in answer.recommendations)
    thrown_away = [*answer.dropped, *answer.evidence_dropped]
    return (
        f"{result.stop_reason}: {len(result.tool_calls)} tool calls, "
        f"{len(result.candidates)} listings found, {len(answer.recommendations)} recommended, "
        f"{reasons} with a reason{f' ({answer.no_reasons})' if answer.no_reasons else ''}"
        f"{' (reply cut short)' if answer.cut_short else ''}, "
        f"thrown away: {', '.join(thrown_away) or 'nothing'}. "
        f"{result.elapsed_ms / 1000:.1f} s, the answer {result.answer_times.total_ms / 1000:.1f} s"
    )


def requests_in(path: Path) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line and not line.startswith("#")]


def ask_each(batch: Batch, queries: Sequence[str], *, first: int = 1) -> bool:
    """Every request from number ``first``. ``False`` if a limit ended it."""
    for number, query in enumerate(queries, start=1):
        if number < first:
            continue
        refusal = batch.purse.refusal(most_a_run_could_cost(batch.settings))
        if refusal is not None:
            say(f"stopped before {number}: {refusal}")
            return False
        batch.run(number, query)
    return True


def settings_for(run_usd: float) -> Settings:
    """What the environment says, in agent mode, with a ceiling of ``run_usd``."""
    chosen = get_settings().model_copy(update={"mode": "agent", "max_query_cost_usd": run_usd})
    for model in (chosen.model_parse, chosen.model_agent, chosen.model_answer):
        rate_for(model)
    return chosen


def backend_for(settings: Settings, *, send: bool) -> LlmBackend:
    """The one `scout ask` would use, or the stand-in unless both ways to pay were chosen."""
    if not send:
        return FakeBackend(router=stand_in)
    if settings.llm_backend != "anthropic":
        raise CheckError("--send calls the paid API, so it also needs SCOUT_LLM_BACKEND=anthropic")
    return build_backend(settings)


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--send", action="store_true", help="call the model. This spends money")
    parser.add_argument("--requests", type=Path, default=REQUESTS, help="a file, one a line")
    parser.add_argument("--start", type=int, default=1, help="the first request to ask (1)")
    parser.add_argument("--max-runs", type=int, default=10, help="the most runs to make (10)")
    parser.add_argument("--max-usd", type=float, default=0.08, help="the most to spend (0.08)")
    parser.add_argument("--run-usd", type=float, default=0.015, help="a run's ceiling (0.015)")
    parser.add_argument("--out", type=Path, help="where to write (data/whole-runs/<time>)")
    chosen = parser.parse_args(arguments)

    purse = Purse(max_calls=chosen.max_runs, max_usd=chosen.max_usd)
    done = False
    try:
        settings = settings_for(chosen.run_usd)
        backend = backend_for(settings, send=chosen.send)
        queries = requests_in(chosen.requests)
        out = folder_for(chosen.out, "whole-runs")
        say(f"{'PAID' if chosen.send else 'a dry run, with no model'}, writing to {out}")
        say(
            f"a run costs about ${LIKELY_RUN_USD}, and at most "
            f"${most_a_run_could_cost(settings):.4f} unless a call is made again. The batch "
            f"stops before one that could take it past ${purse.max_usd}"
        )
        batch = Batch(settings, backend, purse, out, paid=chosen.send)
        done = ask_each(batch, queries, first=chosen.start)
    except (RuntimeError, ValueError, UnknownModelError, psycopg.Error, OSError) as exc:
        sys.stderr.write(f"the batch stopped: {type(exc).__name__}: {exc}\n")
    finally:
        say(f"{purse.calls} runs, ${purse.spent_usd:.5f}")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
