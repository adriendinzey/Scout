"""The one interface every node uses to reach Claude.

Nodes never ``import anthropic``. They take an :class:`LlmBackend` and call
:meth:`LlmBackend.complete`, so the same graph runs against the real API and
against :class:`~scout.llm.fake_backend.FakeBackend`. That is what keeps CI free
and makes a whole agent loop reproducible offline.

**One call shape, not two.** ``complete`` takes a message list that may already
contain ``tool_use`` and ``tool_result`` blocks and returns the assistant turn
plus its stop reason. Parse is the one-turn case of the same call — it passes no
tools. A single-shot "prompt in, text out" interface would have to be thrown away
the moment the agent node lands.

**Structured output is requested with the API's JSON-schema response format**
(``output_config.format``), not by asking for JSON in prose and not by forcing a
single-tool call. Prose is never parsed: when a caller passes a
``response_schema``, the backend hands back :attr:`LlmResponse.json_output`
already decoded, or raises :class:`LlmSchemaError`. A forced tool call would also
work, but the response format is enforced by the schema compiler rather than by
the model's goodwill, and it leaves ``tool_choice`` free for the agent loop.

**No failure here is reported as an empty result.** An API error, a refusal, and
a response that does not match the requested schema each raise a distinct,
catchable exception. The agent cannot tell "no listings matched" from "the call
failed", and would start relaxing filters to fix a broken network.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Final, Literal, Protocol, runtime_checkable

from scout.llm.pricing import Usage, model_alias

# Generous enough for a parse, a tool call, or a short cited answer without
# truncating mid-JSON; a caller that needs more passes its own. The default
# models think unless told not to -- Haiku 5.5 at `medium` effort when sent no
# level -- and reasoning is drawn from this same budget, so a node sets its own
# budget and effort together, as Parse does, rather than discover the default
# as a `max_tokens` stop reason.
DEFAULT_MAX_TOKENS = 4096

# Mirrors the API's own set. Scout does not collapse these into a bool, because
# "the model finished" and "the model ran out of room" must be told apart: a
# truncated search that reads like a complete one is the worst output Scout can
# produce, and the Answer node has to say which happened.
StopReason = Literal[
    "end_turn",
    "tool_use",
    "max_tokens",
    "stop_sequence",
    "pause_turn",
    "refusal",
    "model_context_window_exceeded",
]

#: Stop reasons that mean the model said what it wanted to say.
FINISHED_STOP_REASONS: frozenset[str] = frozenset({"end_turn", "stop_sequence"})

# How much the model thinks before it answers, sent as `output_config.effort`.
# Not every model takes it -- Haiku 4.5 rejects the field with a 400 -- so a
# request carries `None` unless its caller chose a level, and then nothing is
# sent. The level is rendered into the prompt, so changing it between requests
# can invalidate the cache -- on some models the cached system prompt too -- and
# a node fixes one level for every request it makes.
Effort = Literal["low", "medium", "high", "xhigh", "max"]

#: The models in Scout's rate table that take an effort level. An allowlist,
#: because the safe failure runs the other way: a model left off it is sent no
#: level and thinks at its own default, while a model wrongly on it rejects
#: every request. A test fails until each model in the rate table is placed.
EFFORT_MODELS: frozenset[str] = frozenset({"claude-haiku-5-5", "claude-sonnet-5", "claude-opus-5"})


#: The least time in which a call could plausibly be answered. With less than this
#: left, asking spends the time and most likely comes back with nothing.
WORTH_TRYING_S: Final = 5.0


def takes_effort(model: str) -> bool:
    """Whether ``model``, alias or dated snapshot, accepts ``output_config.effort``."""
    return model_alias(model) in EFFORT_MODELS


# --- Errors ----------------------------------------------------------------


class LlmError(Exception):
    """Base for every failure at the LLM boundary."""


class LlmApiError(LlmError):
    """The call itself failed: network, timeout, rate limit, 5xx, bad key.

    ``retryable`` distinguishes "try again" (429, 5xx, connection reset) from
    "this request will never work" (400, 401, 404), so a caller can back off
    without inspecting status codes it should not have to know about.
    """

    def __init__(self, message: str, *, retryable: bool, status_code: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


class LlmTimeoutError(LlmApiError):
    """No answer came back in the time the call was given.

    Its own type because what it means depends on the clock: for a query that
    has used up its time it is that limit being reached, and for one that has
    not it is the API failing like any other way. What the call cost is not
    known, and it may have been billed.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True)


class LlmResponseError(LlmError):
    """The call succeeded but the model returned something Scout cannot use.

    Carries what the call cost. A refused or unusable response is billed like any
    other, and dropping its tokens here would understate every run and let the
    per-query cost ceiling be quietly overrun by exactly the calls that went
    wrong most often.
    """

    def __init__(
        self, message: str, *, model: str | None = None, usage: Usage | None = None
    ) -> None:
        super().__init__(message)
        self.model = model
        self.usage = usage


class LlmSchemaError(LlmResponseError):
    """Output did not match the requested schema, or was not valid JSON.

    Carries the raw text so a caller can retry once with the failure fed back to
    the model, and so the trace records what the model actually said.
    """

    def __init__(
        self,
        message: str,
        *,
        raw_output: str,
        model: str | None = None,
        usage: Usage | None = None,
    ) -> None:
        super().__init__(message, model=model, usage=usage)
        self.raw_output = raw_output


class LlmRefusalError(LlmResponseError):
    """The model declined the request.

    A refusal is not an empty result. It ends the run with a stated reason.
    """

    def __init__(
        self,
        message: str,
        *,
        category: str | None = None,
        model: str | None = None,
        usage: Usage | None = None,
    ) -> None:
        super().__init__(message, model=model, usage=usage)
        self.category = category


class LlmEmptyResponseError(LlmResponseError):
    """The model finished its turn with nothing to act on.

    Either no content blocks at all, or thinking alone: Haiku 5.5 sometimes
    writes its whole answer into its thinking and ends the turn with no text
    and no tool call. A turn cut short before any answer is not this error; it
    is reported under the reason it stopped (see :func:`require_an_answer`).
    """


# --- Content blocks --------------------------------------------------------
#
# Scout models these itself rather than passing the SDK's block objects around,
# because the whole point of this layer is that nothing above it knows the
# Anthropic SDK exists. The translation lives in `anthropic_backend`.


@dataclass(frozen=True, slots=True)
class DocumentBlock:
    """Source material sent for the model to cite, always with citations on.

    Always on because the API refuses a request that mixes documents with
    citations on and off, and nothing in Scout sends one it does not want cited.
    """

    #: Shown to the model and never citable, so it may say what the document is.
    title: str
    #: What can be cited. A string is prose, which the API splits into sentences.
    #: A tuple is cited by the piece: each item is the least that can be cited.
    content: str | tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Citation:
    """A passage the API says a span of its answer rests on.

    The API builds it from the documents it was sent rather than from what the
    model typed. Whether it is a passage worth relying on, such as one from the
    right document, is for the caller to check.
    """

    #: Which of the request's documents, counted from 0 over every message.
    document: int
    #: From `start` up to but not including `end`: characters of a document sent as
    #: prose, and pieces of one sent in pieces.
    start: int
    end: int
    #: The passage, as the API copied it out.
    quote: str


@dataclass(frozen=True, slots=True)
class TextBlock:
    """A span of prose, and what it cites.

    A cited answer arrives as many of these, split in the middle of lines. Join
    their text with nothing between, not with :attr:`LlmResponse.text`.
    """

    text: str
    citations: tuple[Citation, ...] = ()


@dataclass(frozen=True, slots=True)
class ThinkingBlock:
    """Reasoning the model returned.

    Kept verbatim — signature included — because a thinking block replayed into a
    later turn of the same conversation must be byte-identical to the one the
    model produced.
    """

    thinking: str
    signature: str


@dataclass(frozen=True, slots=True)
class RedactedThinkingBlock:
    """Reasoning the API returned encrypted, because part of it was safety-redacted.

    Opaque, and kept verbatim for the same reason as :class:`ThinkingBlock`. A
    model that thinks by default can return one in any turn, and dropping it
    would make the turn unreplayable; raising on it would fail a turn whose
    answer is perfectly readable.
    """

    data: str


@dataclass(frozen=True, slots=True)
class ToolUseBlock:
    """The model asking for a tool, with the arguments it chose."""

    id: str
    name: str
    arguments: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class ToolResultBlock:
    """What running that tool produced, on its way back to the model.

    ``is_error`` carries a structured tool error — a bad filter, an unknown
    field — which the model is expected to read and correct. It is not how a
    system failure is reported; those raise.
    """

    tool_use_id: str
    content: str
    is_error: bool = False


ContentBlock = (
    TextBlock
    | DocumentBlock
    | ThinkingBlock
    | RedactedThinkingBlock
    | ToolUseBlock
    | ToolResultBlock
)

Role = Literal["user", "assistant"]


@dataclass(frozen=True, slots=True)
class Message:
    """One turn of the conversation."""

    role: Role
    content: tuple[ContentBlock, ...]

    @staticmethod
    def user(text: str) -> Message:
        """A plain user turn."""
        return Message(role="user", content=(TextBlock(text),))

    @staticmethod
    def assistant(*blocks: ContentBlock) -> Message:
        """An assistant turn, usually :meth:`LlmResponse.as_message`."""
        return Message(role="assistant", content=tuple(blocks))

    @staticmethod
    def tool_results(*results: ToolResultBlock) -> Message:
        """Tool results go back as a *user* turn, all of them in one message.

        Splitting results across several messages teaches the model to stop
        asking for tools in parallel.
        """
        return Message(role="user", content=tuple(results))


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """A tool offered to the model.

    ``input_schema`` is generated from the tool's Pydantic input model, so the
    schema the model sees and the validation the code applies cannot drift.
    """

    name: str
    description: str
    input_schema: Mapping[str, Any]


# --- The call --------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LlmRequest:
    """Everything one call needs, as a single value.

    A request is a value rather than a pile of keyword arguments so that it can
    be recorded, compared, and asserted on. The prompt cache is a *prefix* match:
    any byte change in ``system`` or ``tools`` silently invalidates it and the
    only symptom is a bigger bill, so a test that builds the request twice and
    compares is the cheap way to catch that.
    """

    model: str
    system: str
    messages: tuple[Message, ...]
    tools: tuple[ToolDefinition, ...] = ()
    response_schema: Mapping[str, Any] | None = None
    max_tokens: int = DEFAULT_MAX_TOKENS
    # The stable prefix — system prompt, grounding block, tool definitions — is
    # cached; the user's query sits after it in `messages` and never is. Turn
    # this off only to measure what caching is worth.
    cache_prefix: bool = True
    # `None` sends no effort at all, so the model runs at its own default and a
    # model without effort levels is not sent a field it would reject.
    effort: Effort | None = None
    # About the longest the whole call may take, retries and the waits between
    # them included; `None` leaves it to the client's own ceiling. Not part of
    # what the model is sent, so it may change from one turn to the next without
    # touching the cached prefix. A caller with a deadline sets it, because a
    # clock checked between calls cannot interrupt one.
    timeout_s: float | None = None


@dataclass(frozen=True, slots=True)
class LlmResponse:
    """One assistant turn, with what it cost and why it stopped."""

    model: str
    content: tuple[ContentBlock, ...]
    stop_reason: StopReason
    usage: Usage
    #: Decoded response body, present only when the request carried a schema.
    json_output: Mapping[str, Any] | None = None

    @property
    def text(self) -> str:
        """Every text block, a line each. Empty when the turn was only a tool call.

        Not for a cited answer, whose lines are split across blocks.
        """
        return "\n".join(block.text for block in self.content if isinstance(block, TextBlock))

    @property
    def tool_uses(self) -> tuple[ToolUseBlock, ...]:
        """The tools the model asked for, in the order it asked."""
        return tuple(block for block in self.content if isinstance(block, ToolUseBlock))

    @property
    def wants_tools(self) -> bool:
        """True when the model asked for a tool rather than finishing."""
        return self.stop_reason == "tool_use"

    @property
    def finished(self) -> bool:
        """True when the model stopped because it had said its piece."""
        return self.stop_reason in FINISHED_STOP_REASONS

    def as_message(self) -> Message:
        """This turn, ready to append to the next request's message list.

        As the model wrote it, but for two things that could not be sent back:
        a blank text block, which the API refuses, and a broken character (half
        of a surrogate pair), which cannot be encoded at all. Either would fail
        the next request and lose the run with it. Thinking blocks are never
        touched, because one is valid only exactly as it was produced. Citations
        are left behind, because no conversation of Scout's goes on past one.
        """
        return Message(
            role="assistant",
            content=tuple(_mended(block) for block in self.content if not _is_blank_text(block)),
        )


def _is_blank_text(block: ContentBlock) -> bool:
    return isinstance(block, TextBlock) and not block.text.strip()


def _mended(block: ContentBlock) -> ContentBlock:
    if isinstance(block, TextBlock):
        return TextBlock(_mend_text(block.text))
    if isinstance(block, ToolUseBlock):
        return replace(block, arguments=_mend_json(dict(block.arguments)))
    return block


def _mend_text(text: str) -> str:
    """``text`` with each lone surrogate replaced by U+FFFD. Any other text is unchanged."""
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


# Any: decoded JSON of whatever shape the model sent.
def _mend_json(value: Any) -> Any:
    if isinstance(value, str):
        return _mend_text(value)
    if isinstance(value, Mapping):
        return {_mend_text(str(key)): _mend_json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_mend_json(item) for item in value]
    return value


@runtime_checkable
class LlmBackend(Protocol):
    """What a node needs from Claude, and nothing else."""

    def complete(self, request: LlmRequest) -> LlmResponse:
        """Run one turn.

        Raises:
            LlmApiError: the call failed, or :func:`check_request` refused to make
                it; ``retryable`` says whether to try again.
            LlmTimeoutError: the call failed because no answer came in time.
            LlmRefusalError: the model declined.
            LlmEmptyResponseError: the turn finished with no content, or with
                thinking alone. On a schema-constrained request a missing body
                is an ``LlmSchemaError`` instead.
            LlmSchemaError: a schema was requested and the body did not match it.
        """
        ...


def check_request(request: LlmRequest) -> None:
    """Refuse, before the call, a request the API is known to answer with a 400.

    Shared by both backends, so a test on the fake cannot pass with a request the
    real one would refuse.
    """
    _check_effort(request)
    _check_citations(request)


def _check_citations(request: LlmRequest) -> None:
    """The API will not cite and hold an answer to a schema in one request."""
    sent = (block for message in request.messages for block in message.content)
    if request.response_schema is not None and any(isinstance(b, DocumentBlock) for b in sent):
        raise LlmApiError(
            "the request sends documents to cite and a response schema, and the API refuses "
            "the two together; ask for one line per field and read the lines instead",
            retryable=False,
        )


def _check_effort(request: LlmRequest) -> None:
    """An effort level goes only to a model listed as taking one.

    So the boundary enforces :data:`EFFORT_MODELS` rather than trusting each node
    to have asked :func:`takes_effort`. The API answers Haiku 4.5 with a 400; a
    model Scout has no rate for could not be priced anyway.
    """
    if request.effort is not None and not takes_effort(request.model):
        raise LlmApiError(
            f"{request.model} is not listed as taking an effort level, and the request "
            f"set {request.effort!r}; send none, or add the model to EFFORT_MODELS",
            retryable=False,
        )


def require_an_answer(
    content: tuple[ContentBlock, ...],
    *,
    stop_reason: str,
    structured: bool,
    model: str,
    usage: Usage,
) -> None:
    """Raise unless the turn holds something a caller can act on.

    Shared by both backends, like :func:`structured_output`. A turn of thinking
    alone is as empty as no blocks at all: Haiku 5.5 sometimes writes its whole
    answer in its thinking and ends the turn with no visible text, and returned
    as finished it would read as an answer that said nothing. But a turn that
    was cut short while thinking -- at ``max_tokens``, most often -- did not
    finish empty, and an identical retry would be cut short the same way, so it
    is reported under the reason it stopped. A structured request is left to
    :func:`structured_output`, which draws the same line for its body, so a
    finished turn with no body is a schema mistake there whether it held
    thinking or nothing at all.
    """
    if structured:
        return
    if not content:
        raise LlmEmptyResponseError(
            f"the model returned no content blocks (stop reason {stop_reason!r})",
            model=model,
            usage=usage,
        )
    if not any(_is_an_answer(block) for block in content):
        if stop_reason not in FINISHED_STOP_REASONS:
            raise _cut_short(stop_reason, "while still thinking, before any answer", model, usage)
        raise LlmEmptyResponseError(
            f"the model returned only thinking, with no text and no tool call "
            f"(stop reason {stop_reason!r})",
            model=model,
            usage=usage,
        )


def _is_an_answer(block: ContentBlock) -> bool:
    """A tool call, or text with something in it: a blank text block says nothing."""
    if isinstance(block, ToolUseBlock):
        return True
    return isinstance(block, TextBlock) and bool(block.text.strip())


#: What a caller can do about a turn that stopped for each reason short of
#: finishing. Running out of room recurs on an identical retry; the other two
#: are turns Scout does not continue at this point, not a broken call.
_CUT_SHORT_REMEDY: Mapping[str, str] = {
    "max_tokens": "an identical retry stops in the same place, so raise max_tokens "
    "or lower the effort level",
    "model_context_window_exceeded": "an identical retry stops in the same place, "
    "so shorten the conversation",
}


def _cut_short(stop_reason: str, when: str, model: str, usage: Usage) -> LlmResponseError:
    """The error for a turn that stopped for a reason other than finishing."""
    remedy = _CUT_SHORT_REMEDY.get(
        stop_reason, "Scout does not continue a turn that stopped this way here"
    )
    return LlmResponseError(
        f"the model stopped with {stop_reason!r} {when}; {remedy}",
        model=model,
        usage=usage,
    )


def structured_output(
    text: str, *, stop_reason: StopReason, model: str, usage: Usage
) -> Mapping[str, Any]:
    """Decode a schema-constrained body, or raise with the call's cost attached.

    Shared by both backends so the fake cannot be more forgiving than the real
    thing.

    A body cut off at ``max_tokens`` is not the model getting the schema wrong,
    and it gets its own error: the retry-once path feeds the validation failure
    back and asks again, which would truncate at exactly the same place. The
    caller has to raise the ceiling instead. The same holds for any turn that
    stopped for a reason other than finishing, such as the context window
    running out: only a finished turn's body can be the model's mistake.
    """
    if stop_reason not in FINISHED_STOP_REASONS:
        raise _cut_short(
            stop_reason, "before finishing a schema-constrained response", model, usage
        )
    return decode_json_output(text, model=model, usage=usage)


def decode_json_output(
    text: str, *, model: str | None = None, usage: Usage | None = None
) -> Mapping[str, Any]:
    """Decode a JSON response body.

    Raises rather than returning ``None``: a caller that asked for structured
    output and got prose has nothing to fall back on.
    """
    if not text.strip():
        raise LlmSchemaError(
            "model returned an empty body for a schema-constrained request",
            raw_output=text,
            model=model,
            usage=usage,
        )
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LlmSchemaError(
            f"model output was not valid JSON: {exc}", raw_output=text, model=model, usage=usage
        ) from exc
    if not isinstance(decoded, dict):
        raise LlmSchemaError(
            f"expected a JSON object, got {type(decoded).__name__}",
            raw_output=text,
            model=model,
            usage=usage,
        )
    return decoded
