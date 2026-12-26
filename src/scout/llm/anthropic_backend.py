"""The real Claude, behind the same interface as the fake.

This is the only module in Scout that imports ``anthropic``. Everything above it
speaks :mod:`scout.llm.backend`'s own block types, which is what lets the graph
run unchanged against the fake.

Two things it is careful about:

**The cacheable prefix.** The API renders a request as ``tools`` → ``system`` →
``messages`` and the cache is a prefix match, so one ``cache_control`` breakpoint
on the last system block covers the tool definitions and the grounding block
together, while the user's query — which changes every time — sits after it and
is never part of the cached prefix. Any byte that moves in that prefix
invalidates the cache silently; the only symptom is a bigger bill, which is why
:class:`~scout.llm.backend.LlmRequest` is a comparable value and the translation
below is a pure function of it.

**What a failure looks like.** Every SDK exception becomes an
:class:`~scout.llm.backend.LlmApiError` that says whether retrying could help. A
refusal, an empty turn, and a body that is not the requested JSON each raise
their own error. Nothing here returns an empty result.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any, assert_never, cast, get_args

import anthropic
from anthropic import transform_schema
from anthropic.types import ContentBlock as AnthropicContentBlock
from anthropic.types import (
    ContentBlockParam,
    DocumentBlockParam,
    MessageParam,
    OutputConfigParam,
    TextBlockParam,
    TextCitation,
    ToolParam,
    ToolUnionParam,
)
from anthropic.types import Message as AnthropicMessage
from anthropic.types import Usage as AnthropicUsage
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from pydantic import SecretStr

from scout.llm.backend import (
    WORTH_TRYING_S,
    Citation,
    ContentBlock,
    DocumentBlock,
    Effort,
    LlmApiError,
    LlmRefusalError,
    LlmRequest,
    LlmResponse,
    LlmResponseError,
    LlmTimeoutError,
    Message,
    RedactedThinkingBlock,
    StopReason,
    TextBlock,
    ThinkingBlock,
    ToolDefinition,
    ToolResultBlock,
    ToolUseBlock,
    check_request,
    require_an_answer,
    structured_output,
)
from scout.llm.pricing import Usage

logger = logging.getLogger(__name__)

_STOP_REASONS: frozenset[str] = frozenset(get_args(StopReason))

# The SDK defaults to a 600-second read timeout and two retries — half an hour
# against a per-query budget of sixty seconds. A wall clock checked between turns
# of the agent loop cannot interrupt a blocked socket, so the ceiling has to sit
# on the client itself. It is for one try, and it is fixed: a longer
# `query_timeout_s` does not raise it, so an answer that takes longer than this
# is cut off even when the query has plenty of time left. (The one exception is
# in `_try_timeout_s`.) A caller that knows how long its query has left sets
# `LlmRequest.timeout_s` as well, for the whole call.
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_RETRIES = 1

# 408 and 409 are transient by definition; 429 and 5xx are the rate limit and the
# server's own trouble. Everything else is a request that will fail the same way
# however many times it is sent.
_RETRYABLE_STATUSES: frozenset[int] = frozenset({408, 409, 429})

# Before the first retry of a call held to a deadline, when the server did not
# say how long to wait. The SDK's own figure.
_FIRST_RETRY_WAIT_S = 0.5

# How far past its timeout a try is allowed for. The timeout is on the socket, so
# connecting comes on top of it, and a try cut off at the ceiling ends a little
# after it. Without this allowance that little could leave too short a time to
# retry in, and a call that hung would fail with seconds of the query to spare.
_OVERRUN_S = 1.0
_MIN_TRY_S = 0.001


class AnthropicBackend:
    """Calls the Anthropic Messages API.

    ``client`` is injectable so the translation and the error mapping can be
    tested against a stub. No test constructs a real client, and none may.
    """

    def __init__(
        self,
        api_key: SecretStr,
        *,
        client: anthropic.Anthropic | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._client = client or anthropic.Anthropic(
            api_key=api_key.get_secret_value(),
            timeout=timeout_s,
            max_retries=max_retries,
        )

    def complete(self, request: LlmRequest) -> LlmResponse:
        """Run one turn against the API."""
        check_request(request)

        params = to_create_params(request)
        try:
            if request.timeout_s is None:
                message = self._client.messages.create(**params)
            else:
                message = self._create_within(request.timeout_s, params)
        except anthropic.APIStatusError as exc:
            raise LlmApiError(
                f"Anthropic API returned {exc.status_code}: {exc.message}",
                retryable=_is_retryable(exc.status_code),
                status_code=exc.status_code,
            ) from exc
        except anthropic.APITimeoutError as exc:
            raise LlmTimeoutError(f"Anthropic API call timed out: {exc}") from exc
        except anthropic.APIConnectionError as exc:
            raise LlmApiError(f"could not reach the Anthropic API: {exc}", retryable=True) from exc
        except anthropic.AnthropicError as exc:
            # Whatever the clauses above did not name: credential and federation
            # failures, a response the SDK could not validate, and the SDK's own
            # retryable errors — which land here only once its retries are spent.
            # None of them is worth Scout trying the identical call again.
            raise LlmApiError(f"Anthropic client failure: {exc}", retryable=False) from exc
        except UnicodeEncodeError as exc:
            # Raised by the HTTP layer, not the SDK, before anything is sent.
            raise LlmApiError(
                f"the request holds a broken character that cannot be sent: {exc.reason}",
                retryable=False,
            ) from exc

        return to_response(message, response_schema=request.response_schema)

    def _create_within(
        self, timeout_s: float, params: MessageCreateParamsNonStreaming
    ) -> AnthropicMessage:
        """The call, over within about ``timeout_s`` however many tries it takes.

        The SDK's own retries cannot be held to that. They give every try the
        same timeout, so a healthy answer would have to fit in half the time,
        and between tries they sleep for as long as the server's Retry-After
        asks. So they are off here, and a failed try is made again only if there
        is time to wait and then to be answered. With less, a retry would only turn
        the API's own error into a timeout.

        A try gets the time that is left, up to the client's own ceiling, which
        is there so that one hung socket cannot use up a whole query. When what
        is left past the ceiling is too little for another try, the try gets
        that too.

        "About", because the timeout is on the socket: it restarts whenever some
        of the answer arrives.
        """
        client = self._client.with_options(max_retries=0)
        give_up_at = time.monotonic() + timeout_s
        for retry in range(self._max_retries):
            try:
                return client.messages.create(
                    **params, timeout=self._try_timeout_s(give_up_at - time.monotonic())
                )
            except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
                wait_s = _retry_wait_s(exc, retry)
                left_s = give_up_at - time.monotonic()
                if wait_s is None or left_s < wait_s + WORTH_TRYING_S:
                    raise
                logger.warning(
                    "retrying an Anthropic call in %.1f s (%s)", wait_s, type(exc).__name__
                )
                time.sleep(wait_s)
        return client.messages.create(
            **params, timeout=self._try_timeout_s(give_up_at - time.monotonic())
        )

    def _try_timeout_s(self, left_s: float) -> float:
        if left_s < self._timeout_s + _OVERRUN_S + _FIRST_RETRY_WAIT_S + WORTH_TRYING_S:
            # Never zero or less, which the client refuses rather than timing out.
            return max(_MIN_TRY_S, left_s)
        return self._timeout_s


def _is_retryable(status_code: int) -> bool:
    return status_code in _RETRYABLE_STATUSES or status_code >= 500


def _retry_wait_s(
    exc: anthropic.APIStatusError | anthropic.APIConnectionError, retry: int
) -> float | None:
    """How long to wait before trying again, or ``None`` if trying again cannot help.

    What the server asked for if it said, or else a short wait that doubles.
    """
    if isinstance(exc, anthropic.APIStatusError):
        if not _is_retryable(exc.status_code):
            return None
        asked = exc.response.headers.get("retry-after")
        if asked is not None and asked.isdecimal():
            return float(asked)
    return _FIRST_RETRY_WAIT_S * float(2**retry)


# --- Translation, out ------------------------------------------------------


def to_create_params(request: LlmRequest) -> MessageCreateParamsNonStreaming:
    """Exactly the arguments :meth:`AnthropicBackend.complete` sends, and no others.

    A pure function of the request, and the only place they are assembled, so a
    recorded request can be compared with what is sent today and nothing can be
    added to the call without showing up in the comparison. A part the request
    does not use is left out rather than sent empty.
    """
    params: MessageCreateParamsNonStreaming = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "messages": to_message_params(request.messages),
    }
    system = to_system_blocks(request.system, cache=request.cache_prefix)
    if system:
        params["system"] = system
    tools = to_tool_params(request.tools)
    if tools:
        params["tools"] = cast(list[ToolUnionParam], tools)
    output_config = to_output_config(request.response_schema, effort=request.effort)
    if output_config is not None:
        params["output_config"] = output_config
    return params


def to_system_blocks(system: str, *, cache: bool) -> list[TextBlockParam]:
    """The system prompt, with the cache breakpoint on its last block.

    Tools render before ``system``, so this one breakpoint caches the tool
    definitions too. A request with tools but no system prompt therefore caches
    nothing — which is fine, because every node Scout has sends one.
    """
    if not system:
        return []
    block: TextBlockParam = {"type": "text", "text": system}
    if cache:
        block["cache_control"] = {"type": "ephemeral"}
    return [block]


def to_tool_params(tools: Sequence[ToolDefinition]) -> list[ToolParam]:
    """Tool definitions in wire shape, in the order given.

    The order is the caller's and is never sorted here: tools are part of the
    cached prefix, so a set rendered in a different order each run would quietly
    cost money.
    """
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "input_schema": cast(Any, dict(tool.input_schema)),
        }
        for tool in tools
    ]


def to_output_config(
    response_schema: Mapping[str, Any] | None, *, effort: Effort | None = None
) -> OutputConfigParam | None:
    """The response format and effort level, or ``None`` when neither was asked for.

    The schema compiler takes a subset of JSON Schema: no numeric or length
    constraints, and every object must close itself with
    ``additionalProperties: false``. A schema straight off a Pydantic model has
    neither property, so the SDK's own ``transform_schema`` normalises it —
    which, better than dropping the constraints, restates them in each field's
    description so the model still sees them as guidance. The Pydantic model
    then re-applies them for real when the response is validated.

    No effort means no ``effort`` key, not ``null``: a model without effort
    levels rejects the field, and one with them runs at its own default.
    """
    config: OutputConfigParam = {}
    if response_schema is not None:
        config["format"] = {
            "type": "json_schema",
            "schema": transform_schema(dict(response_schema)),
        }
    if effort is not None:
        config["effort"] = effort
    return config or None


def to_message_params(messages: Sequence[Message]) -> list[MessageParam]:
    """Scout's messages in wire shape, tool blocks included."""
    return [_to_message_param(message) for message in messages]


def _to_message_param(message: Message) -> MessageParam:
    # The SDK types each role's message separately, and a dict whose role is a
    # variable matches none of them, so each role is spelled out.
    content = [_to_block_param(b) for b in message.content]
    if message.role == "user":
        return {"role": "user", "content": content}
    return {"role": "assistant", "content": content}


def _to_block_param(block: ContentBlock) -> ContentBlockParam:
    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text}
    if isinstance(block, DocumentBlock):
        return _to_document_param(block)
    if isinstance(block, ThinkingBlock):
        return {
            "type": "thinking",
            "thinking": block.thinking,
            "signature": block.signature,
        }
    if isinstance(block, RedactedThinkingBlock):
        return {"type": "redacted_thinking", "data": block.data}
    if isinstance(block, ToolUseBlock):
        return {
            "type": "tool_use",
            "id": block.id,
            "name": block.name,
            "input": dict(block.arguments),
        }
    if isinstance(block, ToolResultBlock):
        return {
            "type": "tool_result",
            "tool_use_id": block.tool_use_id,
            "content": block.content,
            "is_error": block.is_error,
        }
    # A block type added to the union and missed here fails type-checking,
    # rather than going out on the wire as whatever the last branch built.
    assert_never(block)


def _to_document_param(document: DocumentBlock) -> DocumentBlockParam:
    param: DocumentBlockParam = {
        "type": "document",
        "title": document.title,
        "source": (
            {"type": "text", "media_type": "text/plain", "data": document.content}
            if isinstance(document.content, str)
            else {
                "type": "content",
                "content": [{"type": "text", "text": piece} for piece in document.content],
            }
        ),
        "citations": {"enabled": True},
    }
    return param


# --- Translation, back -----------------------------------------------------


def to_response(message: AnthropicMessage, *, response_schema: Any | None = None) -> LlmResponse:
    """Turn an API response into an :class:`LlmResponse`, or raise.

    Separated from the call so the mapping — including every way it refuses —
    can be tested without a client at all.
    """
    stop_reason = message.stop_reason

    usage = to_usage(message.usage)

    if stop_reason == "refusal":
        details = message.stop_details
        category = getattr(details, "category", None)
        explanation = getattr(details, "explanation", None) or "no explanation given"
        raise LlmRefusalError(
            f"the model declined the request: {explanation}",
            category=category,
            model=message.model,
            usage=usage,
        )

    if stop_reason is None or stop_reason not in _STOP_REASONS:
        raise LlmResponseError(
            f"unrecognised stop reason {stop_reason!r}; Scout branches on this value, "
            f"so treating it as 'finished' would report a truncated run as a complete one",
            model=message.model,
            usage=usage,
        )

    content = tuple(
        _from_block(block, model=message.model, usage=usage) for block in message.content
    )
    require_an_answer(
        content,
        stop_reason=stop_reason,
        structured=response_schema is not None,
        model=message.model,
        usage=usage,
    )

    json_output = None
    if response_schema is not None:
        json_output = structured_output(
            "\n".join(b.text for b in content if isinstance(b, TextBlock)),
            stop_reason=cast(StopReason, stop_reason),
            model=message.model,
            usage=usage,
        )

    return LlmResponse(
        model=message.model,
        content=content,
        stop_reason=cast(StopReason, stop_reason),
        usage=usage,
        json_output=json_output,
    )


def _from_block(block: AnthropicContentBlock, *, model: str, usage: Usage) -> ContentBlock:
    """One response block in Scout's own vocabulary.

    An unrecognised block type raises rather than being dropped: silently losing
    part of an answer is indistinguishable from the model having said less. The
    call's cost rides along, because the turn was billed whether or not Scout
    could read it.

    Both kinds of thinking block are kept. Haiku 5.5 thinks unless told not to,
    so either can arrive in a turn whose text is a perfectly good answer, and
    ``redacted_thinking`` is what the API sends when part of the reasoning was
    safety-redacted.
    """
    if block.type == "text":
        return TextBlock(
            block.text,
            citations=tuple(
                _from_citation(citation, model=model, usage=usage)
                for citation in block.citations or ()
            ),
        )
    if block.type == "thinking":
        return ThinkingBlock(thinking=block.thinking, signature=block.signature)
    if block.type == "redacted_thinking":
        return RedactedThinkingBlock(data=block.data)
    if block.type == "tool_use":
        return ToolUseBlock(
            id=block.id, name=block.name, arguments=dict(cast(Mapping[str, Any], block.input))
        )
    raise LlmResponseError(
        f"content block {block.type!r} in the assistant turn is one Scout does not model, "
        f"so part of this answer cannot be read",
        model=model,
        usage=usage,
    )


def _from_citation(citation: TextCitation, *, model: str, usage: Usage) -> Citation:
    """One citation, of either kind of document Scout sends.

    Any other kind points into something Scout never sent, so there is nothing to
    check it against. It raises, as a content block Scout does not model does.
    """
    if citation.type == "char_location":
        start, end = citation.start_char_index, citation.end_char_index
    elif citation.type == "content_block_location":
        start, end = citation.start_block_index, citation.end_block_index
    else:
        raise LlmResponseError(
            f"a citation of type {citation.type!r} is one Scout does not model, so what this "
            f"answer rests on cannot be read",
            model=model,
            usage=usage,
        )
    return Citation(
        document=citation.document_index, start=start, end=end, quote=citation.cited_text
    )


def to_usage(usage: AnthropicUsage) -> Usage:
    """Token counts in the shape :func:`~scout.llm.pricing.cost_usd` prices.

    Cache reads and writes are kept apart from plain input tokens because they
    bill at roughly a tenth and 1.25x of the input rate; folding them together
    would make the reported spend wrong in both directions.
    """
    return Usage(
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_input_tokens or 0,
        cache_write_tokens=usage.cache_creation_input_tokens or 0,
    )
