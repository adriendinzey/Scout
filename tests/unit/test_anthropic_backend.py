"""The real backend's translation, caching, and error mapping.

Every test here drives a stub in place of the SDK client. Nothing in this file
opens a socket or reads an API key, which is why the suite is green with
ANTHROPIC_API_KEY unset.
"""

from __future__ import annotations

import json
from typing import Any, cast, get_args, get_type_hints

import anthropic
import pytest
from anthropic.types import (
    CitationCharLocation,
    CitationContentBlockLocation,
    CitationPageLocation,
    OutputConfigParam,
    RefusalStopDetails,
)
from anthropic.types import Message as SdkMessage
from anthropic.types import RedactedThinkingBlock as SdkRedactedThinkingBlock
from anthropic.types import TextBlock as SdkTextBlock
from anthropic.types import ThinkingBlock as SdkThinkingBlock
from anthropic.types import ToolUseBlock as SdkToolUseBlock
from anthropic.types import Usage as SdkUsage
from pydantic import BaseModel, Field, SecretStr

from scout.config import Settings
from scout.llm import anthropic_backend
from scout.llm.anthropic_backend import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT_S,
    AnthropicBackend,
    to_create_params,
    to_message_params,
    to_output_config,
    to_response,
    to_system_blocks,
    to_tool_params,
    to_usage,
)
from scout.llm.backend import (
    Citation,
    DocumentBlock,
    Effort,
    LlmApiError,
    LlmEmptyResponseError,
    LlmRefusalError,
    LlmRequest,
    LlmResponse,
    LlmResponseError,
    LlmSchemaError,
    LlmTimeoutError,
    Message,
    RedactedThinkingBlock,
    TextBlock,
    ThinkingBlock,
    ToolDefinition,
    ToolResultBlock,
    ToolUseBlock,
)
from scout.llm.pricing import Usage

GROUNDING = "You are Scout. Neighbourhoods are integer ids; never invent a column name."

SEARCH_TOOL = ToolDefinition(
    name="search_listings",
    description="Rank listings matching a filter set.",
    input_schema={
        "type": "object",
        "properties": {"limit": {"type": "integer", "minimum": 1}},
        "required": ["limit"],
    },
)


# --- A stub in place of the SDK client -------------------------------------


class StubMessages:
    def __init__(self, result: SdkMessage | Exception) -> None:
        self.result = result
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> SdkMessage:
        self.kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class StubClient:
    def __init__(self, result: SdkMessage | Exception) -> None:
        self.messages = StubMessages(result)


def sdk_message(
    *,
    content: list[Any] | None = None,
    stop_reason: str | None = "end_turn",
    usage: SdkUsage | None = None,
    stop_details: RefusalStopDetails | None = None,
) -> SdkMessage:
    return SdkMessage(
        id="msg_stub",
        content=content if content is not None else [SdkTextBlock(type="text", text="hi")],
        model="claude-haiku-4-5",
        role="assistant",
        stop_reason=cast(Any, stop_reason),
        stop_details=stop_details,
        type="message",
        usage=usage or SdkUsage(input_tokens=10, output_tokens=5),
    )


def backend_for(result: SdkMessage | Exception) -> tuple[AnthropicBackend, StubClient]:
    stub = StubClient(result)
    backend = AnthropicBackend(SecretStr("unused"), client=cast(anthropic.Anthropic, stub))
    return backend, stub


def request(**kwargs: Any) -> LlmRequest:
    defaults: dict[str, Any] = {
        "model": "claude-haiku-4-5",
        "system": GROUNDING,
        "messages": (Message.user("quiet place near the water"),),
    }
    return LlmRequest(**{**defaults, **kwargs})


class StubHttpResponse:
    """Only what the SDK's exception classes read off a response.

    Stubbed rather than built from the SDK's HTTP library, because which library
    that is has changed before and this test is about Scout's error mapping.
    """

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        self.headers: dict[str, str] = {}
        self.request = None


def api_error(status: int) -> anthropic.APIStatusError:
    return anthropic.APIStatusError("boom", response=cast(Any, StubHttpResponse(status)), body=None)


# --- The cacheable prefix --------------------------------------------------


def test_the_stable_prefix_is_marked_cacheable() -> None:
    blocks = to_system_blocks(GROUNDING, cache=True)

    assert blocks == [{"type": "text", "text": GROUNDING, "cache_control": {"type": "ephemeral"}}]


def test_caching_can_be_turned_off_to_measure_what_it_is_worth() -> None:
    assert to_system_blocks(GROUNDING, cache=False) == [{"type": "text", "text": GROUNDING}]


def test_an_empty_system_prompt_produces_no_blocks() -> None:
    assert to_system_blocks("", cache=True) == []


def test_the_volatile_query_stays_out_of_the_cached_prefix() -> None:
    """The breakpoint sits on the system block; the user's query is after it."""
    backend, stub = backend_for(sdk_message())
    backend.complete(request(tools=(SEARCH_TOOL,)))

    system = stub.messages.kwargs["system"]
    messages = stub.messages.kwargs["messages"]
    assert system[-1]["cache_control"] == {"type": "ephemeral"}
    assert "quiet place near the water" not in json.dumps(system)
    assert not any("cache_control" in block for m in messages for block in m["content"])


def test_the_prefix_is_byte_identical_across_different_queries() -> None:
    """Any drift here invalidates the cache silently; the only symptom is cost.

    Driven through two real calls with different user turns, because the
    regression worth catching is something *query-derived* folded into the
    prefix — a hash, a message count, a rendered filter set — not a timestamp.
    Building the same literals twice could only catch the latter.
    """
    backend, stub = backend_for(sdk_message())

    backend.complete(
        request(
            messages=(Message.user("quiet place near the water for two"),), tools=(SEARCH_TOOL,)
        )
    )
    first = json.dumps(
        {"tools": stub.messages.kwargs["tools"], "system": stub.messages.kwargs["system"]}
    )

    backend.complete(
        request(
            messages=(
                Message.user("somewhere lively for eight, any price"),
                Message.assistant(ToolUseBlock("toolu_1", "count_matches", {"guests": 8})),
                Message.tool_results(ToolResultBlock("toolu_1", '{"count": 41}')),
            ),
            tools=(SEARCH_TOOL,),
        )
    )
    second = json.dumps(
        {"tools": stub.messages.kwargs["tools"], "system": stub.messages.kwargs["system"]}
    )

    assert first == second


def test_tool_definitions_keep_the_order_they_were_given() -> None:
    other = ToolDefinition(name="count_matches", description="Count.", input_schema={})
    assert [t["name"] for t in to_tool_params((SEARCH_TOOL, other))] == [
        "search_listings",
        "count_matches",
    ]


def test_tool_definitions_carry_their_schema() -> None:
    (param,) = to_tool_params((SEARCH_TOOL,))

    assert param["description"] == "Rank listings matching a filter set."
    assert param["input_schema"]["properties"]["limit"]["type"] == "integer"


def test_the_call_sends_exactly_the_assembled_arguments() -> None:
    """One function builds them, so a recorded request can be compared with the call."""
    backend, stub = backend_for(
        sdk_message(content=[SdkTextBlock(type="text", text='{"max_price": 90}')])
    )
    sent = request(
        model="claude-haiku-5-5",
        tools=(SEARCH_TOOL,),
        response_schema={"type": "object", "properties": {"max_price": {"type": "number"}}},
        effort="low",
    )

    backend.complete(sent)

    assert stub.messages.kwargs == to_create_params(sent)
    assert set(stub.messages.kwargs) == {
        "model",
        "max_tokens",
        "messages",
        "system",
        "tools",
        "output_config",
    }


def test_no_tools_and_no_schema_are_omitted_from_the_call() -> None:
    backend, stub = backend_for(sdk_message())
    backend.complete(request())

    assert "tools" not in stub.messages.kwargs
    assert "output_config" not in stub.messages.kwargs


# --- Structured output -----------------------------------------------------


def test_structured_output_is_requested_as_a_json_schema() -> None:
    config = to_output_config({"type": "object", "properties": {"max_price": {"type": "number"}}})

    assert config is not None
    assert config["format"]["type"] == "json_schema"
    assert config["format"]["schema"]["properties"] == {"max_price": {"type": "number"}}


def test_the_schema_is_normalised_before_it_is_sent() -> None:
    """Pydantic emits constraints the schema compiler refuses."""
    config = to_output_config(
        {"type": "object", "properties": {"guests": {"type": "integer", "minimum": 1}}}
    )

    assert config is not None
    sent = config["format"]["schema"]
    assert "minimum" not in sent["properties"]["guests"]
    assert sent["additionalProperties"] is False


def test_a_constraint_is_restated_to_the_model_rather_than_lost() -> None:
    """The compiler will not enforce it, so the model is told about it instead."""
    config = to_output_config(
        {"type": "object", "properties": {"guests": {"type": "integer", "minimum": 1}}}
    )

    assert config is not None
    assert "minimum: 1" in config["format"]["schema"]["properties"]["guests"]["description"]


def test_a_schema_off_a_pydantic_model_is_accepted_whole() -> None:
    """The case this exists for: a model written the way the Parse node will."""

    class Window(BaseModel):
        nights: int = Field(ge=1, le=30)

    class ParsedQuery(BaseModel):
        semantic_query: str = Field(max_length=200)
        max_price: float | None = Field(default=None, gt=0)
        accommodates: int = Field(default=1, ge=1)
        neighbourhoods: list[str] = Field(default_factory=list)
        window: Window | None = None

    config = to_output_config(ParsedQuery.model_json_schema())

    assert config is not None
    sent = config["format"]["schema"]
    assert not _has_unsupported(sent)
    assert sent["additionalProperties"] is False
    assert sent["$defs"]["Window"]["additionalProperties"] is False
    assert set(sent["properties"]) == {
        "semantic_query",
        "max_price",
        "accommodates",
        "neighbourhoods",
        "window",
    }


#: What the structured-output compiler refuses: numeric, string, and the richer
#: array and object constraints, plus `default`.
UNSUPPORTED_KEYWORDS = frozenset(
    {
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "minItems",
        "maxItems",
        "uniqueItems",
        "default",
    }
)


def _has_unsupported(node: object) -> bool:
    if isinstance(node, dict):
        return any(key in UNSUPPORTED_KEYWORDS for key in node) or any(
            _has_unsupported(value) for value in node.values()
        )
    if isinstance(node, list):
        return any(_has_unsupported(item) for item in node)
    return False


# --- Effort ----------------------------------------------------------------

PRICE_SCHEMA = {"type": "object", "properties": {"max_price": {"type": "number"}}}


def test_an_effort_level_goes_out_next_to_the_format() -> None:
    config = to_output_config(PRICE_SCHEMA, effort="low")

    assert config is not None
    assert config["effort"] == "low"
    assert config["format"]["type"] == "json_schema"


def test_no_effort_sends_no_effort_key_at_all() -> None:
    """A model without effort levels rejects the field outright, even as null."""
    config = to_output_config(PRICE_SCHEMA)

    assert config is not None
    assert "effort" not in config


def test_an_effort_level_is_sent_without_a_format() -> None:
    assert to_output_config(None, effort="high") == {"effort": "high"}


def test_effort_reaches_the_call_on_a_real_request() -> None:
    backend, stub = backend_for(
        sdk_message(content=[SdkTextBlock(type="text", text='{"max_price": 90}')])
    )
    backend.complete(request(model="claude-haiku-5-5", response_schema=PRICE_SCHEMA, effort="low"))

    sent = stub.messages.kwargs["output_config"]
    assert sent["effort"] == "low"
    assert sent["format"]["schema"]["properties"] == PRICE_SCHEMA["properties"]


def test_a_request_without_effort_sends_none_on_a_real_request() -> None:
    backend, stub = backend_for(
        sdk_message(content=[SdkTextBlock(type="text", text='{"max_price": 90}')])
    )
    backend.complete(request(response_schema=PRICE_SCHEMA))

    assert "effort" not in stub.messages.kwargs["output_config"]


def test_an_effort_level_for_a_model_not_listed_is_refused_before_the_call() -> None:
    """The boundary enforces the list; a node that forgot to ask is stopped here."""
    backend, stub = backend_for(sdk_message())

    with pytest.raises(LlmApiError, match="effort") as caught:
        backend.complete(request(model="claude-haiku-4-5", effort="low"))
    assert not caught.value.retryable
    assert stub.messages.kwargs == {}  # nothing was sent, so nothing was billed


def test_scouts_effort_levels_are_the_ones_the_sdk_accepts() -> None:
    """A level the SDK does not know would reach the API and come back a 400."""
    optional_levels = get_type_hints(OutputConfigParam)["effort"]
    (sdk_levels,) = (arg for arg in get_args(optional_levels) if arg is not type(None))

    assert set(get_args(Effort)) == set(get_args(sdk_levels))


def test_two_requests_at_one_effort_send_one_output_config() -> None:
    """Effort is rendered into the prompt: if it moved, the cache would miss."""
    backend, stub = backend_for(
        sdk_message(content=[SdkTextBlock(type="text", text='{"max_price": 90}')])
    )
    sent = []
    for query in ("quiet place near the water", "a loft for eight"):
        backend.complete(
            request(
                model="claude-haiku-5-5",
                messages=(Message.user(query),),
                response_schema=PRICE_SCHEMA,
                effort="low",
            )
        )
        sent.append(json.dumps(stub.messages.kwargs["output_config"]))

    assert sent[0] == sent[1]


def test_a_schema_request_comes_back_decoded() -> None:
    body = json.dumps({"max_price": 200})
    backend, _ = backend_for(sdk_message(content=[SdkTextBlock(type="text", text=body)]))

    response = backend.complete(request(response_schema={"type": "object"}))
    assert response.json_output == {"max_price": 200}


def test_prose_where_json_was_asked_for_raises() -> None:
    backend, _ = backend_for(
        sdk_message(content=[SdkTextBlock(type="text", text="about two hundred pounds")])
    )

    with pytest.raises(LlmSchemaError):
        backend.complete(request(response_schema={"type": "object"}))


# --- Messages out, response back -------------------------------------------


PROSE = DocumentBlock(title="Listing 1: guest review 1", content="Very quiet. A desk too.")
PIECES = DocumentBlock(title="Listing 1: facts", content=("Sleeps 2.", "1 bedroom."))


def test_documents_go_out_with_citations_on_and_facts_in_their_own_pieces() -> None:
    """Prose the API splits into sentences; pieces it cites one at a time, as given."""
    (message,) = to_message_params((Message("user", (PIECES, PROSE, TextBlock("Which?"))),))

    assert message["content"] == [
        {
            "type": "document",
            "title": "Listing 1: facts",
            "source": {
                "type": "content",
                "content": [
                    {"type": "text", "text": "Sleeps 2."},
                    {"type": "text", "text": "1 bedroom."},
                ],
            },
            "citations": {"enabled": True},
        },
        {
            "type": "document",
            "title": "Listing 1: guest review 1",
            "source": {
                "type": "text",
                "media_type": "text/plain",
                "data": "Very quiet. A desk too.",
            },
            "citations": {"enabled": True},
        },
        {"type": "text", "text": "Which?"},
    ]


def test_citations_come_back_beside_the_text_they_support() -> None:
    quiet = CitationCharLocation(
        type="char_location",
        cited_text="Very quiet. ",
        document_index=1,
        document_title="Listing 1: guest review 1",
        start_char_index=0,
        end_char_index=12,
    )
    sleeps = CitationContentBlockLocation(
        type="content_block_location",
        cited_text="Sleeps 2.",
        document_index=0,
        document_title="Listing 1: facts",
        start_block_index=0,
        end_block_index=1,
    )
    backend, _ = backend_for(
        sdk_message(
            content=[
                SdkTextBlock(type="text", text="1: "),
                SdkTextBlock(type="text", text="Quiet, for two.", citations=[quiet, sleeps]),
            ]
        )
    )

    response = backend.complete(request(messages=(Message("user", (PIECES, PROSE)),)))

    assert response.content == (
        TextBlock("1: "),
        TextBlock(
            "Quiet, for two.",
            citations=(Citation(1, 0, 12, "Very quiet. "), Citation(0, 0, 1, "Sleeps 2.")),
        ),
    )


def test_a_citation_scout_cannot_check_raises_with_what_the_call_cost() -> None:
    """A page of a PDF, which Scout never sends: nothing here to hold it against."""
    page = CitationPageLocation(
        type="page_location",
        cited_text="Very quiet.",
        document_index=0,
        start_page_number=1,
        end_page_number=2,
    )
    backend, _ = backend_for(
        sdk_message(content=[SdkTextBlock(type="text", text="Quiet.", citations=[page])])
    )

    with pytest.raises(LlmResponseError, match="page_location") as caught:
        backend.complete(request())
    assert caught.value.usage == Usage(input_tokens=10, output_tokens=5)


def test_documents_and_a_schema_are_refused_together_before_the_call() -> None:
    """The API answers the pair with a 400."""
    backend, stub = backend_for(sdk_message())

    with pytest.raises(LlmApiError, match="documents to cite and a response schema") as caught:
        backend.complete(
            request(messages=(Message("user", (PROSE,)),), response_schema=PRICE_SCHEMA)
        )
    assert not caught.value.retryable
    assert stub.messages.kwargs == {}


def test_tool_use_and_tool_result_blocks_round_trip_to_the_wire() -> None:
    messages = (
        Message.user("under 150"),
        Message.assistant(ToolUseBlock(id="toolu_1", name="count_matches", arguments={"x": 1})),
        Message.tool_results(ToolResultBlock("toolu_1", '{"count": 3}')),
    )

    params = to_message_params(messages)

    assert params[1]["role"] == "assistant"
    assert params[1]["content"] == [
        {"type": "tool_use", "id": "toolu_1", "name": "count_matches", "input": {"x": 1}}
    ]
    assert params[2]["role"] == "user"
    assert params[2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "content": '{"count": 3}',
            "is_error": False,
        }
    ]


def test_a_thinking_block_is_replayed_verbatim() -> None:
    params = to_message_params((Message.assistant(ThinkingBlock("why not", "sig-abc")),))

    assert params[0]["content"] == [
        {"type": "thinking", "thinking": "why not", "signature": "sig-abc"}
    ]


def test_a_structured_tool_error_goes_back_flagged() -> None:
    params = to_message_params(
        (Message.tool_results(ToolResultBlock("toolu_1", "unknown field", is_error=True)),)
    )

    assert params[0]["content"][0]["is_error"] is True


def test_a_tool_call_comes_back_with_its_arguments_and_stop_reason() -> None:
    message = sdk_message(
        content=[
            SdkToolUseBlock(type="tool_use", id="toolu_9", name="field_stats", input={"f": "price"})
        ],
        stop_reason="tool_use",
    )

    response = to_response(message)

    assert response.wants_tools
    assert response.tool_uses == (
        ToolUseBlock(id="toolu_9", name="field_stats", arguments={"f": "price"}),
    )


def test_a_redacted_thinking_block_comes_back_and_is_replayed_verbatim() -> None:
    """A model that thinks by default can send one in any turn; raising on it
    would fail a turn whose answer is perfectly readable."""
    message = sdk_message(
        content=[
            SdkRedactedThinkingBlock(type="redacted_thinking", data="opaque-ciphertext"),
            SdkTextBlock(type="text", text="three places fit"),
        ]
    )

    response = to_response(message)

    assert response.content == (
        RedactedThinkingBlock("opaque-ciphertext"),
        TextBlock("three places fit"),
    )
    assert to_message_params((response.as_message(),))[0]["content"] == [
        {"type": "redacted_thinking", "data": "opaque-ciphertext"},
        {"type": "text", "text": "three places fit"},
    ]


@pytest.mark.parametrize(
    "thinking",
    [
        # Haiku 5.5's default: the reasoning is omitted, and only its signature comes back.
        SdkThinkingBlock(type="thinking", thinking="", signature="sig-omitted"),
        SdkRedactedThinkingBlock(type="redacted_thinking", data="opaque-ciphertext"),
    ],
)
def test_thinking_ahead_of_a_schema_answer_leaves_the_answer_intact(thinking: Any) -> None:
    """The decoded body and the text come from text blocks alone."""
    body = json.dumps({"max_price": 120})
    message = sdk_message(content=[thinking, SdkTextBlock(type="text", text=body)])

    response = to_response(message, response_schema=PRICE_SCHEMA)

    assert response.json_output == {"max_price": 120}
    assert response.text == body


def test_text_and_thinking_come_back_as_scouts_own_blocks() -> None:
    message = sdk_message(
        content=[
            SdkThinkingBlock(type="thinking", thinking="considering", signature="sig"),
            SdkTextBlock(type="text", text="three places fit"),
        ]
    )

    response = to_response(message)

    assert response.content == (ThinkingBlock("considering", "sig"), TextBlock("three places fit"))
    assert response.text == "three places fit"


# --- Usage -----------------------------------------------------------------


def test_cache_reads_and_writes_are_captured_separately() -> None:
    usage = to_usage(
        SdkUsage(
            input_tokens=12,
            output_tokens=34,
            cache_read_input_tokens=5_000,
            cache_creation_input_tokens=600,
        )
    )

    assert usage == Usage(
        input_tokens=12, output_tokens=34, cache_read_tokens=5_000, cache_write_tokens=600
    )


def test_absent_cache_counts_are_zero_not_none() -> None:
    assert to_usage(SdkUsage(input_tokens=1, output_tokens=2)) == Usage(
        input_tokens=1, output_tokens=2
    )


def test_usage_reaches_the_caller_on_a_real_call() -> None:
    backend, _ = backend_for(
        sdk_message(usage=SdkUsage(input_tokens=7, output_tokens=3, cache_read_input_tokens=900))
    )

    assert backend.complete(request()).usage.cache_read_tokens == 900


# --- Failures, none of which are an empty result ---------------------------


@pytest.mark.parametrize("status", [429, 500, 503, 408, 409])
def test_a_retryable_api_failure_says_so(status: int) -> None:
    backend, _ = backend_for(api_error(status))

    with pytest.raises(LlmApiError) as caught:
        backend.complete(request())
    assert caught.value.retryable is True
    assert caught.value.status_code == status


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_a_permanent_api_failure_says_so(status: int) -> None:
    backend, _ = backend_for(api_error(status))

    with pytest.raises(LlmApiError) as caught:
        backend.complete(request())
    assert caught.value.retryable is False


def test_a_connection_failure_is_retryable() -> None:
    backend, _ = backend_for(anthropic.APIConnectionError(request=cast(Any, None)))

    with pytest.raises(LlmApiError) as caught:
        backend.complete(request())
    assert caught.value.retryable is True


def test_a_timeout_is_retryable_and_told_apart_from_other_failures() -> None:
    """For a query that is out of time it is a limit; any other failure never is."""
    backend, _ = backend_for(anthropic.APITimeoutError(request=cast(Any, None)))

    with pytest.raises(LlmTimeoutError) as caught:
        backend.complete(request())
    assert caught.value.retryable is True
    assert isinstance(caught.value, LlmApiError)

    refused, _ = backend_for(anthropic.APIConnectionError(request=cast(Any, None)))
    with pytest.raises(LlmApiError) as other:
        refused.complete(request())
    assert not isinstance(other.value, LlmTimeoutError)


def test_a_refusal_raises_with_its_category_and_its_cost() -> None:
    message = sdk_message(
        stop_reason="refusal",
        stop_details=RefusalStopDetails(type="refusal", category="cyber", explanation="no"),
        usage=SdkUsage(input_tokens=1_200, output_tokens=8),
    )
    backend, _ = backend_for(message)

    with pytest.raises(LlmRefusalError) as caught:
        backend.complete(request())
    assert caught.value.category == "cyber"
    assert caught.value.usage == Usage(input_tokens=1_200, output_tokens=8)
    assert caught.value.model == "claude-haiku-4-5"


def test_a_truncated_schema_response_names_max_tokens() -> None:
    message = sdk_message(
        content=[SdkTextBlock(type="text", text='{"max_price": 2')],
        stop_reason="max_tokens",
    )
    backend, _ = backend_for(message)

    with pytest.raises(LlmResponseError, match="max_tokens") as caught:
        backend.complete(request(response_schema={"type": "object"}))
    assert not isinstance(caught.value, LlmSchemaError)


def test_an_empty_turn_raises_rather_than_returning_no_content() -> None:
    backend, _ = backend_for(sdk_message(content=[]))

    with pytest.raises(LlmEmptyResponseError):
        backend.complete(request())


THINKING_ONLY = [
    SdkThinkingBlock(type="thinking", thinking="", signature="sig-omitted"),
    SdkRedactedThinkingBlock(type="redacted_thinking", data="opaque-ciphertext"),
]


def test_a_turn_of_thinking_alone_raises_rather_than_reading_as_an_empty_answer() -> None:
    """Haiku 5.5 sometimes puts its whole answer in its thinking and ends the turn."""
    message = sdk_message(
        content=list(THINKING_ONLY), usage=SdkUsage(input_tokens=900, output_tokens=60)
    )

    with pytest.raises(LlmEmptyResponseError, match="only thinking") as caught:
        to_response(message)
    assert caught.value.usage == Usage(input_tokens=900, output_tokens=60)


def test_thinking_and_a_blank_text_block_is_still_an_empty_answer() -> None:
    """A text block with nothing in it says nothing, whatever its type."""
    message = sdk_message(content=[*THINKING_ONLY, SdkTextBlock(type="text", text="  \n")])

    with pytest.raises(LlmEmptyResponseError, match="only thinking"):
        to_response(message)


def test_a_structured_turn_of_thinking_alone_is_a_missing_body() -> None:
    with pytest.raises(LlmSchemaError, match="empty body"):
        to_response(sdk_message(content=list(THINKING_ONLY)), response_schema=PRICE_SCHEMA)


def test_running_out_while_thinking_on_a_structured_request_names_max_tokens() -> None:
    message = sdk_message(content=list(THINKING_ONLY), stop_reason="max_tokens")

    with pytest.raises(LlmResponseError, match="max_tokens") as caught:
        to_response(message, response_schema=PRICE_SCHEMA)
    assert not isinstance(caught.value, LlmSchemaError)


@pytest.mark.parametrize("stop_reason", ["max_tokens", "model_context_window_exceeded"])
def test_a_turn_cut_short_while_thinking_is_reported_under_why_it_stopped(
    stop_reason: str,
) -> None:
    """Not an empty answer: an identical retry would be cut short the same way."""
    message = sdk_message(content=list(THINKING_ONLY), stop_reason=stop_reason)

    with pytest.raises(LlmResponseError, match=stop_reason) as caught:
        to_response(message)
    assert not isinstance(caught.value, LlmEmptyResponseError)


def test_a_structured_turn_with_no_blocks_at_all_is_a_missing_body() -> None:
    """The same mistake as a turn of thinking alone, and retried the same way."""
    with pytest.raises(LlmSchemaError, match="empty body"):
        to_response(sdk_message(content=[]), response_schema=PRICE_SCHEMA)


@pytest.mark.parametrize("stop_reason", ["tool_use", "pause_turn"])
def test_a_turn_scout_does_not_continue_is_not_called_a_retry_that_would_fail(
    stop_reason: str,
) -> None:
    message = sdk_message(content=list(THINKING_ONLY), stop_reason=stop_reason)

    with pytest.raises(LlmResponseError, match="does not continue") as caught:
        to_response(message)
    assert "same place" not in str(caught.value)


def test_a_structured_turn_that_did_not_finish_is_not_a_schema_mistake() -> None:
    """Only a finished turn's body can be the model's mistake; Parse retries those."""
    message = sdk_message(
        content=[SdkTextBlock(type="text", text='{"max_pr')],
        stop_reason="model_context_window_exceeded",
    )

    with pytest.raises(LlmResponseError, match="model_context_window_exceeded") as caught:
        to_response(message, response_schema=PRICE_SCHEMA)
    assert not isinstance(caught.value, LlmSchemaError)


def test_an_unrecognised_stop_reason_raises_rather_than_reading_as_finished() -> None:
    """A stop reason the API grows later must not silently read as 'finished'."""
    message = sdk_message(usage=SdkUsage(input_tokens=40_000, output_tokens=2_000))
    message.stop_reason = cast(Any, "something_the_api_added_later")

    with pytest.raises(LlmResponseError, match="unrecognised stop reason") as caught:
        to_response(message)
    assert caught.value.usage == Usage(input_tokens=40_000, output_tokens=2_000)
    assert caught.value.model == "claude-haiku-4-5"


def test_a_missing_stop_reason_raises() -> None:
    with pytest.raises(LlmResponseError):
        to_response(sdk_message(stop_reason=None))


def test_a_truncated_turn_reports_max_tokens_rather_than_looking_complete() -> None:
    response = to_response(sdk_message(stop_reason="max_tokens"))

    assert response.stop_reason == "max_tokens"
    assert not response.finished


def test_an_unreadable_content_block_raises_rather_than_being_dropped() -> None:
    class UnknownBlock:
        type = "server_tool_use"

    message = sdk_message(usage=SdkUsage(input_tokens=40_000, output_tokens=2_000))
    message.content = cast(Any, [UnknownBlock()])

    with pytest.raises(LlmResponseError, match="does not model") as caught:
        to_response(message)
    # The turn was billed whether or not Scout could read it.
    assert caught.value.usage == Usage(input_tokens=40_000, output_tokens=2_000)
    assert caught.value.model == "claude-haiku-4-5"


def test_the_client_is_given_a_bounded_timeout_and_retry_count() -> None:
    """The SDK's own defaults are a 600-second read across three attempts, which
    no wall clock checked between turns of the agent loop could interrupt."""
    backend = AnthropicBackend(SecretStr("sk-ant-not-real"), timeout_s=12.0, max_retries=0)
    client = backend._client

    assert client.timeout == 12.0
    assert client.max_retries == 0


def test_the_default_client_ceiling_fits_inside_a_query_budget() -> None:
    settings = Settings(_env_file=None)
    worst_case = DEFAULT_TIMEOUT_S * (DEFAULT_MAX_RETRIES + 1)

    assert worst_case <= settings.query_timeout_s


class TimedClient:
    """A client on a clock of its own: each try takes a while, then answers or fails.

    ``tries`` is each try's outcome and how long it would take. One that would
    outlast the timeout it is given times out instead, as a real one does, and
    ``overrun_s`` late: the timeout is on the socket, and connecting comes on top.
    """

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *tries: tuple[SdkMessage | Exception, float],
        overrun_s: float = 0.0,
    ) -> None:
        self.now = 0.0
        self.overrun_s = overrun_s
        self.tries = list(tries)
        self.timeouts: list[float] = []
        self.sdk_retries: list[int] = []
        self.messages = self
        monkeypatch.setattr(anthropic_backend.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(anthropic_backend.time, "sleep", self._sleep)

    def _sleep(self, seconds: float) -> None:
        self.now += seconds

    def with_options(self, *, max_retries: int) -> TimedClient:
        self.sdk_retries.append(max_retries)
        return self

    def create(self, *, timeout: float, **sent: Any) -> SdkMessage:
        self.timeouts.append(timeout)
        outcome, takes = self.tries.pop(0)
        if takes > timeout:
            self.now += timeout + self.overrun_s
            raise anthropic.APITimeoutError(request=cast(Any, None))
        self.now += takes
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def complete(self, timeout_s: float) -> LlmResponse:
        backend = AnthropicBackend(
            SecretStr("unused"),
            client=cast(anthropic.Anthropic, self),
            timeout_s=30.0,
            max_retries=1,
        )
        return backend.complete(request(timeout_s=timeout_s))


def overloaded(retry_after: str | None = None) -> anthropic.APIStatusError:
    error = api_error(529)
    if retry_after is not None:
        error.response.headers["retry-after"] = retry_after
    return error


def test_a_call_with_a_deadline_may_use_all_of_the_time_that_is_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared out between tries in advance, a healthy answer would be cut off at half."""
    client = TimedClient(monkeypatch, (sdk_message(), 11.0))

    assert client.complete(timeout_s=20.0).text == "hi"
    assert client.timeouts == [20.0]
    assert client.sdk_retries == [0]


def test_a_call_that_fails_fast_is_tried_again_in_the_time_that_is_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = TimedClient(monkeypatch, (overloaded(), 1.0), (sdk_message(), 5.0))

    assert client.complete(timeout_s=20.0).text == "hi"
    assert client.timeouts == [20.0, 18.5]  # a second failing, and half a second's wait


def test_no_try_is_given_more_than_the_client_s_own_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = TimedClient(monkeypatch, (sdk_message(), 31.0), (sdk_message(), 2.0))

    assert client.complete(timeout_s=600.0).text == "hi"
    assert client.timeouts == [30.0, 30.0]


def test_a_wait_the_server_asks_for_is_kept_when_there_is_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = TimedClient(monkeypatch, (overloaded("4"), 0.0), (sdk_message(), 1.0))

    client.complete(timeout_s=20.0)

    assert client.timeouts == [20.0, 16.0]


@pytest.mark.parametrize(
    ("asked", "left_s"),
    [("60", 5.0), ("57", 58.0), ("16", 20.0)],
    ids=["past the deadline", "a second to spare", "too little to be answered in"],
)
def test_a_wait_that_leaves_no_time_for_an_answer_is_not_waited(
    monkeypatch: pytest.MonkeyPatch, asked: str, left_s: float
) -> None:
    """The SDK sleeps for whatever Retry-After says. Doing that and then giving the
    last try a second would report the API's own error as a timeout, a minute late."""
    client = TimedClient(monkeypatch, (overloaded(asked), 0.0), (sdk_message(), 4.5))

    with pytest.raises(LlmApiError) as caught:
        client.complete(timeout_s=left_s)
    assert caught.value.status_code == 529
    assert client.now == 0.0


@pytest.mark.parametrize("left_s", [30.3, 35.4, 36.4])
def test_a_try_gets_the_time_past_the_ceiling_that_is_too_short_for_another(
    monkeypatch: pytest.MonkeyPatch, left_s: float
) -> None:
    """Cut off at 30 seconds it would fail with a moment left and no time to retry,
    which reads as the API failing, and the run would lose what it had found."""
    hung = TimedClient(monkeypatch, (sdk_message(), 1_000.0))
    with pytest.raises(LlmTimeoutError):
        hung.complete(timeout_s=left_s)
    assert hung.timeouts == [left_s]
    assert hung.now == left_s

    slow = TimedClient(monkeypatch, (sdk_message(), left_s - 0.1))
    assert slow.complete(timeout_s=left_s).text == "hi"


def test_with_time_for_another_try_the_ceiling_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TimedClient(monkeypatch, (sdk_message(), 1_000.0), (sdk_message(), 5.0))

    assert client.complete(timeout_s=37.0).text == "hi"
    assert client.timeouts == [30.0, 6.5]


@pytest.mark.parametrize("left_s", [29.9, 30.3, 35.4, 35.5, 35.8, 36.4, 36.5, 36.8, 40.0, 58.0])
@pytest.mark.parametrize("overrun_s", [0.0, 0.3, 0.9])
def test_a_call_that_hangs_never_gives_up_with_time_to_spare(
    monkeypatch: pytest.MonkeyPatch, left_s: float, overrun_s: float
) -> None:
    """Whatever is left when it starts. A caller reads a timeout with time to spare
    as the API failing, and the run would lose every listing it had found."""
    hung = (sdk_message(), 1_000.0)
    client = TimedClient(monkeypatch, hung, hung, overrun_s=overrun_s)

    with pytest.raises(LlmTimeoutError):
        client.complete(timeout_s=left_s)

    assert client.now >= left_s - 1e-9


def test_the_log_of_a_retry_carries_only_the_kind_of_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    failure = anthropic.InternalServerError(
        "Sarah's cosy flat", response=cast(Any, StubHttpResponse(500)), body=None
    )
    client = TimedClient(monkeypatch, (failure, 0.0), (sdk_message(), 1.0))

    client.complete(timeout_s=20.0)

    assert "retrying an Anthropic call in 0.5 s (InternalServerError)" in caplog.text
    assert "Sarah" not in caplog.text


def test_a_call_that_hangs_is_over_when_its_time_is(monkeypatch: pytest.MonkeyPatch) -> None:
    hung = (sdk_message(), 1_000.0)
    client = TimedClient(monkeypatch, (overloaded(), 1.0), hung)

    with pytest.raises(LlmTimeoutError):
        client.complete(timeout_s=20.0)
    # Exactly used up, so a caller asking its own clock reads the deadline as reached.
    assert client.now == 20.0


def test_a_call_that_can_never_work_is_not_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TimedClient(monkeypatch, (api_error(400), 0.1))

    with pytest.raises(LlmApiError) as caught:
        client.complete(timeout_s=20.0)
    assert not caught.value.retryable
    assert len(client.timeouts) == 1


def test_a_call_with_no_deadline_leaves_retrying_to_the_client() -> None:
    backend, stub = backend_for(sdk_message())
    backend.complete(request())
    assert "timeout" not in stub.messages.kwargs


def test_text_that_cannot_be_encoded_is_a_failed_call_not_a_crash() -> None:
    """The HTTP layer raises its own error for it, which no caller expects."""
    backend, _ = backend_for(UnicodeEncodeError("utf-8", "\ud83d", 0, 1, "surrogates not allowed"))

    with pytest.raises(LlmApiError, match="broken character") as caught:
        backend.complete(request())
    assert not caught.value.retryable


def test_the_time_left_never_reaches_the_model() -> None:
    """It changes every turn, so in the prompt it would cost the cache every turn."""
    assert to_create_params(request(timeout_s=12.0)) == to_create_params(request())
