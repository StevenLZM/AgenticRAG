"""Offline wire contracts for a single model-driven function-calling round."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agentic_rag.observability.logging import event_emission_scope
from agentic_rag.observability.provider_usage import install_provider_meter
from agentic_rag.runtime.model_gateway import (
    FunctionRequest,
    ModelCall,
    ModelGateway,
    ModelOutputTruncatedError,
    ToolTurn,
)
from tests.unit.runtime.test_model_gateway import SNAPSHOT, UsageEmitter


TOOLS = (
    {"name": "lookup", "parameters": {"type": "object", "properties": {"term": {"type": "string"}}}},
    {"name": "inspect", "parameters": {"type": "object", "properties": {}}},
)
REQUESTS = (
    FunctionRequest(name="lookup", arguments='{"term": "private input"}'),
    FunctionRequest(name="inspect", arguments="{}"),
)


@pytest.fixture(params=["chat", "responses"])
def call(request):
    return ModelCall(
        messages=({"role": "user", "content": "private prompt"},),
        tools=TOOLS, protocol=request.param, snapshot=SNAPSHOT,
        max_output_tokens=128, thinking="disabled",
    )


def reply(protocol, *, calls=(), text="done", truncated=False):
    if protocol == "chat":
        return SimpleNamespace(
            model="served-model",
            choices=[SimpleNamespace(
                finish_reason="length" if truncated else "tool_calls" if calls else "stop",
                message=SimpleNamespace(
                    content=text,
                    tool_calls=[
                        SimpleNamespace(id=f"c{i}", type="function", function=SimpleNamespace(**fn.model_dump()))
                        for i, fn in enumerate(calls)
                    ],
                ),
            )],
            usage=SimpleNamespace(prompt_tokens=21, completion_tokens=8, prompt_cache_hit_tokens=4),
        )
    return {
        "model": "served-model",
        "status": "incomplete" if truncated else "completed",
        "incomplete_details": {"reason": "max_output_tokens"} if truncated else None,
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": text}]},
            *({"type": "function_call", "call_id": f"c{i}", **fn.model_dump()} for i, fn in enumerate(calls)),
        ],
        "usage": {"input_tokens": 21, "output_tokens": 8, "input_tokens_details": {"cached_tokens": 4}},
    }


def provider(protocol, *responses):
    endpoint = AsyncMock(side_effect=responses)
    other = AsyncMock(side_effect=AssertionError("unexpected protocol fallback"))
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=endpoint if protocol == "chat" else other)),
        responses=SimpleNamespace(create=endpoint if protocol == "responses" else other),
    )
    install_provider_meter(client)
    return ModelGateway(client, sleep=AsyncMock()), endpoint


async def test_native_parallel_calls_preserve_order_hide_preamble_and_bill_once(call):
    gateway, endpoint = provider(call.protocol, reply(call.protocol, calls=REQUESTS, text="private draft"))
    emitter = UsageEmitter()
    async with event_emission_scope(emitter, "run", "tools", user_id="owner"):
        result = await gateway.complete_tools(call)

    endpoint.assert_awaited_once()
    sent = endpoint.await_args.kwargs
    assert sent["model"] == call.requested_model == result.requested_model
    assert "response_format" not in sent and "text" not in sent
    if call.protocol == "chat":
        assert sent["messages"] == list(call.messages)
        assert sent["tools"] == [{"type": "function", "function": fn} for fn in TOOLS]
        assert sent["extra_body"] == {"thinking": {"type": "disabled"}}
        assert sent["max_tokens"] == 128
    else:
        assert sent["input"] == list(call.messages)
        assert sent["tools"] == [{"type": "function", **fn} for fn in TOOLS]
        assert sent["reasoning"] == {"effort": "none"}
        assert sent["max_output_tokens"] == 128
    assert result.value == ToolTurn(text="", calls=REQUESTS)
    assert result.actual_model == "served-model"
    assert result.usage_complete and result.attempts == 1
    assert (result.input_tokens, result.output_tokens) == (21, 8)
    assert [event["event_type"] for event in emitter.calls] == [
        "PROVIDER_REQUEST_STARTED", "PROVIDER_REQUEST_COMPLETED", "LLM_COMPLETED",
    ]
    started, completed, aggregate = [e["attributes"] for e in emitter.calls]
    assert started["provider_request_id"] == completed["provider_request_id"]
    assert completed["cached_input_tokens"] == 4
    assert completed["input_tokens"] == aggregate["input_tokens"] == 21
    assert completed["output_tokens"] == aggregate["output_tokens"] == 8
    assert aggregate["attempts"] == 1
    assert "private" not in repr(emitter.calls)


async def test_natural_stop_preserves_plain_text_without_fabricating_a_call(call):
    gateway, endpoint = provider(call.protocol, reply(call.protocol, text="最终答复。"))
    result = await gateway.complete_tools(call)
    assert result.value == ToolTurn(text="最终答复。")
    endpoint.assert_awaited_once()


async def test_truncated_batch_is_never_dispatched_or_repaired_but_provider_usage_is_recorded(call):
    gateway, endpoint = provider(call.protocol, reply(call.protocol, calls=REQUESTS, truncated=True))
    emitter = UsageEmitter()
    async with event_emission_scope(emitter, "run", "tools", user_id="owner"):
        with pytest.raises(ModelOutputTruncatedError):
            await gateway.complete_tools(call)
    endpoint.assert_awaited_once()
    billed = [e["attributes"] for e in emitter.calls if e["event_type"] == "PROVIDER_REQUEST_COMPLETED"]
    assert len(billed) == 1 and billed[0]["output_tokens"] == 8


async def test_untrusted_arguments_reach_runtime_validation_without_gateway_repair(call):
    bad = (FunctionRequest(name="unknown", arguments="{bad-json"),)
    gateway, endpoint = provider(call.protocol, reply(call.protocol, calls=bad))
    result = await gateway.complete_tools(call)
    assert result.value == ToolTurn(calls=bad)
    endpoint.assert_awaited_once()


async def test_failed_attempt_prevents_claiming_complete_usage(call):
    gateway, endpoint = provider(call.protocol, TimeoutError("transient"), reply(call.protocol, calls=REQUESTS))
    result = await gateway.complete_tools(call)
    assert result.value.calls == REQUESTS
    assert endpoint.await_count == result.attempts == 2
    assert result.output_tokens == 8 and not result.usage_complete


async def test_single_attempt_budget_does_not_retry_a_failed_tool_turn(call):
    gateway, endpoint = provider(call.protocol, TimeoutError("transient"), reply(call.protocol))
    with pytest.raises(TimeoutError):
        await gateway.complete_tools(call.model_copy(update={"max_provider_attempts": 1}))
    endpoint.assert_awaited_once()


async def test_missing_usage_on_tool_only_response_is_unknown(call):
    response = reply(call.protocol, calls=REQUESTS)
    if call.protocol == "chat":
        response.usage = None
        response.choices[0].message.content = None
    else:
        response.pop("usage")
        response["output"] = [item for item in response["output"] if item["type"] == "function_call"]
    gateway, _ = provider(call.protocol, response)
    result = await gateway.complete_tools(call)
    assert result.value == ToolTurn(calls=REQUESTS)
    assert not result.usage_complete
