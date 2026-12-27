"""Per-SDK-request usage, including unsuccessful attempts; never log prompts."""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from agentic_rag.observability.logging import _EMISSION_SCOPE, emit_model_usage, stable_event_key


def _get(value, key, default=None):
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def usage_fields(response, kind):
    usage = _get(response, "usage")
    cache = _get(usage, "prompt_cache_hit_tokens", _get(_get(usage, "prompt_tokens_details"), "cached_tokens",
        _get(_get(usage, "input_tokens_details"), "cached_tokens")))
    return {"input_tokens": _get(usage, "prompt_tokens", _get(usage, "input_tokens")),
            "output_tokens": 0 if kind == "embedding" else _get(usage, "completion_tokens", _get(usage, "output_tokens")),
            "cached_input_tokens": 0 if kind == "embedding" else cache,
            "actual_model": _get(response, "model")}


def _metered(create):
    return getattr(create, "_agenticrag_metered", False) is True


@asynccontextmanager
async def provider_request(kind, model, *, stream_create=None) -> AsyncIterator[dict[str, Any] | None]:
    """Record a single SDK attempt. Stream usage arrives at provider EOF."""
    scope = _EMISSION_SCOPE.get()
    if scope is None or scope.user_id is None or (stream_create is not None and not _metered(stream_create)):
        yield None
        return
    identity = uuid4().hex
    attributes = {"provider_request_id": identity, "operation": kind, "requested_model": model}

    async def emit(status, details):
        event_type = f"PROVIDER_REQUEST_{status.upper()}"
        try:
            await scope.emitter.emit(run_id=scope.run_id, user_id=scope.user_id, event_type=event_type,
                node_name=scope.operation, summary=status,
                event_key=stable_event_key(scope.run_id, identity, event_type), attributes={**attributes, **details})
        except Exception:
            # A missing begin/end pair causes incomplete evaluation usage.
            pass

    await emit("started", {})
    started = time.perf_counter()
    usage: dict[str, Any] = {}
    try:
        yield usage
    except (Exception, asyncio.CancelledError, GeneratorExit) as error:
        await emit("failed", {"error_class": type(error).__name__})
        raise
    latency = round((time.perf_counter() - started) * 1000)
    await emit("completed", {**usage, "latency_ms": latency})
    # Non-streaming gateway calls already emit aggregate usage including retries.
    if stream_create is not None and all(
        type(usage.get(key)) is int and usage[key] >= 0 for key in ("input_tokens", "output_tokens")
    ):
        await emit_model_usage(input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                               latency_ms=latency, attempts=1)


def meter_create(original, kind):
    async def metered(*args, **kwargs):
        # The streaming gateway owns the whole attempt, including consumption.
        if kwargs.get("stream") or _EMISSION_SCOPE.get() is None:
            return await original(*args, **kwargs)
        async with provider_request(kind, kwargs.get("model")) as usage:
            response = await original(*args, **kwargs)
            if usage is not None:
                usage.update(usage_fields(response, kind))
            return response
    metered._agenticrag_metered = True
    return metered


def install_provider_meter(client):
    for path, kind in (("chat.completions", "llm"), ("responses", "llm"), ("embeddings", "embedding")):
        resource = client
        for name in path.split("."):
            resource = getattr(resource, name, None)
        create = getattr(resource, "create", None)
        if create is not None and not _metered(create):
            resource.create = meter_create(create, kind)
