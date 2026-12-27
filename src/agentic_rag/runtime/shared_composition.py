"""Shared, graph-independent Run snapshot and retrieval adapters."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from openai import AsyncOpenAI

from agentic_rag.config import Settings
from agentic_rag.persistence.repositories import ParentChunk, ParentRepository
from agentic_rag.runtime.evaluation_identity import (
    evaluation_config_fingerprint,
    query_implementation_fingerprint,
)
from agentic_rag.runtime.model_gateway import prompt_hashes
from agentic_rag.runtime.models import RuntimeConfigSnapshot


class QueryCompositionError(RuntimeError):
    """Raised when the Query Worker cannot be safely composed."""


_LEGACY_PROMPTS = (
    "chat_v2",
    "router_v2",
    "evidence_grader_v2",
    "research_agent_v1",
    "generator_v1",
    "faithfulness_v1",
    "memory_extractor_v1",
    "context_compactor_v1",
    "tool_agent_v1",
)


class _OpenAIEmbedding:
    """Qwen-compatible query and document embedding adapter."""

    def __init__(self, client: AsyncOpenAI, model: str, dimensions: int) -> None:
        self._client = client
        self._model = model
        self._dimensions = dimensions

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        response = await self._client.embeddings.create(
            model=self._model,
            input=list(texts),
            dimensions=self._dimensions,
        )
        vectors = [list(item.embedding) for item in response.data]
        if any(len(vector) != self._dimensions for vector in vectors):
            raise QueryCompositionError("embedding provider returned an invalid dimension")
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]


class _SessionParentRepository(ParentRepository):
    """Open a short scoped SQL session per parent hydration operation."""

    def __init__(self, session_factory: Any) -> None:
        self._factory = session_factory

    async def get_many(self, parent_ids: list[str], scope: Any) -> list[ParentChunk]:
        from agentic_rag.persistence.repositories import SqlAlchemyParentRepository

        async with self._factory() as session:
            return await SqlAlchemyParentRepository(session).get_many(parent_ids, scope)


def _credential(value: object, name: str) -> str:
    secret = value.get_secret_value() if value is not None and hasattr(value, "get_secret_value") else ""
    if not isinstance(secret, str) or not secret.strip() or secret.startswith("replace-with-"):
        raise QueryCompositionError(f"{name} credentials are required for Query Worker")
    return secret


def build_query_snapshot(settings: Settings) -> RuntimeConfigSnapshot:
    supervisor = settings.supervisor_version if settings.supervisor_enabled else None
    use_tools = supervisor in ("supervisor-v2", "supervisor-v3")
    try:
        if supervisor == "supervisor-v3":
            from agentic_rag.orchestration.react_tools import tool_fingerprint as react_fingerprint

            hashes = {"react_tools": react_fingerprint()}
        elif use_tools:
            from agentic_rag.orchestration.supervisor_tools import tool_fingerprint

            hashes = {"supervisor_tools": tool_fingerprint()}
        else:
            hashes = prompt_hashes(_LEGACY_PROMPTS)
    except (OSError, ValueError) as error:
        raise QueryCompositionError("query prompt artifacts are unavailable") from error
    if settings.embedding_dimensions != 1024:
        raise QueryCompositionError("Query Worker requires 1024-dimensional embeddings")
    return RuntimeConfigSnapshot(
        app_version="0.1.0",
        graph_version=supervisor or "query-v2",
        orchestration_version=supervisor,
        answer_protocol_version="answer-v3" if use_tools else "answer-v2" if supervisor else None,
        supervisor_review_timeout_seconds=settings.supervisor_review_timeout_seconds if supervisor == "supervisor-v2" else None,
        prompt_version="prompt-v3" if use_tools else "prompt-v2",
        routing_policy_version=None if use_tools else "routing-v2",
        prompt_hashes=tuple(sorted(hashes.items())),
        main_model_id=settings.main_model,
        light_model_id=settings.light_model,
        deepseek_protocol=settings.deepseek_protocol,
        embedding_model=settings.embedding_model,
        embedding_dimensions=1024,
        reranker_version=settings.reranker_model,
        retrieval_config_version="retrieval-ik-v1" if settings.lexical_analysis == "ik" else "retrieval-v1",
        index_generation=settings.index_generation,
        memory_config_version="agent_memories_v1-v1",
        expected_representation_version=settings.expected_representation_version,
        context_build_fingerprint=settings.context_build.fingerprint("0" * 64) if settings.context_pipeline_enabled else None,
        query_context_version="business-v1" if settings.query_context_enabled else None,
        max_research_rounds=settings.max_research_rounds,
        max_answer_revisions=settings.max_answer_revisions,
        query_run_timeout_seconds=settings.query_run_timeout_seconds,
        max_evidence_tokens=settings.max_evidence_tokens,
        research_context_soft_limit_tokens=settings.research_context_soft_limit_tokens,
        max_parallel_subagents_per_run=settings.max_parallel_subagents_per_run,
        provider_config_fingerprint=evaluation_config_fingerprint(settings),
        query_implementation_fingerprint=query_implementation_fingerprint(),
    )
