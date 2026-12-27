"""Production composition root for the Query Worker graph."""

from __future__ import annotations

import asyncio
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

from openai import AsyncOpenAI

from agentic_rag.config import Settings
from agentic_rag.query.audit import (
    CitationValidator,
    EvidenceGrader,
    FaithfulnessAuditor,
    ParentRepositoryAuthorizationResolver,
)
from agentic_rag.query.evidence_builder import EvidenceBuilder, PackedEvidence
from agentic_rag.query.generation import AnswerGenerator
from agentic_rag.query.routing_policy import RuntimeCapabilities
from agentic_rag.persistence.conversations import SqlAlchemyConversationReader
from agentic_rag.query.research_loop import ResearchAgentLoop, ResearchLoopDependencies
from agentic_rag.query.subagents import (
    ChildResearchState,
    ChildWorker,
    SubagentDispatcher,
    SubagentTools,
)
from agentic_rag.query.tools import ResearchContext, ResearchToolset, RetrievalPort
from agentic_rag.retrieval.models import EvidenceBatch
from agentic_rag.retrieval.adapters.elasticsearch import (
    ElasticsearchBm25Index,
    ElasticsearchVectorIndex,
)
from agentic_rag.retrieval.graph import RetrievalDependencies, RetrievalService
from agentic_rag.retrieval.parents import ParentFetcher
from agentic_rag.retrieval.reranker import Reranker
from agentic_rag.runtime.model_gateway import ModelGateway
from agentic_rag.runtime.concurrency import ConcurrencyManager
from agentic_rag.runtime.models import RuntimeConfigSnapshot
from agentic_rag.domain.models import UserScope
from agentic_rag.observability.logging import AgentEventEmitter
from agentic_rag.observability.tracing import TraceRecorder
from agentic_rag.runtime.shared_composition import (
    QueryCompositionError,
    _credential,
    _OpenAIEmbedding,
    _SessionParentRepository,
    build_query_snapshot,
)

if TYPE_CHECKING:
    from agentic_rag.query.graph import QueryGraphDependencies


def build_subagent_dispatcher(
    *,
    retrieval: RetrievalPort,
    evidence_builder: EvidenceBuilder,
    snapshot: RuntimeConfigSnapshot,
    concurrency: ConcurrencyManager,
    tool_runtime: Any = None,
) -> SubagentDispatcher:
    """Compose bounded children that inherit only server-owned query context."""
    tools = ResearchToolset(retrieval, evidence_builder, tool_runtime)

    async def child_worker(
        child: ChildResearchState,
        child_tools: SubagentTools,
    ) -> tuple[EvidenceBatch, PackedEvidence]:
        child_scope = UserScope.model_validate(dict(child.scope))
        inherited = RuntimeConfigSnapshot.model_validate(dict(child.runtime_config_snapshot))
        from agentic_rag.tool_runtime.models import ToolContext
        from agentic_rag.retrieval.query_context import QueryBusinessContext
        business = QueryBusinessContext.model_validate(dict(child.business_context)) if child.business_context else None
        metadata = child.tool_context
        context = ResearchContext(scope=child_scope, snapshot=inherited, business_context=business,
            tool_context=ToolContext(scope=child_scope, snapshot=inherited, run_id=str(metadata["run_id"]),
                session_id=str(metadata["session_id"]), deadline=float(str(metadata["deadline"])), business_context=business) if metadata else None,
            call_prefix=str(metadata.get("call_prefix", "child")))
        return await child_tools.retrieve_evidence(
            query=child.question,
            context=context,
            target_id=child.todo_id,
        )

    return SubagentDispatcher(
        tools=tools,
        concurrency=concurrency,
        worker=cast(ChildWorker, child_worker),
        memory_summary="",
        evidence_manifest={},
    )


async def build_query_dependencies(
    container: object,
    settings: Settings,
    *,
    child_index: str | None = None,
    concurrency: ConcurrencyManager | None = None,
) -> QueryGraphDependencies:
    """Build all process-owned QueryGraph collaborators from one snapshot."""
    from agentic_rag.query.graph import QueryGraphDependencies

    deepseek_key = _credential(settings.deepseek_api_key, "AGENTIC_RAG_DEEPSEEK_API_KEY")
    qwen_key = _credential(settings.qwen_api_key, "AGENTIC_RAG_QWEN_API_KEY")
    try:
        cross_encoder_type = getattr(import_module("sentence_transformers"), "CrossEncoder")
    except ImportError as error:
        raise QueryCompositionError(
            "reranker dependency sentence-transformers is not installed"
        ) from error

    snapshot = build_query_snapshot(settings)
    shared_concurrency = concurrency or ConcurrencyManager(
        run_limit=settings.max_concurrent_query_runs,
        llm_limit=settings.max_concurrent_llm_calls,
        reranker_limit=settings.max_concurrent_reranks,
        per_run_subagent_limit=snapshot.max_parallel_subagents_per_run,
    )
    elasticsearch = getattr(container, "elasticsearch", None)
    repositories = getattr(container, "repositories", None)
    artifacts = getattr(container, "artifacts", None)
    event_repository = getattr(container, "event_repository", None)
    memory = getattr(container, "memory_service", None)
    if elasticsearch is None or repositories is None or artifacts is None or event_repository is None:
        raise QueryCompositionError("Query Worker container is missing persistence boundaries")
    if memory is None:
        raise QueryCompositionError("Query Worker container is missing memory boundary")

    # The SDK transport must outlive the gateway's per-operation deadline so
    # timeout classification and the single retry budget stay in our boundary.
    deepseek_timeout = max(float(snapshot.query_run_timeout_seconds) + 5.0, 5.0)
    deepseek = AsyncOpenAI(
        api_key=deepseek_key,
        base_url=settings.deepseek_base_url,
        timeout=deepseek_timeout,
        max_retries=0,
    )
    qwen = AsyncOpenAI(api_key=qwen_key, base_url=settings.qwen_embedding_base_url, timeout=30.0, max_retries=0)
    tool_runtime = None
    try:
        from agentic_rag.observability.provider_usage import install_provider_meter
        install_provider_meter(deepseek)
        install_provider_meter(qwen)
        # ModelGateway derives the diagnostic client timeout from the configured
        # provider client when the SDK exposes it.  Keep construction positional
        # for lightweight test doubles and alternate gateway adapters.
        gateway = ModelGateway(deepseek)
        embedding = _OpenAIEmbedding(qwen, settings.embedding_model, settings.embedding_dimensions)
        cross_encoder = cross_encoder_type(settings.reranker_model)
        from agentic_rag.runtime.context_composition import pair_adapter
        context_sources = getattr(container, "context_sources", None)
        query_compiler = getattr(container, "query_compiler", None)
        if settings.expected_representation_version and context_sources is None:
            raise QueryCompositionError("enabled representation requires current SQL source authority")
        if settings.query_context_enabled and query_compiler is None:
            raise QueryCompositionError("enabled query context requires configured compiler")
        reranker = Reranker(
            cross_encoder,
            model_version=settings.reranker_model,
            max_concurrent_reranks=settings.max_concurrent_reranks,
            max_candidates=200,
            **({"pair_tokenizer": pair_adapter(cross_encoder, settings)} if settings.expected_representation_version or settings.query_context_enabled else {}),
        )
        parents = _SessionParentRepository(repositories.session_factory)
        retrieval = RetrievalService(
            RetrievalDependencies(
                embedding=embedding,
                vector=ElasticsearchVectorIndex(
                    elasticsearch,
                    index_generation=settings.index_generation,
                    expected_representation_version=settings.expected_representation_version,
                    index=child_index,
                ),
                lexical=ElasticsearchBm25Index(
                    elasticsearch,
                    index_generation=settings.index_generation,
                    expected_representation_version=settings.expected_representation_version,
                    index=child_index,
                    lexical_analysis=settings.lexical_analysis,
                ),
                reranker=reranker,
                parent_fetcher=ParentFetcher(parents),
                lane_timeout_seconds=10.0,
                context_sources=context_sources,
                query_compiler=query_compiler,
            )
        )
        evidence_builder = EvidenceBuilder()
        from agentic_rag.runtime.tool_composition import build_tool_runtime
        tool_runtime, tool_capabilities = build_tool_runtime(settings, retrieval=retrieval)
        subagents = build_subagent_dispatcher(
            retrieval=retrieval,
            evidence_builder=evidence_builder,
            snapshot=snapshot,
            concurrency=shared_concurrency,
            tool_runtime=tool_runtime,
        )
        research_loop = ResearchAgentLoop(
            ResearchLoopDependencies(
                gateway=gateway,
                retrieval=retrieval,
                evidence_builder=evidence_builder,
                subagents=subagents,
                tool_runtime=tool_runtime,
            )
        )
        emitter = AgentEventEmitter(
            event_repository,
            artifacts,
            runtime_config_snapshot_id=snapshot.snapshot_id,
        )
        dependencies = QueryGraphDependencies(
            memory=cast(Any, memory),
            query_compiler=query_compiler,
            gateway=gateway,
            retrieval=retrieval,
            evidence_builder=evidence_builder,
            evidence_grader=cast(Any, EvidenceGrader(gateway)),
            research_loop=research_loop,
            generator=AnswerGenerator(gateway),
            faithfulness_auditor=FaithfulnessAuditor(gateway),
            citation_validator=CitationValidator(),
            authorization_resolver=ParentRepositoryAuthorizationResolver(parents, context_sources=context_sources),
            event_repository=event_repository,
            trace_recorder=TraceRecorder(runtime_config_snapshot_id=snapshot.snapshot_id),
            event_emitter=emitter,
            concurrency=shared_concurrency,
            owned_resources=(deepseek, qwen, reranker, *((tool_runtime,) if tool_runtime is not None else ())),
            deployment_snapshot_id=snapshot.snapshot_id,
            capabilities=RuntimeCapabilities(knowledge_base=True, tool_capabilities=tool_capabilities),
            conversations=SqlAlchemyConversationReader(repositories.session_factory),
            tool_runtime=tool_runtime,
        )
        return dependencies
    except QueryCompositionError:
        if tool_runtime is not None:
            await tool_runtime.aclose()
        await deepseek.close()
        await qwen.close()
        raise
    except Exception as error:
        if tool_runtime is not None:
            await tool_runtime.aclose()
        await deepseek.close()
        await qwen.close()
        raise QueryCompositionError(f"Query Worker dependency composition failed: {type(error).__name__}") from error


async def close_query_dependencies(dependencies: QueryGraphDependencies) -> None:
    """Close only resources owned by the Query composition root."""
    for resource in reversed(dependencies.owned_resources):
        close = getattr(resource, "aclose", None) or getattr(resource, "close", None)
        if callable(close):
            value = close()
            if asyncio.iscoroutine(value):
                await value


__all__ = [
    "QueryCompositionError",
    "build_query_snapshot",
    "build_subagent_dispatcher",
    "build_query_dependencies",
    "close_query_dependencies",
]
