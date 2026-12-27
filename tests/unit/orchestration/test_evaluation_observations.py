"""Formal Supervisor retrieval and provider observations."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agentic_rag.config import Settings
from agentic_rag.observability.logging import AgentEventEmitter, event_emission_scope
from agentic_rag.observability.provider_usage import install_provider_meter
from agentic_rag.orchestration import composition
from agentic_rag.orchestration.agents import AnalysisAgent
from agentic_rag.orchestration.analysis_assessment import assess
from agentic_rag.orchestration.contracts import (
    CandidateResult,
    Criterion,
    ParentObservation,
    PreparedBundle,
    content_hash,
)
from agentic_rag.orchestration.coordinator import Coordinator
from agentic_rag.orchestration.evidence import EvidencePreparer
from agentic_rag.persistence.artifacts import LocalArtifactStore
from agentic_rag.retrieval.graph import RetrievalDependencies, RetrievalService
from agentic_rag.runtime.model_gateway import ModelCall, ModelGateway
from agentic_rag.runtime.models import EvaluationMetadata, RetrievalBudget
from tests.unit.orchestration.test_agents import Execution, analysis_task, inputs
from tests.unit.orchestration.test_evidence import SNAPSHOT, Hydrator, candidate, ranked
from tests.unit.orchestration.test_streaming import StreamClient
from tests.unit.retrieval.test_graph import (
    REQUEST,
    SCOPE,
    FakeEmbedding,
    FakeLexical,
    FakeParentFetcher,
    FakeReranker,
    FakeVector,
    RecordingEvents,
    hit,
)


def evaluation_snapshot():
    return SNAPSHOT.model_copy(update={
        "graph_version": "supervisor-v1",
        "orchestration_version": "supervisor-v1",
        "answer_protocol_version": "answer-v2",
        "evaluation": EvaluationMetadata(
            session_id="isolated", dataset_sha256="a" * 64, corpus_snapshot_id="b" * 64,
            retrieval_budget=RetrievalBudget(dense_k=5, bm25_k=5, rrf_k=4, rerank_k=3, parent_k=2),
        ),
    })


async def test_evaluation_records_each_parent_order_with_reuse_and_degradation():
    snapshot = evaluation_snapshot()
    vector = FakeVector([])
    lexical = FakeLexical([])
    lexical.error = TimeoutError("bm25 unavailable")
    fetcher = FakeParentFetcher()
    retrieval = RetrievalService(RetrievalDependencies(
        embedding=FakeEmbedding(), vector=vector, lexical=lexical,
        reranker=FakeReranker(degraded=True), parent_fetcher=fetcher,
    ))

    async def search(*ids):
        vector.hits = [hit(i).model_copy(update={"lane_rank": rank}) for rank, i in enumerate(ids, 1)]
        batch = await retrieval.retrieve_candidates(REQUEST, SCOPE, snapshot)
        assert batch.degraded_components == ("bm25", "reranker")
        obs = batch.observation
        assert obs.candidate_budget["parent_k"] == 2
        assert tuple(obs.stages) == ("dense", "bm25", "rrf", "rerank")
        assert tuple(h.child_id for h in obs.stages["rerank"]) == ids[:3]
        assert not obs.hydrated_parent_ids
        return batch

    fast = CandidateResult(
        origin="fast_pipeline", origin_key="fast", criterion_ids=("answer",),
        candidates=(await search("a", "b", "z", "x"),),
    )
    task = CandidateResult(
        origin_key="lookup", criterion_ids=("amount",), round_id=2,
        candidates=(await search("b", "a", "z", "x"), await search()),
    )
    assert not fetcher.calls
    bundle = await EvidencePreparer(fetcher).prepare(
        [fast, task], [Criterion(id="amount", description="amount")],
        SCOPE, snapshot, coverage_aliases={"fast": ("amount",)},
    )
    assert len(fetcher.calls) == 1
    assert [p.parent_id for p in fetcher.calls[0][0]] == ["parent-a", "parent-b"]
    raw = bundle.model_dump(mode="json")
    assert raw.get("parent_observations") == [
        {
            "candidate_hash": content_hash(result.model_dump(mode="json")),
            "batch_index": index,
            "target_ids": ["amount"],
            "selected_parent_ids": ids,
            "hydrated_parent_ids": ids,
        }
        for result, index, ids in (
            (fast, 0, ["parent-a", "parent-b"]),
            (task, 0, ["parent-b", "parent-a"]),
            (task, 1, []),
        )
    ]
    assert PreparedBundle.model_validate(raw).bundle_hash == content_hash(raw)


async def test_non_eval_bundle_hash_and_wire_format_are_stable():
    result = await EvidencePreparer(Hydrator()).prepare(
        [candidate("lookup", "amount", ranked())],
        [Criterion(id="amount", description="amount")], SCOPE, SNAPSHOT,
    )
    raw = result.model_dump(mode="json")
    assert "parent_observations" not in raw
    assert PreparedBundle.model_validate(raw).bundle_hash == content_hash(raw)


async def test_private_parent_observations_never_enter_analysis_or_assessment_prompts():
    evidence, ref = await inputs()
    observation = ParentObservation(
        candidate_hash="a" * 64, batch_index=0, target_ids=("revenue",),
        selected_parent_ids=("p1",), hydrated_parent_ids=("p1",),
    )
    bundle = evidence.bundle.model_copy(update={"parent_observations": (observation,)})
    grade = evidence.grade.model_copy(update={"bundle_hash": bundle.bundle_hash})
    evidence = evidence.model_copy(update={"bundle": bundle, "grade": grade})
    task = analysis_task()
    execution = Execution({"findings": [{"statement": "ACME revenue", "evidence_refs": [ref]}]})
    result = await AnalysisAgent().execute(task, [evidence], {}, execution, dependency_results={"r1": "grade-1"})
    execution.responses.append({"result_hash": content_hash(result), "decision": "accepted", "supported_criteria": ["revenue"]})
    await assess(task, result, [evidence], execution)
    assert evidence.bundle.model_dump(mode="json")["parent_observations"]
    for (_, payload), key in zip(execution.calls, ("inputs", "evidence"), strict=True):
        assert "parent_observations" not in payload[key][0]["bundle"]
        assert payload[key][0]["grade"]["bundle_hash"] == bundle.bundle_hash


def attributes(events, artifacts):
    return [artifacts.read_json(artifacts.describe(e.payload_ref))["attributes"] for e in events]


async def test_composed_worker_attributes_real_sdk_usage_only_to_evaluation_claims(store, tmp_path, monkeypatch):
    events, artifacts = RecordingEvents(), LocalArtifactStore(tmp_path / "artifacts")
    container = SimpleNamespace(
        repositories=SimpleNamespace(session_factory=store.session_factory),
        event_repository=events,
        artifacts=artifacts,
        elasticsearch=object(),
    )
    settings = Settings(
        _env_file=None, mysql_dsn="unused", deepseek_base_url="https://unused",
        deepseek_api_key="offline", qwen_embedding_base_url="https://unused", qwen_api_key="offline",
    )
    calls = []

    async def create(**kwargs):
        calls.append(kwargs["model"])
        return {
            "model": "actual",
            "choices": [{"message": {"content": '{"kind":"fact","reason":"short","requires_calculation":false,"multiple_targets":false}'}}],
            "usage": {"prompt_tokens": 19, "completion_tokens": 3, "prompt_cache_hit_tokens": 5},
        }

    async def embed(**kwargs):
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.0] * kwargs["dimensions"])],
            usage={"prompt_tokens": 17},
        )

    clients = iter((
        SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
        SimpleNamespace(embeddings=SimpleNamespace(create=embed)),
    ))
    monkeypatch.setattr(composition, "AsyncOpenAI", lambda **kwargs: next(clients))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=lambda _: None))
    monkeypatch.setattr(composition.ElasticsearchChildIndexStore, "validate_search_target", AsyncMock())
    monkeypatch.setattr(composition, "ElasticsearchVectorIndex", lambda *a, **kw: FakeVector([]))
    monkeypatch.setattr(composition, "ElasticsearchBm25Index", lambda *a, **kw: FakeLexical([]))
    executor, _ = await composition.build_executor(container, settings, "all")
    snapshot = evaluation_snapshot()
    await store.initialize(run_id="eval-run", user_id="user-1", question="private input", snapshot=snapshot)
    for work in await store.list_ready("route"):
        claim = await store.claim(work["id"], "router")
        decision = await executor(claim)
        assert decision["kind"] == "fact"
        if claim.run_id == "eval-run":
            await store.receive_result(await store.submit_result(claim, decision))
            await Coordinator(store).advance(claim.run_id)
    assert calls == ["test", "test"]
    assert [e.event_type for e in events.events] == [
        "PROVIDER_REQUEST_STARTED", "PROVIDER_REQUEST_COMPLETED", "LLM_COMPLETED",
    ]
    for event in events.events:
        assert (event.run_id, event.user_id, event.node_name) == ("eval-run", "user-1", "route")
        assert event.runtime_config_snapshot_id == snapshot.snapshot_id
    data = attributes(events.events, artifacts)
    assert data[1]["actual_model"] == "actual" and data[1]["cached_input_tokens"] == 5
    assert data[1]["input_tokens"] == 19 and data[1]["output_tokens"] == 3
    assert "private input" not in str(data)

    work = (await store.list_ready("fast_retrieval"))[0]
    fast = await executor(await store.claim(work["id"], "lookup"))
    assert fast["candidates"][0]["observation"]["candidate_budget"]["parent_k"] == 2
    assert [e.event_type for e in events.events[3:]] == ["PROVIDER_REQUEST_STARTED", "PROVIDER_REQUEST_COMPLETED"]
    event = events.events[-1]
    assert (event.run_id, event.node_name) == ("eval-run", "fast_retrieval")
    embedding = attributes([event], artifacts)[0]
    assert embedding["operation"] == "embedding" and embedding["input_tokens"] == 17


@pytest.mark.parametrize("outcome", ["complete", "eof", "closed", "cancelled"])
async def test_meter_counts_stream_once_only_after_terminal_usage(tmp_path, outcome):
    events, artifacts = RecordingEvents(), LocalArtifactStore(tmp_path)
    emitter = AgentEventEmitter(events, artifacts, runtime_config_snapshot_id="snapshot")
    client = StreamClient(incomplete=outcome == "eof")
    install_provider_meter(client)
    wrapped = client.create
    install_provider_meter(client)
    assert client.create is wrapped
    stream = ModelGateway(client).stream(ModelCall(messages=(), snapshot=evaluation_snapshot()))
    async with event_emission_scope(emitter, "run", "answer", user_id="u"):
        assert (await anext(stream)).text == "first"
        assert [e.event_type for e in events.events] == ["PROVIDER_REQUEST_STARTED"]
        if outcome == "closed":
            await stream.aclose()
        elif outcome == "cancelled":
            pending = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        elif outcome == "eof":
            client.release.set()
            with pytest.raises(RuntimeError, match="terminal"):
                await anext(stream)
        else:
            client.release.set()
            assert [e.kind async for e in stream] == ["delta", "completed"]
    assert client.closed and client.calls == 1
    data = attributes(events.events, artifacts)
    assert data[0]["provider_request_id"] == data[1]["provider_request_id"]
    assert "first" not in str(data)
    if outcome == "complete":
        assert [e.event_type for e in events.events[1:]] == ["PROVIDER_REQUEST_COMPLETED", "LLM_COMPLETED"]
        assert data[1]["input_tokens"] == 4 and data[1]["output_tokens"] == 2
    else:
        assert [e.event_type for e in events.events[1:]] == ["PROVIDER_REQUEST_FAILED"]
        assert "input_tokens" not in data[1]


@pytest.mark.parametrize("has_usage", [True, False])
async def test_responses_stream_missing_usage_is_not_a_zero_token_success(tmp_path, has_usage):
    events, artifacts = RecordingEvents(), LocalArtifactStore(tmp_path)
    emitter = AgentEventEmitter(events, artifacts, runtime_config_snapshot_id="snapshot")
    response = {"model": "actual", "status": "completed"}
    if has_usage:
        response["usage"] = {"input_tokens": 23, "output_tokens": 7, "input_tokens_details": {"cached_tokens": 5}}

    async def chunks():
        yield {"type": "response.completed", "response": response}

    async def create(**kwargs):
        return chunks()

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    install_provider_meter(client)
    async with event_emission_scope(emitter, "run", "answer", user_id="u"):
        stream = ModelGateway(client).stream(ModelCall(messages=(), snapshot=evaluation_snapshot()))
        assert [e.kind async for e in stream] == ["completed"]
    data = attributes(events.events, artifacts)
    assert data[1]["actual_model"] == "actual"
    if has_usage:
        assert (data[1]["input_tokens"], data[1]["output_tokens"], data[1]["cached_input_tokens"]) == (23, 7, 5)
    else:
        assert "input_tokens" not in data[1] and "output_tokens" not in data[1]
        assert len(data) == 2
