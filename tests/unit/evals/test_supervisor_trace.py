"""Exercise the evaluation adapter against the actual SQL supervisor lifecycle."""

from datetime import timedelta
import json

import pytest
from sqlalchemy import delete, insert, select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from agentic_rag.orchestration import schema
from agentic_rag.orchestration.agents import AnalysisResult
from agentic_rag.orchestration.contracts import CandidateResult, Finding, content_hash
from agentic_rag.orchestration.evidence import EvidencePreparer
from agentic_rag.orchestration.execution import StageExecutor
from agentic_rag.orchestration.store import CoordinationStore
from agentic_rag.orchestration.streaming import (
    QualityResult,
    append_delta,
    complete_quality,
    complete_text,
    fail_output,
    public_answer,
    source_snapshot,
)
from agentic_rag.persistence.repositories import agent_events, agent_runs
from agentic_rag.retrieval.models import RankedHitRef, RetrievalObservation
from agentic_rag.runtime.models import EvaluationMetadata
from evals.runtime_protocol import (
    SUPERVISOR, SUPERVISOR_V2, ProjectionPending, TraceProtocolError, verify_final_response,
)
from tests.unit.orchestration.test_contracts import group_payload, task_payload
from tests.unit.orchestration.test_evidence import SNAPSHOT, Hydrator, ranked
from tests.unit.orchestration.test_runtime import complete

CONFIG = SNAPSHOT.model_copy(update={
    "graph_version": "supervisor-v1",
    "orchestration_version": "supervisor-v1",
    "answer_protocol_version": "answer-v2",
    "evaluation": EvaluationMetadata(session_id="offline", dataset_sha256="a" * 64,
                                     corpus_snapshot_id="b" * 64),
})
CONFIG_V2 = CONFIG.model_copy(update={
    "graph_version": "supervisor-v2", "orchestration_version": "supervisor-v2",
    "answer_protocol_version": "answer-v3",
})


@pytest.fixture
async def supervisor(tmp_path, request):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'coordination.db'}")
    try:
        async with engine.begin() as db:
            await db.run_sync(schema.metadata.create_all)
        store = CoordinationStore(async_sessionmaker(engine, expire_on_commit=False),
                                  enforce_source_access=False)
        config, question = getattr(request, "param", (CONFIG, "Revenue?"))
        await store.initialize(run_id="run-1", user_id="user-1", question=question, snapshot=config)
        yield engine, store
    finally:
        await engine.dispose()


def candidate(config=CONFIG, origin_key="fast", query="revenue"):
    first, second = ranked("p1").hits[0], ranked("p2", content="unused candidate").hits[0]
    hits = (first, second)
    refs = tuple(RankedHitRef.model_validate(hit, from_attributes=True) for hit in hits)
    observation = RetrievalObservation(
        user_id="user-1", snapshot_id=config.snapshot_id, index_generation=config.index_generation,
        stages={"dense": (), "bm25": refs[::-1], "rrf": refs, "rerank": refs},
        selected_parent_ids=(), hydrated_parent_ids=(),
    )
    batch = ranked().model_copy(update={
        "snapshot_id": config.snapshot_id, "hits": hits, "observation": observation,
        "degraded_components": ("dense",), "query": query,
    })
    return CandidateResult(origin_key=origin_key, origin="fast_pipeline", criterion_ids=("answer",),
                           candidates=(batch,), context={"reason": "private planning"})


async def prepare_and_grade(store, *, criterion="answer", sufficient=True, legacy=False):
    work, = await store.list_ready("prepare")
    claim = await store.claim(work["id"], "prepare")
    prepared = await StageExecutor(store, None, preparer=EvidencePreparer(Hydrator()))(claim)
    if legacy:
        prepared.pop("parent_observations", None)
    ref = next(iter(prepared["packed"]["manifest"]))
    result = await store.submit_result(claim, prepared)
    await store.receive_result(result)
    grade_ref = await complete(store, "grade", {
        "bundle_hash": content_hash(prepared), "decision": "sufficient" if sufficient else "insufficient",
        "coverage": [{"criterion_id": criterion, "status": "supported" if sufficient else "unsupported",
                      "evidence_refs": [ref] if sufficient else []}],
        "gaps": [] if sufficient else [{"criterion_id": criterion, "description": "missing source"}],
    })
    return grade_ref, ref


async def start_fast(store):
    await complete(store, "route", {"kind": "fact", "reason": "private routing", "requires_calculation": False, "multiple_targets": False})
    await complete(store, "fast_retrieval", candidate().model_dump(mode="json"))


async def fast(store, *, quality="passed", legacy=False):
    await start_fast(store)
    _, ref = await prepare_and_grade(store, legacy=legacy)
    await finish(store, ref, quality=quality)


async def finish(store, ref=None, *, quality="passed"):
    answer = await store.claim((await store.list_ready("answer"))[0]["id"], "answer")
    if ref:
        await append_delta(store, answer, "Revenue is ")
        await append_delta(store, answer, f"120 million. [cite:{ref}]")
    else:
        await append_delta(store, answer, "Which firm?")
    if quality == "interrupted":
        await fail_output(store, answer, "worker_lost")
        return
    await complete_text(store, answer)
    check = await store.claim((await store.list_ready("quality"))[0]["id"], "quality")
    if quality == "unavailable":
        await fail_output(store, check, "quality_timeout")
    else:
        raw = check.state["answer"]
        await complete_quality(store, check, QualityResult(
            input_hash=raw["input_hash"], answer_hash=raw["answer_hash"], faithfulness=quality,
            issues=["private quality rationale"],
        ))


async def public_run(store, config=CONFIG):
    row = await store.read_run("run-1")
    return {
        "id": row["id"], "user_id": row["user_id"],
        "runtime_config_snapshot_id": config.snapshot_id, "question": row["data"]["question"],
        "status": row["status"], "error_code": row["data"].get("termination_reason") if row["status"] == "failed" else None,
        "answer": public_answer(row).model_dump(mode="json") if row["data"]["answer"] else None,
        "answer_sources": source_snapshot(row) if row["data"]["answer"] else None,
        "route": row["data"]["route"], "created_at": row["created_at"] - timedelta(seconds=1),
        "finished_at": row["created_at"] + timedelta(seconds=5),
    }


async def collect(engine, run, config=CONFIG):
    from evals.supervisor_trace import collect_supervisor_trace

    async with engine.connect() as db:
        return await collect_supervisor_trace(db, run, config)


async def test_fast_retrieval_uses_actual_stage_rankings_and_final_frozen_context(supervisor):
    from evals.formal_command import actual_contexts

    engine, store = supervisor
    await fast(store)
    run = await public_run(store)
    trace = await collect(engine, run)
    assert trace == json.loads(json.dumps(trace)) == await collect(engine, run)
    assert trace["route"] == "fast_rag" and trace["execution_version"] == "supervisor-v1"
    assert trace["answer_protocol_version"] == "answer-v2"
    assert trace["quality_status"] == "passed" and trace["answer_mode"] == "full"
    assert trace["public_answer"] == run["answer"]
    assert trace["answer"] == "Revenue is 120 million."
    assert trace["ttft_seconds"] >= 1
    assert trace["retrieval_calls"] == 1
    batch, = trace["retrieval_rounds"]
    assert batch["stages"]["bm25"] == ["c-p2", "c-p1"]
    assert batch["stages"]["rerank"] == ["c-p1", "c-p2"]
    assert batch["stage_status"]["dense"] == "failed"
    assert batch["stage_status"]["rrf"] == "degraded"
    assert batch["stage_status"]["parent"] == "available"
    assert batch["parent_ids"] == ["p1", "p2"]
    assert not batch["observation"]["hydrated_parent_ids"]
    assert [item["parent_id"] for item in trace["context_items"]] == ["p1"]
    assert len(actual_contexts(trace)) == 1
    assert trace["grades"][0]["decision"] == "sufficient"
    assert "private" not in json.dumps(trace) and "unused candidate" not in json.dumps(trace)


@pytest.mark.parametrize("quality", ["failed", "unavailable", "interrupted"])
async def test_quality_failure_is_distinct_from_interrupted_text(supervisor, quality):
    engine, store = supervisor
    await fast(store, quality=quality, legacy=True)
    trace = await collect(engine, await public_run(store))
    assert trace["retrieval_rounds"][0]["stage_status"]["parent"] == "unknown"
    if quality == "interrupted":
        assert trace["outcome"] == "worker_lost" and trace["terminal_status"] == "interrupted"
        assert trace["quality_status"] == "unavailable"
        assert trace["failure_stage"] == "answer"
    else:
        assert trace["outcome"] == "completed" and trace["quality_status"] == quality
    assert trace["public_answer"]["text"].startswith("Revenue")


async def test_failure_before_frozen_inputs_does_not_fabricate_empty_observations(supervisor):
    engine, store = supervisor
    await store.abort("run-1", "deadline")
    trace = await collect(engine, await public_run(store))
    assert trace["context_items"] is None and trace["ttft_seconds"] is None
    assert trace["answer"] == "" and trace["public_answer"] is None
    assert trace["outcome"] == "deadline" and trace["quality_status"] is None


@pytest.mark.parametrize("change", [
    "tenant", "snapshot", "question", "input", "public", "chunk", "candidate", "result_hash",
    "rehash_input", "status", "public_sources", "pending", "grade", "parent_join", "answer_hash", "route",
])
async def test_reject_inconsistent_persisted_supervisor_proofs(supervisor, change):
    engine, store = supervisor
    await fast(store)
    run = await public_run(store)
    async with engine.begin() as db:
        if change == "tenant":
            run["user_id"] = "another"
        elif change == "status":
            run["status"] = "failed"
        elif change == "public_sources":
            run["answer_sources"] = {"invalid": "snapshot"}
        elif change == "public":
            run["answer"]["text"] = "another answer"
        elif change == "chunk":
            await db.execute(delete(schema.chunks).where(schema.chunks.c.seq == 1))
        elif change in {"route", "grade"}:
            await db.execute(delete(schema.results).where(schema.results.c.stage == change))
        elif change == "parent_join":
            table = schema.results
            payload = (await db.execute(select(table.c.payload).where(table.c.stage == "prepare"))).scalar_one()
            payload["parent_observations"][0]["batch_index"] = 12
            await db.execute(update(table).where(table.c.stage == "prepare").values(
                payload=payload, content_hash=content_hash(payload),
            ))
        elif change in {"candidate", "result_hash"}:
            table = schema.results
            payload = (await db.execute(select(table.c.payload).where(table.c.stage == "fast_retrieval"))).scalar_one()
            payload["candidates"][0]["observation"]["stages"]["rerank"][0]["user_id"] = "other"
            await db.execute(update(table).where(table.c.stage == "fast_retrieval").values(
                payload=payload, content_hash=content_hash(payload) if change == "candidate" else "0" * 64
            ))
        else:
            data = (await db.execute(select(schema.runs.c.data))).scalar_one()
            if change in {"input", "rehash_input"}:
                data["answer"]["input"]["evidence"][0]["content"] = "tampered"
                if change == "rehash_input":
                    data["answer"]["input_hash"] = content_hash(data["answer"]["input"])
            elif change == "pending":
                data["answer"]["faithfulness"] = run["answer"]["faithfulness"] = "pending"
            elif change == "answer_hash":
                data["answer"]["answer_hash"] = "changed"
            elif change == "snapshot":
                data["snapshot"]["evaluation"]["dataset_sha256"] = "9" * 64
            else:
                data["question"] = "another question"
            await db.execute(update(schema.runs).values(data=data))
    with pytest.raises(TraceProtocolError):
        await collect(engine, run)


async def test_runtime_collector_reads_isolated_sql_run_without_query_checkpoint(supervisor, tmp_path):
    from evals.collector import RuntimeCollector

    engine, store = supervisor
    await fast(store)
    run = await public_run(store)
    thread = "eval-v2-" + "f" * 32
    async with engine.begin() as db:
        await db.run_sync(agent_runs.create)
        await db.run_sync(agent_events.create)
        await db.execute(insert(agent_runs).values(
            **run, thread_id=thread, checkpoint_thread_id=f"query:user-1:{thread}",
            runtime_config_snapshot=CONFIG.model_dump(mode="json"),
        ))
    collector = RuntimeCollector(engine, tmp_path / "no-query-checkpoint")
    await collector.preflight(SUPERVISOR)
    args = dict(run_id=run["id"], user_id=run["user_id"], question=run["question"], snapshot_id=CONFIG.snapshot_id)
    trace = await collector.collect_v2(**args)
    assert trace["public_answer"] == run["answer"]
    assert trace["ttft_seconds"] >= 1 and trace["total_seconds"] == 6
    assert trace["provider_usage"]["status"] == "unknown"
    async with engine.begin() as db:
        await db.execute(update(agent_runs).values(status="running", active_slot=1))
    with pytest.raises(ProjectionPending):
        await collector.collect_v2(**args)
    async with engine.begin() as db:
        await db.execute(update(agent_runs).values(status="completed", active_slot=None,
                                                   checkpoint_thread_id="query:user-1:eval-v2-foreign"))
    with pytest.raises(ValueError):
        await collector.collect_v2(**args)


async def supervise(store, **decision):
    item, = await store.list_ready("supervisor")
    return await complete(store, "supervisor", {
        "input_hash": item["payload"]["input_hash"], "decision": {"reason": "private plan", **decision},
    })


async def decide(store, **decision):
    from agentic_rag.orchestration.supervisor_tools import ToolDecision

    item, = await store.list_ready("supervisor")
    return await complete(store, "supervisor", {
        "input_hash": item["payload"]["input_hash"],
        "decision": ToolDecision.model_validate(decision).model_dump(mode="json"),
    })


@pytest.mark.parametrize("supervisor,decision,route,mode", [
    ((CONFIG_V2, "Hello"), {"calls": [{"name": "chat", "args": {"text": "Hi!"}}]}, "chat", "chat"),
    ((CONFIG_V2, "Revenue?"), {"action": "clarify", "question": "Which firm?"}, "clarify", "clarification"),
], indirect=["supervisor"])
async def test_direct_v3_answer_has_no_route_answer_or_review_worker(supervisor, decision, route, mode):
    engine, store = supervisor
    await decide(store, **decision)
    run = await public_run(store, CONFIG_V2)
    trace = await collect(engine, run, CONFIG_V2)
    assert trace["execution_version"] == "supervisor-v2" and trace["answer_protocol_version"] == "answer-v3"
    assert trace["public_answer"] == run["answer"]
    assert trace["quality_status"] == "not_applicable" and trace["answer_mode"] == mode
    assert trace["ttft_seconds"] >= 1 and trace["runtime_route"] == route
    assert trace["context_items"] == trace["grades"] == trace["cited_evidence_ids"] == []
    assert [w["stage"] for w in trace["work_items"]] == ["supervisor"]
    assert [a["action"] for a in trace["actions"]] == [route]
    assert trace["retrieval_calls"] == 0 and trace["supervisor_decisions"] == 1
    verify_final_response(dict(run, run_id=run["id"], answer_protocol_version="answer-v3"), trace, SUPERVISOR_V2)
    async with engine.begin() as db:
        await db.execute(update(schema.chunks).where(schema.chunks.c.seq == 2).values(data={"faithfulness": "pending"}))
    with pytest.raises(TraceProtocolError):
        await collect(engine, run, CONFIG_V2)


@pytest.mark.parametrize("supervisor", [(CONFIG_V2, "Revenue?")], indirect=True)
async def test_v3_fast_calls_are_bound_to_distinct_work_and_only_active_evidence_is_published(supervisor):
    from evals.agent_metrics_v2 import agent_metrics

    engine, store = supervisor
    groups = []
    for query, on_sufficient in (("revenue", "observe"), ("annual revenue", "finish")):
        await decide(store, calls=[{"name": "fast_retrieval", "args": {"query": query, "on_sufficient": on_sufficient}}])
        work, = await store.list_ready("fast_retrieval")
        group = work["payload"]["group_key"]
        groups.append(group)
        await complete(store, "fast_retrieval", candidate(CONFIG_V2, group, query).model_dump(mode="json"))
        grade_ref, ref = await prepare_and_grade(store)
    await finish(store, ref)
    run = await public_run(store, CONFIG_V2)
    trace = await collect(engine, run, CONFIG_V2)
    assert trace["route"] == "fast_rag" and trace["runtime_route"] == "fast"
    assert [r["origin_key"] for r in trace["retrieval_rounds"]] == groups
    assert groups == ["fast:" + c["call_id"] for c in trace["tool_calls"]]
    assert len(set(groups)) == 2 and trace["supervisor_decisions"] == trace["retrieval_calls"] == 2
    assert [a["action"] for a in trace["actions"]] == ["fast_retrieval", "fast_retrieval"]
    assert [g["group_key"] for g in trace["grades"]] == groups
    assert [g["grade_ref"] for g in trace["public_answer"]["evidence_assessments"]] == [grade_ref]
    assert trace["quality_status"] == "passed" and trace["cited_evidence_ids"] == [ref]
    mixed = dict(run["answer"], protocol_version="answer-v2")
    with pytest.raises(TraceProtocolError, match="protocol"):
        verify_final_response(dict(run, run_id=run["id"], answer_protocol_version="answer-v3", answer=mixed),
                              dict(trace, public_answer=mixed), SUPERVISOR_V2)
    assert trace["ttft_seconds"] >= 1 and "private" not in json.dumps(trace)
    assert agent_metrics(trace)["budget_exhausted"] is None
    stages = [w["stage"] for w in trace["work_items"]]
    assert stages.count("grade") == 2 and stages.count("quality") == 1 and "route" not in stages
    async with engine.begin() as db:
        await db.execute(update(schema.work_items).where(schema.work_items.c.id == work["id"]).values(
            payload={**work["payload"], "group_key": groups[0]}))
    with pytest.raises(TraceProtocolError):
        await collect(engine, run, CONFIG_V2)


@pytest.mark.parametrize("supervisor", [(CONFIG_V2, "Translate: hello")], indirect=True)
async def test_user_input_still_binds_the_answer_worker_but_does_not_invent_a_review(supervisor):
    engine, store = supervisor
    await decide(store, action="finish", mode="user_input")
    item, = await store.list_ready("answer")
    claim = await store.claim(item["id"], "writer")
    await append_delta(store, claim, "你好")
    await complete_text(store, claim)
    trace = await collect(engine, await public_run(store, CONFIG_V2), CONFIG_V2)
    assert trace["answer"] == "你好" and trace["answer_mode"] == "user_input"
    assert trace["quality_status"] == "not_applicable"
    assert {w["stage"] for w in trace["work_items"]} == {"supervisor", "answer"}
    assert trace["tool_calls"] == [] and trace["retrieval_calls"] == 0


@pytest.mark.parametrize("supervisor", [(CONFIG_V2, "Revenue?")], indirect=True)
async def test_tool_actions_keep_decisions_distinct_from_todos_and_accepted_tasks(supervisor):
    engine, store = supervisor
    await decide(store, calls=[
        {"name": "todo_write", "args": {"expected_revision": 0, "steps": [{"key": "sales", "title": "private plan"}]}},
        {"name": "spawn_agents", "args": {"tasks": [{"key": "sales", "role": "retrieval", "objective": "private task"}]}},
    ])
    result = candidate(CONFIG_V2, "sales").model_copy(update={"origin": "agent_task", "criterion_ids": ("sales",)})
    await complete(store, "retrieval", result.model_dump(mode="json"))
    _, ref = await prepare_and_grade(store, criterion="sales")
    await decide(store, action="finish")
    await finish(store, ref)
    trace = await collect(engine, await public_run(store, CONFIG_V2), CONFIG_V2)
    assert trace["supervisor_decisions"] == 2
    assert [a["action"] for a in trace["actions"]] == ["todo_write", "spawn_agents", "finish"]
    assert [c["name"] for c in trace["tool_calls"]] == ["todo_write", "spawn_agents"]
    assert trace["tasks"][0]["acceptance"] == "accepted" and trace["todo_revision"] == 1
    assert trace["todos"] == [{"id": "sales", "status": "completed", "blocked_by": []}]
    assert "private" not in json.dumps(trace) and trace.get("todo_history") is None


@pytest.mark.parametrize("supervisor", [(CONFIG_V2, "Hello")], indirect=True)
@pytest.mark.parametrize("fault", ["wrong_result", "different_chat_text", "duplicate_receipt"])
async def test_v3_rejects_unbound_tool_output(supervisor, fault):
    engine, store = supervisor
    await decide(store, calls=[{"name": "chat", "args": {"text": "Hi!"}}])
    run = await public_run(store, CONFIG_V2)
    async with engine.begin() as db:
        if fault == "different_chat_text":
            table = schema.results
            payload = await db.scalar(select(table.c.payload))
            payload["decision"]["calls"][0]["args"]["text"] = "other"
            await db.execute(update(table).values(payload=payload, content_hash=content_hash(payload)))
        else:
            data = await db.scalar(select(schema.runs.c.data))
            if fault == "wrong_result":
                data["tool_calls"][0]["call_id"] = "other:0"
            else:
                data["tool_calls"] *= 2
            await db.execute(update(schema.runs).values(data=data))
    with pytest.raises(TraceProtocolError):
        await collect(engine, run, CONFIG_V2)


@pytest.mark.parametrize("supervisor", [(CONFIG_V2, "Revenue?")], indirect=True)
async def test_v3_sql_collector_preserves_per_stage_model_usage_latency_and_pricing(supervisor, tmp_path):
    from dataclasses import asdict
    from unittest.mock import AsyncMock

    from agentic_rag.observability.logging import AgentEventEmitter, emit_model_usage, event_emission_scope
    from agentic_rag.observability.provider_usage import provider_request
    from agentic_rag.persistence.artifacts import LocalArtifactStore
    from evals.collector import RuntimeCollector
    from evals.costs_v2 import Pricing, stage_usage

    engine, store = supervisor
    await decide(store, calls=[{"name": "fast_retrieval", "args": {"query": "revenue", "on_sufficient": "finish"}}])
    item, = await store.list_ready("fast_retrieval")
    result = candidate(CONFIG_V2, item["payload"]["group_key"])
    await complete(store, "fast_retrieval", result.model_dump(mode="json"))
    _, ref = await prepare_and_grade(store)
    await finish(store, ref)
    run = await public_run(store, CONFIG_V2)

    # Exercise the production log sanitizer, scoped artifacts and read-back.
    repo = AsyncMock()
    root = tmp_path / "artifacts"
    emitter = AgentEventEmitter(repo, LocalArtifactStore(root), runtime_config_snapshot_id=CONFIG_V2.snapshot_id)
    stages = {"supervisor": "main", "grade": "light", "answer": "main", "quality": "light"}
    for stage, model in stages.items():
        async with event_emission_scope(emitter, run["id"], stage, user_id=run["user_id"]):
            async with provider_request("llm", model) as usage:
                usage.update(input_tokens=100, output_tokens=10, cached_input_tokens=0, actual_model=model)
            await emit_model_usage(input_tokens=100, output_tokens=10, attempts=1, latency_ms=3)
    async with engine.begin() as db:
        await db.run_sync(agent_runs.create)
        await db.run_sync(agent_events.create)
        await db.execute(insert(agent_runs).values(
            **run, thread_id="eval-v2-tools", checkpoint_thread_id="query:user-1:eval-v2-tools",
            runtime_config_snapshot=CONFIG_V2.model_dump(mode="json"),
        ))
        for i, event in enumerate(repo.append.await_args_list, 1):
            await db.execute(insert(agent_events).values(
                {**asdict(event.args[0]), "id": i, "created_at": run["created_at"]},
            ))
    collector = RuntimeCollector(engine, tmp_path / "missing-checkpoint", root)
    await collector.preflight(SUPERVISOR_V2)
    trace = await collector.collect_v2(run_id=run["id"], user_id=run["user_id"],
                                       question=run["question"], snapshot_id=CONFIG_V2.snapshot_id)
    assert trace["model_operations"] == trace["provider_usage"]["requests"] == 4
    assert trace["total_seconds"] == 6 and trace["ttft_seconds"] >= 1
    assert trace["provider_requests"]["status"] == "available"
    tariff = Pricing(currency="CNY", effective_date="2026-10-01", source="offline fixture", models={
        m: dict(input_per_million=rate, output_per_million=rate, cached_input_per_million=0)
        for m, rate in (("main", 2), ("light", 1))
    })
    breakdown = stage_usage(trace["timeline"], tariff)
    assert {stage: row["models"][0] for stage, row in breakdown.items()} == stages
    assert breakdown["quality"]["cost"] == pytest.approx(110 / 1e6)
    assert breakdown["supervisor"]["cost"] == pytest.approx(220 / 1e6)


@pytest.mark.parametrize("accepted", [True, False])
async def test_research_reuses_fast_results_and_tracks_analysis_bindings(supervisor, accepted):
    engine, store = supervisor
    await start_fast(store)
    await prepare_and_grade(store, sufficient=False)
    lookup = task_payload()
    lookup["sources"]["document_ids"] = ["d-p1", "d-p2"]
    analysis = task_payload("a1", role="analysis", dependencies=[{"task_key": "r1"}])
    analysis["sources"]["document_ids"] = ["d-p1", "d-p2"]
    group = {**group_payload("r1"), "retained_fast_criteria": ["revenue"]}
    await supervise(store, action="dispatch", plan={"tasks": [lookup, analysis], "groups": [group]})
    result = candidate().model_copy(update={
        "origin_key": "r1", "origin": "agent_task", "criterion_ids": ("revenue",),
        "candidates": candidate().candidates * 2,
    })
    await complete(store, "retrieval", result.model_dump(mode="json"))
    grade_ref, ref = await prepare_and_grade(store, criterion="revenue")
    report = AnalysisResult(
        task_key="a1", status="completed" if accepted else "needs_input", calculations=(), gaps=(),
        findings=(Finding(statement="Revenue is 120 million.", evidence_refs=(ref,), criterion_ids=("revenue",)),)
        if accepted else (),
        dependency_results={"r1": grade_ref}, context={"thought": "private analysis"},
    )
    await complete(store, "analysis", report.model_dump(mode="json"))
    decision = "accepted" if accepted else "needs_input"
    assessment_ref = await complete(store, "analysis_grade", {
        "result_hash": content_hash(report), "decision": decision,
        "supported_criteria": ["revenue"] if accepted else [],
        "gaps": [] if accepted else [{"criterion_id": "revenue", "description": "private gap direction"}],
    })
    mode = "full" if accepted else "partial"
    await supervise(store, action="answer", answer_mode=mode)
    await finish(store, ref)
    trace = await collect(engine, await public_run(store))
    assert trace["route"] == "research" and trace["answer_mode"] == mode
    assert trace["quality_status"] == ("passed" if accepted else "unavailable") and trace["outcome"] == "completed"
    assert trace["retrieval_calls"] == 3
    assert [r["origin_key"] for r in trace["retrieval_rounds"]] == ["fast", "r1", "r1"]
    assert trace["retrieval_rounds"][0]["target_ids"] == ["answer", "revenue"]
    tasks = {task["task_key"]: task for task in trace["tasks"]}
    assert tasks["a1"]["dependency_results"] == {"r1": grade_ref}
    assert tasks["a1"]["acceptance"] == ("accepted" if accepted else "rejected")
    assert tasks["r1"]["acceptance"] == "accepted"
    assert trace["public_answer"]["analysis_assessments"] == (
        [{"task_key": "a1", "assessment_ref": assessment_ref}] if accepted else []
    )
    assert [g["acceptance"] for g in trace["grades"]] == ["rejected", "accepted"]
    assert trace["grades"][0]["gap_criteria"] == ["answer"]
    assert trace["grades"][1]["group_revision"] == trace["grades"][1]["aggregation_version"] == 1
    assert [a["action"] for a in trace["actions"]] == ["dispatch", decision, "answer"]
    assert trace["actions"][1]["gap_criteria"] == ([] if accepted else ["revenue"])
    assert [w["stage"] for w in trace["work_items"]].count("analysis") == 1
    assert all(w["elapsed_seconds"] >= 0 for w in trace["work_items"] if w["elapsed_seconds"] is not None)
    assert "private" not in json.dumps(trace)


async def test_clarification_has_observed_empty_context(supervisor):
    engine, store = supervisor
    await complete(store, "route", {"kind": "clarify", "reason": "ambiguous",
                                  "requires_calculation": False, "multiple_targets": False})
    await finish(store)
    trace = await collect(engine, await public_run(store))
    assert trace["context_items"] == [] and trace["retrieval_rounds"] == []
    assert trace["answer_mode"] == "clarification" and trace["quality_status"] == "passed"


async def test_stream_cancellation_retains_partial_body_and_only_strips_verified_citations(supervisor):
    engine, store = supervisor
    await start_fast(store)
    _, ref = await prepare_and_grade(store)
    work, = await store.list_ready("answer")
    claim = await store.claim(work["id"], "writer")
    await append_delta(store, claim, "  [ci")
    await append_delta(store, claim, f"te:{ref}] ")
    await append_delta(store, claim, "Revenue [cite:unverified]")
    await store.cancel("run-1", "user-1")
    run = await public_run(store)
    async with engine.begin() as db:
        await db.execute(update(schema.chunks).where(schema.chunks.c.seq == 4).values(
            created_at=run["created_at"] + timedelta(seconds=2),
        ))
    trace = await collect(engine, run)
    assert trace["terminal_status"] == trace["outcome"] == "cancelled"
    assert trace["answer"] == "Revenue [cite:unverified]"
    assert trace["ttft_seconds"] == 2


async def test_failed_preparation_keeps_retrieval_without_inventing_parent_selection(supervisor):
    engine, store = supervisor
    await start_fast(store)
    work, = await store.list_ready("prepare")
    claim = await store.claim(work["id"], "preparer")
    await store.fail(claim, "hydrate_failed")
    await store.abort("run-1", "deadline")
    trace = await collect(engine, await public_run(store))
    assert trace["context_items"] is None and trace["retrieval_calls"] == 1
    assert trace["retrieval_rounds"][0]["stage_status"]["parent"] == "unknown"
    assert {"code": "hydrate_failed", "stage": "prepare"} in trace["errors"]


async def test_only_cancellation_before_initialization_can_lack_supervisor_state(supervisor, tmp_path):
    from evals.collector import RuntimeCollector
    from evals.runtime_protocol import MissingRunState

    engine, store = supervisor
    queued = {**await public_run(store), "status": "cancelled", "started_at": None}
    cancelled = {**queued, "id": "never-initialized"}
    with pytest.raises(MissingRunState):
        await collect(engine, cancelled)
    with pytest.raises(TraceProtocolError):
        await collect(engine, {**queued, "user_id": "another"})
    with pytest.raises(TraceProtocolError):
        await collect(engine, {**queued, "id": "missing", "status": "failed"})
    with pytest.raises(TraceProtocolError):
        await collect(engine, {**queued, "id": "missing", "route": "fast"})
    async with engine.begin() as db:
        await db.run_sync(agent_runs.create)
        await db.run_sync(agent_events.create)
        await db.execute(insert(agent_runs).values(
            **cancelled, thread_id="eval-v2-cancel", checkpoint_thread_id="query:user-1:eval-v2-cancel",
            runtime_config_snapshot=CONFIG.model_dump(mode="json"),
        ))
    trace = await RuntimeCollector(engine, tmp_path / "absent").collect_v2(
        run_id=cancelled["id"], user_id=cancelled["user_id"], question=cancelled["question"],
        snapshot_id=CONFIG.snapshot_id,
    )
    assert trace["outcome"] == "cancelled" and trace["retrieval_calls"] is None


async def test_result_joins_use_identity_when_tied_timestamps_sort_grade_before_prepare(supervisor, monkeypatch):
    engine, store = supervisor
    ids = iter(["d-route", "c-fast", "b-prepare", "a-grade"])
    monkeypatch.setattr("agentic_rag.orchestration.store.new_id", lambda: next(ids))
    await fast(store)
    run = await public_run(store)
    async with engine.begin() as db:
        await db.execute(update(schema.results).values(created_at=run["finished_at"]))
    trace = await collect(engine, run)
    assert trace["grades"][0]["grade_ref"] == "a-grade"
    assert trace["retrieval_rounds"][0]["result_ref"] == "c-fast"
    assert trace["retrieval_rounds"][0]["parent_ids"] == ["p1", "p2"]


@pytest.mark.parametrize("supervisor", [(CONFIG_V2, "Revenue?")], indirect=True)
async def test_empty_partial_is_a_verified_terminal_event_without_model_credit(supervisor):
    engine, store = supervisor
    await decide(store, calls=[{"name":"fast_retrieval","args":{"query":"revenue","on_sufficient":"finish"}}])
    work, = await store.list_ready("fast_retrieval")
    group = work["payload"]["group_key"]
    await complete(store, "fast_retrieval", candidate(CONFIG_V2, group, "revenue").model_dump(mode="json"))
    await prepare_and_grade(store, sufficient=False)
    await decide(store, action="finish",mode="partial")
    run = await public_run(store, CONFIG_V2)
    trace = await collect(engine,run,CONFIG_V2)
    assert trace["answer_origin"] == "terminal_status" and trace["quality_status"] == "unavailable"
    assert not any(w["stage"] in ("quality","answer") for w in trace["work_items"])
    verify_final_response(dict(run, run_id=run["id"], answer_protocol_version="answer-v3"), trace, SUPERVISOR_V2)


@pytest.mark.parametrize("supervisor", [(CONFIG_V2, "Revenue?")], indirect=True)
async def test_rejected_draft_is_private_and_no_model_answer_gets_credit(supervisor):
    engine, store = supervisor
    await decide(store, calls=[{"name": "fast_retrieval", "args": {"query": "revenue", "on_sufficient": "finish"}}])
    work, = await store.list_ready("fast_retrieval")
    group = work["payload"]["group_key"]
    await complete(store, "fast_retrieval", candidate(CONFIG_V2, group, "revenue").model_dump(mode="json"))
    _, ref = await prepare_and_grade(store)
    await finish(store, ref, quality="failed")
    run = await public_run(store, CONFIG_V2)
    trace = await collect(engine, run, CONFIG_V2)
    assert trace["answer_origin"] == "terminal_status"
    assert "120 million" not in trace["public_answer"]["text"] and not trace["cited_evidence_ids"]
    verify_final_response(dict(run, run_id=run["id"], answer_protocol_version="answer-v3"), trace, SUPERVISOR_V2)
