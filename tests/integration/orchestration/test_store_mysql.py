"""Run only against an explicitly provided disposable MySQL schema."""
import asyncio
import os
from uuid import uuid4

import pytest
from sqlalchemy import delete, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from agentic_rag.orchestration import schema
from agentic_rag.orchestration.contracts import content_hash
from agentic_rag.orchestration.store import CoordinationStore
from tests.unit.orchestration.test_evidence import SNAPSHOT, candidate, ranked
from tests.unit.orchestration.test_store import plan

pytestmark = pytest.mark.integration


async def test_mysql_candidate_hash_survives_json_score_roundtrip():
    dsn = os.getenv("AGENTIC_RAG_TEST_MYSQL_DSN")
    if not dsn:
        pytest.skip("set AGENTIC_RAG_TEST_MYSQL_DSN to an explicitly disposable schema")
    engine = create_async_engine(dsn)
    run_id = str(uuid4())
    try:
        async with engine.begin() as conn:
            await conn.run_sync(schema.metadata.create_all)
        async with engine.connect() as conn:
            # Keep all test rows inside an outer transaction rolled back on close.
            await conn.begin()
            factory = async_sessionmaker(conn, join_transaction_mode="create_savepoint")
            store = CoordinationStore(factory, enforce_source_access=False)
            await store.initialize(run_id=run_id, user_id="user-1", question="Compare", snapshot=SNAPSHOT)
            work = await store.submit_plan(run_id, "decision", 0, plan())
            expected = {}
            for key, work_id, score in zip(("r1", "r2"), work, (1 / 71, 0.025779967159277502), strict=True):
                claim = await store.claim(work_id, "worker")
                result = candidate(key, "revenue", ranked(score=score))
                result_id = await store.submit_result(claim, result.model_dump(mode="json"))
                stored = await store.read_result(result_id)
                expected[key] = {"result_id": result_id, "hash": content_hash(stored["payload"])}
            frozen = await store.collect_group(run_id, "g1")
            assert {m["task_key"]: m["results"] for m in frozen["members"]} == {
                key: [ref] for key, ref in expected.items()
            }
    finally:
        await engine.dispose()


@pytest.mark.parametrize("same_work", [True, False])
async def test_mysql_repeatable_read_has_one_claim_winner_and_case_sensitive_keys(same_work):
    dsn = os.getenv("AGENTIC_RAG_TEST_MYSQL_DSN")
    if not dsn:
        pytest.skip("set AGENTIC_RAG_TEST_MYSQL_DSN to an explicitly disposable schema")
    engine = create_async_engine(dsn, isolation_level="REPEATABLE READ")
    run_id = str(uuid4())
    try:
        async with engine.begin() as conn:
            await conn.run_sync(schema.metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        first, second = CoordinationStore(factory), CoordinationStore(factory)
        await first.initialize(run_id=run_id, user_id="test", question="q", snapshot=SNAPSHOT.model_copy(update={"max_parallel_subagents_per_run": 1}))
        work = await first.submit_plan(run_id, "decision", 0, plan())
        winners = await asyncio.gather(first.claim(work[0], "one"), second.claim(work[0 if same_work else 1], "two"))
        assert sum(value is not None for value in winners) == 1
        async with factory() as db:
            collations = (await db.execute(text("SHOW FULL COLUMNS FROM agent_work_items"))).mappings().all()
        assert next(c for c in collations if c["Field"] == "logical_key")["Collation"].endswith("_bin")
    finally:
        async with engine.begin() as conn:
            for table in reversed(list(schema.metadata.tables.values())):
                if "run_id" in table.c:
                    await conn.execute(delete(table).where(table.c.run_id == run_id))
            await conn.execute(delete(schema.runs).where(schema.runs.c.id == run_id))
        await engine.dispose()


async def test_mysql_tool_supervisor_replays_inbox_and_publishes_one_graded_lookup():
    """Exercise v2 input hashes, fast group identity and finalization after JSON round-trips."""
    from agentic_rag.orchestration.evidence import EvidencePreparer
    from agentic_rag.orchestration.execution import StageExecutor
    from agentic_rag.orchestration.service import CoordinationService
    from agentic_rag.orchestration.worker import AgentWorker
    from tests.unit.orchestration.test_evidence import Hydrator
    from tests.unit.orchestration.test_full_path import Broker
    from tests.unit.orchestration.test_tool_supervisor import Provider, invoke

    dsn = os.getenv("AGENTIC_RAG_TEST_MYSQL_DSN")
    if not dsn:
        pytest.skip("set AGENTIC_RAG_TEST_MYSQL_DSN to an explicitly disposable schema")
    engine = create_async_engine(dsn)
    run_id = str(uuid4())
    try:
        async with engine.begin() as conn:
            await conn.run_sync(schema.metadata.create_all)
        async with engine.connect() as conn:
            await conn.begin()
            store = CoordinationStore(
                async_sessionmaker(conn, join_transaction_mode="create_savepoint", expire_on_commit=False),
                enforce_source_access=False,
            )
            snapshot = SNAPSHOT.model_copy(update={
                "graph_version": "supervisor-v2", "orchestration_version": "supervisor-v2",
                "answer_protocol_version": "answer-v3", "main_model_id": "main", "light_model_id": "flash",
            })
            await store.initialize(run_id=run_id, user_id="user-1", question="What was the revenue?", snapshot=snapshot)
            provider = Provider({"calls": [invoke("fast_retrieval", query="Annual revenue", on_sufficient="finish")]})
            worker = AgentWorker(store, StageExecutor(store, provider, retrieval=provider,
                preparer=EvidencePreparer(Hydrator())), worker_id="worker", role="all")
            for n in range(12):
                service = CoordinationService(store, Broker(), worker_id=str(n))
                await service.tick(public_runs=False)
                await worker.run_one()
                row = await store.read_run(run_id)
                if row["status"] == "completed":
                    break
            assert row["status"] == "completed"
            assert row["data"]["answer"]["faithfulness"] == "passed"
            assert len(row["data"]["tool_calls"]) == 1
            assert provider.calls == [("ToolDecision", "main"), ("GradeResult", "flash"),
                                      ("Answer", "main"), ("QualityResult", "flash")]
    finally:
        await engine.dispose()
