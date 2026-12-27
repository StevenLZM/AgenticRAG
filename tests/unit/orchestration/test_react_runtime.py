"""Exercise native calls through the leased workers and the formal trace reader."""

import json
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from agentic_rag.orchestration import schema
from agentic_rag.orchestration.coordinator import Coordinator
from agentic_rag.orchestration.evidence import EvidencePreparer
from agentic_rag.orchestration.execution import StageExecutor
from agentic_rag.orchestration.react_tools import arithmetic
from agentic_rag.orchestration.worker import AgentWorker
from agentic_rag.query.calculator import UnsafeExpression
from agentic_rag.runtime.model_gateway import ModelGateway
from tests.unit.evals.test_supervisor_trace import (
    CONFIG_V2,
    candidate,
    collect,
    public_run,
    supervisor,  # noqa: F401
)
from tests.unit.orchestration.test_evidence import Hydrator


CONFIG = CONFIG_V2.model_copy(update={"graph_version": "supervisor-v3", "orchestration_version": "supervisor-v3"})


def request(name, **args):
    return {"function": {"name": name, "arguments": json.dumps(args)}}


class Client:
    def __init__(self, *turns):
        self.turns = iter(turns)
        self.chat = SimpleNamespace(completions=self)
        self.requests = []

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        turn = next(self.turns)
        msg = {"content": turn} if isinstance(turn, str) else {"tool_calls": turn}
        return {"choices": [{"message": msg}], "usage": {"completion_tokens": 12}}


class Retrieval:
    async def retrieve_candidates(self, req, scope, snapshot):
        return candidate(snapshot, query=req.query).candidates[0]


async def drive(store, client):
    executor = StageExecutor(
        store, ModelGateway(client), retrieval=Retrieval(), preparer=EvidencePreparer(Hydrator())
    )
    worker = AgentWorker(store, executor, worker_id="native", role="all")
    for _ in range(24):
        if not await worker.run_one():
            break
        async with store.session_factory() as db:
            ids = list((await db.scalars(select(schema.results.c.id))).all())
        for result_id in reversed(ids):
            await store.receive_result(result_id)
        # Resume with a new coordinator on every tick. Duplicate notifications must be harmless.
        await Coordinator(store).advance("run-1")
        await Coordinator(store).advance("run-1")
    return await store.read_run("run-1")


@pytest.mark.parametrize("supervisor", [(CONFIG, "Double the amount.")], indirect=True)
async def test_native_react_dispatch_and_audit(supervisor):  # noqa: F811
    engine, store = supervisor
    client = Client(
        [
            request("todo_write", steps=["read"]),
            request("search_knowledge", query="amount"),
            request("search_knowledge", query="other", strategy="keyword"),
        ],
        [request("calculate", expression="120*2", sources=["s1"]), request("todo_write", steps=[])],
        "240 million [cite:s1][cite:forged]",
    )
    run = await drive(store, client)
    assert run["status"] == "completed"
    answer = run["data"]["answer"]
    assert answer["faithfulness"] == "unreviewed"
    assert answer["input"]["analyses"][0]["result"]["calculations"][0]["value"] == "240"
    assert len(answer["input"]["evidence"]) == 2
    assert "forged" not in answer["text"]
    assert len(client.requests) == 3
    assert "Revenue is 120" in client.requests[-1]["messages"][1]["content"]
    assert run["data"]["budget"]["queries"]["used"] == 2
    trace = await collect(engine, await public_run(store, CONFIG), CONFIG)
    assert trace["retrieval_calls"] == 2 and trace["answer"] == "240 million"
    assert trace["grades"] == [] and not trace["tasks"]
    assert trace["quality_status"] == "unreviewed"


@pytest.mark.parametrize("supervisor", [(CONFIG, "Help")], indirect=True)
async def test_bad_parameters_do_not_drop_other_results(supervisor):  # noqa: F811
    engine, store = supervisor
    client = Client(
        [request("search_knowledge", query="amount", user_id="other"), request("unknown")],
        [request("calculate", expression="12/0"), request("search_knowledge", query="amount")],
        "Found it [cite:s1]",
    )
    run = await drive(store, client)
    assert run["status"] == "completed"
    calls = run["data"]["tool_calls"]
    assert [c["status"] for c in calls] == ["failed", "failed", "failed", "succeeded"]
    assert "user_id" in calls[0]["output"]["error"]
    assert "division by zero" in calls[2]["output"]["hint"]
    assert "other" not in str(calls[0])
    trace = await collect(engine, await public_run(store, CONFIG), CONFIG)
    assert trace["retrieval_calls"] == 1


@pytest.mark.parametrize("expression", ["2**3", "1/0", "3 + a", "f(3)", "2[0]", "0.1.2", "5//2"])
def test_calculator_is_bounded(expression):
    with pytest.raises(UnsafeExpression):
        arithmetic(expression)


def test_decimal_arithmetic():
    assert arithmetic("(0.1 + 0.2) * 3") == "0.9"


@pytest.mark.parametrize("supervisor", [(CONFIG, "Please find it.")], indirect=True)
async def test_delegation_can_use_direct_search_sources(supervisor):  # noqa: F811
    engine, store = supervisor
    client = Client(
        [request("search_knowledge", query="amount")],
        [request("spawn_agent", role="analysis", objective="Read the source")],
        '{"summary": "Use s1"}',
        [request("search_knowledge", query="another")],
        [request("search_knowledge", query="once again")],
        "Use [cite:s1]",
    )
    run = await drive(store, client)
    assert run["status"] == "completed"
    assert "Revenue is 120" in client.requests[2]["messages"][-1]["content"]
    assert run["data"]["tool_calls"][1]["output"] == {"advice": "Use s1"}
    trace = await collect(engine, await public_run(store, CONFIG), CONFIG)
    assert len(trace["retrieval_rounds"]) == 3


@pytest.mark.parametrize("supervisor", [(CONFIG, "Initial")], indirect=True)
async def test_unauthorized_source_revocation_blocks_history(supervisor):  # noqa: F811
    from datetime import datetime, timedelta
    from sqlalchemy import insert, update
    from sqlalchemy.ext.asyncio import async_sessionmaker
    from agentic_rag.domain.models import UserScope
    from agentic_rag.persistence.conversations import SqlAlchemyConversationReader
    from agentic_rag.persistence.repositories import agent_runs, documents, document_versions

    engine, store = supervisor
    client = Client([request("search_knowledge", query="amount")], "A [cite:s1]")
    run = await drive(store, client)
    public = await public_run(store, CONFIG)
    start = datetime(2026, 1, 1)
    async with engine.begin() as db:
        for table in (agent_runs, documents, document_versions):
            await db.run_sync(table.create)
        for item in run["data"]["answer"]["input"]["evidence"]:
            await db.execute(
                insert(documents).values(
                    id=item["document_id"],
                    user_id="user-1",
                    source_type="upload",
                    filename="test",
                    mime_type="text/plain",
                    content_hash="hash",
                    status="active",
                    created_at=start,
                    updated_at=start,
                )
            )
            await db.execute(
                insert(document_versions).values(
                    id=item["document_version_id"],
                    document_id=item["document_id"],
                    version_no=1,
                    parser_version="test",
                    pipeline_version="test",
                    embedding_version="test",
                    index_generation=CONFIG.index_generation,
                    status="active",
                    created_at=start,
                )
            )
        for i in (1, 2):
            await db.execute(
                insert(agent_runs).values(
                    id=f"run-{i}",
                    user_id="user-1",
                    thread_id="t",
                    checkpoint_thread_id="thread",
                    active_slot=None if i == 1 else 1,
                    status="completed" if i == 1 else "running",
                    question=f"q-{i}",
                    runtime_config_snapshot_id=CONFIG.snapshot_id,
                    runtime_config_snapshot=CONFIG.model_dump(mode="json"),
                    created_at=start + timedelta(minutes=i),
                    finished_at=start + timedelta(minutes=i) if i == 1 else None,
                    answer_sources=public["answer_sources"] if i == 1 else None,
                    answer=public["answer"] if i == 1 else None,
                )
            )
    reader = SqlAlchemyConversationReader(async_sessionmaker(engine))

    async def history():
        context = await reader.load(UserScope(user_id="user-1"), run_id="run-2", thread_id="t")
        return [turn.content for turn in context.history]

    assert await history() == ["q-1", "A"]
    uncited = run["data"]["react"]["sources"]["s2"]
    async with engine.begin() as db:
        await db.execute(
            update(documents).where(documents.c.id == uncited["document_id"]).values(status="deleted")
        )
    assert await history() == ["q-1"]


@pytest.mark.parametrize("supervisor", [(CONFIG, "Private")], indirect=True)
async def test_broken_receipt_rejected_by_collector(supervisor):  # noqa: F811
    from sqlalchemy import update
    from evals.runtime_protocol import TraceProtocolError

    engine, store = supervisor
    row = await drive(store, Client([request("search_knowledge", query="amount")], "A [cite:s1]"))
    pub = await public_run(store, CONFIG)
    receipt = row["data"]["tool_calls"][0]
    receipt.pop("result_ref")
    receipt.pop("work_id")
    async with engine.begin() as db:
        await db.execute(update(schema.runs).values(data=row["data"]))
    with pytest.raises(TraceProtocolError, match="missing worker"):
        await collect(engine, pub, CONFIG)
