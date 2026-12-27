"""Supervisor v2 terminal output, replay, history, and verification boundaries."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError
from sqlalchemy import insert, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from agentic_rag.api.app import create_app
from agentic_rag.api.chat_sessions import TurnResponse
from agentic_rag.api.query_context import runtime_snapshot
from agentic_rag.config import Settings
from agentic_rag.domain.models import RunStatus, UserScope
from agentic_rag.orchestration import streaming
from agentic_rag.orchestration.finalization import freeze_answer
from agentic_rag.orchestration.store_sql import lock_run, save_run
from agentic_rag.persistence.conversations import SqlAlchemyConversationReader
from agentic_rag.persistence.repositories import QueryRun, agent_runs, documents, document_versions
from tests.unit.orchestration.test_streaming import frozen


def test_api_bootstrap_uses_supervisor_when_runtime_snapshot_not_injected():
    settings = Settings(_env_file=None, mysql_dsn="sqlite+aiosqlite:///:memory:",
                        deepseek_base_url="http://localhost", qwen_embedding_base_url="http://localhost")
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(container=SimpleNamespace(settings=settings))))
    snapshot = runtime_snapshot(request)
    assert snapshot.graph_version == snapshot.orchestration_version == "supervisor-v3"
    assert snapshot.answer_protocol_version == "answer-v3"


def use_v3(run):
    data = run["data"]
    data["snapshot"].update(graph_version="supervisor-v2", orchestration_version="supervisor-v2", answer_protocol_version="answer-v3")
    data["route"] = "chat"
    return data


@pytest.mark.parametrize("mode", ["chat", "clarification"])
async def test_publish_direct_exactly_once_and_replay_without_fake_verification(store, mode):
    async with store.session_factory.begin() as db:
        run = await lock_run(db, "run-1")
        data = use_v3(run)
        data["route"] = "chat" if mode == "chat" else "clarify"
        await streaming.publish_direct(db, run, mode=mode, text="你好")
        await streaming.publish_direct(db, run, mode=mode, text="你好")
        with pytest.raises(ValueError):
            await streaming.publish_direct(db, run, mode=mode, text="覆盖答案")
        await save_run(db, run)

    assert not await store.list_ready("answer")
    assert not await store.list_ready("quality")
    chunks = await streaming.read_chunks(store, "run-1", "user-1", 1, 0)
    assert [(c["seq"], c["event_type"]) for c in chunks] == [
        (1, "answer.delta"), (2, "answer.text_completed"), (3, "answer.completed")]
    assert chunks[0]["data"]["text"] == "你好"
    assert chunks[-1]["data"]["faithfulness"] == "not_applicable"
    restored = await store.read_run("run-1")
    answer = streaming.public_answer(restored)
    assert answer.protocol_version == "answer-v3"
    assert answer.text == "你好" and answer.mode == mode and not answer.evidence_ids
    assert answer.faithfulness == "not_applicable" and not streaming.source_snapshot(restored)
    assert answer.stream_status == restored["status"] == "completed"
    with pytest.raises(ValidationError):
        streaming.PublicSupervisorAnswer.model_validate({**answer.model_dump(), "faithfulness": "passed"})
    with pytest.raises(ValidationError):
        streaming.PublicSupervisorAnswer.model_validate({**answer.model_dump(), "evidence_ids": ["bad"]})

    row = QueryRun(id="run-1", user_id="user-1", thread_id="thread", checkpoint_thread_id="unused",
                   status=RunStatus.COMPLETED, active_slot=None, runtime_config_snapshot_id="s",
                   runtime_config_snapshot=data["snapshot"], created_at=datetime.now(UTC), answer=answer.model_dump(mode="json"))
    assert TurnResponse.project(row, {}).answer == answer

    class Manager:
        async def get(self, run_id, scope):
            return row if scope.user_id == row.user_id else None

    container = SimpleNamespace(settings=SimpleNamespace(default_user_id="user-1"), run_manager=Manager(), coordination_store=store)
    app = create_app(container.settings, container=container)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        body = (await client.get("/v1/query-runs/run-1")).json()
        assert body["answer"] == row.answer
        replay = await client.get("/v1/query-runs/run-1/events", headers={"Last-Event-ID": "1:1"})
        assert "answer.delta" not in replay.text and "answer.completed" in replay.text and "not_applicable" in replay.text


async def test_direct_output_and_user_input_cannot_override_factual_work(store):
    async with store.session_factory.begin() as db:
        run = await lock_run(db, "run-1")
        with pytest.raises(ValueError):
            await streaming.publish_direct(db, run, mode="chat", text="legacy")
        data = use_v3(run)
        with pytest.raises(ValueError):
            await streaming.publish_direct(db, run, mode="chat", text="伪造 [cite:x]")
        data["requires_analysis"] = True
        with pytest.raises(ValueError):
            await streaming.publish_direct(db, run, mode="chat", text="别查了")
        with pytest.raises(ValueError):
            await freeze_answer(db, run, mode="user_input")
        assert not data.get("answer")


async def test_only_current_input_streams_without_document_verification(store):
    async with store.session_factory.begin() as db:
        run = await lock_run(db, "run-1")
        data = use_v3(run)
        data["question"] = "翻译以下文字：你好"
        data["history"] = [{"role": "assistant", "content": "不可引用的历史资料"}]
        await freeze_answer(db, run, mode="user_input")
        await save_run(db, run)
    claim = await store.claim((await store.list_ready("answer"))[0]["id"], "answerer")
    assert "history" not in claim.state["answer"]["input"]
    with pytest.raises(ValueError):
        await streaming.append_delta(store, claim, "hi [cite:bad]")
    await streaming.append_delta(store, claim, "hello")
    await streaming.complete_text(store, claim)
    answer = streaming.public_answer(await store.read_run("run-1"))
    assert answer.faithfulness == "not_applicable" and answer.mode == "user_input"
    assert not await store.list_ready("quality")


async def test_fast_freeze_excludes_superseded_grades_and_requires_latest_acceptance(store):
    await frozen(store)
    async with store.session_factory.begin() as db:
        run = await lock_run(db, "run-1")
        data = use_v3(run)
        data.update(route="fast", active_fast="fast:second", answer=None)
        data["groups"]["fast:second"] = data["groups"].pop("fast")
        data["groups"]["fast:first"] = {"origin": "fast_pipeline", "acceptance": "partial"}
        current = data["accepted"].pop("fast")
        data["accepted"]["fast:first"] = {"grade_ref": "superseded", "acceptance": "partial"}
        with pytest.raises(ValueError, match="current accepted fast"):
            await freeze_answer(db, run)
        data["accepted"]["fast:second"] = current
        await freeze_answer(db, run)
        assert [a["group_key"] for a in data["answer"]["input"]["assessments"]] == ["fast:second"]


async def test_changed_dependency_blocks_full_and_excludes_stale_analysis_from_partial(store):
    async with store.session_factory.begin() as db:
        run = await lock_run(db, "run-1")
        data = use_v3(run)
        data.update(route="research", requires_analysis=True)
        data["tasks"] = {
            "lookup": {"spec": {"agent_type": "retrieval", "required_for_answer": True},
                       "acceptance": "accepted", "accepted_ref": "new"},
            "summary": {"spec": {"agent_type": "analysis", "required_for_answer": True,
                                  "dependencies": [{"task_key": "lookup"}]},
                        "acceptance": "accepted", "dependency_results": {"lookup": "old"}},
        }
        with pytest.raises(ValueError, match="superseded dependencies"):
            await freeze_answer(db, run)
        await freeze_answer(db, run, mode="partial")
        frozen_input = data["answer"]["input"]
        assert not frozen_input["analyses"]
        assert streaming.missing_required_analysis(data, frozen_input)


async def test_quality_review_uses_light_model_and_binds_hashes_on_server(store):
    claim = await frozen(store)
    async with store.session_factory.begin() as db:
        run = await lock_run(db, "run-1")
        data = use_v3(run)
        await save_run(db, run)
    key = data["answer"]["input"]["evidence"][0]["evidence_id"]
    await streaming.append_delta(store, claim, f"A fact [cite:{key}]")
    await streaming.complete_text(store, claim)
    quality = await store.claim((await store.list_ready("quality"))[0]["id"], "quality")

    class Execution:
        async def structured(self, role, body, schema, *, light):
            assert role == "final_faithfulness" and light
            assert "input_hash" not in body and "answer_hash" not in body
            assert not {"input_hash", "answer_hash"} & schema.model_json_schema()["properties"].keys()
            with pytest.raises(ValidationError):
                schema.model_validate({"input_hash": "wrong", "faithfulness":"passed"})
            return schema.model_validate({"faithfulness":"passed"})

    await streaming.execute_output(store, quality, Execution())
    answer = streaming.public_answer(await store.read_run("run-1"))
    assert answer.protocol_version == "answer-v3"
    assert answer.faithfulness == "passed" and answer.evidence_ids == (key,)


async def test_history_includes_supervisor_v2_and_v3_public_text_without_old_references():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        anchor = datetime(2026, 1, 1)
        async with engine.begin() as db:
            for table in (agent_runs, documents, document_versions):
                await db.run_sync(table.create)
            await db.execute(insert(documents).values(
                id="d", user_id="u", source_type="upload", filename="test", mime_type="text/plain",
                content_hash="hash", status="active", source_trust="untrusted", created_at=anchor, updated_at=anchor))
            await db.execute(insert(document_versions).values(
                id="v", document_id="d", version_no=1, parser_version="test", pipeline_version="test",
                embedding_version="test", index_generation="test", status="active", created_at=anchor))
            sources = {"run_id": "r-0", "runtime_config_snapshot_id": "s", "items": [
                {"evidence_id": "src1", "document_id": "d", "document_version_id": "v", "parent_id": "p"}
            ]}
            for i, protocol in enumerate(("answer-v2", "answer-v3", "answer-v3")):
                start = anchor + timedelta(minutes=i)
                answer = {"protocol_version": protocol, "mode": "full" if i == 0 else "chat", "text": "原文[cite:src1]" if i == 0 else "你好",
                          "faithfulness": "passed" if i == 0 else "not_applicable", "epoch":1, "seq":3, "stream_status":"completed",
                          "evidence_ids": ["src1"] if i == 0 else [], "evidence_assessments": [], "analysis_assessments": [], "limitations": []}
                await db.execute(insert(agent_runs).values(
                    id=f"r-{i}", user_id="u", thread_id="t", checkpoint_thread_id="thread",
                    active_slot=None if i < 2 else 1, status="completed" if i < 2 else "running", question=f"q-{i}", runtime_config_snapshot_id="s",
                    runtime_config_snapshot={"answer_protocol_version":protocol}, created_at=start,
                    answer_sources=sources if i == 0 else None,
                    finished_at=start if i < 2 else None, answer=answer if i < 2 else None))
        reader = SqlAlchemyConversationReader(async_sessionmaker(engine))
        result = await reader.load(UserScope(user_id="u"), run_id="r-2", thread_id="t")
        assert [t.content for t in result.history] == ["q-0", "原文", "q-1", "你好"]
        async with engine.begin() as db:
            await db.execute(update(documents).where(documents.c.id == "d").values(status="deleted"))
        result = await reader.load(UserScope(user_id="u"), run_id="r-2", thread_id="t")
        assert [t.content for t in result.history] == ["q-0", "q-1", "你好"]
    finally:
        await engine.dispose()
