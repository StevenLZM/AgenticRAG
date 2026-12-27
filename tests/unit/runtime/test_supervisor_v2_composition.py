"""Run admission and legacy drain must follow the persisted snapshot."""

import os
import subprocess
import sys
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from agentic_rag.config import Settings
from agentic_rag.domain.models import UserScope
from agentic_rag.orchestration import schema
from agentic_rag.orchestration.service import CoordinationService
from agentic_rag.orchestration.store import CoordinationStore
from agentic_rag.orchestration.store_sql import INITIAL_STREAM
from agentic_rag.persistence.conversations import SqlAlchemyConversationReader
from agentic_rag.persistence.repositories import (
    DEFAULT_QUERY_OUTBOX_STREAM,
    agent_runs,
    metadata,
    task_outbox,
)
from agentic_rag.query.routing_context import RoutingContextUnavailable
from agentic_rag.runtime.context_composition import validate_context_configuration
from agentic_rag.runtime.models import EvaluationMetadata, RuntimeConfigSnapshot
from agentic_rag.runtime.query_composition import build_query_snapshot
from agentic_rag.runtime.query_phase_reader import QueryPhaseReader
from agentic_rag.runtime.run_manager import RunManager, TransactionalRunRepository


@pytest.fixture(autouse=True)
def clear_deployment_overrides(monkeypatch):
    for field in (
        "MAIN_MODEL", "LIGHT_MODEL", "MEM0_LLM_MODEL", "SUPERVISOR_ENABLED", "SUPERVISOR_VERSION",
        "SUPERVISOR_REVIEW_TIMEOUT_SECONDS", "CONTEXT_DEPLOYMENT_ROLES",
    ):
        monkeypatch.delenv(f"AGENTIC_RAG_{field}", raising=False)


def _settings(**values):
    return Settings(
        _env_file=None,
        mysql_dsn="sqlite+aiosqlite:///:memory:",
        deepseek_base_url="http://localhost/v1",
        qwen_embedding_base_url="http://localhost/v1",
        **values,
    )


def test_new_queries_only_fingerprint_supervisor_tools():
    settings = _settings(supervisor_version="supervisor-v2", context_release_enabled=True)
    validate_context_configuration(settings)
    assert {"coordinator", "all"} <= set(settings.context_deployment_roles)
    snapshot = build_query_snapshot(settings)
    assert snapshot.graph_version == snapshot.orchestration_version == "supervisor-v2"
    assert snapshot.answer_protocol_version == "answer-v3"
    assert snapshot.routing_policy_version is None
    assert snapshot.main_model_id == snapshot.light_model_id == "deepseek-flash"
    assert snapshot.supervisor_review_timeout_seconds == 15.0
    from agentic_rag.orchestration.supervisor_tools import tool_fingerprint

    assert snapshot.prompt_hash_map == {"supervisor_tools": tool_fingerprint()}
    assert RuntimeConfigSnapshot.model_validate_json(snapshot.model_dump_json()) == snapshot


def test_native_supervisor_is_the_default():
    from agentic_rag.orchestration.react_tools import tool_fingerprint

    snapshot = build_query_snapshot(_settings())
    assert snapshot.graph_version == snapshot.orchestration_version == "supervisor-v3"
    assert snapshot.answer_protocol_version == "answer-v3"
    assert snapshot.supervisor_review_timeout_seconds is None
    assert snapshot.prompt_hash_map == {"react_tools": tool_fingerprint()}


def test_flash_defaults_are_shared_by_all_entrypoints():
    from types import SimpleNamespace
    from agentic_rag.api.query_context import runtime_snapshot
    from scripts.live_model_smoke import _snapshot

    settings = _settings()
    container = SimpleNamespace(settings=SimpleNamespace())
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(container=container)))
    for snapshot in (build_query_snapshot(settings), runtime_snapshot(request), _snapshot(settings)):
        assert snapshot.main_model_id == snapshot.light_model_id == settings.mem0_llm_model == "deepseek-flash"


def test_smoke_uses_the_configured_deployment_models():
    from scripts.live_model_smoke import _snapshot

    snapshot = _snapshot(_settings(main_model="custom-main", light_model="custom-light"))
    assert (snapshot.main_model_id, snapshot.light_model_id) == ("custom-main", "custom-light")


def test_legacy_runtime_requires_explicit_selection():
    legacy = _settings(supervisor_enabled=False, context_release_enabled=True)
    validate_context_configuration(legacy)
    assert "query" in legacy.context_deployment_roles
    query = build_query_snapshot(legacy)
    assert query.graph_version == "query-v2" and query.orchestration_version is None
    supervisor = build_query_snapshot(_settings(supervisor_version="supervisor-v1"))
    assert supervisor.graph_version == supervisor.orchestration_version == "supervisor-v1"
    assert supervisor.answer_protocol_version == "answer-v2"
    assert supervisor.routing_policy_version == query.routing_policy_version == "routing-v2"
    assert "router_v2" in supervisor.prompt_hash_map
    for old in (query, supervisor):
        assert old.supervisor_review_timeout_seconds is None
        restored = RuntimeConfigSnapshot.model_validate(old.model_dump(exclude={"supervisor_review_timeout_seconds"}))
        assert restored.snapshot_id == old.snapshot_id


def test_review_timeout_override_is_frozen_and_bounded(monkeypatch):
    old = build_query_snapshot(_settings(supervisor_version="supervisor-v2"))
    monkeypatch.setenv("AGENTIC_RAG_SUPERVISOR_REVIEW_TIMEOUT_SECONDS", "4.5")
    new = build_query_snapshot(_settings(supervisor_version="supervisor-v2"))
    assert new.supervisor_review_timeout_seconds == 4.5
    assert new.snapshot_id != old.snapshot_id
    for invalid in (0, -0.5, 301):
        with pytest.raises(ValidationError):
            _settings(supervisor_review_timeout_seconds=invalid)
        with pytest.raises(ValidationError):
            RuntimeConfigSnapshot.model_validate(dict(new.model_dump(), supervisor_review_timeout_seconds=invalid))


def test_legacy_worker_rejects_supervisor_settings_before_any_setup(monkeypatch):
    from scripts import run_query_worker

    monkeypatch.setattr(run_query_worker, "get_settings", _settings)
    monkeypatch.setattr(run_query_worker, "run", lambda settings: pytest.fail("legacy worker started"))
    with pytest.raises(SystemExit, match="run_agent_worker.py"):
        run_query_worker.main()


def test_application_and_agent_worker_import_without_query_graph_or_router():
    # A fresh interpreter avoids hiding eager imports behind pytest's module cache.
    subprocess.run(
        [
            sys.executable, "-B", "-c",
            "import sys\n"
            "sys.modules['agentic_rag.query.graph'] = None\n"
            "sys.modules['agentic_rag.query.router'] = None\n"
            "sys.modules['agentic_rag.orchestration.supervisor'] = None\n"
            "import agentic_rag.orchestration.tool_dispatch\n"
            "import scripts.run_api\n"
            "import scripts.run_agent_worker\n"
            "import agentic_rag.orchestration.supervisor_tools\n",
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        check=True,
    )


@pytest.fixture
async def sessions():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(metadata.create_all)
        await conn.run_sync(schema.metadata.create_all)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


async def test_public_queue_routes_from_snapshot_and_only_reconciles_supervisors(sessions):
    repository = TransactionalRunRepository(sessions)
    manager = RunManager(session_factory=sessions, runs=repository)
    scope = UserScope(user_id="owner")
    v2 = await manager.create(scope, "thread-1", "hello", build_query_snapshot(_settings()))
    v1 = await repository.create_queued(
        scope, "thread-2", build_query_snapshot(_settings(supervisor_version="supervisor-v1")),
        question="legacy supervisor",
    )
    query = await repository.create_queued(
        scope, "thread-3", build_query_snapshot(_settings(supervisor_enabled=False)),
        question="legacy query",
    )
    async with sessions() as db:
        streams = dict((await db.execute(select(task_outbox.c.aggregate_id, task_outbox.c.stream_name))).all())
    assert streams == {v2.id: INITIAL_STREAM, v1.id: INITIAL_STREAM, query.id: DEFAULT_QUERY_OUTBOX_STREAM}
    store = CoordinationStore(sessions)
    broker = AsyncMock()
    service = CoordinationService(store, broker, worker_id="test")
    assert await service.reconcile_public_runs()
    assert broker.publish.await_count == 2
    async with sessions() as db:
        assert set(await db.scalars(select(schema.runs.c.id))) == {v1.id, v2.id}
        assert dict((await db.execute(select(agent_runs.c.id, agent_runs.c.status))).all()) == {
            v2.id: "running", v1.id: "running", query.id: "queued",
        }


async def test_freezes_only_scoped_public_history_once_and_skips_evaluation(sessions, monkeypatch):
    repository = TransactionalRunRepository(sessions)
    scope = UserScope(user_id="owner")
    snapshot = build_query_snapshot(_settings())
    for user, thread, question in (
        (scope, "thread", "甲公司 2024 年年报披露的营业收入是多少？"),
        (scope, "another", "unrelated"),
        (UserScope(user_id="other"), "thread", "private"),
    ):
        run = await repository.create_queued(user, thread, snapshot, question=question)
        async with sessions.begin() as db:
            await db.execute(update(agent_runs).where(agent_runs.c.id == run.id).values(
                status="completed", active_slot=None, finished_at=run.created_at,
            ))
    followup = await repository.create_queued(scope, "thread", snapshot, question="那 2023 年呢？")
    evaluation = EvaluationMetadata(session_id="eval", dataset_sha256="a" * 64, corpus_snapshot_id="b" * 64)
    await repository.create_queued(
        scope, "eval", snapshot.model_copy(update={"evaluation": evaluation}), question="evaluation",
    )
    reader = AsyncMock(wraps=SqlAlchemyConversationReader(sessions).load)
    monkeypatch.setattr(SqlAlchemyConversationReader, "load", reader)
    store = CoordinationStore(sessions)
    service = CoordinationService(store, AsyncMock(), worker_id="test")
    await service.reconcile_public_runs()
    await service.reconcile_public_runs()
    reader.assert_awaited_once_with(scope, run_id=followup.id, thread_id="thread")
    data = (await store.read_run(followup.id))["data"]
    assert [(turn["role"], turn["content"]) for turn in data["history"]] == [
        ("user", "甲公司 2024 年年报披露的营业收入是多少？"),
    ]


async def test_history_failure_is_retried_without_blocking_other_threads(sessions, monkeypatch):
    repository = TransactionalRunRepository(sessions)
    scope = UserScope(user_id="owner")
    snapshot = build_query_snapshot(_settings())
    followup = await repository.create_queued(scope, "followup", snapshot, question="那 2023 年呢？")
    independent = await repository.create_queued(scope, "other", snapshot, question="hello")
    store = CoordinationStore(sessions)
    service = CoordinationService(store, AsyncMock(), worker_id="test")
    read = SqlAlchemyConversationReader.load

    async def unavailable(self, scope, *, run_id, thread_id):
        if thread_id == "followup":
            raise RoutingContextUnavailable("retry")
        return await read(self, scope, run_id=run_id, thread_id=thread_id)

    with monkeypatch.context() as patch:
        patch.setattr(SqlAlchemyConversationReader, "load", unavailable)
        await service.reconcile_public_runs()
        async with sessions() as db:
            assert set(await db.scalars(select(schema.runs.c.id))) == {independent.id}
    await service.reconcile_public_runs()
    assert (await store.read_run(followup.id))["status"] == "active"


async def test_public_replay_does_not_project_a_foreign_coordination_run(sessions):
    scope = UserScope(user_id="owner")
    snapshot = build_query_snapshot(_settings())
    repository = TransactionalRunRepository(sessions)
    run = await repository.create_queued(scope, "thread", snapshot, question="hello")
    store = CoordinationStore(sessions)
    await store.initialize(run_id=run.id, user_id="other", question="hello", snapshot=snapshot)
    await CoordinationService(store, AsyncMock(), worker_id="test").reconcile_public_runs()
    failed = await repository.get(run.id, scope)
    assert failed.status.value == "failed" and failed.answer is None


async def test_active_supervisor_stages_expose_only_scoped_public_phases(sessions):
    store = CoordinationStore(sessions)
    snapshot = build_query_snapshot(_settings())
    stages = {
        "supervisor": "processing", "fast_retrieval": "retrieving", "analysis": "researching",
        "grade": "auditing", "analysis_grade": "auditing", "quality": "auditing",
    }
    for stage in (*stages, "foreign", "finished"):
        await store.initialize(
            run_id=stage, user_id="other" if stage == "foreign" else "owner",
            question="private", snapshot=snapshot,
        )
        async with sessions.begin() as db:
            await db.execute(update(schema.work_items).where(schema.work_items.c.run_id == stage).values(
                stage=stage if stage in stages else "retrieval",
                status="succeeded" if stage == "finished" else "running",
            ))
    reader = QueryPhaseReader(sessions, supervisor_enabled=True)
    assert await reader.latest(UserScope(user_id="owner"), [*stages, "foreign", "finished"]) == stages
