"""Exercise the actual formal entrypoint with local SQL and a zero-cost HTTP stub."""
from datetime import datetime
import json
import sqlite3
from types import SimpleNamespace

import httpx
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from agentic_rag.orchestration import schema
from agentic_rag.persistence.repositories import agent_events, agent_runs
from agentic_rag.runtime.models import EvaluationMetadata
from evals import formal_command as formal
from evals.collector import RuntimeCollector
from evals.runtime_protocol import TraceProtocolError, protocol_for
from tests.unit.evals.test_collector import SNAPSHOT, observed
from tests.unit.evals.test_gold_v2_validation import gold_payload, snapshot_payload


def deployment(supervisor):
    return SNAPSHOT.model_copy(update={
        "graph_version": "supervisor-v1" if supervisor else "query-v2",
        "answer_protocol_version": "answer-v2" if supervisor else None,
        "orchestration_version": "supervisor-v1" if supervisor else None,
    })


def checkpoint(path):
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE checkpoints(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, type TEXT, checkpoint BLOB)")


async def database(private=False, url="sqlite+aiosqlite://"):
    engine = create_async_engine(url)
    async with engine.begin() as db:
        await db.run_sync(lambda conn: agent_runs.metadata.create_all(conn, tables=[agent_runs, agent_events]))
        if private:
            await db.run_sync(schema.metadata.create_all)
    return engine


class NoPaidJudge:
    metadata_v2 = {}
    fingerprint = "test"

    def configure_requests(self, *args):
        pass

    async def aclose(self):
        pass


async def prepare(tmp_path, monkeypatch, *, supervisor=False, private=False):
    dataset = tmp_path / "inputs" / "gold.jsonl"
    corpus = dataset.with_name("corpus.json")
    corpus.parent.mkdir()
    formal.write_json(corpus, snapshot_payload())
    dataset.write_text("".join(json.dumps(dict(gold_payload(), case_id=f"case{i}", question=f"Q{i}")) + "\n"
                               for i in range(3)))
    args = SimpleNamespace(dataset=dataset, corpus_snapshot=corpus, check=True, resume=None, split="dev",
        output_dir=tmp_path / "output", snapshot_mode=None, case_id=None, api_url=None, retrieval_budget=None,
        smoke=None, limit=None, max_cases=4, max_wall_seconds=60, query_timeout=3, max_judge_requests=10)
    engine = await database(private, f"sqlite+aiosqlite:///{tmp_path / 'public.db'}")
    settings = SimpleNamespace(default_user_id="u", elasticsearch_url="http://localhost:9200", mysql_dsn="",
        query_checkpoint_path=tmp_path / "query.db", artifact_root=tmp_path / "artifacts")
    base = deployment(supervisor)
    summary = dict(runtime_config_snapshot_id=base.snapshot_id, graph_version=base.graph_version,
        index_generation="g1", evaluation_requests_enabled=True,
        dependencies=dict(mysql="available", redis="available", elasticsearch="available",
                          checkpoints="unavailable" if supervisor else "available"))
    if supervisor:
        summary.update(orchestration_version="supervisor-v1", answer_protocol_version="answer-v2")
    env = SimpleNamespace(args=args, base=base, settings=settings, summary=summary, posts=[], runs={}, engine=engine)

    async def handle(request):
        if request.url.path == "/v1/runtime/summary":
            return httpx.Response(200, json=summary)
        if request.method == "POST":
            body = json.loads(request.content)
            env.posts.append(body)
            run_id = f"run{len(env.posts)}"
            snap = base.model_copy(update={"evaluation": EvaluationMetadata.model_validate(body["evaluation"])})
            env.runs[run_id] = dict(run_id=run_id, thread_id=body["thread_id"], question=body["query"],
                runtime_config_snapshot_id=snap.snapshot_id, answer_protocol_version=base.answer_protocol_version,
                status="completed", answer=None)
            if hasattr(env, "after_submit"):
                await env.after_submit(env.runs[run_id], snap)
            return httpx.Response(202, json=dict(run_id=run_id, thread_id=body["thread_id"], status="queued"))
        if hasattr(env, "poll_status"):
            return httpx.Response(env.poll_status)
        return httpx.Response(200, json=env.runs[request.url.path.split("/")[-1]])

    async def live(snapshot, *args):
        return snapshot.model_dump()

    client_type = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client_type(transport=httpx.MockTransport(handle), **kw))
    monkeypatch.setattr(formal, "create_mysql_engine", lambda _: engine)
    monkeypatch.setattr(formal, "Settings", lambda: settings)
    monkeypatch.setattr(formal, "build_query_snapshot", lambda _: env.base)
    monkeypatch.setattr(formal, "verify_originals", lambda *a: {})
    monkeypatch.setattr(formal, "capture_live_snapshot", live)
    monkeypatch.setattr(formal, "formal_judge_config", lambda _: None)
    monkeypatch.setattr(formal, "FormalRagasJudge", lambda _: NoPaidJudge())
    monkeypatch.setattr(formal, "implementation_hash", lambda: "fixed")
    return env


@pytest.mark.parametrize("supervisor", [False, True])
async def test_check_selects_only_required_backend(tmp_path, monkeypatch, capsys, supervisor):
    env = await prepare(tmp_path, monkeypatch, supervisor=supervisor, private=supervisor)
    if not supervisor:
        checkpoint(env.settings.query_checkpoint_path)
    assert await formal.run_formal(env.args) == 0
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    for view in [result["binding"], result["preflight"]]:
        assert view["execution_version"] == env.base.graph_version
        assert view["answer_protocol_version"] == ("answer-v2" if supervisor else "answer-v1")
        assert view["trace_source"] == ("supervisor_sql" if supervisor else "query_checkpoint")
        assert view["scoring_policy_version"]
    assert not env.posts and not env.args.output_dir.exists()
    assert env.settings.query_checkpoint_path.exists() is not supervisor


async def test_supervisor_tools_preflight_needs_only_sql_and_pins_answer_v3(tmp_path, monkeypatch, capsys):
    env = await prepare(tmp_path, monkeypatch, supervisor=True, private=True)
    versions = dict(graph_version="supervisor-v2", orchestration_version="supervisor-v2",
                    answer_protocol_version="answer-v3")
    env.base = env.base.model_copy(update=versions)
    env.summary.update(**versions, runtime_config_snapshot_id=env.base.snapshot_id)
    assert await formal.run_formal(env.args) == 0
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    for view in (result["binding"], result["preflight"]):
        assert view["execution_version"] == "supervisor-v2"
        assert view["answer_protocol_version"] == "answer-v3"
        assert view["trace_source"] == "supervisor_sql"
    assert not env.posts and not env.args.output_dir.exists() and not env.settings.query_checkpoint_path.exists()
    for field, old in (("answer_protocol_version", "answer-v2"), ("orchestration_version", "supervisor-v1")):
        with pytest.raises(TraceProtocolError):
            protocol_for(env.base.model_copy(update={field: old}))


@pytest.mark.parametrize("version", ["supervisor-v1", "supervisor-v2"])
async def test_legacy_checkpoint_runner_denies_sql_answer_before_submitting(tmp_path, monkeypatch, version):
    from scripts.run_real_rag_evaluation import evaluate_cases

    allocation = dict(allocation_id="fixture", manifest_sha256="a" * 64, api_url="http://test", index_generation="g")
    formal.write_json(tmp_path / "gold-mapping.json", allocation)
    requests = []

    async def handler(request):
        requests.append((request.method, request.url.path))
        return httpx.Response(200, json=dict(graph_version=version, index_generation="g"))

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
    with pytest.raises(TraceProtocolError, match="--corpus-snapshot"):
        await evaluate_cases(tmp_path, allocation, {}, [])
    assert requests == [("GET", "/v1/runtime/summary")]


@pytest.mark.parametrize("fault", ["missing_sql", "no_checkpoint", "bad_checkpoint", "answer", "graph",
                                    "orchestration", "generation", "unsupported", "disabled", "dependency"])
async def test_real_submission_preflight_fails_without_post(tmp_path, monkeypatch, fault):
    env = await prepare(tmp_path, monkeypatch, supervisor=fault == "missing_sql")
    env.args.check = False
    if fault == "bad_checkpoint":
        env.settings.query_checkpoint_path.touch()
    elif fault not in {"missing_sql", "no_checkpoint"}:
        checkpoint(env.settings.query_checkpoint_path)
    if fault == "unsupported":
        env.base = env.base.model_copy(update={"graph_version": "other"})
        env.summary.update(graph_version="other", runtime_config_snapshot_id=env.base.snapshot_id)
    elif fault == "dependency":
        env.summary["dependencies"]["checkpoints"] = "unavailable"
    else:
        env.summary.update({"answer": {"answer_protocol_version": "answer-v2"}, "graph": {"graph_version": "bad"},
            "orchestration": {"orchestration_version": "supervisor-v1"}, "generation": {"index_generation": "g2"},
            "disabled": {"evaluation_requests_enabled": False}}.get(fault, {}))
    with pytest.raises(ValueError):
        await formal.run_formal(env.args)
    assert not env.posts and not env.args.output_dir.exists()
    if fault == "no_checkpoint":
        assert not env.settings.query_checkpoint_path.exists()


@pytest.mark.parametrize("transient,submitted", [(True, 2), (False, 1)])
async def test_collection_failure_breaks_batch_and_retains_run(tmp_path, monkeypatch, transient, submitted):
    env = await prepare(tmp_path, monkeypatch)
    checkpoint(env.settings.query_checkpoint_path)
    env.args.check = False

    async def broken(*args, **kwargs):
        if transient:
            raise OSError("credentials must never reach artifacts")
        raise ValueError("invalid projection")

    monkeypatch.setattr(RuntimeCollector, "collect_v2", broken)
    assert await formal.run_formal(env.args) == 1
    assert len(env.posts) == submitted
    output = env.args.output_dir
    failures = formal.read_json(output / "failures.json")
    assert "credentials" not in json.dumps(failures)
    assert failures["case0"]["run_id"] == "run1"
    assert failures["case0"]["failure_stage"] == "collection"
    assert failures["case0"]["query_status"] == "completed"
    assert failures["case0"]["trace_observed"] is False
    assert failures["case2"]["status"] == "pending"
    assert not (output / "judges").exists()
    assert formal.read_json(output / "queries/case0.json")["run_id"] == "run1"


async def test_query_collection_checks_exact_evaluation_scope_before_checkpoint(tmp_path):
    engine = await database()
    path = tmp_path / "query.db"
    checkpoint(path)
    run, state = observed()
    evaluation = EvaluationMetadata(session_id="same", dataset_sha256="a"*64, corpus_snapshot_id="b"*64)
    snapshot = deployment(False).model_copy(update={"evaluation": evaluation})
    run.update(runtime_config_snapshot_id=snapshot.snapshot_id, runtime_config_snapshot=snapshot.model_dump(mode="json"),
               created_at=datetime.now(), thread_id="eval-v2-t", checkpoint_thread_id="query:u1:eval-v2-t")
    run["answer"]["runtime_config_snapshot_id"] = snapshot.snapshot_id
    state.update(runtime_config_snapshot=run["runtime_config_snapshot"])
    state["retrieval_batches"][0]["observation"]["snapshot_id"] = snapshot.snapshot_id
    kind, payload = JsonPlusSerializer().dumps_typed({"channel_values": state})
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO checkpoints VALUES (?, '', '1', ?, ?)", (run["checkpoint_thread_id"], kind, payload))
    async with engine.begin() as db:
        await db.execute(agent_runs.insert().values(**run))
    collector = RuntimeCollector(engine, path)
    params = dict(run_id="run1", user_id="u1", question="question", snapshot_id=snapshot.snapshot_id)
    try:
        trace = await collector.collect_v2(**params, thread_id="eval-v2-t")
        assert trace["quality_status"] == "passed" and trace["retrieval_calls"] == 1
        assert trace["provider_requests"]["status"] == "unknown"
        with pytest.raises(ValueError, match="scope"):
            await collector.collect_v2(**params, thread_id="eval-v2-other")
        async with engine.begin() as db:
            await db.execute(agent_runs.update().values(runtime_config_snapshot=deployment(False).model_dump(mode="json")))
        with pytest.raises(ValueError, match="snapshot"):
            await collector.collect_v2(**params)
    finally:
        await engine.dispose()


@pytest.mark.parametrize("supervisor", [True, False])
async def test_join_after_projection_lag_validates_wire_answer_and_never_resubmits(tmp_path, supervisor):
    from evals.runtime_protocol import ProjectionPending, TraceProtocolError, protocol_for
    from tests.unit.evals.test_formal_eval_command import cases

    protocol = protocol_for(deployment(supervisor))
    case = cases()[0]
    answer = (dict(protocol_version="answer-v2", epoch=1, seq=3, text="60", stream_status="completed",
                   faithfulness="passed", mode="full", evidence_assessments=[], analysis_assessments=[],
                   evidence_ids=[], limitations=[]) if supervisor else
              dict(audited=True, segments=[dict(kind="content", text="60", evidence_ids=[])],
                   runtime_config_snapshot_id="snapshot", status=None, evidence_parent_ids=[], route="research",
                   client_provenance=None, citation_coverage=None))
    value = dict(run_id="r", status="completed", question=case.question, runtime_config_snapshot_id="snapshot",
                 answer_protocol_version=protocol.wire_version, answer=answer)
    posts, polls = [], []

    def handle(request):
        if request.method == "POST":
            posts.append(json.loads(request.content))
            value["thread_id"] = posts[0]["thread_id"]
            return httpx.Response(202, json=dict(run_id="r", status="queued", thread_id=value["thread_id"]))
        return httpx.Response(200, json=value)

    async def collect(**kwargs):
        polls.append(kwargs)
        if len(polls) == 1:
            raise ProjectionPending()
        return dict(execution_version=protocol.execution_version, answer_protocol_version=protocol.answer_protocol_version,
                    run_status="completed", run_id="r", runtime_config_snapshot_id="snapshot", public_answer=answer)

    async with httpx.AsyncClient(base_url="http://evaluation", transport=httpx.MockTransport(handle)) as client:
        evaluator = formal.FormalHttpClient(client, SimpleNamespace(collect_v2=collect), "snapshot", {}, tmp_path,
                                            protocol=protocol)
        assert (await evaluator.query(case))["public_answer"] == answer
        assert len(polls) == 2 and polls[0]["thread_id"] == value["thread_id"]
        value["answer"] = dict(answer, **({"faithfulness": "failed"} if supervisor else {"route": "fast_rag"}))
        with pytest.raises(TraceProtocolError, match="answer"):
            await evaluator.query(case)
        value.update(answer=answer, answer_protocol_version=None if supervisor else "answer-v2")
        with pytest.raises(TraceProtocolError, match="protocol"):
            await evaluator.query(case)
        value.update(answer_protocol_version=protocol.wire_version, error_code="SOURCE_ACCESS_REVOKED")
        with pytest.raises(TraceProtocolError, match="authorization"):
            await evaluator.query(case)
        assert len(posts) == 1 and len(polls) == 3


async def test_replay_selects_original_sql_backend_and_retains_pending_cases(tmp_path, monkeypatch):
    env = await prepare(tmp_path, monkeypatch, supervisor=True, private=True)
    env.args.check = False

    async def broken(*args, **kwargs):
        raise ValueError("invalid projection")

    monkeypatch.setattr(RuntimeCollector, "collect_v2", broken)
    assert await formal.run_formal(env.args) == 1
    source = env.args.output_dir
    source_ledger = source / "queries/case0.json"
    ledger = source_ledger.read_bytes()
    query = env.posts[0]
    target = env.base.model_copy(update={"evaluation": EvaluationMetadata.model_validate(query["evaluation"])})
    db = await database(private=True)
    async with db.begin() as conn:
        await conn.execute(agent_runs.insert().values(id="run1", user_id="u", status="completed", question=query["query"],
            thread_id=query["thread_id"], checkpoint_thread_id="query:u:" + query["thread_id"], created_at=datetime.now(),
            runtime_config_snapshot_id=target.snapshot_id, runtime_config_snapshot=target.model_dump(mode="json")))
    monkeypatch.setattr(formal, "create_mysql_engine", lambda _: db)
    env.base = deployment(False)
    env.summary.update(runtime_config_snapshot_id=env.base.snapshot_id, graph_version="query-v2",
                       orchestration_version=None, answer_protocol_version=None, evaluation_requests_enabled=False)
    env.args.replay_from = source
    env.args.output_dir = tmp_path / "replay"
    public = dict(protocol_version="answer-v2", epoch=1, seq=3, text="请澄清", stream_status="completed",
                  faithfulness="passed", mode="clarification", evidence_assessments=[], analysis_assessments=[],
                  evidence_ids=[], limitations=[])
    env.runs["run1"]["answer"] = public

    async def original(*args, **kwargs):
        from tests.unit.evals.test_runtime_scoring import trace
        return trace("supervisor-v1", run_id="run1", runtime_config_snapshot_id=target.snapshot_id,
                     answer_mode="clarification", public_answer=public, answer=public["text"])

    monkeypatch.setattr(RuntimeCollector, "collect_v2", original)
    assert await formal.run_formal(env.args) == 1  # Two source cases were never submitted.
    report = formal.read_json(env.args.output_dir / "report.json")
    assert report["experiment"]["execution_version"] == "supervisor-v1"
    assert report["pending_cases"] == 2 and report["observed_cases"] == 1
    assert report["new_submissions"] == 0 and report["reused_runs"] == 1
    assert source_ledger.read_bytes() == ledger
    assert len(env.posts) == 1 and not env.settings.query_checkpoint_path.exists()


async def test_failed_before_checkpoint_preserves_terminal_status_and_unknown_metrics(tmp_path):
    path = tmp_path / "query.db"
    checkpoint(path)
    engine = await database()
    snapshot = deployment(False).model_copy(update={"evaluation": EvaluationMetadata(
        session_id="s", dataset_sha256="a" * 64, corpus_snapshot_id="b" * 64)})
    try:
        async with engine.begin() as db:
            await db.execute(agent_runs.insert().values(id="r", user_id="u", status="failed", question="Q",
                thread_id="eval-v2-t", checkpoint_thread_id="query:u:eval-v2-t", created_at=datetime.now(),
                error_code="worker_timeout", runtime_config_snapshot_id=snapshot.snapshot_id,
                runtime_config_snapshot=snapshot.model_dump(mode="json")))
        params = dict(run_id="r", user_id="u", question="Q", snapshot_id=snapshot.snapshot_id)
        collector = RuntimeCollector(engine, path)
        trace = await collector.collect_v2(**params)
        assert trace["run_status"] == "failed" and trace["outcome"] == "worker_timeout"
        for key in ("context_items", "retrieval_calls", "research_rounds", "quality_status", "ttft_seconds"):
            assert trace[key] is None
        async with engine.begin() as db:
            await db.execute(agent_runs.update().values(status="completed", error_code=None))
        with pytest.raises(ValueError, match="checkpoint"):
            await collector.collect_v2(**params)
    finally:
        await engine.dispose()


async def test_query_checkpoint_to_report_resume_and_event_integrity(tmp_path, monkeypatch):
    from dataclasses import asdict
    from agentic_rag.observability.logging import AgentEventEmitter
    from agentic_rag.persistence.artifacts import LocalArtifactStore
    from agentic_rag.query.public_answer import project_public_answer

    env = await prepare(tmp_path, monkeypatch)
    env.args.check, env.args.limit = False, 1
    checkpoint(env.settings.query_checkpoint_path)
    artifacts = LocalArtifactStore(env.settings.artifact_root)

    async def after_submit(value, snapshot):
        key = "query:u:" + value["thread_id"]
        public = {"status": "clarify", "route": "research"}
        value["answer"] = project_public_answer(public, runtime_config_snapshot_id=snapshot.snapshot_id).model_dump(mode="json")
        state = dict(run_id="run1", request={"question": value["question"]}, scope={"user_id": "u"},
                     runtime_config_snapshot=snapshot.model_dump(mode="json"), route={"route": "research"},
                     termination_reason="clarify", answer={"status": "clarify"},
                     packed_context={"index_generation": "g1", "items": [], "rendered_context": ""})
        kind, payload = JsonPlusSerializer().dumps_typed({"channel_values": state})
        with sqlite3.connect(env.settings.query_checkpoint_path) as db:
            db.execute("INSERT INTO checkpoints VALUES (?, '', '1', ?, ?)", (key, kind, payload))
        events = []

        async def append(event):
            events.append(dict(asdict(event), id=len(events) + 1, created_at=datetime.now()))
            return len(events)

        emitter = AgentEventEmitter(SimpleNamespace(append=append), artifacts, runtime_config_snapshot_id=snapshot.snapshot_id)
        common = dict(provider_request_id="req", operation="llm", requested_model="model")
        await emitter.emit(run_id="run1", user_id="u", event_type="PROVIDER_REQUEST_STARTED", attributes=common)
        await emitter.emit(run_id="run1", user_id="u", event_type="PROVIDER_REQUEST_COMPLETED",
            attributes=dict(common, input_tokens=12, output_tokens=5, cached_input_tokens=0, prompt="private"))
        async with env.engine.begin() as db:
            await db.execute(agent_runs.insert().values(id="run1", user_id="u", status="completed",
                question=value["question"], answer=public, route="research", thread_id=value["thread_id"],
                checkpoint_thread_id=key, created_at=datetime.now(), finished_at=datetime.now(),
                runtime_config_snapshot_id=snapshot.snapshot_id, runtime_config_snapshot=state["runtime_config_snapshot"]))
            await db.execute(agent_events.insert(), events)

    env.after_submit = after_submit
    assert await formal.run_formal(env.args) == 0
    output = env.args.output_dir
    report = formal.read_json(output / "report.json")
    assert report["new_submissions"] == 1 and report["reused_runs"] == 0
    assert report["observed_cases"] == report["evaluated_cases"] == 1
    assert report["confirmed_successes"] == 0 and report["failure_classes"] == {"clarification": 1}
    assert report["provider_usage"]["value"] == {"input_tokens": 12, "output_tokens": 5, "requests": 1}
    assert report["cost"]["value"] is None
    trace = (output / "traces/case0.json").read_bytes()
    assert b"private" not in trace and not (output / "judges").exists()
    env.args.resume, env.args.output_dir = output, None
    assert await formal.run_formal(env.args) == 0
    report = formal.read_json(output / "report.json")
    assert report["new_submissions"] == 0 and report["reused_runs"] == 1

    # An event reference that now belongs to another event invalidates cached evidence.
    async with env.engine.begin() as db:
        await db.execute(agent_events.update().where(agent_events.c.id == 2).values(event_key="foreign"))
    assert await formal.run_formal(env.args) == 1
    assert formal.read_json(output / "failures.json")["case0"]["failure_stage"] == "collection"
    assert len(env.posts) == 1 and (output / "traces/case0.json").read_bytes() == trace


@pytest.mark.parametrize("status,submitted", [(404, 1), (503, 2)])
async def test_polling_failures_also_stop_submissions(tmp_path, monkeypatch, status, submitted):
    env = await prepare(tmp_path, monkeypatch)
    env.args.check = False
    checkpoint(env.settings.query_checkpoint_path)

    env.poll_status = status
    assert await formal.run_formal(env.args) == 1
    failures = formal.read_json(env.args.output_dir / "failures.json")
    assert len(env.posts) == submitted
    assert failures["case0"]["failure_stage"] == "collection"
    assert failures["case0"]["query_status"] == "submitted"
    assert failures["case2"]["status"] == "pending"
