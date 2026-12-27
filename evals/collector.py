"""Private, scoped runtime observation projection. Missing evidence is an error."""
import asyncio
from contextlib import closing
import sqlite3
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from agentic_rag.observability.metrics import verified_event_attributes
from agentic_rag.orchestration import schema
from agentic_rag.persistence.artifacts import LocalArtifactStore
from agentic_rag.persistence.repositories import AgentEvent, agent_events, agent_runs
from agentic_rag.retrieval.models import RetrievalObservation
from agentic_rag.runtime.models import RuntimeConfigSnapshot
from agentic_rag.query.public_answer import project_public_answer
from evals.runtime_protocol import (
    QUERY, SUPERVISOR_PROTOCOLS, MissingRunState, ProjectionPending, TraceProtocolError, protocol_for,
)
from evals.supervisor_trace import collect_supervisor_trace


class RuntimeCollector:
    """Select a private trace backend from the verified, isolated Run snapshot."""

    def __init__(self, engine, checkpoint_path: Path, artifact_root: Path | None = None):
        self.engine = engine
        self.checkpoint_path = checkpoint_path
        self.artifact_root = artifact_root

    async def collect(self, *, run_id, user_id, snapshot_id, question):
        fields = ("id", "user_id", "runtime_config_snapshot_id", "question", "status", "answer", "route", "checkpoint_thread_id")
        async with self.engine.connect() as connection:
            run = (await connection.execute(select(*(agent_runs.c[name] for name in fields)).where(
                agent_runs.c.id == run_id, agent_runs.c.user_id == user_id,
                agent_runs.c.runtime_config_snapshot_id == snapshot_id, agent_runs.c.question == question,
            ))).mappings().one_or_none()
        if run is None:
            raise ValueError("scoped run unavailable")
        if not run["checkpoint_thread_id"].startswith(f"query:{user_id}:"):
            raise ValueError("checkpoint thread scope mismatch")
        state = await asyncio.to_thread(read_checkpoint, self.checkpoint_path, run["checkpoint_thread_id"])
        return project_verified_state(run, state, run_id=run_id, user_id=user_id,
                                       snapshot_id=snapshot_id, question=question)

    async def preflight(self, protocol):
        tables = [agent_runs, agent_events]
        if protocol in SUPERVISOR_PROTOCOLS:
            tables.extend([schema.runs, schema.results, schema.work_items, schema.chunks, schema.snapshots])
        elif protocol != QUERY:
            raise TraceProtocolError("unsupported trace source")
        try:
            async with self.engine.connect() as db:
                for table in tables:
                    await db.execute(select(table).limit(0))
            if protocol == QUERY:
                await asyncio.to_thread(check_checkpoint_schema, self.checkpoint_path)
        except (SQLAlchemyError, sqlite3.Error, OSError) as exc:
            raise TraceProtocolError(f"cannot read required {protocol.trace_source} evaluation storage") from exc

    async def scoped_run(self, db, *, run_id, user_id, snapshot_id, question, thread_id=None):
        expected = {"id": run_id, "user_id": user_id, "runtime_config_snapshot_id": snapshot_id, "question": question}
        run = (await db.execute(select(agent_runs).filter_by(**expected))).mappings().one_or_none()
        # Recheck exact equality even when the SQL collation is case-insensitive.
        if (not run or any(run[key] != value for key, value in expected.items())
                or not run["thread_id"].startswith("eval-v2-")
                or (thread_id is not None and thread_id != run["thread_id"])
                or run["checkpoint_thread_id"] != f"query:{user_id}:{run['thread_id']}"):
            raise TraceProtocolError("isolated evaluation Run scope mismatch")
        if run["error_code"] == "SOURCE_ACCESS_REVOKED":
            raise TraceProtocolError("source access revoked")
        snapshot = RuntimeConfigSnapshot.model_validate(run["runtime_config_snapshot"])
        if (snapshot.snapshot_id != snapshot_id or not snapshot.evaluation
                or snapshot.evaluation.memory_policy != "disabled"):
            raise TraceProtocolError("evaluation snapshot or isolation mismatch")
        return dict(run), snapshot

    async def collect_v2(self, *, run_id, user_id, snapshot_id, question, thread_id=None):
        from evals.trace_v2 import project_case_trace

        async with self.engine.connect() as db:
            run, snapshot = await self.scoped_run(db, run_id=run_id, user_id=user_id, snapshot_id=snapshot_id,
                                                  question=question, thread_id=thread_id)
            protocol = protocol_for(snapshot)
            if run["status"] not in {"completed", "failed", "cancelled"}:
                raise ProjectionPending()
            try:
                if protocol in SUPERVISOR_PROTOCOLS:
                    trace = await collect_supervisor_trace(db, run, snapshot)
                else:
                    key = run["checkpoint_thread_id"]
                    state = await asyncio.to_thread(read_checkpoint, self.checkpoint_path, key)
                    trace = project_case_trace(run, state, snapshot_id=snapshot_id)
                    trace["todo_history"] = await asyncio.to_thread(read_todo_history, self.checkpoint_path, key, run)
            except MissingRunState:
                if run["status"] == "completed" or run["answer"] is not None:
                    raise
                trace = terminal_without_state(run, protocol)
            events = (await db.execute(select(agent_events).where(agent_events.c.run_id == run_id,
                agent_events.c.user_id == user_id, agent_events.c.runtime_config_snapshot_id == snapshot_id
            ).order_by(agent_events.c.id))).mappings().all()
        timeline, usage = [], []
        artifacts = LocalArtifactStore(self.artifact_root) if self.artifact_root and self.artifact_root.is_dir() else None
        for event in events:
            if (event["run_id"], event["user_id"], event["runtime_config_snapshot_id"]) != (run_id, user_id, snapshot_id):
                raise TraceProtocolError("event scope mismatch")
            verified = verified_event_attributes(AgentEvent(**event), artifacts)
            attributes = {k: verified[k] for k in EVENT_FIELDS if k in verified}
            timeline.append({"event_type": event["event_type"], "node_name": event["node_name"],
                             "created_at": event["created_at"].isoformat(), "attributes": attributes})
            if event["event_type"] == "LLM_COMPLETED":
                usage.append(attributes)
        trace["timeline"] = timeline
        from evals.costs_v2 import provider_requests
        trace["provider_requests"] = provider_requests(timeline)
        trace["model_operations"] = len(usage) if usage else None
        if usage and all(type(u.get("input_tokens")) is int and u["input_tokens"] > 0
                         and type(u.get("output_tokens")) is int and u["output_tokens"] >= 0 for u in usage):
            trace["provider_usage"] = {"status": "observed_partial",
                "input_tokens": sum(u["input_tokens"] for u in usage),
                "output_tokens": sum(u["output_tokens"] for u in usage), "cost": None,
                "embedding_usage_status": "unknown", "completeness": "unverified",
                "requests": sum(u.get("attempts", 1) for u in usage),
                "invocation_tracking": "available" if all(u.get("invocation_id") for u in usage) else "legacy_may_deduplicate"}
        if trace["memory_policy"] != "disabled":
            raise ValueError("evaluation was not memory isolated")
        if run["created_at"] and run["finished_at"]:
            trace["total_seconds"] = (run["finished_at"] - run["created_at"]).total_seconds()
        return trace


def terminal_without_state(run, protocol):
    """A Run can fail or be cancelled before its first private checkpoint."""
    return {"schema_version": 2, "run_id": run["id"], "user_id": run["user_id"], "question": run["question"],
            "runtime_config_snapshot_id": run["runtime_config_snapshot_id"], "memory_policy": "disabled",
            "execution_version": protocol.execution_version, "answer_protocol_version": protocol.answer_protocol_version,
            "route": run["route"], "runtime_route": run["route"], "run_status": run["status"],
            "terminal_status": run["status"], "outcome": run["error_code"] or run["status"],
            "answer": "", "public_answer": None, "cited_evidence_ids": [], "quality_status": None, "answer_mode": None,
            "answer_origin": "terminal_status", "context_items": None, "context_source": None, "rendered_context": None,
            "research_rounds": None, "retrieval_rounds": [], "retrieval_calls": None, "actions": None,
            "provider_usage": {"status": "unknown", "input_tokens": None, "output_tokens": None, "cost": None},
            "ttft_seconds": None, "total_seconds": None}


EVENT_FIELDS = (
    "provider_request_id", "requested_model", "actual_model", "operation", "input_tokens", "output_tokens",
    "cached_input_tokens", "attempts", "invocation_id", "latency_ms", "queue_wait_seconds", "node_latency_seconds",
    "run_latency_seconds", "retrieval_rounds", "candidate_count", "error_class", "termination_reason",
)


def check_checkpoint_schema(path: Path):
    with closing(sqlite3.connect(path.expanduser().resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("SELECT thread_id,checkpoint_ns,checkpoint_id,type,checkpoint FROM checkpoints LIMIT 0")


def read_todo_history(path: Path, thread_id: str, run):
    connection = sqlite3.connect(path.expanduser().resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = connection.execute("SELECT type,checkpoint FROM checkpoints WHERE thread_id=? AND checkpoint_ns='' "
                                  "ORDER BY checkpoint_id DESC LIMIT 200", (thread_id,)).fetchall()
        history: list[dict] = []
        for kind, payload in reversed(rows):
            if len(payload) > 20_000_000:
                raise ValueError("checkpoint oversized")
            state = JsonPlusSerializer(pickle_fallback=False).loads_typed((kind, payload)).get("channel_values", {})
            todos = state.get("research", {}).get("todos", [])
            if todos and (state.get("run_id") != run["id"] or state.get("scope", {}).get("user_id") != run["user_id"]
                          or RuntimeConfigSnapshot.model_validate(state["runtime_config_snapshot"]).snapshot_id
                          != run["runtime_config_snapshot_id"]):
                raise TraceProtocolError("Todo checkpoint scope mismatch")
            if todos and (not history or history[-1]["todos"] != todos):
                history.append({"research_round": state.get("research_attempt_count"), "todos": todos})
        return history
    finally:
        connection.close()


def read_checkpoint(path: Path, thread_id: str):
    """Read one local runtime checkpoint without creating/migrating its database."""
    connection = sqlite3.connect(path.expanduser().resolve().as_uri() + "?mode=ro", uri=True)
    try:
        row = connection.execute(
            "SELECT type, checkpoint FROM checkpoints WHERE thread_id=? AND checkpoint_ns='' "
            "ORDER BY checkpoint_id DESC LIMIT 1", (thread_id,),
        ).fetchone()
        if row is None:
            raise MissingRunState("checkpoint unavailable")
        if len(row[1]) > 20_000_000:
            raise ValueError("checkpoint oversized")
        checkpoint = JsonPlusSerializer(pickle_fallback=False).loads_typed((row[0], row[1]))
        state = checkpoint.get("channel_values")
        if not isinstance(state, dict):
            raise ValueError("checkpoint has no state")
        return state
    finally:
        connection.close()


def project_verified_state(run, state, *, run_id, user_id, snapshot_id, question):
    if (run["id"] != run_id or run["user_id"] != user_id
            or run["runtime_config_snapshot_id"] != snapshot_id or run["question"] != question
            or state["run_id"] != run_id or state["scope"]["user_id"] != user_id
            or state["request"]["question"] != question):
        raise ValueError("runtime scope, run, question or snapshot mismatch")
    snapshot = RuntimeConfigSnapshot.model_validate(state["runtime_config_snapshot"])
    if snapshot.snapshot_id != snapshot_id:
        raise ValueError("checkpoint snapshot mismatch")
    route = state.get("route", {}).get("route")
    if route not in {"fast_rag", "research", "chat"} or run.get("route") not in {None, route}:
        raise ValueError("actual route is unavailable or inconsistent")
    termination = state.get("termination_reason")
    answer = dict(state.get("answer") or {"status": termination})
    if termination == "completed":
        answer.pop("status", None)
    else:
        answer["status"] = termination
    projected = project_public_answer(answer,
        evidence_parent_ids=(list(dict.fromkeys(item["parent_id"] for item in state.get("evidence", [])
                                               if item.get("parent_id")))
                             if answer.get("audited") is True else []),
        route=route, runtime_config_snapshot_id=snapshot_id if termination == "completed" else None,
        require_audited=termination == "completed" and route != "chat")
    persisted = project_public_answer(run.get("answer"))
    if run["status"] != "completed" or projected is None or persisted != projected:
        raise ValueError("terminal public answer differs from checkpoint projection")
    pack = state.get("packed_context", {})
    if route != "chat" and pack.get("index_generation") != snapshot.index_generation:
        raise ValueError("packed context belongs to another generation")
    contexts = [item["content"] for item in pack.get("items", [])]
    if any(not isinstance(content, str) or not content.strip() for content in contexts):
        raise ValueError("invalid observed context")
    rounds = []
    for ordinal, batch in enumerate(state.get("retrieval_batches", [])):
        trace = RetrievalObservation.model_validate(batch.get("observation"))
        if (trace.user_id != user_id or trace.snapshot_id != snapshot_id
                or trace.index_generation != snapshot.index_generation):
            raise ValueError("retrieval observation belongs to another scope")
        if set(trace.stages) != {"dense", "bm25", "rrf", "rerank"}:
            raise ValueError("retrieval stages missing")
        stages = {}
        for name, hits in trace.stages.items():
            if any(hit.user_id != user_id for hit in hits):
                raise ValueError("foreign retrieval hit")
            stages[name] = list(dict.fromkeys(hit.parent_id for hit in hits))
        hydrated = [parent["parent_id"] for parent in batch["parents"]]
        if hydrated != list(trace.hydrated_parent_ids):
            raise ValueError("hydrated ranking differs from batch")
        rounds.append({"ordinal": ordinal, "target_ids": batch.get("target_ids", []),
                       "stages": stages, "parent_ids": hydrated,
                       "observation": trace.model_dump(mode="json")})
    return {"run_id": run_id, "user_id": user_id, "runtime_config_snapshot_id": snapshot_id,
            "answer": dict(run["answer"]),
            "route": route, "contexts": contexts, "rendered_context": pack.get("rendered_context", ""),
            "retrieval_rounds": rounds, "ranking_scope": "single-retrieval" if len(rounds) == 1 else "per-retrieval",
            "ranked_parent_ids": rounds[0]["parent_ids"] if len(rounds) == 1 else None,
            "final_context_parent_ids": [item["parent_id"] for item in pack.get("items", [])]}
