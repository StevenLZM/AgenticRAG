"""Scoped projections of actual checkpoints, not expected routes or TopK guesses."""
from __future__ import annotations

from agentic_rag.query.answer_sources import build_answer_sources, cited_ids
from agentic_rag.query.evidence_builder import PackedEvidence, matches_manifest
from agentic_rag.query.public_answer import project_public_answer
from agentic_rag.retrieval.models import RetrievalObservation
from agentic_rag.runtime.models import RuntimeConfigSnapshot


def project_retrieval_round(observation, *, ordinal, query, target_ids, degraded_components,
                            parent_ids, user_id, snapshot):
    """Use actual per-call ranks. A missing join is distinct from an empty result."""
    observed = RetrievalObservation.model_validate(observation)
    if (observed.user_id != user_id or observed.snapshot_id != snapshot.snapshot_id
            or observed.index_generation != snapshot.index_generation
            or any(h.user_id != user_id for hits in observed.stages.values() for h in hits)):
        raise ValueError("foreign retrieval observation")
    if set(observed.stages) != {"dense", "bm25", "rrf", "rerank"}:
        raise ValueError("retrieval stages missing")
    if parent_ids is not None:
        parents = {hit.parent_id for hit in observed.stages["rerank"]}
        if len(set(parent_ids)) != len(parent_ids) or not set(parent_ids) <= parents:
            raise ValueError("observed Parents must come from this retrieval")
    degraded = set(degraded_components)
    status = {name: "failed" if name in degraded else "available" for name in ("dense", "bm25")}
    status.update(rrf="degraded" if degraded & {"dense", "bm25"} else "available",
                  rerank="fallback" if "reranker" in degraded else "available",
                  parent="unknown" if parent_ids is None else "available")
    return {"ordinal": ordinal, "query": query, "target_ids": list(target_ids),
            "stages": {k: [h.child_id for h in v] for k, v in observed.stages.items()},
            "stage_status": status, "degraded_components": sorted(degraded),
            "parent_ids": list(parent_ids or ()), "observation": observed.model_dump(mode="json")}


def project_case_trace(run: dict, state: dict, *, snapshot_id: str) -> dict:
    snapshot = RuntimeConfigSnapshot.model_validate(state["runtime_config_snapshot"])
    if (run["id"] != state["run_id"] or run["user_id"] != state["scope"]["user_id"]
            or run["question"] != state["request"]["question"] or snapshot.snapshot_id != snapshot_id
            or run["runtime_config_snapshot_id"] != snapshot_id):
        raise ValueError("trace scope/run/question/snapshot mismatch")
    route = state.get("route", {}).get("route")
    answer = project_public_answer(run.get("answer"), runtime_config_snapshot_id=snapshot_id)
    outcome = state.get("termination_reason") or run["status"]
    if run["status"] == "completed":
        from evals.collector import project_verified_state
        project_verified_state(run, state, run_id=run["id"], user_id=run["user_id"],
                               snapshot_id=snapshot_id, question=run["question"])
        if route != "chat" and "packed_context" not in state:
            raise ValueError("actual context missing")
    else:
        outcome = run.get("error_code") or run["status"]
    pack = state.get("packed_context")
    if pack is not None and pack.get("index_generation") != snapshot.index_generation:
        raise ValueError("context generation mismatch")
    items = pack.get("items", []) if isinstance(pack, dict) else None
    citations = cited_ids(answer)
    if citations or run.get("answer_sources") is not None or (pack and "manifest" in pack):
        packed = PackedEvidence.model_validate(pack)
        if (len(packed.items) != len(packed.manifest)
                or len({item.evidence_id for item in packed.items}) != len(packed.items)
                or any(not matches_manifest(item, packed.manifest.get(item.evidence_id)) for item in packed.items)):
            raise ValueError("packed context and manifest differ")
        if not set(citations) <= packed.manifest.keys():
            raise ValueError("citation outside packed evidence")
        if run.get("answer_sources") is not None:
            if answer is None:
                raise ValueError("published sources without a public answer")
            sources = build_answer_sources(answer, packed, run_id=run["id"], snapshot_id=snapshot_id)
            if sources is None or sources.model_dump(mode="json") != run["answer_sources"]:
                raise ValueError("published sources differ from checkpoint")
    rounds = []
    for ordinal, batch in enumerate(state.get("retrieval_batches", [])):
        observation = RetrievalObservation.model_validate(batch.get("observation"))
        parent_ids = [p["parent_id"] for p in batch.get("parents", [])]
        if parent_ids != list(observation.hydrated_parent_ids):
            raise ValueError("actual Parent order mismatch")
        rounds.append(project_retrieval_round(
            observation, ordinal=ordinal, query=batch.get("query"), target_ids=batch.get("target_ids", []),
            degraded_components=batch.get("degraded_components", []), parent_ids=parent_ids,
            user_id=run["user_id"], snapshot=snapshot))
    research = state.get("research", {})
    # Deliberately omit model thinking/planning prompts. Only public actions,
    # immutable evidence refs, and constrained Todo state belong in this trace.
    observations = [{k: o[k] for k in ("kind", "ok", "type", "tool", "todo_id", "todo_ids", "completed_todo_ids", "blocked_todo_ids", "status", "action", "reason", "error_code") if k in o}
                    for o in research.get("observations", []) if isinstance(o, dict)]
    terminal_status = outcome
    # The public terminal status intentionally hides operational errors. The
    # evaluator must retain that distinction, rather than credit an outage as
    # an evidence-grounded refusal.
    if outcome == "cannot_answer" and observations:
        final = observations[-1]
        cause = final.get("error_code") or final.get("reason")
        if cause in {"model_unavailable", "research_evidence_invalid", "research_action_invalid",
                     "subagent_failed", "tool_unavailable"}:
            outcome = cause
    mode = state.get("response_mode")
    origin = "model" if answer and answer.segments else "terminal_status"
    if run["status"] == "completed" and mode in {"technical_error", "clarify", "capability_unavailable"}:
        origin = "controlled_response"
        if mode == "technical_error":
            from agentic_rag.query.routing_policy import PolicyDecision, technical_failure
            policy = PolicyDecision.model_validate(state["policy_decision"])
            outcome = technical_failure(policy.reason_code).reason_code
    quality = ("passed" if answer and (answer.audited or answer.tool_audited) and outcome == "completed"
               else "failed" if outcome == "audit_failed" else None)
    answer_mode = ("clarification" if mode == "clarify" or outcome == "clarify"
                   else "full" if origin == "model" and outcome == "completed" else None)
    return {"schema_version": 2, "run_id": run["id"], "user_id": run["user_id"],
            "execution_version": "query-v2", "answer_protocol_version": "answer-v1",
            "quality_status": quality, "answer_mode": answer_mode, "runtime_route": route,
            "context_source": "query_checkpoint", "initial_route": state.get("initial_route"),
            "executed_path": state.get("executed_path"),
            "runtime_config_snapshot_id": snapshot_id, "route": route, "outcome": outcome,
            "run_status": run["status"], "question": run["question"], "terminal_status": terminal_status,
            "answer": "\n".join(s.text for s in answer.segments) if answer else "",
            "answer_origin": origin, "cited_evidence_ids": list(citations),
            "public_answer": answer.model_dump(mode="json") if answer else None,
            "context_items": items, "rendered_context": pack.get("rendered_context") if pack else None,
            "retrieval_rounds": rounds, "ranking_scope": "per-retrieval", "retrieval_calls": len(rounds),
            "research_rounds": state.get("research_attempt_count", 0), "todos": research.get("todos", []),
            "gaps": research.get("gaps"), "actions": observations, "audit_results": state.get("audit_results", []),
            "errors": [{"code": e.get("code")} for e in state.get("errors", [])],
            "memory_policy": snapshot.evaluation.memory_policy if snapshot.evaluation else "standard",
            "provider_usage": {"status": "unknown", "input_tokens": None, "output_tokens": None, "cost": None},
            "ttft_seconds": None, "total_seconds": None}
