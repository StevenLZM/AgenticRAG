"""Evidence-grounded Agent diagnostics, independent from answer similarity."""
from __future__ import annotations

from itertools import combinations


def agent_metrics(trace):
    violations = set()
    for state in trace.get("todo_history") or []:
        todos = {t["id"]: t for t in state.get("todos", [])}
        for key, todo in todos.items():
            if todo.get("status") in {"in_progress", "completed"}:
                for dep in todo.get("blocked_by", []):
                    if dep not in todos or todos[dep].get("status") != "completed":
                        violations.add((key, dep))
    rounds = trace.get("retrieval_rounds") or []
    queries = [r["query"] for r in rounds if r.get("query")]
    groups = {}
    for batch in rounds:
        reranked = (batch.get("stages") or {}).get("rerank")
        if reranked is None or batch.get("stage_status", {}).get("rerank", "available") not in {"available", "degraded"}:
            continue
        for target in batch.get("target_ids", []):
            groups.setdefault(target, set()).update(reranked)
    overlaps = [len(a & b) / len(a | b) for a, b in combinations(groups.values(), 2) if a or b]
    budget_exhausted = trace.get("budget_exhausted")
    if trace.get("execution_version") in {None, "query-v2"} and trace.get("outcome"):
        budget_exhausted = float(trace["outcome"] == "research_round_limit")
    return {"research_rounds": trace.get("research_rounds"), "retrieval_calls": trace.get("retrieval_calls"),
            "supervisor_decisions": trace.get("supervisor_decisions"),
            "model_operations": trace.get("model_operations"),
            "tool_call_count": len(trace["tool_calls"]) if trace.get("tool_calls") is not None else None,
            "action_count": len(trace["actions"]) if trace.get("actions") is not None else None,
            "dependency_violations": len(violations) if trace.get("todo_history") is not None else None,
            "repeated_retrieval_rate": (len(queries) - len(set(queries))) / len(queries) if queries and len(queries) == len(rounds) else None,
            "subagent_chunk_overlap": sum(overlaps) / len(overlaps) if overlaps else None,
            "budget_exhausted": budget_exhausted,
            "todo_history_status": "observed" if trace.get("todo_history") is not None else "unknown"}
