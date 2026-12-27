"""One task-success policy for both formal runtime projections."""

from __future__ import annotations

from evals.answer_judge import evaluate_task_success

FAILURE_STAGES = {
    "routing_context_unavailable": "routing",
    "router_unavailable": "routing",
    "router_schema_invalid": "routing",
    "research_round_limit": "research",
    "research_action_invalid": "research",
    "research_evidence_invalid": "evidence",
    "evidence_grader_unavailable": "evidence",
    "retrieval_unavailable": "retrieval",
}


def should_judge(trace: dict) -> bool:
    """Only final model text is meaningful input to the independent judge."""
    # Legacy artifacts used outcome alone. New versions also require a
    # completed runtime, since a failed stream can retain partial model text.
    legacy = not trace.get("execution_version") and trace.get("run_status") is None
    return (
        (legacy or trace.get("run_status") == "completed")
        and trace.get("outcome") in {"completed", "cannot_answer"}
        and trace.get("terminal_status") in {None, "completed", "cannot_answer"}
        and trace.get("answer_mode") not in {"chat", "clarification", "user_input"}
        and trace.get("answer_origin", "model") == "model"
        and bool((trace.get("answer") or "").strip())
    )


def score_outcome(case, trace, verdict, fields, *, grounded=None) -> dict:
    """Keep delivery, internal quality and independently judged correctness distinct."""
    result = {name: trace.get(name) for name in (
        "execution_version", "answer_protocol_version", "run_status", "terminal_status",
        "answer_mode", "quality_status",
    )}
    quality = trace.get("quality_status")
    outcome = trace["outcome"]
    if not should_judge(trace):
        if outcome == "audit_failed":
            reason, failure, stage = "quality_failed", "quality_failed", "quality"
        elif outcome == "clarify" or trace.get("answer_mode") == "clarification":
            reason, failure, stage = "clarification", "clarification", "answer"
        elif outcome == "completed" and trace.get("answer_mode") in {"chat", "user_input"}:
            # These modes skip document verification. They cannot satisfy a
            # formal RAG case, even when the case expects a grounded refusal.
            reason, failure, stage = trace["answer_mode"], "non_evidence_answer", "answer"
        else:
            reason = "runtime_outcome" if outcome not in {"completed", "cannot_answer"} else "no_actual_answer"
            failure = "system_failure"
            stage = trace.get("failure_stage") or FAILURE_STAGES.get(outcome, "runtime")
        success = {"status": "evaluated", "value": 0.0, "reason": reason}
    elif quality == "failed":
        # Retain independent judge diagnostics, without allowing a positive
        # verdict to override a failed publication check.
        success = {"status": "evaluated", "value": 0.0, "reason": "quality_failed"}
        failure, stage = "quality_failed", "quality"
    else:
        success = evaluate_task_success(case, outcome, verdict, fields, grounded=grounded)
        if success.get("reason") == "gold_insufficient_for_extra_claims":
            failure, stage = "gold_issue", "gold"
        elif success["value"] is None:
            failure, stage = "judge_error", "judge"
        elif success["value"] == 0:
            failure, stage = "answer_incorrect", "answer"
        elif quality != "passed" and ("quality_status" in trace or trace.get("execution_version")):
            success = {"status": "unknown", "value": None, "reason": "quality_unverified"}
            failure, stage = "quality_unverified", "quality"
        else:
            failure, stage = None, None
    return {**result, "task_success": success, "failure_class": failure, "failure_stage": stage}
