"""Read terminal Supervisor evidence directly from the run's immutable SQL artifacts."""
from __future__ import annotations

import re

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncConnection

from agentic_rag.orchestration import schema
from agentic_rag.orchestration.analysis_assessment import AnalysisAssessment
from agentic_rag.orchestration.agents import AnalysisResult
from agentic_rag.orchestration.assessment import validate_grade
from agentic_rag.orchestration.contracts import CandidateResult, GradeResult, PreparedBundle, content_hash
from agentic_rag.orchestration.finalization import non_document_input
from agentic_rag.orchestration.store_sql import utc
from agentic_rag.orchestration.streaming import public_answer, source_snapshot
from agentic_rag.orchestration.supervisor import SupervisorDecision
from agentic_rag.orchestration.supervisor_tools import ChatCall, ToolDecision, todo_view
from agentic_rag.query.evidence_builder import EvidenceBuilder, EvidenceItem, expand_support_ids
from agentic_rag.retrieval.models import RankedHitRef
from agentic_rag.runtime.models import RuntimeConfigSnapshot

from evals.runtime_protocol import SUPERVISOR_PROTOCOLS, SUPERVISOR_V2, MissingRunState, TraceProtocolError, protocol_for
from evals.trace_v2 import project_retrieval_round


def _verify_stream(run, answer, public, chunks, *, insufficient=False):
    """Replay the *whole* epoch, including citation and terminal events."""
    expected = {"completed": "completed", "failed": "interrupted", "cancelled": "cancelled"}
    status = expected[run["status"]]
    if (not chunks or len(chunks) != public.seq or public.stream_status != status
            or public.faithfulness == "pending" or chunks[-1]["event_type"] != f"answer.{status}"
            or (status != "completed" and public.faithfulness != "unavailable")
            or chunks[-1]["data"].get("faithfulness") != public.faithfulness):
        raise ValueError("incomplete supervisor answer stream")
    text, citations = [], []
    # A citation can be split across multiple deltas. Locate the first body
    # character on the verified text, then map its offset to the original event.
    markers = {f"[cite:{ref}]" for ref in public.evidence_ids}
    offset = next((m.start() for m in re.finditer(r"\[cite:[^\]]{1,80}\]|\S", public.text)
                   if m[0] not in markers), len(public.text))
    first, length = None, 0
    completed = False
    text_status = "not_applicable" if public.faithfulness == "not_applicable" else "pending"
    if public.faithfulness == "unreviewed":
        text_status = "unreviewed"
    if insufficient:
        text_status = "unavailable"
    for seq, chunk in enumerate(chunks, 1):
        if chunk["epoch"] != public.epoch or chunk["seq"] != seq:
            raise ValueError("answer stream sequence mismatch")
        if seq == public.seq:
            break
        kind, data = chunk["event_type"], chunk["data"]
        if completed:
            raise ValueError("answer stream changed after text completion")
        if kind == "answer.delta" and data["mode"] == public.mode:
            text.append(data["text"])
            length += len(data["text"])
            if first is None and length > offset:
                first = (utc(chunk["created_at"]) - utc(run["created_at"])).total_seconds()
        elif kind == "answer.citation":
            citations.append(data["evidence_id"])
        elif kind == "answer.text_completed" and data.get("faithfulness") == text_status:
            completed = True
        else:
            raise ValueError("unexpected answer stream event")
    if ("".join(text) != public.text or tuple(citations) != public.evidence_ids
            or sorted(citations) != answer.get("published_citations", [])
            or (status == "completed" and not completed)
            or (completed and answer.get("answer_hash") != content_hash({"text": public.text}))):
        raise ValueError("answer stream and frozen text differ")
    return first


def _answer_view(run, row, work, chunks, accepted, results):
    answer = row["data"]["answer"]
    if answer is None:
        if run["status"] == "completed" or run.get("answer") is not None or run.get("answer_sources") or chunks:
            raise ValueError("missing frozen supervisor answer")
        return {"answer": "", "public_answer": None, "cited_evidence_ids": [], "answer_origin": "terminal_status",
                "answer_mode": None, "quality_status": None, "terminal_status": run["status"],
                "context_items": None, "rendered_context": None, "ttft_seconds": None}

    frozen = answer["input"]
    public = public_answer(row)
    direct = public.protocol_version == SUPERVISOR_V2.wire_version and public.mode in {"chat", "clarification"}
    react = row["data"]["snapshot"].get("orchestration_version") == "supervisor-v3"
    if not react and (direct or public.mode == "user_input"):
        question = public.text if public.mode == "clarification" else ""
        if (frozen != non_document_input(row["data"], public.mode, question)
                or any(w["stage"] == "quality" for w in work.values())):
            raise ValueError("unexpected evidence or review for a non-document answer")
    insufficient = not react and ((public.protocol_version == SUPERVISOR_V2.wire_version or row["data"].get("requires_calculation"))
                    and public.mode == "partial"
                    and not frozen["evidence"] and not frozen["analyses"])
    if insufficient:
        from agentic_rag.orchestration.streaming import insufficient_message
        reason, message = insufficient_message(row["data"])
        if (public.text != message or public.faithfulness != "unavailable"
                or {"reason": reason} not in frozen["limitations"] or any(w["stage"] == "quality" for w in work.values())):
            raise ValueError("invalid empty partial response")
    expected_question = run["question"]
    if public.protocol_version == SUPERVISOR_V2.wire_version and public.mode in {"full", "partial"}:
        # New snapshots retain the original question. Older runs froze a resolved
        # question, stored durably alongside the raw turn.
        if row["data"]["question"] != run["question"]:
            raise ValueError("supervisor user turn mismatch")
        if "requires_calculation" not in row["data"]:
            expected_question = row["data"].get("resolved_question", run["question"])
    binding = {"epoch": answer["epoch"], "input_hash": content_hash(frozen)}
    if (frozen["question"] != expected_question or answer["input_hash"] != binding["input_hash"]
            or [w["payload"] for w in work.values() if w["stage"] == "answer"] != ([] if react or direct or insufficient else [binding])):
        raise ValueError("frozen supervisor input mismatch")
    if (run.get("answer") != public.model_dump(mode="json")
            or ("answer_sources" in run and run["answer_sources"] != source_snapshot(row))):
        raise ValueError("public and frozen supervisor answers differ")
    first = _verify_stream(run, answer, public, chunks, insufficient=insufficient)

    if react:
        from agentic_rag.orchestration.react_loop import reports
        registered = row["data"]["react"]["sources"]
        if (frozen["assessments"] or frozen["analyses"] != reports(row["data"])
                or frozen["evidence"] != [registered[k] for k in sorted(registered, key=lambda k: int(k[1:]))]
                or public.faithfulness != ("not_applicable" if direct else "unreviewed")):
            raise ValueError("invalid native tool answer projection")

    for report in ([] if react else frozen["analyses"]):
        task = row["data"]["tasks"][report["task_key"]]
        analysis = results.get(report["result_ref"])
        assessment = results.get(report["assessment_ref"])
        if (task["acceptance"] != "accepted" or task["accepted_ref"] != report["assessment_ref"]
                or task["analysis_result_ref"] != report["result_ref"] or not analysis or not assessment
                or analysis["stage"] != "analysis" or assessment["stage"] != "analysis_grade"
                or work[assessment["work_id"]]["payload"]["analysis_ref"] != report["result_ref"]
                or assessment["payload"]["decision"] != "accepted"):
            raise ValueError("frozen analysis does not bind an accepted assessment")

    allowed = {e["evidence_id"] for e in registered.values()} if react else set()
    for assessment in frozen["assessments"]:
        grade = accepted.get(assessment["grade_ref"])
        if (not grade or assessment["bundle_hash"] != grade["bundle_hash"]
                or assessment["group_key"] != grade["group_key"]):
            raise ValueError("frozen assessment does not bind an accepted grade")
        allowed.update(ref for c in grade["coverage"] if c["status"] == "supported" for ref in c["evidence_refs"])
    allowed = expand_support_ids(allowed, frozen.get("support_links", {}))
    items = [EvidenceItem.model_validate(item) for item in frozen["evidence"]]
    if any(item.evidence_id not in allowed for item in items):
        raise ValueError("frozen evidence outside accepted coverage")
    # Use the common scoring view, in the exact order sent to the answer model.
    # Keep the public answer untouched (including invalid citation markers).
    verified = set(public.evidence_ids)
    text = re.sub(r"\[cite:([^\]]{1,80})\]", lambda m: "" if m[1] in verified else m[0], public.text)
    failure = ("quality" if "answer_hash" in answer else "answer") if public.stream_status == "interrupted" else None
    return {"answer": text.strip(), "public_answer": run["answer"], "answer_origin": "model" if text.strip() and not insufficient and not answer.get("rejected_draft_hash") else "terminal_status",
            "failure_stage": failure, "cited_evidence_ids": list(public.evidence_ids),
            "answer_mode": public.mode, "quality_status": public.faithfulness,
            "terminal_status": public.stream_status, "ttft_seconds": first,
            "context_items": frozen["evidence"],
            "rendered_context": "\n".join(EvidenceBuilder._render_item(item) for item in items)}


def _join_parents(bundle, frozen, results, candidates, parents):
    """An earlier result can contribute to many preparations, but is only one call."""
    raw, batches = [], []
    for member in frozen["members"]:
        for ref in member["results"]:
            key = ref["result_id"]
            candidate = candidates.get(key)
            if (not candidate or candidate.origin_key != member["task_key"]
                    or results[key]["content_hash"] != ref["hash"]):
                raise ValueError("prepared evidence references foreign retrieval result")
            raw.append(results[key]["payload"])
            targets = tuple(member.get("criterion_ids", candidate.criterion_ids))
            batches.extend((key, i, targets) for i in range(len(candidate.candidates)))
    if bundle.input_hash != content_hash(raw):
        raise ValueError("prepared evidence does not bind retrieval results")
    if not bundle.parent_observations:
        return  # Older bundles did not persist the external hydration step.
    for (key, i, targets), obs in zip(batches, bundle.parent_observations, strict=True):
        if (obs.candidate_hash != results[key]["content_hash"] or obs.batch_index != i
                or obs.selected_parent_ids != obs.hydrated_parent_ids or obs.target_ids != targets):
            raise ValueError("parent observation does not match frozen candidate")
        ids, seen_targets = parents.setdefault((key, i), (list(obs.hydrated_parent_ids), []))
        if ids != list(obs.hydrated_parent_ids):
            raise ValueError("conflicting parent observations for reused retrieval")
        seen_targets.extend(target for target in targets if target not in seen_targets)


def _rounds(candidates, parents, user_id, snapshot):
    rounds = []
    for key, result in candidates.items():
        for index, batch in enumerate(result.candidates):
            obs = batch.observation
            actual = tuple(RankedHitRef.model_validate(h, from_attributes=True) for h in batch.hits)
            if (batch.user_id != user_id or batch.snapshot_id != snapshot.snapshot_id
                    or batch.index_generation != snapshot.index_generation or not obs
                    or actual != obs.stages.get("rerank")):
                raise ValueError("retrieval batch and observation differ")
            ids, targets = parents.get((key, index), (None, result.criterion_ids))
            entry = project_retrieval_round(
                obs, ordinal=len(rounds), query=batch.query, target_ids=targets,
                degraded_components=batch.degraded_components, parent_ids=ids,
                user_id=user_id, snapshot=snapshot,
            )
            rounds.append({**entry, "result_ref": key, "batch_index": index,
                           "origin": result.origin, "origin_key": result.origin_key,
                           "task_revision": result.task_revision, "input_version": result.input_version,
                           "round_id": result.round_id})
    return rounds


def _dependency_order(result):
    # A database timestamp can tie across stages. Resolve input references in
    # dependency order while preserving SQL order within calls, actions and errors.
    if "error" not in result["payload"]:
        if result["stage"] in ("fast_retrieval", "retrieval"):
            return 0
        if result["stage"] == "prepare":
            return 1
    return 2


def _tool_state(data, decisions: dict[str, ToolDecision]):
    """Join executed calls to durable decisions, without exporting arguments or private plan text."""
    proposed = {f"{key}:{i}": call for key, decision in decisions.items() for i, call in enumerate(decision.calls)}
    calls = []
    for receipt in data["tool_calls"]:
        # A rejected or superseded decision can lack a receipt. The reverse,
        # including a second receipt for one proposal, cannot be legitimate.
        call = proposed.pop(receipt["call_id"], None)
        if call is None or receipt["name"] != call.name:
            raise ValueError("unbound supervisor tool receipt")
        if isinstance(call, ChatCall) and (data["route"] != "chat" or call.args.text != data["answer"]["text"]):
            raise ValueError("chat tool text differs from published answer")
        calls.append({key: receipt[key] for key in ("name", "call_id", "status")})
    answer = data["answer"]
    if answer:
        mode = answer["input"]["mode"]
        if mode == "chat" and [c["name"] for c in calls] != ["chat"]:
            raise ValueError("missing exclusive chat receipt")
        if mode == "clarification":
            from agentic_rag.orchestration.streaming import clarification_text
            if not any(d.action == "clarify" and clarification_text(data, d.question) == answer["text"]
                       for d in decisions.values()):
                raise ValueError("clarification differs from supervisor decision")
        if mode == "user_input" and not any(d.action == "finish" and d.mode == mode for d in decisions.values()):
            raise ValueError("user-input answer lacks a finish decision")
    # Only final task-backed state is durable. Do not fabricate a todo history.
    return {
        "tool_calls": calls,
        "todo_revision": data["todo_revision"],
        "todos": [{"id": t["key"], "status": t["status"], "blocked_by": t["blocked_by"]} for t in todo_view(data)],
    }


def _stages(results, work, snapshots, row, snapshot):
    candidates, bundles, parents, accepted = {}, {}, {}, {}
    grades, actions, errors = [], [], []
    data = row["data"]
    if snapshot.orchestration_version == "supervisor-v3":
        from evals.react_trace import react_stages
        return react_stages(results, work, row, snapshot)
    decisions = {}
    tools = snapshot.orchestration_version == SUPERVISOR_V2.execution_version
    if tools and any(w["stage"] == "route" for w in work.values()):
        raise ValueError("unexpected router stage in tool supervisor")
    finished = {w["id"] for w in work.values() if w["status"] == "succeeded" and w["stage"] not in ("answer", "quality")}
    if not finished <= {r["work_id"] for r in results.values()}:
        raise ValueError("completed supervisor work lacks durable result")
    for result in sorted(results.values(), key=_dependency_order):
        key = result["id"]
        item = work.get(result["work_id"])
        payload, stage = result["payload"], result["stage"]
        if (not item or item["stage"] != stage or result["content_hash"] != content_hash(payload)):
            raise ValueError("supervisor result work identity or content hash mismatch")
        source = item["payload"]
        if "error" in payload:
            errors.append({"stage": stage, "code": payload["error"]})
        elif stage in ("fast_retrieval", "retrieval"):
            candidate = CandidateResult.model_validate(payload)
            if stage == "fast_retrieval":
                group = source["group_key"] if tools else "fast"
                if (candidate.origin != "fast_pipeline" or candidate.origin_key != group
                        or candidate.criterion_ids != ("answer",)):
                    raise ValueError("fast retrieval identity mismatch")
                if tools and (len(candidate.candidates) != 1 or candidate.candidates[0].query != source["query"].strip()
                              or not any(c["name"] == "fast_retrieval" and group == c["group_key"] == f"fast:{c['call_id']}"
                                         and c["query"] == source["query"] for c in data["tool_calls"])):
                    raise ValueError("fast retrieval missing its supervisor tool call")
            elif (candidate.origin != "agent_task" or candidate.origin_key != source["task_key"]
                    or candidate.task_revision != source["revision"] or candidate.round_id != source["round_id"]
                    or candidate.input_version != source["input_version"]):
                raise ValueError("retrieval task identity mismatch")
            candidates[key] = candidate
        elif stage == "prepare":
            frozen = snapshots.get(source["snapshot_id"])
            bundle = PreparedBundle.model_validate(payload)
            if (not frozen or frozen["run_id"] != row["id"] or content_hash(frozen) != source["snapshot_id"]
                    or any(frozen[k] != source[k] for k in ("group_key", "group_revision", "aggregation_version"))
                    or bundle.packed.index_generation != snapshot.index_generation):
                raise ValueError("evidence snapshot mismatch")
            _join_parents(bundle, frozen, results, candidates, parents)
            bundles[key] = bundle
        elif stage == "grade":
            bundle = bundles.get(source["bundle_ref"])
            if not bundle or work[results[source["bundle_ref"]]["work_id"]]["payload"] != {
                    k: v for k, v in source.items() if k != "bundle_ref"}:
                raise ValueError("grade references missing evidence bundle")
            grade = GradeResult.model_validate(payload)
            validate_grade(grade, bundle)
            group = source["group_key"]
            frozen = snapshots[source["snapshot_id"]]
            entry = {"group_key": group, "grade_ref": key, "bundle_hash": grade.bundle_hash,
                     "group_revision": frozen["group_revision"], "aggregation_version": frozen["aggregation_version"],
                     "missing_members": frozen["missing_members"], "gap_criteria": [g.criterion_id for g in grade.gaps],
                     "decision": grade.decision, "acceptance": None,
                     "coverage": [c.model_dump(mode="json", exclude={"explanation"}) for c in grade.coverage]}
            grades.append(entry)
            current = data["accepted"].get(group)
            if current and current["grade_ref"] == key:
                if any(current[k] != source[k] for k in ("bundle_ref", "snapshot_id")):
                    raise ValueError("accepted evidence bundle mismatch")
                entry["acceptance"] = current["acceptance"]
                accepted[key] = entry
        elif stage == "supervisor" and tools:
            if payload["input_hash"] != source["input_hash"]:
                raise ValueError("supervisor tool decision input mismatch")
            decision = ToolDecision.model_validate(payload["decision"])
            decisions[key] = decision
            # A single decision can contain both a plan and a delegation.
            # Keep the requested actions separate from actual tool outcomes.
            names = [call.name for call in decision.calls] or [decision.action]
            actions.extend({"kind": stage, "action": name} for name in names)
        elif stage == "supervisor":
            decision = SupervisorDecision.model_validate(payload["decision"])
            actions.append({"kind": stage, "action": decision.action, "group_key": decision.group_key,
                            "task_keys": ([t.key for t in decision.plan.tasks] if decision.plan else list(decision.task_keys)),
                            "gap_criteria": [g.criterion_id for g in decision.gaps]})
        elif stage == "analysis_grade":
            assessment = AnalysisAssessment.model_validate(payload)
            row_input = results.get(source["analysis_ref"])
            if not row_input or row_input["stage"] != "analysis":
                raise ValueError("missing analysis input")
            report = AnalysisResult.model_validate(row_input["payload"])
            if (content_hash(report) != assessment.result_hash or report.task_key != source["task_key"]
                    or source["dependency_results"] != report.dependency_results
                    or any(results.get(ref, {}).get("stage") != "grade" for ref in report.dependency_results.values())):
                raise ValueError("analysis assessment input mismatch")
            actions.append({"kind": stage, "task_key": source["task_key"], "action": assessment.decision,
                            "dependency_results": report.dependency_results, "assessment_ref": key,
                            "gap_criteria": [g.criterion_id for g in assessment.gaps]})
    if data.get("termination_reason"):
        errors.append({"code": data["termination_reason"]})
    rounds = _rounds(candidates, parents, row["user_id"], snapshot)
    return rounds, grades, accepted, actions, errors, _tool_state(data, decisions) if tools else {"todos": []}


def _work_items(work, results, chunks):
    """Wall time from enqueue to durable result, including queue time and retries."""
    ends = {r["work_id"]: r["created_at"] for r in results.values()}
    streamed = {c["event_type"]: c["created_at"] for c in chunks}
    output = []
    for key, item in work.items():
        stage = item["stage"]
        end = ends.get(key)
        if stage == "answer":
            end = streamed.get("answer.text_completed") or streamed.get("answer.interrupted")
        elif stage == "quality":
            end = streamed.get("answer.completed")
        payload = item["payload"]
        output.append({"stage": stage, "status": item["status"], "attempt_count": item["attempt_count"],
                       "error_code": item["error_code"], "task_key": payload.get("task_key"),
                       "group_key": payload.get("group_key"), "group_revision": payload.get("group_revision"),
                       "aggregation_version": payload.get("aggregation_version"),
                       "elapsed_seconds": (utc(end) - utc(item["created_at"])).total_seconds() if end else None})
    return output


async def collect_supervisor_trace(connection: AsyncConnection, run: dict, snapshot: RuntimeConfigSnapshot) -> dict:
    """Join only observations from this terminal public run and its pinned eval snapshot."""
    try:
        return await _collect(connection, run, snapshot)
    except MissingRunState:
        raise
    except (ValidationError, KeyError, TypeError, AttributeError):
        # Validation errors can include raw SQL payloads or private model input.
        raise TraceProtocolError("malformed supervisor observation") from None
    except ValueError as exc:
        raise TraceProtocolError(str(exc)) from exc


async def _collect(connection, run, snapshot):
    protocol = protocol_for(snapshot)
    if not snapshot.evaluation or protocol not in SUPERVISOR_PROTOCOLS or run["runtime_config_snapshot_id"] != snapshot.snapshot_id:
        raise ValueError("supervisor evaluation snapshot mismatch")
    row = (await connection.execute(select(schema.runs).where(
        schema.runs.c.id == run["id"], schema.runs.c.user_id == run["user_id"]))).mappings().one_or_none()
    # A queued public Run can be cancelled before the Coordinator has seen it.
    # Never treat a different owner's record as a missing initialization.
    if (row is None and run["status"] == "cancelled"
            and all(run.get(k) is None for k in ("route", "answer", "answer_sources", "started_at"))
            and not await connection.scalar(select(select(schema.runs.c.id).where(schema.runs.c.id == run["id"]).exists()))):
        raise MissingRunState("cancelled before supervisor initialization")
    if not row or run["status"] not in ("completed", "failed", "cancelled"):
        raise ValueError("missing or non-terminal supervisor run")
    data = row["data"]
    if (row["user_id"] != run["user_id"] or row["id"] != run["id"]
            or RuntimeConfigSnapshot.model_validate(data["snapshot"]).snapshot_id != snapshot.snapshot_id
            or data["question"] != run["question"]
            or (run["status"] == "failed" and run.get("error_code") != data.get("termination_reason"))
            or row["status"] != run["status"] or run.get("route") != data["route"]):
        raise ValueError("supervisor scope, question, snapshot or public projection mismatch")

    async def read(table, *order):
        stmt = select(table).where(table.c.run_id == run["id"]).order_by(*order)
        records = (await connection.execute(stmt)).mappings().all()
        if any(r["run_id"] != run["id"] for r in records):
            raise ValueError("foreign supervisor observation")
        return records

    work = {w["id"]: w for w in await read(schema.work_items, schema.work_items.c.created_at, schema.work_items.c.id)}
    results = {r["id"]: r for r in await read(schema.results, schema.results.c.created_at, schema.results.c.id)}
    snapshots = {s["id"]: s["data"] for s in await read(schema.snapshots)}
    chunks = await read(schema.chunks, schema.chunks.c.epoch, schema.chunks.c.seq)
    rounds, grades, accepted, actions, errors, tool_state = _stages(results, work, snapshots, row, snapshot)
    answer = _answer_view(run, row, work, chunks, accepted, results)
    tasks = [{"task_key": key, "agent_type": task["spec"]["agent_type"],
              "dependencies": task["spec"]["dependencies"], "state": task["state"],
              "dependency_results": task.get("dependency_results"), "accepted_ref": task.get("accepted_ref"),
              "supported_criteria": task.get("supported_criteria"),
              "acceptance": task["acceptance"], "revision": task["revision"],
              "input_version": task["input_version"], "round_id": task["round_id"]}
             for key, task in data["tasks"].items()]
    outcome = (run.get("error_code") or "failed") if run["status"] == "failed" else run["status"]
    return {"schema_version": 2, "run_id": run["id"], "user_id": run["user_id"], "question": run["question"],
            "runtime_config_snapshot_id": snapshot.snapshot_id, "execution_version": protocol.execution_version,
            "answer_protocol_version": protocol.answer_protocol_version, "outcome": outcome, "run_status": run["status"],
            "runtime_route": data["route"], "route": "fast_rag" if data["route"] == "fast" else data["route"],
            "memory_policy": snapshot.evaluation.memory_policy,
            "context_source": "frozen_answer_input" if data["answer"] else None,
            "retrieval_rounds": rounds, "ranking_scope": "per-retrieval", "retrieval_calls": len(rounds),
            "research_rounds": None, "supervisor_decisions": data["decision_count"],
            "attempted_queries": data["budget"]["queries"]["used"], "tasks": tasks, **tool_state,
            "work_items": _work_items(work, results, chunks), "termination_reason": data.get("termination_reason"),
            "actions": actions, "errors": errors, "grades": grades, "audit_results": [],
            "provider_usage": {"status": "unknown", "input_tokens": None, "output_tokens": None, "cost": None},
            "total_seconds": None, **answer}
