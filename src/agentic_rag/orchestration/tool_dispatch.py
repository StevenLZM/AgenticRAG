"""Execute a validated supervisor decision atomically under the coordinator's run lock."""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from agentic_rag.orchestration.continuation import continue_locked
from agentic_rag.orchestration.contracts import DispatchPlan, TaskSpec
from agentic_rag.orchestration.dispatch import enqueue_task, submit_plan_locked
from agentic_rag.orchestration.finalization import freeze_answer
from agentic_rag.orchestration.store import BudgetExceeded
from agentic_rag.orchestration.store_sql import enqueue
from agentic_rag.orchestration.streaming import publish_direct
from agentic_rag.orchestration.supervisor_tools import (
    ChatCall,
    FastCall,
    Lookup,
    Spawn,
    SpawnCall,
    TodoCall,
    ToolDecision,
    WritePlan,
    compile_plan,
    retryable_analysis,
    todo_view,
)
from agentic_rag.query.todos import TodoItem, TodoReducer
from agentic_rag.retrieval.query_compiler import QueryCompiler


def _write(data: dict[str, Any], args: WritePlan, plan: DispatchPlan | None) -> None:
    if args.expected_revision != data["todo_revision"]:
        raise ValueError("stale todo revision")
    # Project edges only for a plan submitted in this same atomic batch. Keep
    # explicit blockers intact so _spawn can reject contradictory assignments.
    steps = [s.model_dump(mode="json") for s in args.steps]
    if plan:
        by_task = {t.key: [d.task_key for d in t.dependencies] for t in plan.tasks}
        for step in steps:
            if not step["blocked_by"]:
                step["blocked_by"] = by_task.get(step["key"], [])
    TodoReducer.validate(
        [TodoItem(id=s["key"], title=s["title"], owner="supervisor", blocked_by=s["blocked_by"]) for s in steps]
    )
    if steps == data["todos"]:
        raise ValueError("unchanged plan")
    by_key = {s["key"]: s for s in steps}
    for old in data["todos"]:
        if old["key"] in data["tasks"] and by_key.get(old["key"]) != old:
            raise ValueError("cannot replace a step bound to an existing task")
    if data["tasks"].keys() - by_key.keys():
        raise ValueError("plan must include prior tasks")
    data["todos"] = steps
    data["todo_revision"] += 1


async def _fast(db: AsyncSession, run: dict[str, Any], call_id: str, args: Lookup) -> dict[str, Any]:
    data = run["data"]
    if data["tasks"] or data["todos"]:
        raise ValueError("use spawn_agents for planned or delegated work")
    query = args.query
    previous = [c for c in data["tool_calls"] if c["name"] == "fast_retrieval"]
    if len(previous) >= 2 or any(c["query"].casefold().split() == query.casefold().split() and c.get("strategy", "hybrid") == args.strategy for c in previous):
        raise ValueError("lookup repeated or limit reached, supplement with spawn_agents or finish partial")
    account = data["budget"]["assessments"]
    if (
        account["used"] >= account["limit"]
        or data["budget"]["queries"]["used"] >= data["budget"]["queries"]["limit"]
    ):
        raise BudgetExceeded("fast lookup budget exhausted")
    account["used"] += 1
    key = f"fast:{call_id}"
    data.update(
        active_fast=key, fast_finish=args.on_sufficient == "finish", route="fast", phase="fast_retrieval"
    )
    payload = {"group_key": key, "query": query, "strategy": args.strategy}
    await enqueue(db, run["id"], "fast_retrieval", key, payload)
    return dict(payload, status="submitted")


async def _retry(db: AsyncSession, run: dict[str, Any], key: str, additional: tuple[str, ...]) -> None:
    data = run["data"]
    if not retryable_analysis(data, key):
        raise ValueError("only a failed analysis may retry once with the same inputs")
    task = data["tasks"][key]
    if additional:
        for source in additional:
            other = data["tasks"].get(source)
            if (not other or other["spec"]["agent_type"] != "retrieval" or other["spec"]["dependencies"]
                    or other["acceptance"] != "accepted" or not other.get("accepted_ref")):
                raise ValueError("only independent accepted retrievals can be appended")
        dependencies = [*task["spec"]["dependencies"], *({"task_key": src} for src in additional)]
        spec = TaskSpec.model_validate({**task["spec"], "dependencies": dependencies})
        if "read_evidence" not in spec.tools.allowed:
            raise ValueError("analysis lacks evidence permission")
        if data["todos"]:
            steps = [dict(step) for step in data["todos"]]
            for step in steps:
                if step["key"] == key:
                    step["blocked_by"] = list(dict.fromkeys([*step["blocked_by"], *additional]))
            TodoReducer.validate([TodoItem(id=s["key"], title=s["title"], owner="supervisor",
                                          blocked_by=s["blocked_by"]) for s in steps])
            data["todos"] = steps
            data["todo_revision"] += 1
        task["spec"] = spec.model_dump(mode="json")
        task["revision"] += 1
        task["input_version"] += 1
    task.update(acceptance="pending", assessment_ref=None, analysis_result_ref=None)
    task["round_id"] += 1
    task.pop("failure_stage", None)
    if not await enqueue_task(db, run, key):
        raise ValueError("analysis dependencies have not been accepted")


async def _spawn(
    db: AsyncSession, run: dict[str, Any], call_id: str, args: Spawn, plan: DispatchPlan | None
) -> list[str]:
    data = run["data"]
    if args.operation == "continue":
        assert args.group_key is not None
        await continue_locked(
            db,
            run,
            call_id,
            run["version"],
            args.group_key,
            list(args.task_keys),
            [gap.model_dump(mode="json") for gap in args.gaps],
        )
        return list(args.task_keys)
    if args.operation == "retry_analysis":
        await _retry(db, run, args.task_keys[0], args.add_dependencies)
        return list(args.task_keys)
    assert plan is not None
    steps = {s["key"]: s for s in data["todos"]}
    for task in plan.tasks:
        if steps and task.key not in steps:
            raise ValueError("each spawned task must correspond to a planned step")
        if steps:
            blockers = set(steps[task.key]["blocked_by"])
            dependencies = {d.task_key for d in task.dependencies}
            if not dependencies <= blockers or any(
                data["tasks"].get(k, {}).get("acceptance") != "accepted" for k in blockers - dependencies
            ):
                raise ValueError("align dependencies with plan, defer steps with outstanding blockers")
    await submit_plan_locked(db, run, call_id, run["version"], plan)
    return [t.key for t in plan.tasks]


async def apply_decision(
    db: AsyncSession, run: dict[str, Any], result_id: str, raw: dict[str, Any], *, context_sources=None,
    query_compiler: QueryCompiler | None = None,
) -> None:
    data = run["data"]
    decision = ToolDecision.model_validate(raw)
    if decision.resolved_question and decision.resolved_question != data.get("resolved_question"):
        if data["tool_calls"] or not data.get("history"):
            raise ValueError("only a first decision with history may resolve a follow-up")
        data["resolved_question"] = decision.resolved_question
        if query_compiler and data.get("business_context"):
            business = data["business_context"]
            fixed = {ref["field"] for ref in business["source_scope"]}
            selected = {(r.field, r.value) for r in await query_compiler.mentions(decision.resolved_question)
                        if r.field not in fixed and r.resolution_status == "resolved"}
            # A rewrite selects a reference. Only an exact original user span
            # may confirm it. This never changes the permissions or input hash.
            for index, turn in reversed(list(enumerate(data["history"]))):
                if not selected or turn["role"] != "user" or turn.get("truncated"):
                    continue
                for ref in await query_compiler.mentions(turn["content"]):
                    if (ref.field, ref.value) in selected and ref.resolution_status == "resolved":
                        business["confirmed_reference"].append({
                            **ref.model_dump(mode="json"), "source_kind": "confirmed_reference",
                            "source_ref": f"history:{index}",
                        })
                        selected.remove((ref.field, ref.value))
    if decision.requires_calculation:
        data["requires_analysis"] = data["requires_calculation"] = True
    if decision.action == "clarify":
        if not decision.question.strip().endswith(("?", "？")):
            raise ValueError("clarification must be a question")
        data["route"] = "clarify"
        await publish_direct(db, run, mode="clarification", text=decision.question)
        return
    if decision.action == "finish":
        if decision.mode == "partial" and not data["tool_calls"] and not data.get("feedback"):
            raise ValueError("check the requested sources before declaring missing evidence")
        if decision.mode == "user_input":
            if data["tool_calls"]:
                raise ValueError("cannot replace tool work with a transformation")
            data["route"] = "user_input"
        if decision.mode == "full" and (
            any(t["status"] != "completed" for t in todo_view(data))
            or (not data["tasks"] and data["route"] != "fast")
        ):
            raise ValueError("finish requires completed steps and current evidence")
        await freeze_answer(db, run, mode=decision.mode, context_sources=context_sources)
        return

    plan = None
    last = decision.calls[-1]
    if isinstance(last, SpawnCall) and last.args.operation == "create":
        plan = compile_plan(data, last.args)
    for index, call in enumerate(decision.calls):
        call_id = f"{result_id}:{index}"
        receipt: dict[str, Any] = {"call_id": call_id, "name": call.name, "status": "completed"}
        if isinstance(call, ChatCall):
            if data["tool_calls"] or any(ch.isdecimal() for ch in call.args.text):
                raise ValueError("chat is for pure conversation only, no lookup or numerical claims")
            data["route"] = "chat"
            await publish_direct(db, run, mode="chat", text=call.args.text)
        elif isinstance(call, FastCall):
            receipt.update(await _fast(db, run, call_id, call.args))
        elif isinstance(call, TodoCall):
            _write(data, call.args, plan)
            receipt.update(revision=data["todo_revision"])
        else:
            data["route"] = "research"
            keys = await _spawn(db, run, call_id, call.args, plan)
            receipt.update(operation=call.args.operation, task_keys=keys)
        data["tool_calls"].append(receipt)
