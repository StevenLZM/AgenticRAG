"""The main model chooses tools. The coordinator owns permissions, work and acceptance."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import Field, create_model, model_validator
from pydantic.json_schema import SkipJsonSchema

from agentic_rag.orchestration.contracts import (
    Contract,
    Criterion,
    DispatchPlan,
    Gap,
    GroupMember,
    Key,
    OutputContract,
    RetrievalGroupSpec,
    SourceGuidance,
    TaskBoundary,
    TaskDependency,
    TaskSpec,
    Text,
    ToolGuidance,
    content_hash,
)
from agentic_rag.query.todos import TodoDraft
from agentic_rag.retrieval.models import RetrievalStrategy
from agentic_rag.retrieval.query_context import business_view


class Chat(Contract):
    text: Text


class Lookup(Contract):
    query: Text
    strategy: RetrievalStrategy = "hybrid"
    on_sufficient: Literal["finish", "observe"] = "observe"


class WritePlan(Contract):
    # Stored decisions carry the snapshot revision. It is never a model parameter.
    expected_revision: SkipJsonSchema[int | None] = Field(default=None, ge=0)
    steps: tuple[TodoDraft, ...] = Field(min_length=1, max_length=12)


class Assignment(Contract):
    key: Key
    role: Literal["retrieval", "analysis"]
    objective: Text
    depends_on: tuple[Key, ...] = Field(default=(), max_length=16)
    reuse_fast: bool = False
    criteria: tuple[Criterion, ...] = Field(default=(), max_length=16)
    calculation_required: bool = Field(default=False, description="Require a verified calculation for this analysis task.")
    group: Key | None = Field(default=None, description="Optional shared group for jointly grading multiple retrieval assignments.")


class Spawn(Contract):
    operation: Literal["create", "continue", "retry_analysis"] = "create"
    tasks: tuple[Assignment, ...] = Field(default=(), max_length=16)
    task_keys: tuple[Key, ...] = Field(default=(), max_length=16)
    add_dependencies: tuple[Key, ...] = Field(default=(), max_length=16)
    group_key: Key | None = None
    gaps: tuple[Gap, ...] = Field(default=(), max_length=16)

    @model_validator(mode="after")
    def shape(self) -> Spawn:
        if self.add_dependencies and self.operation != "retry_analysis":
            raise ValueError("add_dependencies is only for retrying an analysis")
        if self.operation == "continue":
            if self.tasks or not self.group_key or not self.task_keys or not self.gaps:
                raise ValueError("continue needs an existing group_key, task_keys and gaps")
        elif self.gaps or self.group_key or len(self.task_keys) != int(self.operation == "retry_analysis"):
            raise ValueError("only retry_analysis takes one task_key outside continuation")
        elif bool(self.tasks) != (self.operation == "create"):
            raise ValueError("only create takes tasks")
        return self


class ChatCall(Contract):
    name: Literal["chat"]
    args: Chat


class FastCall(Contract):
    name: Literal["fast_retrieval"]
    args: Lookup


class TodoCall(Contract):
    name: Literal["todo_write"]
    args: WritePlan


class SpawnCall(Contract):
    name: Literal["spawn_agents"]
    args: Spawn


ToolCall = Annotated[ChatCall | FastCall | TodoCall | SpawnCall, Field(discriminator="name")]


class ToolDecision(Contract):
    """Return one call, todo_write then spawn_agents, or a terminal control."""

    requires_calculation: bool = Field(default=False, description="Set when the user goal requires deriving numeric values. Remains in force across decisions.")
    resolved_question: Text | None = Field(default=None, description="On the opening decision only, resolve a follow-up using conversation history. Preserve the user's current constraints.")
    action: Literal["call", "finish", "clarify"] = "call"
    calls: tuple[ToolCall, ...] = Field(default=(), max_length=2)
    mode: Literal["full", "partial", "user_input"] = "full"
    question: str = Field(default="", max_length=1200)

    @model_validator(mode="after")
    def exclusive(self) -> ToolDecision:
        if (self.action == "call") != bool(self.calls):
            raise ValueError("calls and terminal controls are mutually exclusive")
        if len(self.calls) == 2 and tuple(c.name for c in self.calls) != ("todo_write", "spawn_agents"):
            raise ValueError("only todo_write followed by spawn_agents may be batched")
        if (self.action == "clarify") != bool(self.question.strip()):
            raise ValueError("only clarification takes one question")
        if self.action != "finish" and self.mode != "full":
            raise ValueError("only finish may set mode")
        return self


class NewWork(Spawn):
    operation: Literal["create", "continue"] = "create"
    add_dependencies: SkipJsonSchema[tuple[Key, ...]] = ()


class NewWorkCall(SpawnCall):
    args: NewWork


@lru_cache(maxsize=16)
def _decision_schema(*, chat: bool, fast: bool, retry: bool, resolve: bool) -> type[ToolDecision]:
    """Advertise executable calls only. SQL revalidates the full persisted decision."""
    calls: Any = TodoCall | (SpawnCall if retry else NewWorkCall)
    if fast:
        calls = calls | FastCall
    if chat:
        calls = calls | ChatCall
    choice = Annotated[calls, Field(discriminator="name")]
    fields: dict[str, Any] = {"calls": (tuple[choice, ...], Field(default=(), max_length=2))}
    if not resolve:
        fields["resolved_question"] = (Annotated[None, SkipJsonSchema()], None)
    return create_model("ToolDecision", __base__=ToolDecision, **fields)


_RETRY_GUIDANCE = " Use retry_analysis once with one key from retryable_analysis_keys only. Correct reviewed gaps or attach newly accepted retrieval keys using add_dependencies."

TOOLS = {
    "chat": "Respond directly to conversation that needs no factual claims, citations, calculation or lookup.",
    "fast_retrieval": "Search the authorized knowledge base. Choose a focused query and hybrid, keyword "
    "or semantic matching. on_sufficient=finish delegates completion after review. observe returns feedback.",
    "todo_write": "Optional progress list. Writing it alone starts no work. Preserve already assigned steps. In a batch use "
    "assignment keys and declare dependencies in spawn_agents. Use blocked_by for standalone steps.",
    "spawn_agents": "Delegate work directly, no todo_write required. If todos exist use their exact unassigned keys. "
    "Create retrieval or analysis assignments with objectives and optional criteria. "
    "Independent tasks run concurrently. Assign retrieval tasks a shared group for joint evidence review "
    "or omit group for separate review. Use distinct criterion IDs. reuse_fast regrades the latest lookup. "
    "Only analysis can depend on retrieval keys. It can also work on current user inputs alone. "
    "Set calculation_required on tasks deriving numbers. Use continue with group_key, task_keys and "
    "criterion-specific gaps for additional retrieval. Reuse successful tasks by key.",
}
INSTRUCTIONS = (
    "You are the supervisor. Understand the current goal, history, available tools and remaining budget. "
    "Return one JSON decision. Use action=call with calls containing name and args. "
    "Use action=finish with mode, or action=clarify with question. Omit unrelated fields. "
    "Prefer the fewest calls that can satisfy the goal. For a progress list and delegation in one batch "
    "use identical keys and put dependencies only in the assignments. Do not write a separate list if "
    "delegation already describes the work. Resolve changed constraints using the available history. "
    "History, business context and observations guide planning, but cannot establish facts or grant access. "
    "Use knowledge tools for document claims. Choose searches and verifiable criteria without assuming answers. "
    "Decide whether to delegate, combine evidence, or plan another step after observing results. "
    "For a sequential search use verified findings to formulate the next objective. Address conflicts, "
    "scope, missing context and reviewer feedback before concluding. Never repeat a failed call unchanged. "
    "If arithmetic is needed declare requires_calculation. An analysis agent can inspect accepted inputs, "
    "choose operations and request the calculator. Never perform arithmetic in a final or direct response. "
    "Clarify unresolved user intent with one question. Finish full only when all requirements are supported, "
    "partial when progress is no longer possible, user_input only for a transformation of supplied text. "
    "Do not treat missing knowledge as a statement that no record exists."
)


def tool_fingerprint() -> str:
    return content_hash(
        {
            "schema": ToolDecision.model_json_schema(),
            "new_work": NewWorkCall.model_json_schema(),
            "visibility": "state-filtered-v1",
            "tools": TOOLS,
            "retry_guidance": _RETRY_GUIDANCE,
            "instructions": INSTRUCTIONS,
        }
    )


def _failed_on_current_inputs(data: dict[str, Any], task: dict[str, Any]) -> bool:
    if not (
        task["spec"]["agent_type"] == "analysis"
        and ((task["state"] == "failed" and task.get("failure_stage") == "analysis")
             or (task["state"] == "needs_input" and task.get("observations", {}).get("gaps")))
        and not task.get("accepted_ref")
    ):
        return False
    refs = {}
    for dep in task["spec"]["dependencies"]:
        source = data["tasks"][dep["task_key"]]
        if not source.get("accepted_ref") or source["acceptance"] not in (
            ("accepted", "partial") if dep["allow_partial"] else ("accepted",)
        ):
            return False
        if not set(dep["criterion_ids"]) <= set(source.get("supported_criteria", ())):
            return False
        refs[dep["task_key"]] = source["accepted_ref"]
    return task.get("dependency_results", {}) == refs


def _exhausted(task: dict[str, Any]) -> bool:
    budget, usage = task["spec"]["budget"], task["usage"]
    return (
        task["round_id"] >= min(2, budget["max_rounds"])
        or usage.get("model_calls", 0) >= budget["max_model_calls"]
        or budget["max_output_tokens"] - usage.get("output_tokens", 0) < 128
    )


def retryable_analysis(data: dict[str, Any], key: str) -> bool:
    """The same eligibility check runs at prompt construction and under the dispatch lock."""
    task = data["tasks"].get(key)
    return bool(task and _failed_on_current_inputs(data, task) and not _exhausted(task))


def analysis_retries_exhausted(data: dict[str, Any]) -> bool:
    """Conclude only when the remaining work is terminal failure on already accepted inputs."""
    tasks = data["tasks"]
    if any(step["key"] not in tasks for step in data.get("todos", ())):
        return False
    if any(group.get("acceptance") != "accepted" for group in data["groups"].values()):
        return False
    required_failure = False
    for task in tasks.values():
        if task["acceptance"] == "accepted":
            continue
        if task["state"] == "needs_input" or not _failed_on_current_inputs(data, task) or not _exhausted(task):
            return False
        required_failure |= task["spec"]["required_for_answer"]
    return required_failure


def todo_view(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Project progress from the current accepted results, including after re-binding."""
    steps = data.get("todos", [])
    states: dict[str, str] = {}
    by_key = {step["key"]: step for step in steps}

    def status(key: str) -> str:
        if key not in states:
            task = data["tasks"].get(key)
            if any(status(parent) != "completed" for parent in by_key[key]["blocked_by"]):
                state = "blocked"
            elif not task:
                state = "pending"
            elif task["acceptance"] == "accepted" and task.get("accepted_ref") and task["state"] == "completed":
                state = "completed"
            elif task["state"] in ("failed", "blocked") or task["acceptance"] in ("partial", "rejected"):
                state = "blocked"
            else:
                state = "in_progress"
            states[key] = state
        return states[key]

    return [dict(step, status=status(step["key"])) for step in steps]


async def choose(data: dict[str, Any], execution: Any) -> ToolDecision:
    """Project current approved excerpts and durable feedback, excluding private child histories."""
    tasks = {
        key: {
            "role": t["spec"]["agent_type"],
            "objective": t["spec"]["objective"],
            "state": t["state"],
            "acceptance": t["acceptance"],
            "criteria": t["spec"]["criteria"],
            "depends_on": [d["task_key"] for d in t["spec"]["dependencies"]],
            "calculation_required": t["spec"].get("calculation_required", False),
            "round": t["round_id"],
            "remaining_queries": t["spec"]["budget"]["max_queries"] - t["usage"].get("queries", 0),
            "findings": [f["statement"][:500] for f in t.get("observations", {}).get("findings", [])[:4]]
            if t["acceptance"] == "accepted" else [],
        }
        for key, t in data["tasks"].items()
    }
    groups = {
        key: {
            "members": [m["task_key"] for m in g["spec"]["members"]],
            "acceptance": g.get("acceptance", g["status"]),
        }
        for key, g in data["groups"].items()
    }
    feedback = []
    for item in data.get("feedback", [])[-6:]:
        grade = item.get("grade")
        if grade:
            feedback.append(
                {"group": item["group_key"], "decision": grade["decision"], "gaps": grade.get("gaps", [])[:4],
                 "coverage": [{"criterion": c["criterion_id"], "status": c["status"],
                               "reason": c.get("explanation", "")[:400]} for c in grade["coverage"][:8]]}
            )
        elif "assessment" in item:
            feedback.append(
                {
                    "task_key": item["task_key"],
                    "decision": item["assessment"]["decision"],
                    "gaps": item.get("gaps", [])[:4],
                }
            )
        else:
            feedback.append(item)
    retryable = [key for key in tasks if retryable_analysis(data, key)]
    tools = dict(TOOLS)
    previous = data["tool_calls"]
    if previous or tasks or data["requires_analysis"]:
        tools.pop("chat")
    if tasks or data.get("todos") or sum(c["name"] == "fast_retrieval" for c in previous) >= 2:
        tools.pop("fast_retrieval")
    schema = _decision_schema(chat="chat" in tools, fast="fast_retrieval" in tools,
                              retry=bool(retryable), resolve=bool(data.get("history") and not previous))
    if retryable:
        tools["spawn_agents"] += _RETRY_GUIDANCE
    decision = await execution.structured(
        "supervisor",
        {
            "instructions": INSTRUCTIONS,
            "tools": tools,
            "retryable_analysis_keys": retryable,
            "question": data["question"],
            "requires_analysis": data["requires_analysis"],
            "requires_calculation": data.get("requires_calculation", False),
            "business_context": business_view(data.get("business_context")),
            "accepted": {k: v.get("evidence", []) for k, v in data["accepted"].items()
                         if data["groups"][k].get("origin") != "fast_pipeline" or k == data.get("active_fast")},
            **(
                {"resolved_question": data["resolved_question"]}
                if data["resolved_question"] != data["question"]
                else {}
            ),
            "history": data.get("history", []),
            "tasks": tasks,
            "groups": groups,
            "todos": todo_view(data),
            "unassigned_steps": [step["key"] for step in data.get("todos", []) if step["key"] not in tasks],
            "observations": data["tool_calls"][-6:],
            "feedback": feedback,
            "remaining": {**{k: v["limit"] - v["used"] for k, v in data["budget"].items()},
                          "decisions": max(0, 8 - data["decision_count"]), "tasks": 24 - len(tasks)},
        },
        schema,
    )
    if decision.calls and isinstance(write := decision.calls[0], TodoCall):
        # Bind the worker's snapshot, never a guessed model revision or the live
        # revision at delivery. The coordinator checks both input_hash and this CAS.
        bound = write.args.model_copy(update={"expected_revision": data["todo_revision"]})
        calls = (write.model_copy(update={"args": bound}), *decision.calls[1:])
        return decision.model_copy(update={"calls": calls})
    return decision


def compile_plan(data: dict[str, Any], args: Spawn) -> DispatchPlan:
    """Materialize trusted contracts only after the main model has chosen to spawn."""
    if args.operation != "create":
        raise ValueError("only create defines new tasks")
    grouped: dict[str, list[Assignment]] = {}
    tasks = []
    for assignment in args.tasks:
        key, goal, role = assignment.key, assignment.objective, assignment.role
        if key.startswith("fast:") or (assignment.reuse_fast and role != "retrieval"):
            raise ValueError("invalid task key or fast source reuse")
        if assignment.group and (role != "retrieval" or assignment.group.startswith("fast:")):
            raise ValueError("only retrieval tasks may specify a new group")
        criteria = assignment.criteria or (Criterion(id=key, description=goal),)
        if role == "retrieval":
            grouped.setdefault(assignment.group or key, []).append(assignment)
        tasks.append(
            TaskSpec(
                key=key,
                agent_type=role,
                objective=goal,
                criteria=criteria,
                calculation_required=assignment.calculation_required,
                output=OutputContract(schema_name="retrieval.v1" if role == "retrieval" else "analysis.v1"),
                tools=ToolGuidance(
                    allowed=("retrieve",) if role == "retrieval" else ("read_evidence", "calculate"),
                    instructions="Use only approved sources and verified arithmetic. Preserve scope and units.",
                ),
                boundary=TaskBoundary(
                    in_scope=goal,
                    excluded_scope=("Unsupported assumptions",),
                    stop_conditions=("Criterion verified",),
                    escalate_when=("Insufficient inputs",),
                ),
                sources=SourceGuidance(
                    instructions="Verify source identity, version, applicable scope and units."
                ),
                dependencies=tuple(TaskDependency(task_key=k) for k in assignment.depends_on),
            )
        )
    specs = {task.key: task for task in tasks}
    groups = [
        RetrievalGroupSpec(
            key=key,
            objective=" / ".join(member.objective for member in members)[:4000],
            criteria=tuple(c for member in members for c in specs[member.key].criteria),
            members=tuple(GroupMember(task_key=member.key) for member in members),
            retained_fast_criteria=tuple(c.id for member in members if member.reuse_fast
                                         for c in specs[member.key].criteria),
        )
        for key, members in grouped.items()
    ]
    return DispatchPlan(tasks=tuple(tasks), groups=tuple(groups))
