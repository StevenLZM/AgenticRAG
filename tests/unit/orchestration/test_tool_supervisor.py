"""Exercise real SQL admission, workers, Inbox and answer projections with a scripted provider."""

import json
import re

import pytest
from sqlalchemy import select

from agentic_rag.orchestration import schema as tables
from agentic_rag.orchestration.coordinator import Coordinator
from agentic_rag.orchestration.evidence import EvidencePreparer
from agentic_rag.orchestration.execution import StageExecutor
from agentic_rag.orchestration.service import CoordinationService
from agentic_rag.orchestration.store_sql import lock_run, save_run
from agentic_rag.orchestration.supervisor_tools import ToolDecision, todo_view
from agentic_rag.orchestration.worker import AgentWorker
from agentic_rag.runtime.model_gateway import ModelResponse
from agentic_rag.runtime.model_stream import ModelStreamEvent
from tests.unit.orchestration.test_evidence import SNAPSHOT, Hydrator, ranked
from tests.unit.orchestration.test_full_path import Broker


def invoke(name, **args):
    return {"name": name, "args": args}


async def start(store, question, **kwargs):
    await store.cancel("run-1", "user-1")
    snapshot = SNAPSHOT.model_copy(
        update={
            "supervisor_review_timeout_seconds": 1.75,
            "graph_version": "supervisor-v2",
            "orchestration_version": "supervisor-v2",
            "answer_protocol_version": "answer-v3",
            "main_model_id": "main",
            "light_model_id": "flash",
        }
    )
    await store.initialize(run_id="v2", user_id="user-1", question=question, snapshot=snapshot, **kwargs)


class Provider:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.calls = []
        self.requests = {}
        self.inputs = []
        self.queries = []

    async def retrieve_candidates(self, request, scope, snapshot, **kwargs):
        self.queries.append(request.query)
        return ranked().model_copy(update={"query": request.query, "snapshot_id": snapshot.snapshot_id})

    async def complete_structured(self, call, schema):
        data = json.loads(call.messages[1]["content"])
        self.requests[schema.__name__] = call
        self.calls.append(
            (
                "AnalysisDraft"
                if any(c.__name__ == "AnalysisDraft" for c in schema.__mro__)
                else schema.__name__,
                call.requested_model,
            )
        )
        if schema.__name__ == "ToolDecision":
            self.inputs.append(data)
            value = next(self.steps)
        elif schema.__name__ == "BoundedQueryPlan":
            value = {"queries": [data["task"]["objective"]], "reason": "Find original values."}
        elif schema.__name__ == "CandidateSummary":
            value = {}
        elif schema.__name__ == "GradeResult":
            value = {
                "decision": "sufficient",
                "coverage": [
                    {"criterion_id": c["id"], "status": "supported", "evidence_refs": data["evidence_ids"]}
                    for c in data["criteria"]
                ],
            }
        elif schema.__name__ == "QualityResult":
            value = {"faithfulness": "passed"}
        elif any(c.__name__ == "AnalysisDraft" for c in schema.__mro__):
            from agentic_rag.orchestration.contracts import content_hash

            q = data["user_input"]["question"]
            value = {
                "calculations": [
                    {
                        "id": "total",
                        "operation": "sum",
                        "criterion_ids": [data["task"]["criteria"][0]["id"]],
                        "operands": [
                            {
                                "value": n,
                                "source_kind": "user_input",
                                "evidence_ref": "query",
                                "bundle_hash": content_hash({"question": q}),
                                "quote": q,
                                "unit": "number",
                                "entity": "user_input",
                                "period": "unspecified",
                            }
                            for n in (100, 120)
                        ],
                    }
                ]
            }
        elif schema.__name__ == "AnalysisAssessment":
            value = {"decision": "accepted", "supported_criteria": [data["task"]["criteria"][0]["id"]]}
        else:
            raise AssertionError(schema.__name__)
        return ModelResponse(
            value=schema.model_validate(value),
            requested_model=call.requested_model,
            actual_model=call.requested_model,
            input_tokens=10,
            output_tokens=20,
            attempts=1,
            latency_ms=1,
        )

    async def stream(self, call):
        self.calls.append(("Answer", call.requested_model))
        frozen = json.loads(call.messages[1]["content"])
        if frozen["evidence"]:
            text = "Revenue is 120 million. [cite:" + frozen["evidence"][0]["evidence_id"] + "]"
        else:
            text = "100 + 120 = 220"
        yield ModelStreamEvent(kind="delta", text=text)
        yield ModelStreamEvent(kind="completed", output_tokens=12)


async def drive(store, provider):
    broker = Broker()
    worker = AgentWorker(
        store,
        StageExecutor(store, provider, retrieval=provider, preparer=EvidencePreparer(Hydrator())),
        worker_id="w",
        role="all",
    )
    for n in range(26):
        await CoordinationService(store, broker, worker_id=str(n)).tick(public_runs=False)
        await worker.run_one()
        run = await store.read_run("v2")
        if run["status"] == "completed":
            return run["data"]
    pytest.fail(f"Did not finish {provider.calls} {run['data'].get('feedback')}")


async def test_pure_chat_one_main_call_no_router_retrieval_or_rewrite(store):
    await start(store, "你好")
    async with store.session_factory() as db:
        first = await db.scalar(select(tables.work_items.c.stage).where(tables.work_items.c.run_id == "v2"))
        assert first == "supervisor"
    provider = Provider({"calls": [invoke("chat", text="你好！")]})
    state = await drive(store, provider)
    assert provider.calls == [("ToolDecision", "main")]
    assert state["answer"]["text"] == "你好！" and not provider.queries
    assert state["answer"]["faithfulness"] == "not_applicable"
    assert not state["groups"] and not state["tasks"]


async def test_fact_delegates_finish_only_after_graded_fast_lookup(store):
    await start(store, "What was the revenue?")
    provider = Provider({"calls": [invoke("fast_retrieval", query="Annual revenue", on_sufficient="finish")]})
    state = await drive(store, provider)
    assert provider.calls == [
        ("ToolDecision", "main"),
        ("GradeResult", "flash"),
        ("Answer", "main"),
        ("QualityResult", "flash"),
    ]
    assert provider.requests["ToolDecision"].timeout_seconds > 1.75
    assert provider.requests["QualityResult"].timeout_seconds == 1.75
    assert provider.requests["GradeResult"].timeout_seconds == 1.75
    assert provider.queries == ["Annual revenue"]
    assert state["answer"]["faithfulness"] == "passed" and not state["tasks"]
    assert state["active_fast"] in state["accepted"]
    assert state["route"] == "fast"


async def test_todo_and_spawn_commit_together_verified_analysis_and_light_review(store):
    await start(store, "Calculate 100 + 120")
    provider = Provider(
        {
            "calls": [
                invoke("todo_write", expected_revision=0, steps=[{"key": "add", "title": "Sum the inputs"}]),
                invoke(
                    "spawn_agents", tasks=[{"key": "add", "role": "analysis", "objective": "Compute the sum"}]
                ),
            ]
        },
        {"action": "finish"},
    )
    state = await drive(store, provider)
    assert not provider.queries
    assert provider.requests["AnalysisAssessment"].timeout_seconds == 1.75
    assert state["tasks"]["add"]["acceptance"] == "accepted"
    assert provider.inputs[-1]["todos"][0]["status"] == "completed"
    assert provider.calls == [
        ("ToolDecision", "main"),
        ("AnalysisDraft", "main"),
        ("AnalysisAssessment", "flash"),
        ("ToolDecision", "main"),
        ("Answer", "main"),
        ("QualityResult", "flash"),
    ]


@pytest.mark.parametrize(
    "value",
    [
        {"calls": [invoke("chat", text="Hi"), invoke("fast_retrieval", query="hello")]},
        {
            "calls": [
                invoke(
                    "todo_write", expected_revision=0, steps=[{"key": "x", "title": "X", "status": "completed"}]
                )
            ]
        },
        {"calls": [invoke("spawn_agents", tasks=[{"key": "x", "role": "supervisor", "objective": "X"}])]},
        {"calls": [invoke("fast_retrieval", query="revenue", user_id="other")]},
        {"action": "finish", "calls": [invoke("chat", text="yes")]},
        {"action": "clarify", "question": ""},
    ],
)
def test_invalid_tool_calls_are_rejected_before_scheduling(value):
    with pytest.raises(ValueError):
        ToolDecision.model_validate(value)


async def test_multiple_fast_calls_have_independent_groups_and_no_fallback_to_chat(store):
    await start(store, "What was the revenue?")
    provider = Provider(
        {"calls": [invoke("fast_retrieval", query="Revenue")]},
        {"calls": [invoke("chat", text="no documents")]},
        {"calls": [invoke("fast_retrieval", query="Net revenue", on_sufficient="finish")]},
    )
    state = await drive(store, provider)
    assert len(state["groups"]) == 2
    assert len(state["accepted"]) == 2
    assert state["answer"]["faithfulness"] == "passed"
    assert provider.queries == ["Revenue", "Net revenue"]
    assert len(provider.inputs) == 3


async def test_timeouts_do_not_retry_an_entire_review_or_mark_it_verified(store):
    class SlowReview(Provider):
        async def complete_structured(self, call, schema):
            if schema.__name__ == "QualityResult":
                raise TimeoutError
            return await super().complete_structured(call, schema)

    await start(store, "What was the revenue?")
    provider = SlowReview({"calls": [invoke("fast_retrieval", query="annual revenue", on_sufficient="finish")]})
    state = await drive(store, provider)
    assert state["answer"]["faithfulness"] == "unavailable"
    assert state["termination_reason"] == "TimeoutError"
    assert provider.calls.count(("Answer", "main")) == 1


async def apply_choice(store, *calls, persisted=False):
    """Deliver one supervisor result twice, without running any scheduled agents."""
    (work,) = await store.list_ready("supervisor")
    claim = await store.claim(work["id"], "supervisor")
    if persisted:
        payload = {"input_hash": work["payload"]["input_hash"], "decision": {"calls": calls}}
    else:
        payload = await StageExecutor(store, Provider({"calls": calls}))(claim)
    result_id = await store.submit_result(claim, payload)
    for _ in range(2):
        await store.receive_result(result_id)
        await Coordinator(store).advance("v2")
    return (await store.read_run("v2"))["data"]


@pytest.mark.parametrize("blockers", [{}, {"blocked_by": []}, {"blocked_by": ["inbound", "stock"]}])
async def test_batch_projects_analysis_dependencies_to_todos_before_dispatch(store, blockers):
    await start(store, "Calculate the closing inventory")
    steps = [
        {"key": "stock", "title": "Check opening balance"},
        {"key": "inbound", "title": "Check purchases"},
        {"key": "balance", "title": "Calculate closing balance", **blockers},
    ]
    tasks = [
        {"key": "stock", "role": "retrieval", "objective": "Find the opening balance"},
        {"key": "inbound", "role": "retrieval", "objective": "Find purchases"},
        {"key": "balance", "role": "analysis", "objective": "Sum", "depends_on": ["stock", "inbound"]},
    ]
    state = await apply_choice(
        store, invoke("todo_write", expected_revision=0, steps=steps), invoke("spawn_agents", tasks=tasks)
    )
    assert state["todo_revision"] == 1 and len(state["tool_calls"]) == 2
    assert not await store.list_ready("supervisor")
    assert len(await store.list_ready("retrieval")) == 2 and not await store.list_ready("analysis")
    assert state["tasks"]["balance"]["state"] == "waiting_dependencies"
    assert set(state["todos"][2]["blocked_by"]) == {"stock", "inbound"}
    assert todo_view(state)[2]["status"] == "blocked"


@pytest.mark.parametrize("legacy", [{}, {"expected_revision": 1}])
async def test_model_cannot_choose_the_revision_of_a_batched_write(store, legacy):
    await start(store, "What does the expense policy say about exceptions?")
    provider = Provider(
        {
            "calls": [
                invoke("todo_write", steps=[{"key": "policy", "title": "Read the policy"}], **legacy),
                invoke("spawn_agents", tasks=[{"key": "policy", "role": "retrieval", "objective": "Policy"}]),
            ]
        },
        {"action": "finish"},
    )
    state = await drive(store, provider)
    assert state["todo_revision"] == 1 and state["tool_calls"][0]["revision"] == 1
    assert len(provider.inputs) == 2 and len(provider.queries) == 1
    assert "expected_revision" not in json.dumps(ToolDecision.model_json_schema())
    assert "todo_revision" not in provider.inputs[0]
    assert not any("decision_rejected" in f for f in state["feedback"])


async def test_older_snapshot_cannot_overwrite_a_newer_plan_or_launch_its_tasks(store):
    await start(store, "Find the policy")
    await apply_choice(store, invoke("todo_write", steps=[{"key": "policy", "title": "Find policy"}]))
    (work,) = await store.list_ready("supervisor")
    claim = await store.claim(work["id"], "supervisor")
    calls = [
        invoke("todo_write", steps=[{"key": "old", "title": "Old scope"}]),
        invoke("spawn_agents", tasks=[{"key": "old", "role": "retrieval", "objective": "Old scope"}]),
    ]
    payload = await StageExecutor(store, Provider({"calls": calls}))(claim)
    assert payload["decision"]["calls"][0]["args"]["expected_revision"] == 1
    result_id = await store.submit_result(claim, payload)
    async with store.session_factory.begin() as db:
        run = await lock_run(db, "v2")
        run["data"]["todo_revision"] += 1
        run["data"]["todos"][0]["title"] = "Updated scope"
        await save_run(db, run)
    await store.receive_result(result_id)
    await Coordinator(store).advance("v2")
    state = (await store.read_run("v2"))["data"]
    assert state["todo_revision"] == 2 and state["todos"][0]["title"] == "Updated scope"
    assert not state["tasks"] and len(state["tool_calls"]) == 1
    assert not await store.list_ready("retrieval")
    assert not state.get("feedback")  # Discarded by the input hash before dispatch.


@pytest.mark.parametrize("batched", [True, False])
async def test_conflicting_task_dependencies_cannot_supersede_planned_blockers(store, batched):
    await start(store, "Compute the balance")
    steps = [
        {"key": "stock", "title": "Check balance"},
        {"key": "cost", "title": "Check cost"},
        {"key": "sum", "title": "Sum", "blocked_by": ["stock"]},
    ]
    write = invoke("todo_write", steps=steps)
    spawn = invoke(
        "spawn_agents",
        tasks=[
            {"key": "stock", "role": "retrieval", "objective": "Balance"},
            {"key": "cost", "role": "retrieval", "objective": "Cost"},
            {"key": "sum", "role": "analysis", "objective": "Sum", "depends_on": ["cost"]},
        ],
    )
    if batched:
        state = await apply_choice(store, write, spawn)
        assert state["todo_revision"] == 0 and not state["tool_calls"] and not state["todos"]
    else:
        initial = await apply_choice(store, write)
        state = await apply_choice(store, spawn)
        assert state["todo_revision"] == 1 and state["todos"] == initial["todos"]
        assert len(state["tool_calls"]) == 1
    assert state["feedback"][-1]["decision_rejected"] == "ValueError"
    assert not state["tasks"] and not await store.list_ready("retrieval")


async def test_rejected_batch_rolls_back_its_plan_and_allows_correct_retry(store):
    await start(store, "Calculate 100 + 120")
    write = invoke("todo_write", expected_revision=0, steps=[{"key": "sum", "title": "Sum the inputs"}])
    task = {"key": "sum", "role": "analysis", "objective": "Compute sum"}
    provider = Provider(
        {"calls": [write, invoke("spawn_agents", tasks=[dict(task, depends_on=["missing"])])]},
        {"calls": [write, invoke("spawn_agents", tasks=[task])]},
        {"action": "finish"},
    )
    state = await drive(store, provider)
    assert provider.inputs[1]["todos"] == []
    assert provider.inputs[1]["tasks"] == {} and provider.inputs[1]["observations"] == []
    assert state["todo_revision"] == 1 and len(state["tool_calls"]) == 2
    assert len({c["call_id"] for c in state["tool_calls"]}) == 2


async def test_same_input_analysis_retry_is_bounded_and_keeps_original_key(store):
    class BrokenOnce(Provider):
        failed = False

        async def complete_structured(self, call, schema):
            if schema.__name__ == "BoundedAnalysisDraft" and not self.failed:
                self.failed = True
                raise ValueError("bad structure")
            return await super().complete_structured(call, schema)

    await start(store, "Calculate 100 + 120")
    provider = BrokenOnce(
        {"calls": [invoke("spawn_agents", tasks=[{"key": "sum", "role": "analysis", "objective": "Sum"}])]},
        {"calls": [invoke("spawn_agents", operation="retry_analysis", task_keys=["sum"])]},
        {"action": "finish"},
    )
    state = await drive(store, provider)
    assert set(state["tasks"]) == {"sum"}
    assert state["tasks"]["sum"]["round_id"] == 2
    assert state["tasks"]["sum"]["acceptance"] == "accepted"
    assert state["tasks"]["sum"]["usage"]["model_calls"] >= 3


async def test_fast_rejected_on_unsupported_grade_and_can_be_reused_by_spawn(store):
    class NeedsMore(Provider):
        graded = 0

        async def complete_structured(self, call, schema):
            reply = await super().complete_structured(call, schema)
            if schema.__name__ == "GradeResult":
                self.graded += 1
                if self.graded == 1:
                    return reply.model_copy(
                        update={
                            "value": schema.model_validate(
                                {
                                    "decision": "insufficient",
                                    "coverage": [{"criterion_id": "answer", "status": "unsupported"}],
                                    "gaps": [{"criterion_id": "answer", "description": "Need annual data"}],
                                }
                            )
                        }
                    )
            return reply

    await start(store, "What was the revenue?")
    provider = NeedsMore(
        {"calls": [invoke("fast_retrieval", query="revenue", on_sufficient="finish")]},
        {
            "calls": [
                invoke(
                    "spawn_agents",
                    tasks=[
                        {
                            "key": "annual",
                            "role": "retrieval",
                            "objective": "Annual revenue",
                            "reuse_fast": True,
                        }
                    ],
                )
            ]
        },
        {"action": "finish"},
    )
    state = await drive(store, provider)
    assert provider.inputs[1]["feedback"][-1]["decision"] == "insufficient"
    assert state["route"] == "research" and state["tasks"]["annual"]["acceptance"] == "accepted"
    snapshot = await store.read_snapshot(state["groups"]["annual"]["snapshot_id"])
    assert {m["task_key"] for m in snapshot["members"]} == {state["active_fast"], "annual"}
    assert provider.queries == ["revenue", "Annual revenue"]


async def test_numerical_claim_cannot_escape_to_chat_and_loop_stops(store):
    await start(store, "你好，帮我查一下甲公司 2024 年年报营业收入")
    bad = {"calls": [invoke("chat", text="收入 788 万。")]}
    provider = Provider(bad, bad)
    state = await drive(store, provider)
    assert len(provider.inputs) == 2
    assert not state["tool_calls"]
    assert state["answer"]["input"]["mode"] == "partial"
    assert state["answer"]["text"] != "收入 788 万。"


async def test_year_followup_rebinds_question_and_never_reuses_last_period(store):
    history = (
        {"role": "user", "content": "甲公司 2024 年年报披露的营业收入是多少？"},
        {"role": "assistant", "content": "去年 999 万元。"},
    )
    await start(store, "那 2023 年呢？", history=history)
    goal = "甲公司 2023 年年报披露的营业收入是多少？"
    provider = Provider({"resolved_question": goal, "calls": [invoke("fast_retrieval", query=goal, on_sufficient="finish")]})
    state = await drive(store, provider)
    assert provider.queries == ["甲公司 2023 年年报披露的营业收入是多少？"]
    assert "2023" in state["answer"]["input"]["question"]
    assert state["answer"]["input"]["question"] == "那 2023 年呢？"
    assert state["answer"]["input"]["resolved_question"] == goal
    assert provider.inputs[0]["history"] == list(history)
    # Random result IDs and bundle hashes can contain the same three digits.
    for payload in (state["answer"]["input"], json.loads(provider.requests["GradeResult"].messages[1]["content"])):
        assert "history" not in payload
        assert not re.search(r"(?<![a-zA-Z0-9])999(?![a-zA-Z0-9])", json.dumps(payload, ensure_ascii=False))


async def test_arithmetic_obligation_denies_fast_finish_and_chat_shortcuts(store):
    await start(store, "甲公司 2024 年与乙公司 2023 年的营业收入相差多少？")
    provider = Provider(
        {
            "requires_calculation": True,
            "calls": [
                invoke("fast_retrieval", query="甲公司 2024 年与乙公司 2023 年营业收入", on_sufficient="finish")
            ]
        },
        {"action": "finish"},
        {"action": "finish", "mode": "partial"},
    )
    state = await drive(store, provider)
    assert state["requires_analysis"]
    assert len(provider.inputs) == 3
    assert state["answer"]["input"]["mode"] == "partial"
    assert state["answer"]["faithfulness"] != "passed"


async def test_stale_and_cyclic_todo_writes_do_not_mutate_plan(store):
    await start(store, "What was the revenue?")
    cycle = [{"key": "x", "title": "X", "blocked_by": ["y"]}, {"key": "y", "title": "Y", "blocked_by": ["x"]}]
    await apply_choice(store, invoke("todo_write", steps=cycle, expected_revision=0))
    rejected = await apply_choice(
        store, invoke("todo_write", expected_revision=1, steps=[{"key": "x", "title": "X"}]), persisted=True
    )
    assert [f["reason"] for f in rejected["feedback"]] == ["dependency cycle", "stale todo revision"]
    provider = Provider({"calls": [invoke("fast_retrieval", query="revenue", on_sufficient="finish")]})
    state = await drive(store, provider)
    assert state["todo_revision"] == 0 and state["todos"] == []
    assert len(state["tool_calls"]) == 1


async def test_replaying_unreceived_results_never_creates_second_work_or_second_answer(store):
    await start(store, "What was the revenue?")
    provider = Provider({"calls": [invoke("fast_retrieval", query="revenue", on_sufficient="finish")]})
    worker = AgentWorker(
        store,
        StageExecutor(store, provider, retrieval=provider, preparer=EvidencePreparer(Hydrator())),
        worker_id="w",
        role="all",
    )
    for stage in ("supervisor", "fast_retrieval", "prepare", "grade"):
        assert await worker.run_one()
        async with store.session_factory() as db:
            result_id = await db.scalar(
                select(tables.results.c.id).where(
                    tables.results.c.run_id == "v2", tables.results.c.stage == stage
                )
            )
        assert result_id
        await Coordinator(store).advance("v2")
        assert not await store.list_ready("supervisor")
        await store.receive_result(result_id)
        await store.receive_result(result_id)
        await Coordinator(store).advance("v2")
        await Coordinator(store).advance("v2")
    state = await drive(store, provider)
    assert len(state["tool_calls"]) == 1 and len(provider.inputs) == 1
    assert len(provider.queries) == 1 and provider.calls.count(("Answer", "main")) == 1


async def test_fast_grader_timeout_exits_without_unsupported_generation_or_grade_retry(store):
    class TimeoutProvider(Provider):
        attempts = 0

        async def complete_structured(self, call, schema):
            if schema.__name__ == "GradeResult":
                self.attempts += 1
                raise TimeoutError
            return await super().complete_structured(call, schema)

    await start(store, "年报的营业收入是多少？")
    provider = TimeoutProvider(
        {"calls": [invoke("fast_retrieval", query="年报营业收入", on_sufficient="finish")]},
        {"action": "finish", "mode": "partial"},
    )
    state = await drive(store, provider)
    assert provider.attempts == 1
    assert provider.calls == [("ToolDecision", "main")] * 2
    assert state["answer"]["faithfulness"] == "unavailable"
    assert "审核" in state["answer"]["text"]
    assert not state["answer"]["input"]["evidence"]


async def test_second_fast_failure_does_not_revive_old_acceptance(store):
    class BrokenSecond(Provider):
        async def retrieve_candidates(self, request, scope, snapshot, **kwargs):
            if self.queries:
                raise ValueError("second search failed")
            return await super().retrieve_candidates(request, scope, snapshot, **kwargs)

    await start(store, "What was the revenue?")
    provider = BrokenSecond(
        {"calls": [invoke("fast_retrieval", query="revenue")]},
        {"calls": [invoke("fast_retrieval", query="net revenue", on_sufficient="finish")]},
        {"action": "finish", "mode": "partial"},
    )
    state = await drive(store, provider)
    assert len(state["accepted"]) == 1
    assert not state["answer"]["input"]["evidence"] and not state["answer"]["input"]["assessments"]
    assert state["answer"]["faithfulness"] == "unavailable"


async def test_batched_analysis_after_accepted_lookup_can_retry_with_same_dependencies(store):
    class BadAnalysis(Provider):
        attempts = 0

        async def complete_structured(self, call, schema):
            if schema.__name__ == "BoundedAnalysisDraft":
                self.attempts += 1
                raise ValueError("invalid result")
            return await super().complete_structured(call, schema)

    await start(store, "Analyze annual revenue")
    retry = {"calls": [invoke("spawn_agents", operation="retry_analysis", task_keys=["evaluate"])]}
    provider = BadAnalysis(
        {
            "calls": [
                invoke(
                    "spawn_agents",
                    tasks=[{"key": "annual", "role": "retrieval", "objective": "Annual revenue"}],
                )
            ]
        },
        {
            "calls": [
                invoke(
                    "spawn_agents",
                    tasks=[
                        {
                            "key": "evaluate",
                            "role": "analysis",
                            "objective": "Analyze",
                            "depends_on": ["annual"],
                        }
                    ],
                )
            ]
        },
        retry,
        retry,
        {"action": "finish", "mode": "partial"},
    )
    state = await drive(store, provider)
    assert provider.attempts == 2
    task = state["tasks"]["evaluate"]
    assert task["dependency_results"] == {"annual": state["tasks"]["annual"]["accepted_ref"]}
    assert task["round_id"] == 2
    assert state["answer"]["faithfulness"] != "passed"


@pytest.mark.parametrize("cite_both", [False, True])
async def test_independent_retrieval_groups_need_their_own_citations_even_for_equal_text(store, cite_both):
    class Compare(Provider):
        async def retrieve_candidates(self, request, scope, snapshot, **kwargs):
            self.queries.append(request.query)
            parent = "p1" if "甲" in request.query else "p2"
            return ranked(parent).model_copy(
                update={"query": request.query, "snapshot_id": snapshot.snapshot_id}
            )

        async def stream(self, call):
            self.calls.append(("Answer", call.requested_model))
            frozen = json.loads(call.messages[1]["content"])
            ids = [e["evidence_id"] for e in frozen["evidence"]]
            cites = "".join(f"[cite:{ref}]" for ref in ids[: 2 if cite_both else 1])
            yield ModelStreamEvent(kind="delta", text="Both are 120 million. " + cites)
            yield ModelStreamEvent(kind="completed", output_tokens=14)

    await start(store, "比较甲公司和乙公司 2024 年年报的营业收入")
    steps = [{"key": "a", "title": "甲公司 2024 年营业收入"}, {"key": "b", "title": "乙公司 2024 年营业收入"}]
    tasks = [{"key": s["key"], "role": "retrieval", "objective": s["title"]} for s in steps]
    provider = Compare(
        {
            "calls": [
                invoke("todo_write", expected_revision=0, steps=steps),
                invoke("spawn_agents", tasks=tasks),
            ]
        },
        {"action": "finish"},
    )
    state = await drive(store, provider)
    assert len(state["answer"]["input"]["evidence"]) == 2
    assert state["answer"]["faithfulness"] == ("passed" if cite_both else "failed")
    assert all(t["status"] == "completed" for t in provider.inputs[-1]["todos"])
