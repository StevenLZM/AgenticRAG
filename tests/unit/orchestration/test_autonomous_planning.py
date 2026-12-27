"""Exercise decisions at the SQL boundary. The provider supplies semantics, not server state."""
import json

import pytest

from agentic_rag.orchestration import streaming
from agentic_rag.orchestration.contracts import GradeResult
from agentic_rag.orchestration.supervisor_tools import ToolDecision
from agentic_rag.runtime.model_stream import ModelStreamEvent
from tests.unit.orchestration.test_tool_supervisor import Provider, drive, invoke, start


@pytest.mark.parametrize("question", [
    "甲公司2026年相较2024年的差旅费用增加多少元？",
    "请计算 100 + 120", "《计算方法》一章如何界定测点？", "新滤片够撑几轮？",
])
async def test_no_question_can_preselect_work_or_force_a_tool(store, question):
    await start(store, question)
    initial = (await store.read_run("v2"))["data"]
    assert not initial["requires_analysis"] and not initial["tasks"]
    provider = Provider({"action": "clarify", "question": "请确认使用哪一版规范？"})
    state = await drive(store, provider)
    assert state["answer"]["input"]["mode"] == "clarification"
    assert "calculation_template" not in provider.inputs[0]
    assert not state["groups"] and not provider.queries


def test_template_command_cannot_create_a_plan():
    with pytest.raises(ValueError):
        ToolDecision.model_validate({"calls": [invoke("spawn_agents", operation="calculation")]})


async def test_accepted_observations_inform_new_work_without_exposing_child_sessions(store):
    await start(store, "请核对原始观测，再按记录中的规则处理。")
    provider = Provider(
        {"calls": [invoke("spawn_agents", tasks=[{"key": "a", "role": "retrieval", "objective": "Observations"}])]},
        {"action": "clarify", "question": "请选择需要使用的记录版本？"},
    )
    state = await drive(store, provider)
    observed = provider.inputs[-1]
    assert "Revenue is 120 million." in str(observed["accepted"])
    assert observed["tasks"]["a"]["depends_on"] == []
    assert "context_ref" not in str(observed) and "result_refs" not in str(observed)
    assert state["answer"]["input"]["mode"] == "clarification"


async def test_grade_promotes_unanticipated_calculation_and_blocks_early_publication(store):
    class Grader(Provider):
        async def complete_structured(self, call, schema):
            response = await super().complete_structured(call, schema)
            if issubclass(schema, GradeResult):
                value = schema.model_validate({**response.value.model_dump(), "requires_calculation": True})
                return response.model_copy(update={"value": value})
            return response

    await start(store, "按记录，这些水够撑到周末吗？")
    provider = Grader(
        {"calls": [invoke("fast_retrieval", query="用水记录", on_sufficient="finish")]},
        {"action": "finish", "mode": "partial"},
    )
    state = await drive(store, provider)
    assert provider.inputs[-1]["requires_calculation"]
    assert state["answer"]["faithfulness"] == "unavailable"
    assert not any(stage == "Answer" for stage, _ in provider.calls)


@pytest.mark.parametrize("mode", ["full", "user_input"])
async def test_model_cannot_publish_new_numbers_even_when_planning_misses_calculation(store, mode):
    class Invented(Provider):
        async def stream(self, call):
            evidence = json.loads(call.messages[1]["content"])["evidence"]
            citations = "".join("[cite:" + e["evidence_id"] + "]" for e in evidence)
            for fragment in ("结果为 7", "31.2" + citations):
                yield ModelStreamEvent(kind="delta", text=fragment)
            yield ModelStreamEvent(kind="completed", output_tokens=12)

    await start(store, "整理以下文字：这款样品待复核。")
    decision = ({"action": "finish", "mode": mode} if mode == "user_input" else
                {"calls": [invoke("fast_retrieval", query="样品", on_sufficient="finish")]})
    state = await drive(store, Invented(decision))
    emitted = await streaming.read_chunks(store, "v2", "user-1", 1, 0)
    assert "731" not in state["answer"]["text"]
    assert "结果为 7" not in str(emitted)
    assert state["answer"]["faithfulness"] != "passed"


async def test_model_can_set_an_analysis_obligation_after_lookup_and_pin_dependencies(store):
    await start(store, "请按说明处理 100 和 120。")
    provider = Provider(
        {"calls": [invoke("spawn_agents", tasks=[{"key": "doc", "role": "retrieval", "objective": "说明"}])]},
        {"calls": [invoke("spawn_agents", tasks=[{"key": "result", "role": "analysis", "objective": "Compute",
                                                   "depends_on": ["doc"], "calculation_required": True}])]},
        {"action": "finish"},
    )
    state = await drive(store, provider)
    assert state["tasks"]["result"]["acceptance"] == "accepted"
    assert provider.inputs[-1]["tasks"]["result"]["depends_on"] == ["doc"]
    assert provider.inputs[-1]["requires_analysis"] and provider.inputs[-1]["requires_calculation"]
    assert state["answer"]["input"]["analyses"][0]["result"]["calculations"][0]["value"] == 220


async def test_reviewer_feedback_can_repair_calculation_without_resetting_budget(store):
    class Correction(Provider):
        rejected = False

        async def complete_structured(self, call, schema):
            data = json.loads(call.messages[1]["content"])
            response = await super().complete_structured(call, schema)
            if schema.__name__ == "AnalysisAssessment" and not self.rejected:
                self.rejected = True
                review = schema.model_validate({"decision": "needs_input", "gaps": [
                    {"criterion_id": "cost", "description": "Recheck measurement units"}]})
                return response.model_copy(update={"value": review})
            if schema.__name__ == "BoundedAnalysisDraft" and self.rejected:
                assert data["context"]["review_gaps"][0]["description"] == "Recheck measurement units"
            return response

    await start(store, "100 和 120 合起来呢？")
    provider = Correction(
        {"calls": [invoke("spawn_agents", tasks=[{"key": "cost", "objective": "合并读数", "role": "analysis",
                                                   "calculation_required": True}])]},
        {"calls": [invoke("spawn_agents", operation="retry_analysis", task_keys=["cost"])]},
        {"action": "finish"},
    )
    state = await drive(store, provider)
    assert state["answer"]["faithfulness"] == "passed"
    assert state["tasks"]["cost"]["usage"]["model_calls"] == 4
    assert state["tasks"]["cost"]["round_id"] == 2


async def test_model_selected_joint_grading_preserves_separate_criteria(store):
    await start(store, "比较两个实验室的结果。")
    provider = Provider({"calls": [invoke("spawn_agents", tasks=[
        {"role": "retrieval", "key": k, "group": "paired", "objective": title,
         "criteria": [{"id": k + "-measure", "description": title}]}
        for k, title in [("a", "白天观测"), ("b", "夜间观测")]])]}, {"action": "finish"})
    state = await drive(store, provider)
    assert set(state["accepted"]["paired"]["supported_criteria"]) == {"a-measure", "b-measure"}
    assert state["answer"]["faithfulness"] == "passed"
    assert len(state["answer"]["input"]["evidence"]) == 1


async def test_obsolete_queued_decision_cannot_resurrect_a_template(store):
    from tests.unit.orchestration.test_tool_supervisor import apply_choice

    await start(store, "新问题")
    state = await apply_choice(store, invoke("spawn_agents", operation="calculation"), persisted=True)
    assert not state["tasks"] and not state["tool_calls"]
    assert state["feedback"][-1]["decision_rejected"]
    assert await store.list_ready("supervisor")


async def test_replan_can_add_newly_discovered_source_to_existing_obligation(store):
    class MissingRule(Provider):
        async def complete_structured(self, call, schema):
            data = json.loads(call.messages[1]["content"])
            response = await super().complete_structured(call, schema)
            if schema.__name__ == "AnalysisAssessment" and not data["evidence"]:
                return response.model_copy(update={"value": schema.model_validate({
                    "decision": "needs_input", "gaps": [{"criterion_id": "cost", "description": "Missing rule"}],
                })})
            return response

    await start(store, "按手册处理 100 和 120。")
    provider = MissingRule(
        {"calls": [invoke("spawn_agents", tasks=[{"key": "cost", "role": "analysis", "objective": "检查结果",
                                                   "calculation_required": True}])]},
        {"calls": [invoke("spawn_agents", tasks=[{"key": "rule", "role": "retrieval", "objective": "查手册"}])]},
        {"calls": [invoke("spawn_agents", operation="retry_analysis", task_keys=["cost"], add_dependencies=["rule"])]},
        {"action": "finish"},
    )
    state = await drive(store, provider)
    task = state["tasks"]["cost"]
    assert task["dependency_results"] == {"rule": state["tasks"]["rule"]["accepted_ref"]}
    assert task["input_version"] == 2 and task["usage"]["model_calls"] == 4
    assert task["spec"]["calculation_required"] and state["answer"]["input"]["mode"] == "full"


@pytest.mark.parametrize("role", ["user", "assistant"])
async def test_resolved_reference_only_uses_prior_user_scope(store, role):
    from agentic_rag.retrieval.query_compiler import QueryCompiler
    from agentic_rag.orchestration.coordinator import Coordinator

    store.query_compiler = QueryCompiler()
    goal = "星河公司明年标准"
    await start(store, "那明年呢？", history=({"role": role, "content": "星河公司标准"},))
    (work,) = await store.list_ready("supervisor")
    claim = await store.claim(work["id"], "supervisor")
    payload = {"input_hash": work["payload"]["input_hash"], "decision": {
        "resolved_question": goal, "calls": [invoke("fast_retrieval", query=goal)],
    }}
    result = await store.submit_result(claim, payload)
    await store.receive_result(result)
    await Coordinator(store).advance("v2")
    state = (await store.read_run("v2"))["data"]
    refs = state["business_context"]["confirmed_reference"]
    assert [r["value"] for r in refs] == (["星河公司"] if role == "user" else [])
    assert state["business_context"]["source_question"] == "那明年呢？"


async def test_no_retrieved_prose_in_unattributed_clarification(store):
    await start(store, "请核对原文。")
    provider = Provider(
        {"calls": [invoke("fast_retrieval", query="收入")]},
        {"action": "clarify", "question": "原文中 Revenue is confidential 这一句指什么？"},
    )
    state = await drive(store, provider)
    chunks = await streaming.read_chunks(store, "v2", "user-1", 1, 0)
    assert state["accepted"] and state["answer"]["input"]["mode"] == "clarification"
    assert state["answer"]["text"].endswith("？")
    assert "confidential" not in str(chunks) + str(state["answer"]["input"])


async def test_same_contract_with_new_keys_cannot_spend_twice_in_one_batch(store):
    from tests.unit.orchestration.test_tool_supervisor import apply_choice

    await start(store, "请核对原文。")
    state = await apply_choice(store, invoke("spawn_agents", tasks=[
        {"key": key, "role": "retrieval", "objective": "Check readings"} for key in ("a", "b")
    ]))
    assert not state["tasks"] and state["budget"]["assessments"]["used"] == 0
    assert state["feedback"][-1]["decision_rejected"]


async def test_unsupported_optional_criteria_never_unlock_an_analysis(store):
    class Unsupported(Provider):
        async def complete_structured(self, call, schema):
            result = await super().complete_structured(call, schema)
            if issubclass(schema, GradeResult):
                result = result.model_copy(update={"value": schema.model_validate({
                    **result.value.model_dump(), "decision": "insufficient",
                    "coverage": [{"criterion_id": "observation", "status": "unsupported"}],
                })})
            return result

    await start(store, "请核对原文。")
    provider = Unsupported({"calls": [invoke("spawn_agents", tasks=[
        {"key": "doc", "role": "retrieval", "objective": "Read observations",
         "criteria": [{"id": "observation", "description": "Original readings", "required": False}]},
        {"key": "report", "role": "analysis", "objective": "Review readings", "depends_on": ["doc"]},
    ])]}, {"action": "finish", "mode": "partial"})
    state = await drive(store, provider)
    assert state["tasks"]["doc"]["acceptance"] == "rejected"
    assert not state["tasks"]["doc"]["accepted_ref"]
    assert not any(name == "AnalysisDraft" for name, _ in provider.calls)


async def test_planned_work_only_exposes_legal_tools_and_reference_options(store):
    await start(store, "Check the report")
    class Capture(Provider):
        async def complete_structured(self, call, schema):
            if schema.__name__ == "ToolDecision":
                self.visible = schema.model_json_schema()
            return await super().complete_structured(call, schema)

    provider = Capture(
        {"calls": [invoke("todo_write", steps=[{"key": "source", "title": "Read report"}])]},
        {"action": "clarify", "question": "Which source?"},
    )
    await drive(store, provider)
    assert "fast_retrieval" in provider.inputs[0]["tools"]
    assert set(provider.inputs[1]["tools"]) == {"spawn_agents", "todo_write"}
    assert "source" in provider.inputs[1]["unassigned_steps"]
    assert "fast_retrieval" not in json.dumps(provider.visible)
    assert "resolved_question" not in provider.visible["properties"]


async def test_server_binds_unique_sources_without_trusting_a_model_digest():
    from agentic_rag.orchestration.agents import analysis_schema
    from agentic_rag.orchestration.contracts import content_hash
    from tests.unit.orchestration.test_agents import inputs

    source, ref = await inputs()
    question = "另加 5 million"
    schema = analysis_schema(2, question=question, inputs=[source])
    raw = {"calculations": [{"id": "result", "criterion_ids": ["total"], "operation": "sum", "operands": [
        {"value": 100, "evidence_ref": ref, "quote": source.bundle.packed.items[0].content,
         "unit": "million", "entity": "ACME", "period": "2024"},
        {"value": 5, "source_kind": "user_input", "evidence_ref": "query", "quote": question,
         "unit": "million", "entity": "user_input", "period": "unspecified"},
    ]}]}
    verified = schema.model_validate(raw).calculations[0]
    assert [o.bundle_hash for o in verified.operands] == [source.grade.bundle_hash, content_hash({"question": question})]
    assert "bundle_hash" not in raw["calculations"][0]["operands"][0]
    raw["calculations"][0]["operands"][0]["bundle_hash"] = "wrong"
    with pytest.raises(ValueError, match="operand"):
        schema.model_validate(raw)


async def test_conflicting_bundle_ids_never_let_server_pick_first_match():
    from agentic_rag.orchestration.agents import analysis_schema
    from tests.unit.orchestration.test_agents import inputs

    source, ref = await inputs()
    replacement = source.bundle.model_copy(update={"uncovered_criteria": ("other",)})
    other = source.model_copy(update={"bundle": replacement, "grade": source.grade.model_copy(
        update={"bundle_hash": replacement.bundle_hash})})
    assert source.grade.bundle_hash != other.grade.bundle_hash
    schema = analysis_schema(2, inputs=[source, other])
    operand = {"value": 100, "evidence_ref": ref, "quote": source.bundle.packed.items[0].content,
               "unit": "million", "entity": "ACME", "period": "2024"}
    raw = {"calculations": [{"id": "result", "criterion_ids": ["total"], "operation": "sum", "operands": [operand]}]}
    with pytest.raises(ValueError, match="bundle_hash"):
        schema.model_validate(raw)
    operand["bundle_hash"] = other.grade.bundle_hash
    assert schema.model_validate(raw).calculations[0].operands[0].bundle_hash == other.grade.bundle_hash
