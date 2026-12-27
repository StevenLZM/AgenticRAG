"""Two-period deltas should not require speculative model decisions or weaken review."""
import json

import pytest

from agentic_rag.orchestration.agents import RetrievalAgent
from agentic_rag.orchestration.supervisor import Supervisor
from agentic_rag.orchestration.validation import validate_dispatch
from tests.unit.orchestration.test_agents import Execution, Retrieval

QUESTION = "远航公司2025年相较2024年的培训补贴增加多少元？列出两年的标准。"


def state():
    return {"question": QUESTION, "requires_analysis": True, "tasks": {}, "groups": {}, "budget": {}, "accepted": {}}


async def test_both_periods_required_before_analysis_and_answer():
    execution = Execution()
    execution.question = QUESTION
    supervisor = Supervisor()
    route = await supervisor.route(QUESTION, execution)
    assert route.requires_calculation and not route.fast
    data = state()
    plan = (await supervisor.decide(data, [], execution)).plan
    validate_dispatch(plan)
    lookup, delta = plan.tasks
    assert len(lookup.criteria) == 2 and all(c.required for c in lookup.criteria)
    assert delta.dependencies[0].task_key == lookup.key
    assert set(delta.dependencies[0].criterion_ids) == {c.id for c in lookup.criteria}
    assert not delta.dependencies[0].allow_partial
    assert set(delta.tools.allowed) == {"read_evidence", "calculate"}
    result = await RetrievalAgent(Retrieval()).execute(lookup, {}, execution)
    assert result.queries == (QUESTION,)
    assert not execution.calls and execution.debits == [("queries", 1)]
    # Re-enter the normal planner for supplements, even for this same lookup.
    execution.responses.extend([{"queries": ["补贴细则"], "reason": "gap"}, {}])
    await RetrievalAgent(Retrieval()).execute(lookup, result.context, execution, round_id=2)
    assert [role for role, _ in execution.calls] == ["retrieval_plan", "retrieval_summary"]


@pytest.mark.parametrize("question", [
    "远航公司2025年培训费标准是多少？",
    "远航公司2025年对比2023年和2024年增加多少元？",
    "远航公司2025年比2024年营收增长多少百分比？",
    "远航公司2025年比2024年成本下降多少？",
    "远航公司2025年比2024年成本增加多少元？再分析三点原因。",
    "远航公司和星光公司2025年比2024年收入增加多少元？",
    "远航公司2025年比2025年成本增加多少元？",
    "仅使用附件二，远航公司2025年比2024年薪资增加多少元？",
    "远航公司2025年比2024年补贴增加多少元？另列交通费。",
])
async def test_other_intents_still_reach_the_planner(question):
    execution = Execution({"kind": "research", "reason": "scope", "multiple_targets": True, "requires_calculation": False})
    await Supervisor().route(question, execution)
    assert execution.calls[0][0] == "router"


async def test_partial_or_stale_comparison_never_auto_answers():
    supervisor = Supervisor()
    data = state()
    plan = (await supervisor.decide(data, [], Execution())).plan
    lookup, delta = plan.tasks
    group = plan.groups[0]
    data["tasks"] = {t.key: {"spec": t.model_dump(mode="json"), "state": "completed", "accepted_ref": t.key+"-ref",
                              "acceptance": "accepted"} for t in plan.tasks}
    data["tasks"][delta.key]["dependency_results"] = {lookup.key: "stale"}
    data["groups"] = {group.key: {"spec": group.model_dump(mode="json"), "acceptance": "accepted"}}
    data["accepted"] = {group.key: {"grade_ref": lookup.key+"-ref"}}
    fallback = {"action": "clarify", "reason": "incomplete", "question": "Where?"}
    execution = Execution(fallback, fallback)
    assert (await supervisor.decide(data, [], execution)).action == "clarify"
    data["tasks"][delta.key]["dependency_results"] = {lookup.key: lookup.key+"-ref"}
    data["groups"][group.key]["acceptance"] = "partial"
    assert (await supervisor.decide(data, [], execution)).action == "clarify"
    data["groups"][group.key]["acceptance"] = "accepted"
    assert (await supervisor.decide(data, [], execution)).action == "answer"
    assert len(execution.calls) == 2


async def test_scoped_comparison_preserves_analysis_and_both_reviews(store):
    from agentic_rag.orchestration.evidence import EvidencePreparer
    from agentic_rag.orchestration.execution import StageExecutor
    from agentic_rag.orchestration.service import CoordinationService
    from agentic_rag.orchestration.store_sql import lock_run, save_run
    from agentic_rag.orchestration.worker import AgentWorker
    from agentic_rag.runtime.model_gateway import ModelResponse
    from tests.unit.orchestration.test_evidence import Hydrator
    from tests.unit.orchestration.test_full_path import Broker, Gateway, Retrieval as Source, _schema_name

    class Reviewer(Gateway):
        async def complete_structured(self, call, schema):
            name = _schema_name(schema)
            content = json.loads(call.messages[1]["content"])
            if name == "QualityResult":
                assert "ast_locator" not in json.dumps(content["frozen_input"])
            if name == "GradeResult":
                assert "ast_locator" not in json.dumps(content["evidence_manifest"])
                assert "scope" in call.messages[0]["content"]
            if name in {"AnalysisDraft", "AnalysisAssessment"}:
                self.calls.append(name)
                ids = [c["id"] for c in content["task"]["criteria"]]
                if name == "AnalysisDraft":
                    inp = content["inputs"][0]
                    item = inp["bundle"]["packed"]["items"][0]
                    operands = [{"value": value, "evidence_ref": item["evidence_id"],
                                 "bundle_hash": inp["grade"]["bundle_hash"], "quote": item["content"],
                                 "unit": "million", "entity": "ACME", "period": str(year)}
                                for value, year in [(100, 2024), (120, 2025)]]
                    value = {"calculations": [{"operation": "difference", "criterion_ids": ids, "id": "inc", "operands": operands}]}
                else:
                    value = {"result_hash": content["result_hash"], "decision": "accepted", "supported_criteria": ids}
                return ModelResponse(value=schema.model_validate(value), requested_model="fake", actual_model="fake",
                                     input_tokens=30, output_tokens=50, attempts=1, latency_ms=1)
            return await super().complete_structured(call, schema)

        async def stream(self, call):
            from agentic_rag.runtime.model_stream import ModelStreamEvent
            data = json.loads(call.messages[1]["content"])
            assert "ast_locator" not in json.dumps(data["evidence"])
            assert data["analyses"][0]["result"]["calculations"][0]["value"] == 20
            yield ModelStreamEvent(kind="delta", text="20 million [cite:"+data["evidence"][0]["evidence_id"]+"]")
            yield ModelStreamEvent(kind="completed", output_tokens=20)

    async with store.session_factory.begin() as db:
        run = await lock_run(db, "run-1")
        run["data"]["question"] = "ACME公司2025年比2024年营收增加了多少？"
        await save_run(db, run)
    gateway, broker = Reviewer(), Broker()
    worker = AgentWorker(store, StageExecutor(store, gateway, retrieval=Source(), preparer=EvidencePreparer(Hydrator())),
                         worker_id="worker", role="all")
    for tick in range(20):
        await CoordinationService(store, broker, worker_id=str(tick)).tick(public_runs=False)
        await worker.run_one()
        run = await store.read_run("run-1")
        if run["status"] == "completed":
            break
    assert run["status"] == "completed"
    assert gateway.calls == ["GradeResult", "AnalysisDraft", "AnalysisAssessment", "QualityResult"]
    assert run["data"]["answer"]["faithfulness"] == "passed"
    assert "ast_locator" in run["data"]["answer"]["input"]["evidence"][0]
