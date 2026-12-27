from importlib import import_module

import pytest
from pydantic import ValidationError

from tests.unit.orchestration.test_agents import Execution


async def test_supervisor_receives_task_contracts_and_feedback_without_private_context():
    module = import_module("agentic_rag.orchestration.supervisor")
    data = {"question": "q", "tasks": {"r1": {"spec": {"objective": "q"}, "state": "waiting_feedback",
        "context_ref": "private-1", "result_refs": ["private-1"], "context": {"secret": "x"}}},
        "groups": {}, "budget": {}, "accepted": {}}
    execution = Execution({"action": "clarify", "reason": "source is ambiguous", "question": "Which year?"})
    await module.Supervisor().decide(data, [], execution)
    assert "private-1" not in str(execution.calls)
    assert "secret" not in str(execution.calls)


def test_actions_do_not_admit_generic_tool_calls_or_mixed_mutations():
    module = import_module("agentic_rag.orchestration.supervisor")
    with pytest.raises(ValidationError):
        module.SupervisorDecision.model_validate({"action": "calculate", "expression": "1+2", "reason": "x"})
    with pytest.raises(ValidationError):
        module.SupervisorDecision.model_validate({"action": "answer", "reason": "ready", "question": "conflicting action"})


@pytest.mark.parametrize("question", [
    "青峰科技公司2024年成都培训费限额是多少？单位是什么？",
    "远帆公司 2023年项目与财务管理制度中，“收款及例外”有哪些规定或记录？",
    "青峰科技公司2024年3月16日断电持续了几分钟？",
    "《蓝山员工手册》中“假期”有哪些规则？",
])
async def test_legacy_router_preserves_model_clarification_for_any_wording(question):
    from agentic_rag.orchestration.supervisor import Supervisor

    execution = Execution({"kind": "clarify", "reason": "No public record, missing document",
                           "clarification": "Please supply a source.", "requires_calculation": False,
                           "multiple_targets": "单位" in question})
    route = await Supervisor().route(question, execution)
    assert route.kind == "clarify" and route.clarification == "Please supply a source."
    assert "knowledge base" in execution.calls[0][1]["instructions"]


@pytest.mark.parametrize("question", [
    "这家公司去年的培训费限额是多少？",
    "青峰公司2024年那项标准是多少？",
    "青峰公司和远帆公司2024年培训费分别是多少？",
    "青峰公司2024年培训费和交通费是多少？",
    "青峰公司2024年培训费增加了多少？",
    "青峰公司2024年库存还有多少台？请说明计算。",
    "青峰公司2024年培训费是多少？谁来审批？",
])
async def test_lookup_guard_does_not_shortcut_other_intents(question):
    from agentic_rag.orchestration.supervisor import Supervisor

    execution = Execution({"kind": "clarify", "reason": "missing scope", "clarification": "Which item?",
                           "requires_calculation": False, "multiple_targets": False})
    assert (await Supervisor().route(question, execution)).kind == "clarify"


async def test_lookup_guard_preserves_business_context_and_calculation():
    from agentic_rag.orchestration.supervisor import Supervisor

    question = "青峰公司2024年培训费限额是多少？"
    scoped = Execution({"kind": "clarify", "reason": "ambiguous business assignment", "clarification": "Which site?",
                        "requires_calculation": False, "multiple_targets": False})
    scoped.business_context = object()
    assert (await Supervisor().route(question, scoped)).kind == "clarify"
    calculation = Execution({"kind": "analysis", "reason": "derived",
                             "requires_calculation": True, "multiple_targets": False})
    assert (await Supervisor().route(question, calculation)).kind == "analysis"


async def test_legacy_router_does_not_override_multiple_targets():
    from agentic_rag.orchestration.supervisor import Supervisor

    execution = Execution({"kind": "fact", "reason": "value and unit", "requires_calculation": False,
                           "multiple_targets": True})
    route = await Supervisor().route("青峰公司2022年补贴的金额是多少？单位是什么？", execution)
    assert route.multiple_targets and not route.fast
