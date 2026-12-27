"""Legacy runs also delegate meaning and planning to the model."""
import pytest
from agentic_rag.orchestration.supervisor import Supervisor
from tests.unit.orchestration.test_agents import Execution


@pytest.mark.parametrize("question", [
    "远航公司2025年相较2024年的培训补贴增加多少元？列出两年的标准。",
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
async def test_every_intent_reaches_the_planner(question):
    execution = Execution({"kind": "research", "reason": "scope", "multiple_targets": True, "requires_calculation": False})
    await Supervisor().route(question, execution)
    assert execution.calls[0][0] == "router"
