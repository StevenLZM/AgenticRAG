"""Compile scoped calculations into the ordinary retrieval and analysis contracts."""
from __future__ import annotations

import re
from typing import Any

from agentic_rag.orchestration.contracts import (
    Criterion, DispatchPlan, GroupMember, OutputContract, RetrievalGroupSpec,
    SourceGuidance, TaskBoundary, TaskDependency, TaskSpec, ToolGuidance,
)
from agentic_rag.orchestration.inventory import ledger_key
from agentic_rag.retrieval.query_compiler import single_company


def planned_calculation(question: str) -> DispatchPlan | None:
    key = ledger_key(question)
    if key is None:
        return comparison_plan(question)
    criteria = (
        Criterion(id="row", description=f"查找编号 {key.code} 的完整表头与唯一明细行，包括期初、入库、出库、期末各列及单位。"),
        Criterion(id="scope", description=f"查找同一版本下 {key.company} {key.year} 的台账范围及数量计算规则。"),
    )
    return _plan(question, criteria, prefix="inventory", lookup_instruction="检索完整编号，保留原始表格和同一版本的范围与口径。",
                 analysis_key="balance", description="按同一行的期初、采购和领用数计算期末库存，核对表中的期末值和单位。",
                 calculation_instruction="从已审核的表格列取值，用期初加入库减出库，列明算式。")


def increase_periods(question: str) -> tuple[str, str] | None:
    """Return baseline, current in question order semantics, not chronological order."""
    comparisons = re.findall(r"(?<!\d)(\d{4})年\s*(?:相较于?|相比于?|比)\s*(\d{4})年", question)
    if len(comparisons) != 1 or not re.search(r"增[加长量]|提高|上升", question):
        return None
    if re.search(r"减少|下降|降低|降幅|绝对值", question):
        return None
    current, baseline = comparisons[0]
    return (baseline, current) if current != baseline else None


def comparison_plan(question: str) -> DispatchPlan | None:
    """Only a single metric, explicit company, two years, and an absolute increase.

    Unresolved entities, source selectors, ratios and other follow-up questions
    need the general planner. No amounts or evidence IDs come from this plan.
    """
    periods = increase_periods(question)
    company = single_company(question)
    if not periods or not company or len(question) > 160 or not question.startswith(company):
        return None
    if re.search(r"附件|文件|文档|仅限|只用|按照|根据|统一|全部|所有|以及|和|与|及|分别|百分|比例|增长率|涨幅|增幅|[％%]", question):
        return None
    if len(re.findall(r"\d{4}年", question)) != 2:
        return None
    # Do not swallow a second objective. The only optional tail is presentation
    # of the same two source values needed to support the difference.
    if not re.fullmatch(
        r"[^，,。？?；;、\n]+(?:增加|增长|提高|上升)了?多少(?:万?元|人|个|天|件|次)?"
        r"(?:[？?，,]\s*(?:请)?(?:列出|给出|列明)(?:两年|各年)的?(?:标准|数值|金额|数据))?[？?。]?",
        question.strip(),
    ):
        return None
    baseline, current = periods
    criteria = tuple(
        Criterion(id=f"period-{year}", description=f"查明{year}年该指标的原始数值、单位和适用范围，引用同一版本的依据。")
        for year in periods
    )
    return _plan(question, criteria, prefix="period", lookup_instruction="查找两期原文，分别保留数值与范围依据。",
                 analysis_key="difference", description=f"使用可比的两期原值，计算{current}年减去{baseline}年的增量。",
                 calculation_instruction=f"使用 difference，先传{baseline}年、再传{current}年。两期原值由操作数保留。")


def _plan(question: str, criteria: tuple[Criterion, ...], *, prefix: str, lookup_instruction: str,
          analysis_key: str, description: str, calculation_instruction: str) -> DispatchPlan:
    scope = SourceGuidance(instructions="核对原文中的主体、地点、适用对象、口径及生效年份，不能跨范围套用。")
    boundary = TaskBoundary(in_scope=question, excluded_scope=("推测未披露的数字或扩大适用范围",),
                            stop_conditions=("已核对所需数据及适用范围",), escalate_when=("依据不足或口径不一致",))
    lookup = TaskSpec(
        key=f"{prefix}-values", agent_type="retrieval", objective=question, criteria=criteria,
        output=OutputContract(schema_name="retrieval.v1"), sources=scope, boundary=boundary,
        tools=ToolGuidance(allowed=("retrieve",), instructions=lookup_instruction),
    )
    delta = TaskSpec(
        key=f"{prefix}-{analysis_key}", agent_type="analysis", objective=question,
        criteria=(Criterion(id=analysis_key, description=description),),
        output=OutputContract(schema_name="analysis.v1"), sources=scope, boundary=boundary,
        tools=ToolGuidance(allowed=("read_evidence", "calculate"), instructions=calculation_instruction),
        dependencies=(TaskDependency(task_key=lookup.key, criterion_ids=tuple(c.id for c in criteria)),),
    )
    group = RetrievalGroupSpec(key=f"{prefix}-sources", objective=question, criteria=criteria,
                               members=(GroupMember(task_key=lookup.key),))
    return DispatchPlan(tasks=(lookup, delta), groups=(group,))


def accepted_comparison(plan: DispatchPlan, state: dict[str, Any]) -> bool:
    """Never bypass replanning for an expanded plan or a superseded input."""
    tasks, groups = state["tasks"], state["groups"]
    lookup, delta = plan.tasks
    group = plan.groups[0]
    if set(tasks) != {lookup.key, delta.key} or set(groups) != {group.key}:
        return False
    for spec in plan.tasks:
        task = tasks[spec.key]
        if (task["spec"] != spec.model_dump(mode="json") or task["state"] != "completed"
                or task["acceptance"] != "accepted" or not task.get("accepted_ref")):
            return False
    grade = tasks[lookup.key]["accepted_ref"]
    return (
        groups[group.key]["spec"] == group.model_dump(mode="json")
        and groups[group.key].get("acceptance") == "accepted"
        and state["accepted"].get(group.key, {}).get("grade_ref") == grade
        and tasks[delta.key].get("dependency_results") == {lookup.key: grade}
    )
