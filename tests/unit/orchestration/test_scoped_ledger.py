"""Regression cases use independent subjects, quantities and identifier shapes."""

import pytest
from pydantic import ValidationError

from agentic_rag.orchestration.agents import AnalysisAgent, EvidenceInput, GroupGrader, RetrievalAgent, calculate
from agentic_rag.orchestration.contracts import Criterion, GradeResult
from agentic_rag.orchestration.evidence import EvidencePreparer
from tests.unit.orchestration.test_agents import Execution, Retrieval, inputs
from tests.unit.orchestration.test_evidence import Hydrator, SCOPE, SNAPSHOT, candidate, ranked

Q = "远航物流公司 2023年仓库台账中设备BOX-71-A的期末库存是多少件？请说明计算。"
RULES = "远航物流公司2023年仓库台账。期末库存等于期初库存加采购减领用。"
ROW = "编号 | 采购(件) | 期初(件) | 领用(件) | 期末(件)\nBOX-71-AA | 3 | 9 | 2 | 10\nBOX-71-A | 8 | 31 | 5 | 34"


async def test_contradictory_evidence_decisions_must_be_repaired_not_overridden():
    inp, _ = await inputs()
    valid = inp.grade.model_dump(mode="json")
    inconsistent = {**valid, "decision": "clarification_required", "gaps": []}
    with pytest.raises(ValidationError, match="gap"):
        await GroupGrader().grade(inp.bundle, Execution(inconsistent))
    incomplete = {**inconsistent, "coverage": [{"criterion_id": "revenue", "status": "unsupported"}],
                  "gaps": [{"criterion_id": "revenue", "description": "Two possible reporting entities"}]}
    answer = await GroupGrader().grade(inp.bundle, Execution(incomplete))
    assert answer.decision == "clarification_required"
    grade = await GroupGrader().grade(inp.bundle, Execution({k: v for k, v in valid.items() if k != "bundle_hash"}))
    assert grade.bundle_hash == inp.bundle.bundle_hash
    with pytest.raises(ValueError, match="bundle"):
        await GroupGrader().grade(inp.bundle, Execution({**valid, "bundle_hash": "stale"}))


async def make_input(row=ROW, rules=RULES, version="v-p1", include_scope=True):
    batch = ranked(content=row)
    parent = batch.hits[0]
    scope = parent.model_copy(update={"document_version_id": version, "parent_id": "scope", "child_id": "c-scope", "content": rules})
    batch = batch.model_copy(update={"hits": (parent, scope)})
    bundle = await EvidencePreparer(Hydrator()).prepare([candidate("lookup", "row", batch)],
        [Criterion(id="row", description="stock")], SCOPE, SNAPSHOT)
    refs = [i.evidence_id for i in bundle.packed.items if include_scope or i.parent_id == "p1"]
    grade = GradeResult.model_validate({"decision": "sufficient", "bundle_hash": bundle.bundle_hash, "coverage": [
        {"status": "supported", "criterion_id": "row", "evidence_refs": refs}]})
    return EvidenceInput(result_ref="accepted", bundle=bundle, grade=grade)


async def analyze(inp):
    from agentic_rag.orchestration.period_comparison import planned_calculation
    plan = planned_calculation(Q)
    execution = Execution()
    execution.question = Q
    lookup, task = plan.tasks
    result = await AnalysisAgent().execute(task, [inp], {}, execution, dependency_results={lookup.key: inp.result_ref})
    assert not execution.calls
    return result


async def test_direct_lookup_and_balance_use_same_version_exact_row_named_columns_and_recompute():
    from agentic_rag.orchestration.agents import CalculationRequest
    from agentic_rag.orchestration.period_comparison import planned_calculation
    from agentic_rag.orchestration.validation import validate_dispatch
    plan = planned_calculation(Q)
    validate_dispatch(plan)
    execution = Execution()
    execution.question = Q
    result = await RetrievalAgent(Retrieval()).execute(plan.tasks[0], {}, execution)
    assert result.queries == (Q,) and execution.debits == [("queries", 1)] and not execution.calls
    inp = await make_input()
    result = await analyze(inp)
    calc, = result.calculations
    assert calc.value == 34 and calc.unit == "件"
    assert [o.value for o in calc.operands] == [31, 8, 5]
    assert all(o.quote == ROW.splitlines()[-1] for o in calc.operands)
    assert set(result.findings[0].evidence_refs) == set(inp.bundle.packed.manifest)
    raw = calc.model_dump(exclude={"expression", "unit", "value"}, mode="json")
    assert calculate(CalculationRequest.model_validate(raw), [inp], question=Q) == calc
    raw["operands"][0]["value"] = 8
    with pytest.raises(ValueError):
        calculate(CalculationRequest.model_validate(raw), [inp], question=Q)


@pytest.mark.parametrize("updates", [
    {"row": ROW.replace(" | 34", " | 43")}, {"row": ROW.replace("采购(件)", "采购(箱)")},
    {"row": ROW + "\n" + ROW.splitlines()[-1]}, {"row": ROW.splitlines()[0]+"\n"+ROW.splitlines()[1]},
    {"rules": RULES.replace("2023", "2021")}, {"rules": RULES.replace("物流", "科技")},
    {"rules": "新" + RULES}, {"rules": RULES.replace("。期末", "。不采用期末")},
    {"rules": RULES.replace("2023年", "2023年和2024年")},
    {"rules": RULES + "期末库存等于期初库存减采购加领用。"},
    {"include_scope": False}, {"version": "old"}, {"row": ROW.replace("领用", "调拨")},
])
async def test_no_computation_when_source_is_ambiguous_or_incompatible(updates):
    result = await analyze(await make_input(**updates))
    assert result.status == "needs_input" and result.gaps and not result.calculations


@pytest.mark.parametrize("text", [Q.replace("2023年", ""), Q.replace("BOX-71-A", "BOX-71-A、BOX-71-B"),
    Q+"还要分析采购趋势。", Q.replace("期末库存", "采购金额"), "请算 10+8-5"])
def test_other_arithmetic_and_multi_target_stay_on_general_path(text):
    from agentic_rag.orchestration.period_comparison import planned_calculation
    assert planned_calculation(text) is None
