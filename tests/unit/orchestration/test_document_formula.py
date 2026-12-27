"""Unfamiliar table layouts, formulas and semantic assessment."""
import pytest
from pydantic import ValidationError

from agentic_rag.orchestration.agents import AnalysisAgent, EvidenceInput, GroupGrader, CalculationRequest, calculate
from agentic_rag.orchestration.contracts import Criterion, GradeResult
from agentic_rag.orchestration.evidence import EvidencePreparer
from tests.unit.orchestration.test_agents import Execution, analysis_task, inputs
from tests.unit.orchestration.test_evidence import Hydrator, SCOPE, SNAPSHOT, candidate, ranked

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


TABLE = "批次 | 吸光量(格) | 参照(格) | 记录人\nBX-16 | 93 | 6 | 白\nBX-1 | 21 | 7 | 高"
RULE = "校正读数 = (吸光量 - 参照) / 参照。"


async def sample():
    batch = ranked(content=TABLE)
    rule = batch.hits[0].model_copy(update={"child_id": "rule", "parent_id": "rule", "content": RULE})
    batch = batch.model_copy(update={"hits": (*batch.hits, rule)})
    bundle = await EvidencePreparer(Hydrator()).prepare([candidate("lookup", "sample", batch)],
        [Criterion(id="sample", description="Source observations and formula")], SCOPE, SNAPSHOT)
    ids = {i.parent_id: i.evidence_id for i in bundle.packed.items}
    grade = GradeResult.model_validate({"decision": "sufficient", "bundle_hash": bundle.bundle_hash, "coverage": [
        {"status": "supported", "criterion_id": "sample", "evidence_refs": list(ids.values())}]})
    source = EvidenceInput(result_ref="grade", bundle=bundle, grade=grade)
    draft = {"calculations": [{"id": "reading", "operation": "expression", "formula": "(v0-v1)/v1",
        "support_refs": [ids["rule"]], "criterion_ids": ["reading"],
        "operands": [{"value": n, "evidence_ref": ids["p1"], "bundle_hash": grade.bundle_hash,
                      "quote": TABLE, "unit": "格", "entity": "BX-1", "period": "unspecified"} for n in [21, 7]]}]}
    task = analysis_task().model_copy(update={
        "calculation_required": True, "objective": "根据原始记录求出 BX-1 的校正读数",
        "criteria": (Criterion(id="reading", description="Verify calibration from rule"),),
    })
    return task, source, draft


@pytest.mark.parametrize("question", ["请算出 BX-1 的校正读数。", "BX-1 校正后该填什么？", "What goes in the corrected field for BX-1?"])
async def test_tabular_calculation_uses_a_rule_and_verified_operands(question):
    task, source, draft = await sample()
    execution = Execution(draft)
    execution.question = question
    result = await AnalysisAgent().execute(task, [source], {}, execution, dependency_results={"lookup": "grade"})
    calc, = result.calculations
    assert calc.value == 2 and result.status == "completed"
    assert set(result.findings[0].evidence_refs) == set(source.bundle.packed.manifest)
    assert calculate(CalculationRequest.model_validate(draft["calculations"][0]), [source]) == calc


@pytest.mark.parametrize("tamper", ["empty", "value", "wrong_source", "alter_formula", "drop_rule", "trimmed_number"])
async def test_sql_recomputes_model_selected_operation_and_its_sources(tamper):
    from agentic_rag.orchestration.agents import AnalysisResult
    from agentic_rag.orchestration.analysis_assessment import validate_record

    task, source, draft = await sample()
    result = await AnalysisAgent().execute(task, [source], {}, Execution(draft), dependency_results={"lookup": "grade"})
    validate_record(task, result, [source], question=task.objective)
    raw = result.model_dump(mode="json")
    calc = raw["calculations"][0]
    if tamper == "empty":
        raw.update(calculations=[], findings=[])
    elif tamper == "value":
        calc["value"] = 3
    elif tamper == "wrong_source":
        calc["operands"][0]["evidence_ref"] = calc["support_refs"][0]
    elif tamper == "alter_formula":
        calc["formula"] = "v0+v1"
    elif tamper == "drop_rule":
        raw["findings"][0]["evidence_refs"].pop()
    else:
        calc["operands"][0].update(quote="2", value=2, entity="unspecified", unit="number")
    with pytest.raises(ValueError):
        validate_record(task, AnalysisResult.model_validate(raw), [source], question=task.objective)
