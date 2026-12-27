"""Contract, arithmetic, evidence and durable replay across unrelated domains."""
from decimal import Decimal

import pytest
from pydantic import ValidationError

from agentic_rag.orchestration.agents import AnalysisAgent, AnalysisResult
from agentic_rag.orchestration.analysis_assessment import AnalysisAssessment, validate_assessment, validate_record
from agentic_rag.orchestration.calculations import (
    CalculationRequest, EvidenceInput, Operand, VerifiedCalculation, analysis_unknown_numbers,
    calculate, calculation_finding,
)
from agentic_rag.orchestration.contracts import Criterion, Finding, GradeResult, content_hash
from agentic_rag.orchestration.evidence import EvidencePreparer
from tests.unit.orchestration.test_agents import Execution, analysis_task
from tests.unit.orchestration.test_evidence import Hydrator, SCOPE, SNAPSHOT, candidate, ranked


def user_request(question, values, operation="sum", *, formula="", units=()):
    return CalculationRequest(
        id="metric", criterion_ids=("measure",), operation=operation, formula=formula,
        operands=tuple(Operand(
            value=str(n), source_kind="user_input", evidence_ref="query", bundle_hash=content_hash({"question": question}),
            quote=question, unit=units[i] if units else "number", entity="user_input", period="unspecified",
        ) for i, n in enumerate(values)),
    )


@pytest.mark.parametrize(("question", "op", "values", "formula", "expected"), [
    ("0.1+0.2", "sum", ("0.1", "0.2"), "", "0.3"),
    ("1,200 ÷ 15", "divide", (1200, 15), "", "80"),
    ("4-12", "subtract", (4, 12), "", "-8"),
    ("84 是 70 的几倍？", "ratio", (70, 84), "", "1.2"),
    ("送检 75，抽样 18 的占比？", "percentage", (18, 75), "", "24"),
    ("从 0.5 到 0.75", "growth_percent", ("0.5", "0.75"), "", "50"),
    ("先前 15，此次 7", "difference", (15, 7), "", "-8"),
    ("9 13 27 31", "mean", (9, 13, 27, 31), "", "20"),
    ("长 13，宽 17", "product", (13, 17), "", "221"),
    ("用于 8 场的 3 批，每批 13，另有 1 件。", "expression", (3, 13, 1, 8), "(v0*v1+v2)/v3", "5"),
    ("0.12345678901234567890123 和 0.01", "sum", ("0.12345678901234567890123", "0.01"), "", "0.13345678901234567890123"),
])
def test_arithmetic_is_deterministic_and_replayable(question, op, values, formula, expected):
    request = user_request(question, values, op, formula=formula)
    verified = calculate(request, [], question=question)
    assert verified.value == Decimal(expected)
    stored = VerifiedCalculation.model_validate_json(verified.model_dump_json())
    assert verified == stored
    assert content_hash(verified) == content_hash(stored)
    replay = CalculationRequest.model_validate(stored.model_dump(exclude={"value", "expression", "unit"}))
    assert calculate(replay, [], question=question) == verified
    assert calculation_finding(verified).evidence_refs == ("query",)


def test_unitless_percentages_are_scaled_only_when_used_as_a_factor():
    question = "80 kg 的 12.5%"
    request = user_request(question, (80, "12.5"), "product", units=("kg", "%"))
    verified = calculate(request, [], question=question)
    assert verified.unit == "kg" and verified.value == 10
    with pytest.raises(ValueError, match="percentage unit"):
        calculate(user_request(question, (80, "12.5"), "product"), [], question=question)
    question = "15% 和 25% 的平均数"
    verified = calculate(user_request(question, (15, 25), "mean", units=("%", "%")), [], question=question)
    assert verified.unit == "%" and verified.value == 20


@pytest.mark.parametrize("op", ["ratio", "growth_percent", "sum", "mean", "difference", "percentage", "subtract"])
def test_mismatched_units_never_receive_an_implicit_conversion(op):
    question = "14 km 与 90 m"
    with pytest.raises(ValueError, match="units"):
        calculate(user_request(question, (14, 90), op, units=("km", "m")), [], question=question)


def test_question_identity_operation_shape_and_zero_division_are_checked():
    question = "原值 0，新值 7"
    request = user_request(question, (0, 7), "growth_percent")
    with pytest.raises(ValueError, match="zero"):
        calculate(request, [], question=question)
    with pytest.raises(ValueError, match="original user input"):
        calculate(request, [], question=question + "。改为 2")
    with pytest.raises(ValidationError, match="formula"):
        user_request(question, (0, 7), "sum", formula="v0+v1")
    with pytest.raises(ValidationError, match="formula"):
        user_request(question, (0, 7), "expression")


async def table_input(*, stale_header=False, drop_rule=False):
    rows = [
        ("readings", "| 风洞甲 | 3.5 | 5.5 |", "t", "v2"),
        ("header", "风洞批次，单位 m，夜间测量", "t", "v1" if stale_header else "v2"),
        ("rule", "采样规范：有效长度 = (入口 + 出口) × 0.4", "spec", "s3"),
    ]
    candidates = []
    for key, text, doc, version in rows:
        batch = ranked(key, content=text)
        hit = batch.hits[0].model_copy(update={"document_id": doc, "document_version_id": version})
        candidates.append(candidate(key, "measure", batch.model_copy(update={"hits": (hit,)})))
    bundle = await EvidencePreparer(Hydrator()).prepare(
        candidates, [Criterion(id="measure", description="Extract inputs and rule")], SCOPE, SNAPSHOT,
    )
    refs = {item.parent_id: item.evidence_id for item in bundle.packed.items}
    supported = [ref for parent, ref in refs.items() if not (drop_rule and parent == "rule")]
    grade = GradeResult.model_validate({
        "bundle_hash": bundle.bundle_hash, "decision": "sufficient",
        "coverage": [{"criterion_id": "measure", "status": "supported", "evidence_refs": supported}],
    })
    evidence = EvidenceInput(result_ref="grade", bundle=bundle, grade=grade)

    def bind(key, value):
        quote = next(item.content for item in bundle.packed.items if item.parent_id == key)
        table = key == "readings"
        return Operand(value=value, evidence_ref=refs[key], bundle_hash=grade.bundle_hash, quote=quote,
                       unit="m" if table else "number", period="夜间" if table else "unspecified",
                       entity="风洞甲" if table else "unspecified", context_refs=(refs["header"],) if table else ())

    request = CalculationRequest(
        id="length", operation="expression", criterion_ids=("measure",), formula="(v0 + v1) * v2",
        operands=(bind("readings", "3.5"), bind("readings", "5.5"), bind("rule", "0.4")),
        support_refs=(refs["rule"],),
    )
    return evidence, request, refs


async def test_analysis_uses_real_row_labels_versioned_headers_and_a_rule_from_another_document():
    evidence, request, refs = await table_input()
    task = analysis_task()
    task = task.model_copy(update={
        "criteria": (Criterion(id="measure", description="Apply documented rule"),),
        "sources": task.sources.model_copy(update={"document_ids": ("t", "spec")}), "calculation_required": True,
    })
    execution = Execution({"calculations": [request.model_dump(mode="json")]})
    execution.question = "按规范，这个夜班的有效长度是多少？"
    result = await AnalysisAgent().execute(task, [evidence], {}, execution, dependency_results={"observe": "grade"})
    assert result.status == "completed"
    assert result.calculations[0].value == Decimal("3.6") and result.calculations[0].unit == "m"
    assert set(result.findings[0].evidence_refs) == set(refs.values())
    validate_record(task, AnalysisResult.model_validate_json(result.model_dump_json()), [evidence], question=execution.question)
    for key, replacement in (("expression", "1+2"), ("value", "4.0"), ("unit", "kg"), ("formula", "v0+v1*v2")):
        raw = result.model_dump(mode="json")
        raw["calculations"][0][key] = replacement
        with pytest.raises(ValueError, match="recomputation"):
            validate_record(task, AnalysisResult.model_validate(raw), [evidence], question=execution.question)
    for field, replacement in (("statement", "Verified result = 888"), ("evidence_refs", [refs["readings"]])):
        raw = result.model_dump(mode="json")
        raw["findings"][0][field] = replacement
        with pytest.raises(ValueError, match="findings"):
            validate_record(task, AnalysisResult.model_validate(raw), [evidence], question=execution.question)
    denied = task.model_copy(update={"tools": task.tools.model_copy(update={"allowed": ("read_evidence",)})})
    with pytest.raises(ValueError, match="authorize"):
        validate_record(denied, result, [evidence], question=execution.question)


async def test_another_version_or_unapproved_rule_cannot_complete_a_table():
    stale, request, _ = await table_input(stale_header=True)
    with pytest.raises(ValueError, match="document version"):
        calculate(request, [stale])
    incomplete, request, refs = await table_input(drop_rule=True)
    with pytest.raises(ValueError, match="support"):
        calculate(request, [incomplete])
    assert refs["rule"] not in {i["evidence_id"] for i in incomplete.for_model()["bundle"]["packed"]["items"]}
    finding = Finding(statement="The coefficient is 0.4", evidence_refs=(refs["readings"],))
    assert analysis_unknown_numbers([finding], [], [incomplete], "0.4?") == ["0.4"]


async def test_missing_calculation_obligation_survives_prose_and_positive_review():
    source, _, refs = await table_input()
    task = analysis_task()
    task = task.model_copy(update={
        "criteria": (Criterion(id="measure", description="Compute"),), "calculation_required": True,
        "sources": task.sources.model_copy(update={"document_ids": ()}),
    })
    result = await AnalysisAgent().execute(task, [source], {}, Execution({
        "findings": [{"statement": "The table has data.", "evidence_refs": [refs["readings"]]}],
    }), dependency_results={"inputs": "grade"})
    assert result.status == "needs_input" and result.gaps and not result.calculations
    fabricated = result.model_copy(update={"status": "completed", "gaps": ()})
    with pytest.raises(ValueError, match="verified calculation"):
        validate_record(task, fabricated, [source], question="")
    approval = AnalysisAssessment(result_hash=content_hash(fabricated), decision="accepted", supported_criteria=("measure",))
    with pytest.raises(ValueError, match="verified calculation"):
        validate_assessment(task, fabricated, approval)
