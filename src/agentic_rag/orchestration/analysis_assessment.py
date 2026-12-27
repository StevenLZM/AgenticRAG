"""Separate analytical acceptance, tied to exact evidence dependency versions."""
from typing import Any, Literal

from pydantic import Field, create_model, model_validator
from pydantic.json_schema import SkipJsonSchema
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from agentic_rag.orchestration import schema
from agentic_rag.orchestration.agents import AnalysisResult, Execution, validate_findings
from agentic_rag.orchestration.assessment import validate_grade
from agentic_rag.orchestration.calculations import (
    CalculationRequest, EvidenceInput, analysis_unknown_numbers, calculate, calculation_finding,
)
from agentic_rag.orchestration.contracts import Contract, Gap, Key, TaskSpec, content_hash
from agentic_rag.orchestration.store_sql import enqueue


class AnalysisAssessment(Contract):
    result_hash: str
    decision: Literal["accepted", "needs_input"]
    supported_criteria: tuple[Key, ...] = Field(default=(), max_length=32)
    gaps: tuple[Gap, ...] = Field(default=(), max_length=32)


async def load_inputs(db: AsyncSession, references: dict[str, str], *, run_id: str | None = None) -> list[EvidenceInput]:
    values = []
    for result_ref in dict.fromkeys(references.values()):
        row = (await db.execute(select(schema.results).where(schema.results.c.id == result_ref))).mappings().one()
        if row["stage"] != "grade" or (run_id is not None and row["run_id"] != run_id):
            raise ValueError("analysis dependencies must reference graded retrieval inputs")
        work = (await db.execute(select(schema.work_items).where(schema.work_items.c.id == row["work_id"]))).mappings().one()
        bundle = (await db.execute(select(schema.results).where(
            schema.results.c.id == work["payload"]["bundle_ref"],
        ))).mappings().one()
        if (bundle["stage"] != "prepare" or bundle["run_id"] != row["run_id"] or work["run_id"] != row["run_id"]
                or row["content_hash"] != content_hash(row["payload"]) or bundle["content_hash"] != content_hash(bundle["payload"])):
            raise ValueError("analysis evidence identity or content mismatch")
        value = EvidenceInput.model_validate({"result_ref": result_ref, "bundle": bundle["payload"], "grade": row["payload"]})
        validate_grade(value.grade, value.bundle)
        values.append(value)
    return values


def _review_schema(task: TaskSpec, result: AnalysisResult, digest: str) -> type[AnalysisAssessment]:
    """Bind each model reply before the gateway closes its one repair opportunity."""
    def check_review(self: AnalysisAssessment) -> AnalysisAssessment:
        validate_assessment(task, result, self)
        return self

    # The stored contract still requires a digest. A fresh review inherits
    # the exact result supplied to this call; reject conflicting echoes.
    return create_model(
        AnalysisAssessment.__name__,
        __base__=AnalysisAssessment,
        __validators__=dict[str, Any](check_review=model_validator(mode="after")(check_review)),
        result_hash=(SkipJsonSchema[str], Field(default_factory=lambda: digest)),
    )


async def assess(task: TaskSpec, result: AnalysisResult, inputs: list[EvidenceInput], execution: Execution) -> AnalysisAssessment:
    digest = content_hash(result)
    assessment = await execution.structured("analysis_assessment", {
        "task": task.model_dump(mode="json"), "result": result.model_dump(mode="json"), "result_hash": digest,
        "review_criteria": [c.id for c in task.criteria],
        "evidence": [i.for_model() for i in inputs],
        "user_question": getattr(execution, "question", ""),
        "instructions": (
            "Use only IDs from review_criteria for supported_criteria and gaps[].criterion_id. "
            "Do not substitute retrieval criteria, task keys or calculation IDs. Omit the server-owned result_hash. "
            "Verify conclusions and each operand against the cited passage, table headers, subject, measure, "
            "period, unit, population and any exclusions. Check that the formula, operand order and comparison "
            "basis match the question and that any documentary rule is cited. Reject conflicts, mismatched "
            "units or scope, omitted inputs and derived quantities lacking a verified calculation. "
            "Calculator success alone is not factual acceptance. Assess semantic support across structured calculations, "
            "verbatim operands, accepted evidence and the original user question. A verified expression satisfies an "
            "equivalent formula requirement; final prose/table formatting is performed later by the answer stage. "
            "Do not reject solely because that prose is not yet rendered. Return needs_input with directed gaps for "
            "unsupported facts, incomparable operands or reasoning. Accept only a completed result with all required "
            "criteria explicitly listed as supported and no gaps."
        ),
    }, _review_schema(task, result, digest), light=True)
    validate_assessment(task, result, assessment)
    return AnalysisAssessment.model_validate(assessment.model_dump())


def validate_assessment(task: TaskSpec, result: AnalysisResult, assessment: AnalysisAssessment) -> None:
    if assessment.result_hash != content_hash(result):
        raise ValueError("analysis assessment input mismatch: omit result_hash, which is bound by the server")
    allowed = {c.id for c in task.criteria}
    if not set(assessment.supported_criteria) <= allowed or any(g.criterion_id not in allowed for g in assessment.gaps):
        raise ValueError(f"analysis assessment exceeds criterion scope: use only {sorted(allowed)} in supported_criteria and gaps")
    if assessment.decision == "accepted":
        if result.status != "completed" or result.gaps or assessment.gaps:
            raise ValueError("analysis acceptance requires a completed result without gaps: use needs_input")
        if task.calculation_required and not result.calculations:
            raise ValueError("analysis requires a verified calculation: use needs_input")
        missing = {c.id for c in task.criteria if c.required}.difference(assessment.supported_criteria)
        if missing:
            raise ValueError(f"analysis acceptance lacks supported criteria {sorted(missing)}: "
                             "include only verified IDs in supported_criteria or return needs_input")


def validate_record(spec: TaskSpec, result: AnalysisResult, inputs: list[EvidenceInput], *, question: str) -> None:
    """Recheck the stored worker payload before it becomes eligible for semantic review."""
    if spec.agent_type != "analysis" or (inputs and "read_evidence" not in spec.tools.allowed):
        raise ValueError("analysis lacks permission to read evidence")
    if result.calculations and "calculate" not in spec.tools.allowed:
        raise ValueError("task does not authorize calculation")
    if result.status == "completed":
        if spec.calculation_required and not result.calculations:
            raise ValueError("analysis requires a verified calculation")
        if not result.findings or result.gaps:
            raise ValueError("completed analysis needs findings and no gaps")
    if result.task_key != spec.key or {i.result_ref for i in inputs} != set(result.dependency_results.values()):
        raise ValueError("analysis dependency mismatch")
    if len(result.findings) > spec.output.max_items or len(result.calculations) > 16:
        raise ValueError("analysis output exceeds contract")
    criteria = {c.id for c in spec.criteria}
    if any(g.criterion_id not in criteria for g in result.gaps):
        raise ValueError("analysis gap exceeds task scope")
    ids = {c.id for c in result.calculations}
    if len(ids) != len(result.calculations) or any(not set(c.criterion_ids) <= criteria for c in result.calculations):
        raise ValueError("duplicate or out-of-scope calculation")
    allowed = set()
    for source in inputs:
        validate_grade(source.grade, source.bundle)
        if spec.sources.document_ids and any(i.document_id not in spec.sources.document_ids for i in source.bundle.packed.items):
            raise ValueError("analysis evidence exceeds source scope")
        allowed.update(source.supported_refs())
    if any(o.source_kind == "user_input" for c in result.calculations for o in c.operands):
        allowed.add("query")
    validate_findings(result.findings, allowed, criteria, calculations=ids)
    generated = []
    for calculation in result.calculations:
        request = CalculationRequest.model_validate(calculation.model_dump(exclude={"expression", "value", "unit"}))
        checked = calculate(request, inputs, question=question)
        if checked != calculation:
            raise ValueError("analysis calculation differs from recomputation")
        generated.append(calculation_finding(checked))
    if [f for f in result.findings if f.kind == "calculation"] != generated:
        raise ValueError("calculation findings do not match verified records")
    prose = [f for f in result.findings if f.kind != "calculation"]
    if analysis_unknown_numbers(prose, result.calculations, inputs, question):
        raise ValueError("unsupported numeric claims in stored analysis")


async def complete_analysis(db: AsyncSession, run: dict[str, Any], item: dict[str, Any], result_id: str, payload: dict[str, Any]) -> None:
    task = run["data"]["tasks"][item["payload"]["task_key"]]
    spec = TaskSpec.model_validate(task["spec"])
    if item["stage"] == "analysis":
        result = AnalysisResult.model_validate(payload)
        if (result.task_key != spec.key or result.task_revision != task["revision"] or result.input_version != task["input_version"]
                or result.round_id != task["round_id"] or result.dependency_results != item["payload"]["dependency_results"]):
            raise ValueError("analysis identity or dependency mismatch")
        current = {d.task_key: run["data"]["tasks"][d.task_key].get("accepted_ref") for d in spec.dependencies}
        if result.dependency_results != current or not all(current.values()):
            raise ValueError("analysis depends on a replaced or unaccepted result")
        inputs = await load_inputs(db, result.dependency_results, run_id=run["id"])
        validate_record(spec, result, inputs, question=run["data"]["question"])
        task["analysis_result_ref"], task["context_ref"], task["state"] = result_id, result_id, "waiting_assessment"
        task["dependency_results"] = result.dependency_results
        await enqueue(db, run["id"], "analysis_grade", f"analysis-grade:{spec.key}:{task['revision']}:{task['input_version']}:{task['round_id']}",
                      {**item["payload"], "analysis_ref": result_id})
    else:
        if item["payload"]["analysis_ref"] != task.get("analysis_result_ref"):
            raise ValueError("analysis review references superseded work")
        result_raw = (await db.execute(select(schema.results.c.payload).where(schema.results.c.id == item["payload"]["analysis_ref"]))).scalar_one()
        result = AnalysisResult.model_validate(result_raw)
        validate_assessment(spec, result, AnalysisAssessment.model_validate(payload))
        task["assessment_ref"], task["state"] = result_id, "waiting_feedback"


async def accept_analysis(db: AsyncSession, run: dict[str, Any], result_id: str, payload: dict[str, Any]) -> None:
    task = next((t for t in run["data"]["tasks"].values() if t.get("assessment_ref") == result_id), None)
    if task is None:
        return
    row = (await db.execute(select(schema.results).where(schema.results.c.id == result_id))).mappings().one()
    work = (await db.execute(select(schema.work_items).where(schema.work_items.c.id == row["work_id"]))).mappings().one()
    binding = work["payload"]
    current_inputs = {d["task_key"]: run["data"]["tasks"][d["task_key"]].get("accepted_ref") for d in task["spec"]["dependencies"]}
    if (row["stage"] != "analysis_grade" or any(binding[name] != task[name] for name in ("revision", "input_version", "round_id"))
            or binding["dependency_results"] != current_inputs or binding["analysis_ref"] != task.get("analysis_result_ref")):
        return  # Durable receipt is not acceptance of a superseded input.
    raw = (await db.execute(select(schema.results.c.payload).where(schema.results.c.id == binding["analysis_ref"]))).scalar_one()
    try:
        assessment = AnalysisAssessment.model_validate(payload)
        result = AnalysisResult.model_validate(raw)
        if result.dependency_results != current_inputs:
            return
        validate_assessment(TaskSpec.model_validate(task["spec"]), result, assessment)
    except ValueError:
        # A review committed by a previous worker can reference a retired
        # schema. Consume its receipt without accepting it or replaying it
        # forever. Keep the original SQL records and all budget charges.
        task.update(state="failed", failure_stage="analysis", acceptance="rejected",
                    accepted_ref=None, assessment_ref=None, analysis_result_ref=None,
                    context_ref=None, supported_criteria=[])
        task.pop("observations", None)
        run["data"].setdefault("feedback", []).append({
            "task_key": task["spec"]["key"], "stage": "analysis_grade",
            "error": "incompatible_analysis_record",
            "reason": "The stored analysis could not be verified. Replan with current inputs or disclose the limitation.",
        })
        return
    task["acceptance"] = "accepted" if assessment.decision == "accepted" else "rejected"
    task["accepted_ref"] = result_id if assessment.decision == "accepted" else None
    task["state"] = "completed" if assessment.decision == "accepted" else "needs_input"
    task["supported_criteria"] = list(assessment.supported_criteria)
    task["observations"] = {"findings": raw["findings"], "gaps": [*raw["gaps"], *payload["gaps"]]}
    run["data"].setdefault("feedback", []).append(
        {"task_key": task["spec"]["key"], "assessment": payload, **task["observations"]})
