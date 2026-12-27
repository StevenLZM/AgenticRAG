"""Isolated specialist stages. Tools and source authority are server-owned."""

from __future__ import annotations

from collections.abc import Sequence
from types import GenericAlias
from typing import Any, Literal, Protocol, TypeVar

from pydantic import Field, create_model, model_validator
from pydantic.json_schema import SkipJsonSchema

from agentic_rag.domain.models import UserScope
from agentic_rag.orchestration.assessment import validate_grade
from agentic_rag.orchestration.contracts import (
    CandidateResult, Contract, Finding, Gap, GradeResult, Key, PreparedBundle, TaskSpec, Text, content_hash,
)
from agentic_rag.orchestration.calculations import (
    CalculationRequest, EvidenceInput, Operand as Operand, OperandBindingError, VerifiedCalculation,
    analysis_unknown_numbers, calculate, calculation_finding, validate_user_operand,
)
from agentic_rag.query.evidence_builder import model_evidence_manifest
from agentic_rag.retrieval.models import RankedCandidates, RetrievalRequest, RetrievalStrategy
from agentic_rag.retrieval.query_context import QueryBusinessContext, business_kwargs
from agentic_rag.retrieval.query_compiler import QueryCompiler
from agentic_rag.runtime.models import RuntimeConfigSnapshot

T = TypeVar("T", bound=Contract)


class Execution(Protocol):
    scope: UserScope
    snapshot: RuntimeConfigSnapshot
    question: str
    business_context: QueryBusinessContext | None

    async def structured(self, role: str, payload: dict[str, Any], schema: type[T], *, light: bool = False) -> T: ...
    async def debit(self, kind: str, amount: int = 1) -> None: ...


class Retriever(Protocol):
    async def retrieve_candidates(self, request: RetrievalRequest, scope: UserScope, snapshot: RuntimeConfigSnapshot, *, business_context: QueryBusinessContext | None = None) -> RankedCandidates: ...


class QueryPlan(Contract):
    strategy: RetrievalStrategy = "hybrid"
    queries: tuple[Text, ...] = Field(min_length=1, max_length=3)
    reason: Text


def query_schema(max_queries: int) -> type[QueryPlan]:
    class BoundedQueryPlan(QueryPlan):
        queries: tuple[Text, ...] = Field(min_length=1, max_length=max_queries)
    return BoundedQueryPlan


class CandidateSummary(Contract):
    findings: tuple[Finding, ...] = Field(default=(), max_length=32)
    gaps: tuple[Gap, ...] = Field(default=(), max_length=32)


def validate_findings(findings: Sequence[Finding], allowed: set[str], criteria: set[str], *, calculations: set[str] | None = None) -> None:
    for finding in findings:
        if not finding.evidence_refs or not set(finding.evidence_refs) <= allowed:
            raise ValueError("finding source is not in the permitted evidence")
        if not set(finding.criterion_ids) <= criteria:
            raise ValueError("finding criterion is outside task scope")
        if finding.kind == "calculation" or finding.calculation_refs:
            if calculations is None or not finding.calculation_refs or not set(finding.calculation_refs) <= calculations:
                raise ValueError("calculation requires an analysis-owned verified computation")


class RetrievalAgent:
    def __init__(self, retrieval: Retriever) -> None:
        self.retrieval = retrieval

    async def execute(
        self, task: TaskSpec, context: dict[str, Any], execution: Execution, *,
        task_revision: int = 1, input_version: int = 1, round_id: int = 1,
        gaps: Sequence[Gap] = (),
    ) -> CandidateResult:
        if task.agent_type != "retrieval" or set(task.tools.allowed) != {"retrieve"}:
            raise ValueError("retrieval role cannot invoke other tools")
        prior = context.get("queries", [])
        remaining = task.budget.max_queries - len(prior)
        if remaining <= 0 or round_id > task.budget.max_rounds:
            raise ValueError("retrieval query/round budget exhausted")
        rounds = task.budget.max_rounds - round_id + 1
        per_round = min(3, (remaining + rounds - 1) // rounds)
        question = getattr(execution, "question", "")
        business = getattr(execution, "business_context", None)
        plan = await execution.structured("retrieval_plan", {
            "question": question, "task": task.model_dump(mode="json"), "context": context,
            "gaps": [g.model_dump(mode="json") for g in gaps],
            "query_budget": {"remaining_queries": remaining, "remaining_rounds": rounds, "max_queries_this_round": per_round},
            "instructions": "Choose a matching strategy and focused queries for the assigned objective. "
            "Retain exact identifiers and relevant constraints. Address gaps within this round's allowance. "
            "Do not repeat an earlier search with the same strategy.",
        }, query_schema(per_round), light=True)
        def normalize(s: str) -> str:
            return " ".join(s.casefold().split())
        strategies = context.get("strategies", ["hybrid"] * len(prior))
        previous = {normalize(q) for q, strategy in zip(prior, strategies, strict=True) if strategy == plan.strategy}
        normalized = [normalize(q) for q in plan.queries]
        if len(set(normalized)) != len(normalized) or set(normalized) & previous:
            raise ValueError("repeated query makes no progress")
        if len(prior) + len(plan.queries) > task.budget.max_queries:
            raise ValueError("query plan exceeds remaining task budget")
        batches = []
        if business is not None:
            business = QueryCompiler.for_task(business, task.objective, task_ref=f"task:{task.key}:{task_revision}", document_ids=task.sources.document_ids)
        for query in plan.queries:
            await execution.debit("queries")
            # Selectors come from the validated task. There is no model argument
            # that can broaden this hard scope or supply a different tenant.
            batch = await self.retrieval.retrieve_candidates(
                RetrievalRequest(query=query, strategy=plan.strategy, document_ids=task.sources.document_ids), execution.scope, execution.snapshot,
                **business_kwargs(business),
            )
            if any(hit.user_id != execution.scope.user_id or (
                task.sources.document_ids and hit.document_id not in task.sources.document_ids
            ) for hit in batch.hits):
                raise ValueError("retrieval violated task source scope")
            batches.append(batch)
        hits = {hit.child_id: hit for batch in batches for hit in batch.hits}
        summary = await execution.structured("retrieval_summary", {
            "task": task.model_dump(mode="json"), "candidates": [h.model_dump(mode="json") for h in hits.values()],
            "instructions": "Return candidate findings with child_id references. No arithmetic or factual acceptance.",
        }, CandidateSummary, light=True)
        criteria = {c.id for c in task.criteria}
        validate_findings(summary.findings, set(hits), criteria)
        if len(summary.findings) > task.output.max_items or any(g.criterion_id not in criteria for g in summary.gaps):
            raise ValueError("summary exceeds task output scope")
        return CandidateResult(
            origin_key=task.key, task_revision=task_revision, input_version=input_version, round_id=round_id,
            criterion_ids=tuple(c.id for c in task.criteria), candidates=tuple(batches),
            findings=summary.findings, gaps=summary.gaps, queries=plan.queries,
            context={"queries": [*prior, *plan.queries], "strategies": [*strategies, *[plan.strategy] * len(plan.queries)],
                     "summary": [f.model_dump(mode="json") for f in summary.findings]},
        )


def _grade_schema(bundle: PreparedBundle) -> type[GradeResult]:
    """Check the exact bundle inside the model gateway's bounded repair path."""
    def check_grade(self: GradeResult) -> GradeResult:
        validate_grade(self, bundle)
        if (self.decision != "sufficient" and not self.gaps
                and all(c.status == "supported" for c in self.coverage)):
            raise ValueError("All criteria supported with no gap. Identify a real gap or use sufficient.")
        if self.decision == "sufficient" and self.gaps:
            raise ValueError("Sufficient evidence cannot have unresolved gaps.")
        return self

    return create_model(
        GradeResult.__name__, __base__=GradeResult,
        __validators__=dict[str, Any](check_grade=model_validator(mode="after")(check_grade)),
        bundle_hash=(SkipJsonSchema[str], Field(default_factory=lambda: bundle.bundle_hash)),
    )


class GroupGrader:
    async def grade(self, bundle: PreparedBundle, execution: Execution, *, source_contracts: Sequence[dict[str, Any]] = ()) -> GradeResult:
        grade = await execution.structured("evidence_grader", {
            "question": getattr(execution, "question", ""),
            "bundle_hash": bundle.bundle_hash, "criteria": [c.model_dump(mode="json") for c in bundle.criteria],
            "evidence": bundle.packed.rendered_context, "evidence_ids": list(bundle.packed.manifest),
            "evidence_requirements": [r.model_dump(mode="json") for r in bundle.packed.evidence_requirements],
            "scope_evidence_missing": bundle.packed.scope_evidence_missing,
            "evidence_manifest": model_evidence_manifest(bundle.packed.manifest),
            "source_contracts": list(source_contracts),
            "instructions": (
                "Judge every criterion against original evidence. Omit bundle_hash. Identify which "
                "sources jointly support each claim, including context, definitions and exclusions. Use context_links to bind separate supporting passages. "
                "Check attribution, applicability, versions, table headers and units. Never combine a "
                "value with context from a different version. Distinguish competing evidence from "
                "different scopes. Report conflicts or gaps with concrete next searches. Missing "
                "evidence cannot establish a negative fact. Metadata and user profiles are not evidence. "
                "Mark sufficient only when all required criteria are supported. Grade retrieval inputs "
                "without doing arithmetic. Set requires_calculation if the user's goal requires a "
                "derived number, even when you have found all the necessary inputs."
            ),
        }, _grade_schema(bundle), light=True)
        validate_grade(grade, bundle)
        return GradeResult.model_validate(grade.model_dump())


class AnalysisDraft(CandidateSummary):
    calculations: tuple[CalculationRequest, ...] = Field(default=(), max_length=16)


def analysis_schema(max_items: int, *, question: str = "", evidence_refs: set[str] | None = None,
                    inputs: Sequence[EvidenceInput] | None = None, allow_calculations: bool = True) -> type[AnalysisDraft]:
    """Check output quota and user-input bindings inside the bounded repair path."""
    # A model selects a source by its published ID. Only the server owns its
    # digest. Conflicting IDs need an explicit digest, never first-match binding.
    bindings: dict[str, set[str]] = {}
    for source in inputs or ():
        for ref in source.supported_refs():
            bindings.setdefault(ref, set()).add(source.grade.bundle_hash)
    if question:
        bindings["query"] = {content_hash({"question": question})}

    class SelectedOperand(Operand):
        bundle_hash: SkipJsonSchema[str]

        @model_validator(mode="before")
        @classmethod
        def bind_source(cls, raw: Any) -> Any:
            if isinstance(raw, dict) and "bundle_hash" not in raw and isinstance(raw.get("evidence_ref"), str):
                matches = bindings.get(raw["evidence_ref"], set())
                if len(matches) != 1:
                    raise ValueError("operand source must identify exactly one accepted bundle")
                return {**raw, "bundle_hash": next(iter(matches))}
            return raw

    # With ambiguous IDs preserve the explicit binding contract in the schema.
    model_draft = AnalysisDraft
    if inputs is not None and all(len(matches) == 1 for matches in bindings.values()):
        request_type = create_model("SelectedCalculation", __base__=CalculationRequest,
            operands=(tuple[SelectedOperand, ...], Field(min_length=1, max_length=16)))
        model_draft = create_model("SelectedDraft", __base__=AnalysisDraft,
            calculations=(GenericAlias(tuple, (request_type, ...)), Field(default=(), max_length=16)))

    def output_budget(self: AnalysisDraft) -> AnalysisDraft:
        errors = []
        if self.calculations and not allow_calculations:
            errors.append("task does not authorize calculation")
        if len(self.findings) + len(self.calculations) > max_items:
            errors.append(f"findings plus calculations must total at most {max_items}; {len(self.calculations)} calculations already consume that many slots. Omit explanatory findings, using findings=[] when calculations fill the quota")
        if question:
            for calculation in self.calculations:
                for operand in calculation.operands:
                    if operand.source_kind == "user_input":
                        try:
                            validate_user_operand(operand, question)
                        except ValueError as error:
                            errors.append(str(error))
        if evidence_refs is not None:
            allowed = set(evidence_refs)
            if question and any(o.source_kind == "user_input" for c in self.calculations for o in c.operands):
                allowed.add("query")
            if any(not set(f.evidence_refs) <= allowed for f in self.findings):
                errors.append("finding source is not in the permitted evidence; cite accepted evidence IDs for document-derived findings. query is only for user-input arithmetic, not calculations based on documents")
        if inputs is not None:
            verified = []
            for request in self.calculations if allow_calculations else ():
                try:
                    verified.append(calculate(request, inputs, question=question))
                except OperandBindingError as error:
                    errors.append(str(error))
                except ValueError:
                    # Missing operands still become explicit gaps in the
                    # executor; they never authorize extra numeric claims.
                    pass
            unknown = analysis_unknown_numbers(self.findings, verified, inputs, question)
            if unknown:
                errors.append(f"unsupported numeric claims {unknown}: omit derived numbers absent from sources and verified calculations")
        if errors:
            raise ValueError("; ".join(dict.fromkeys(errors)))
        return self

    return create_model("BoundedAnalysisDraft", __base__=model_draft,
        __validators__=dict[str, Any](output_budget=model_validator(mode="after")(output_budget)))


class AnalysisResult(Contract):
    task_key: Key
    task_revision: int = 1
    input_version: int = 1
    round_id: int = 1
    dependency_results: dict[str, str]
    status: Literal["completed", "needs_input"]
    findings: tuple[Finding, ...]
    calculations: tuple[VerifiedCalculation, ...]
    gaps: tuple[Gap, ...]
    context: dict[str, Any]


class AnalysisAgent:
    async def execute(
        self, task: TaskSpec, inputs: Sequence[EvidenceInput], context: dict[str, Any], execution: Execution, *,
        dependency_results: dict[str, str], task_revision: int = 1, input_version: int = 1, round_id: int = 1,
    ) -> AnalysisResult:
        if task.agent_type != "analysis" or (inputs and "read_evidence" not in task.tools.allowed):
            raise ValueError("analysis role requires read_evidence")
        question = getattr(execution, "question", "")
        if (not inputs and not question) or {i.result_ref for i in inputs} != set(dependency_results.values()):
            raise ValueError("analysis must pin every dependency result")
        for value in inputs:
            validate_grade(value.grade, value.bundle)
            if task.sources.document_ids and not {e.document_id for e in value.bundle.packed.items} <= set(task.sources.document_ids):
                raise ValueError("analysis evidence exceeds source scope")
        allowed = {r for i in inputs for c in i.grade.coverage if c.status == "supported" for r in c.evidence_refs}
        draft = await execution.structured("analysis", {
            "task": task.model_dump(mode="json"), "context": context,
            "inputs": [v.for_model() for v in inputs],
            "user_input": {"question": question, "input_hash": content_hash({"question": question}), "evidence_ref": "query"},
            "instructions": (
                "Interpret the goal using accepted originals. Check meaning, dimensions, applicable rules, "
                "scope, comparability and order. Use the actual headers, row labels and definitions. "
                "List rule evidence in support_refs and any separate same-version operand context in context_refs. If information is missing or conflicting, report directed gaps. "
                "Submit calculations with exact contiguous quotes and copied source metadata. Use "
                "source_kind=user_input and evidence_ref=query only for numbers "
                "in the current question. For those operands use verbatim metadata or unit=number, "
                "entity=user_input, period=unspecified. Use evidence_ref from the supported passages. Omit source hashes unless explicitly required by the schema. "
                "Choose the operation and order. For expression use formula with zero-based operand variables "
                "v0, v1, etc., parentheses and arithmetic operators only. Never invent constants. "
                "The executor supplies calculation findings. Do not repeat their results. "
                "Other findings must cite accepted evidence. Attach limitations to any inference."
            ),
        }, analysis_schema(task.output.max_items, question=question, evidence_refs=allowed, inputs=inputs,
                           allow_calculations="calculate" in task.tools.allowed))
        if draft.calculations and "calculate" not in task.tools.allowed:
            raise ValueError("task does not authorize calculation")
        criteria = {c.id for c in task.criteria}
        verified = []
        gaps = list(draft.gaps)
        if any(g.criterion_id not in criteria for g in gaps):
            raise ValueError("analysis gap is outside task scope")
        if len({c.id for c in draft.calculations}) != len(draft.calculations):
            raise ValueError("duplicate calculation key")
        for request in draft.calculations:
            if not set(request.criterion_ids) <= criteria:
                raise ValueError("calculation exceeds task scope")
            try:
                verified.append(calculate(request, inputs, question=question))
            except ValueError as error:
                gaps.append(Gap(criterion_id=request.criterion_ids[0], description=str(error), search_direction="Retrieve the missing comparable source operands"))
        # Match durable submission: query provenance becomes available only
        # after user-input operands have actually passed source validation.
        if any(o.source_kind == "user_input" for calculation in verified for o in calculation.operands):
            allowed.add("query")
        if any(f.kind == "calculation" for f in draft.findings):
            raise ValueError("calculation findings are generated by the executor")
        if analysis_unknown_numbers(draft.findings, verified, inputs, question):
            raise ValueError("unsupported numeric claims in analysis findings")
        validate_findings(draft.findings, allowed, criteria, calculations={c.id for c in verified})
        findings = [*draft.findings, *(calculation_finding(c) for c in verified)]
        if len(findings) > task.output.max_items:
            raise ValueError("analysis output exceeds contract")
        if task.calculation_required and not verified and not gaps:
            gaps.append(Gap(criterion_id=task.criteria[0].id, description="Required calculation missing"))
        if not findings and not gaps:
            gaps.append(Gap(criterion_id=task.criteria[0].id, description="No supported analysis findings"))
        return AnalysisResult(
            task_key=task.key, task_revision=task_revision, input_version=input_version, round_id=round_id,
            dependency_results=dependency_results, status="needs_input" if gaps else "completed",
            findings=tuple(findings), calculations=tuple(verified), gaps=tuple(gaps),
            context={"summary": [f.model_dump(mode="json") for f in findings]},
        )
