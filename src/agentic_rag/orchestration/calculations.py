"""Verified arithmetic over explicit, immutable source references."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import Field, PlainSerializer, model_validator

from agentic_rag.orchestration.assessment import validate_grade
from agentic_rag.orchestration.contracts import Contract, Finding, GradeResult, Key, PreparedBundle, Text, content_hash
from agentic_rag.orchestration.numeric_grounding import contains_operand, evidence_text, unsupported_numbers
from agentic_rag.query.calculator import SafeCalculator


class EvidenceInput(Contract):
    result_ref: Key
    bundle: PreparedBundle
    grade: GradeResult

    def supported_refs(self) -> set[str]:
        return {r for c in self.grade.coverage if c.status == "supported" for r in c.evidence_refs}

    def for_model(self) -> dict[str, Any]:
        """Send accepted passages with original table structure and source identity."""
        packed = self.bundle.packed
        fields = {"content", "evidence_id", "document_id", "document_version_id", "heading_path",
                  "covered_target_ids", "source_kind", "supports_claim_ids", "support_source_refs"}
        supported = self.supported_refs()
        return {
            "result_ref": self.result_ref,
            "grade": self.grade.model_dump(mode="json"),
            "bundle": {
                "criteria": [c.model_dump(mode="json") for c in self.bundle.criteria],
                "packed": {
                    "items": [item.model_dump(mode="json", include=fields) for item in packed.items
                              if item.evidence_id in supported],
                    "evidence_requirements": [r.model_dump(mode="json") for r in packed.evidence_requirements],
                    "scope_evidence_missing": list(packed.scope_evidence_missing),
                },
            },
        }


def _wire_value(value: Decimal) -> float | str:
    """Preserve historical JSON numbers and hashes when a float round-trips exactly."""
    number = float(value)
    return number if Decimal(str(number)) == value else str(value)


Amount = Annotated[Decimal, Field(allow_inf_nan=False), PlainSerializer(_wire_value, when_used="json")]


class Operand(Contract):
    source_kind: Literal["evidence", "user_input"] = Field(default="evidence", description="Use user_input only for query.")
    value: Amount = Field(description="Literal numeric value as printed, without grouping or unit. Preserve exact decimals as strings.")
    evidence_ref: Key
    bundle_hash: str = Field(description="Copy the source grade.bundle_hash or user_input.input_hash.")
    quote: Text = Field(description="Verbatim contiguous passage containing the complete numeric token.")
    unit: Text = Field(max_length=128, description="Copy the unit, including %, or use number if unitless.")
    entity: Text = Field(description="Copy the source label or use unspecified. User arithmetic may use user_input.")
    period: Text = Field(description="Copy the period if present or use unspecified.")
    context_refs: tuple[Key, ...] = Field(default=(), max_length=8, exclude_if=lambda v: not v,
        description="Accepted evidence IDs in this bundle and document version for separate headings or scope.")

    @model_validator(mode="after")
    def query_binding(self) -> Operand:
        if (self.evidence_ref == "query") != (self.source_kind == "user_input"):
            raise ValueError("query operands require source_kind=user_input; external operands require source_kind=evidence")
        if self.source_kind == "user_input" and self.context_refs:
            raise ValueError("user input cannot borrow document metadata")
        if len(self.value.as_tuple().digits) > 48 or abs(int(self.value.as_tuple().exponent)) > 64:
            raise ValueError("operand precision exceeds calculator bound")
        return self


class CalculationRequest(Contract):
    id: Key
    operation: Literal[
        "sum", "mean", "difference", "subtract", "product", "divide", "ratio",
        "growth_percent", "percentage", "expression",
    ] = Field(description=(
        "difference=v1-v0, ratio=v1/v0, growth_percent=(v1-v0)/v0 as %. "
        "subtract=v0-v1, divide=v0/v1, percentage=v0/v1 as %. "
        "sum, mean and product use all operands. Percent factors are scaled on multiplication or division."
    ))
    operands: tuple[Operand, ...] = Field(min_length=1, max_length=16)
    criterion_ids: tuple[Key, ...] = Field(min_length=1, max_length=32)
    formula: str = Field(default="", max_length=512, exclude_if=lambda v: not v, description=(
        "For operation=expression only. Use v0, v1, ... in operand order with + - * / and parentheses. "
        "No literals or calls. Bind each constant to its own source operand."
    ))
    support_refs: tuple[Key, ...] = Field(default=(), max_length=16, exclude_if=lambda v: not v,
        description="Approved evidence IDs for any additional rule, formula or premise used.")

    @model_validator(mode="after")
    def formula_contract(self) -> CalculationRequest:
        if bool(self.formula.strip()) != (self.operation == "expression"):
            raise ValueError("supply formula exactly when operation is expression")
        if len(self.source_refs()) > 32:
            raise ValueError("calculation exceeds the finding source limit")
        return self

    def source_refs(self) -> tuple[str, ...]:
        refs = [r for operand in self.operands for r in (operand.evidence_ref, *operand.context_refs)]
        return tuple(dict.fromkeys([*refs, *self.support_refs]))


class VerifiedCalculation(CalculationRequest):
    expression: str
    value: Amount
    unit: str


class OperandBindingError(ValueError):
    """A malformed source reference that the model can repair within its budget."""


def validate_user_operand(operand: Operand, question: str) -> None:
    errors = []
    if (not question or operand.evidence_ref != "query" or operand.bundle_hash != content_hash({"question": question})
            or operand.quote not in question):
        errors.append("operand is not bound to the original user input")
    for name, value, generic in (
        ("unit", operand.unit, "number"), ("entity", operand.entity, "user_input"), ("period", operand.period, "unspecified"),
    ):
        if value != generic and value not in question:
            errors.append(f"operand metadata {name}={value!r} is absent from the original user input; copy its exact label or use {name}={generic!r}")
    if errors:
        raise OperandBindingError("; ".join(errors))


def _document_source(operand: Operand, source: EvidenceInput) -> str:
    supported = source.supported_refs()
    items = {item.evidence_id: item for item in source.bundle.packed.items if item.evidence_id in supported}
    item = items.get(operand.evidence_ref)
    if item is None or operand.quote not in item.content:
        raise ValueError("operand quote is absent from accepted evidence")
    context = [*item.heading_path, operand.quote]
    for ref in operand.context_refs:
        other = items.get(ref)
        if other is None or (other.document_id, other.document_version_id) != (item.document_id, item.document_version_id):
            raise OperandBindingError("operand context must reference accepted evidence from the same document version")
        context.extend([*other.heading_path, other.content])
    for label, generic in ((operand.unit, "number"), (operand.entity, "unspecified"), (operand.period, "unspecified")):
        if label != generic and not any(label in text for text in context):
            raise OperandBindingError("operand entity/period/unit lacks source context; copy from quote, heading or context_refs")
    return item.content


def calculate(request: CalculationRequest, inputs: Sequence[EvidenceInput], *, question: str = "") -> VerifiedCalculation:
    indexed = {}
    allowed: set[str] = set()
    for source in inputs:
        validate_grade(source.grade, source.bundle)
        indexed[source.grade.bundle_hash] = source
        allowed.update(source.supported_refs())
    if not set(request.support_refs) <= allowed:
        raise OperandBindingError("calculation support must reference accepted evidence")
    for operand in request.operands:
        if operand.source_kind == "user_input":
            validate_user_operand(operand, question)
            text = question
        else:
            bound = indexed.get(operand.bundle_hash)
            if bound is None:
                raise OperandBindingError("operand refers to an unaccepted bundle; copy the source grade.bundle_hash")
            text = _document_source(operand, bound)
        if not contains_operand(text, operand.quote, operand.value, operand.unit):
            raise ValueError("operand value is absent from its source quote or its percentage unit is missing")

    bindings = [(o.value, o.unit) for o in request.operands]
    op = request.operation
    names = [f"v{i}" for i in range(len(bindings))]
    if op == "expression":
        formula = request.formula
    elif op in {"sum", "mean", "product"}:
        formula = ("*" if op == "product" else "+").join(names)
        if op == "mean":
            # The cardinality is computed from the validated inputs, never supplied by the model.
            formula = f"({formula})/v{len(names)}"
            bindings.append((Decimal(len(names)), "number"))
    else:
        if len(bindings) != 2:
            raise ValueError("binary operation requires two operands")
        if op in {"ratio", "growth_percent", "percentage"} and bindings[0][1] != bindings[1][1]:
            raise ValueError("ratio and percentage require matching units")
        formula = {
            "difference": "v1-v0", "ratio": "v1/v0", "growth_percent": "(v1-v0)/v0",
            "subtract": "v0-v1", "divide": "v0/v1", "percentage": "v0/v1",
        }[op]
    percent = op in {"growth_percent", "percentage"} or (op == "mean" and bindings[0][1] in {"%", "％"})
    result = SafeCalculator().evaluate_bound(formula, bindings, as_percent=percent)
    return VerifiedCalculation(**request.model_dump(), expression=result.expression, value=result.value,
                               unit="ratio" if op == "ratio" else result.unit)


def calculation_finding(calculation: VerifiedCalculation) -> Finding:
    return Finding(
        statement=f"{calculation.id}: {calculation.expression} = {calculation.value:f} {calculation.unit}",
        kind="calculation", evidence_refs=calculation.source_refs(),
        calculation_refs=(calculation.id,), criterion_ids=calculation.criterion_ids,
    )


def analysis_unknown_numbers(findings: Sequence[Finding], calculations: Sequence[VerifiedCalculation],
                             inputs: Sequence[EvidenceInput], question: str) -> list[str]:
    """Only the passages and calculations attributed to each finding can support it."""
    unknown = set()
    for finding in findings:
        sources = [question] if "query" in finding.evidence_refs else []
        for value in inputs:
            refs = value.supported_refs().intersection(finding.evidence_refs)
            sources.extend(evidence_text(item.model_dump(mode="json")) for item in value.bundle.packed.items
                           if item.evidence_id in refs)
        verified = [c.model_dump(mode="json") for c in calculations if c.id in finding.calculation_refs
                    and set(c.source_refs()) <= set(finding.evidence_refs)]
        unknown.update(unsupported_numbers("\n".join((finding.statement, *finding.limitations)), sources, verified))
    return sorted(unknown)
