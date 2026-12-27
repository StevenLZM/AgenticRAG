"""Bind annual per-person lodging ceilings to their approved applicability clauses."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from agentic_rag.orchestration.assessment import validate_grade
from agentic_rag.orchestration.contracts import TaskSpec
from agentic_rag.orchestration.period_comparison import comparison_plan, increase_periods
from agentic_rag.retrieval.policy_scope import applicability_pattern, policy_text
from agentic_rag.retrieval.query_compiler import single_company

if TYPE_CHECKING:
    from agentic_rag.orchestration.agents import EvidenceInput


@dataclass(frozen=True)
class AnnualCeiling:
    year: str
    site: str
    population: str
    tax: str
    amount: int
    quote: str
    bundle_hash: str
    evidence_ref: str
    scope_ref: str


# A complete affirmative clause, not a number anywhere in the paragraph.
_CEILING = re.compile(
    r"(?:^|[。；\n])\s*(?P<quote>(?P<year>\d{4})年\s*(?P<site>[\u4e00-\u9fff]{2,10})"
    r"住宿报销上限为\s*每人每晚\s*(?P<amount>[0-9]{1,9})\s*元(?:人民币)?"
    r"(?:[，,]\s*(?P<tax>含税|不含税))?)(?=[，,。；\n]|$)"
)
_SCOPE = re.compile(
    r"(?P<site>[\u4e00-\u9fff]{2,10})办公点的(?P<population>[\u4e00-\u9fff]{2,16})"
    r"[，,]自(?P<year>\d{4})年1月1日起(?:执行|生效|实施|施行)(?=[，,。；\n]|$)"
)


def _annual_ceiling(source: EvidenceInput, company: str, year: str) -> AnnualCeiling:
    # covered_target_ids are retrieval hints. Only grade.coverage grants a
    # particular criterion access to an amount and its scope.
    refs = {
        ref
        for c in source.grade.coverage
        if c.criterion_id == f"period-{year}" and c.status == "supported"
        for ref in c.evidence_refs
    }
    items = [i for i in source.bundle.packed.items if i.evidence_id in refs and i.source_kind == "parent_chunk"]
    applies = applicability_pattern(company)
    scopes = []
    amounts = []
    for item in items:
        text = policy_text(item.content)
        for m in applies.finditer(text):
            scope = _SCOPE.match(text, m.end())
            if scope and scope["year"] == year:
                scopes.append((item, scope))
        for amount in _CEILING.finditer(item.content):
            if amount["year"] == year:
                amounts.append((item, amount))
    if len(scopes) != 1:
        raise ValueError(f"need one approved {year} company applicability clause")
    scope_item, scope = scopes[0]
    matched = [
        (item, match)
        for item, match in amounts
        if (item.document_id, item.document_version_id)
        == (scope_item.document_id, scope_item.document_version_id)
    ]
    if len(matched) != 1 or matched[0][1]["site"] != scope["site"]:
        raise ValueError(f"need one {year} lodging ceiling matching the approved document, version and site")
    body, amount = matched[0]
    return AnnualCeiling(
        year,
        amount["site"],
        scope["population"],
        amount["tax"] or "",
        int(amount["amount"]),
        amount["quote"],
        source.bundle.bundle_hash,
        body.evidence_id,
        scope_item.evidence_id,
    )


def policy_operands(
    task: TaskSpec, question: str, inputs: Sequence[EvidenceInput]
) -> tuple[AnnualCeiling, AnnualCeiling] | None:
    """None leaves other tasks on their normal path. A failed binding needs evidence, never a guess."""
    if task.key != "period-difference" or "住宿报销上限" not in question:
        return None
    plan = comparison_plan(question)
    periods = increase_periods(question)
    company = single_company(question)
    if not plan or task != plan.tasks[1] or not periods or not company:
        return None
    baseline, current = periods
    # Other metrics, explicit selectors, restrictions or conversion requests
    # require their own evidence contracts.
    if not re.match(
        rf"{current}年(?:相较于?|相比于?|比){baseline}年的?(?:每人每晚)?住宿报销上限"
        r"(?:增加|增长|提高|上升)了?多少元(?:[？?，,。]|$)",
        re.sub(r"\s+", "", question[len(company) :]),
    ):
        return None
    if len(inputs) != 1 or inputs[0].grade.decision != "sufficient" or inputs[0].grade.gaps:
        raise ValueError("need a single fully approved two-period source group")
    source = inputs[0]
    validate_grade(source.grade, source.bundle)
    before = _annual_ceiling(source, company, baseline)
    after = _annual_ceiling(source, company, current)
    if (before.site, before.population, before.tax) != (after.site, after.population, after.tax):
        raise ValueError("annual lodging limits require the same site, population and tax basis")
    return before, after
