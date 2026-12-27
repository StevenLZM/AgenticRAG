"""Resolve a named inventory row from approved, version-matched ledger evidence."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

from agentic_rag.retrieval.query_compiler import single_company, single_identifier

if TYPE_CHECKING:
    from agentic_rag.orchestration.agents import EvidenceInput


@dataclass(frozen=True)
class LedgerKey:
    company: str
    year: str
    code: str


def ledger_key(question: str) -> LedgerKey | None:
    company = single_company(question)
    code = single_identifier(question)
    years = re.findall(r"(?<!\d)\d{4}年", question)
    if not company or not code or len(years) != 1 or not question.startswith(company):
        return None
    if len(question) > 200 or re.search(r"附件|仅限|仅用|比较|分别|分析|汇总|调整|预测|及其|金额|平均|差异", question):
        return None
    if not re.fullmatch(
        r"[^？?。；;、\n]+期末(?:库存|结存|余额)(?:数量)?(?:有|是|为)?(?:多少|几)[\u4e00-\u9fff]{0,2}"
        r"(?:[？?，,]\s*(?:请)?(?:说明|列出|给出|展示)计算(?:过程|公式|方法)?)?[？?。]?", question.strip()
    ):
        return None
    return LedgerKey(company, years[0], code)


@dataclass(frozen=True)
class BalanceRow:
    key: LedgerKey
    bundle_hash: str
    evidence_ref: str
    scope_ref: str
    quote: str
    unit: str
    amounts: tuple[int, int, int]
    closing: int


# Named columns, never a fixed cell offset or a number found in another row.
_COLUMNS = (("期初", "期初库存"), ("采购", "入库"), ("领用", "出库"), ("期末", "期末库存"))


def _cells(line: str) -> list[str]:
    return [v.strip() for v in line.strip().strip("|").split("|")]


def _rows(text: str, key: LedgerKey):
    header = None
    for line in text.splitlines():
        if "|" not in line:
            header = None
            continue
        cells = _cells(line)
        if cells[0].endswith(("编号", "代号", "编码", "型号", "代码")):
            header = cells
            continue
        if not header or cells[0] != key.code:
            continue
        if len(cells) != len(header) or len(header) != 5:
            raise ValueError("inventory row has unsupported or missing columns")
        columns = [re.fullmatch(r"(.+?)[（(]([^()（）]+)[)）]", re.sub(r"\s+", "", c)) for c in header[1:]]
        units = {c[2] for c in columns if c}
        if not all(columns) or len(units) != 1:
            raise ValueError("inventory columns require a common explicit unit")
        amounts = []
        for names in _COLUMNS:
            values = [v for c, v in zip(columns, cells[1:], strict=True) if c and c[1] in names]
            if len(values) != 1 or not re.fullmatch(r"\d{1,12}", values[0]):
                raise ValueError("inventory column absent, duplicated or not an integer")
            amounts.append(int(values[0]))
        yield line, units.pop(), amounts


def _matches_scope(content: str, key: LedgerKey) -> bool:
    # A substring can belong to a longer company name, a negation or a second
    # reporting period. A calculated balance needs one affirmative rule.
    text = re.sub(r"[^\S\n]+", "", content)
    prefix = r"(?:^|[\n。；：:])"
    owner = prefix + re.escape(key.company + key.year) + r"[^。；\n]*(?:台账|库存|清单)"
    rule = (r"期末(?:库存)?(?:等于|=)期初(?:库存)?(?:加|\+)(?:本期)?"
            r"(?:采购|入库)(?:减|[-−])(?:本期)?(?:领用|出库)")
    return (
        set(re.findall(r"\d{4}年", text)) == {key.year}
        and bool(re.search(owner, text))
        and len(re.findall(r"期末(?:库存)?(?:等于|=)", text)) == 1
        and bool(re.search(prefix + rule + r"(?:[。；\n]|$)", text))
    )


def balance_row(question: str, inputs: Sequence[EvidenceInput]) -> BalanceRow:
    key = ledger_key(question)
    if not key:
        raise ValueError("a single scoped inventory question is required")
    matches = []
    for source in inputs:
        if source.grade.decision != "sufficient":
            continue
        accepted = {ref for c in source.grade.coverage if c.status == "supported" for ref in c.evidence_refs}
        items = [e for e in source.bundle.packed.items if e.evidence_id in accepted]
        scopes = {}
        for item in items:
            if _matches_scope(item.content, key):
                scopes[(item.document_id, item.document_version_id)] = item.evidence_id
        for item in items:
            scope = scopes.get((item.document_id, item.document_version_id))
            if scope:
                for quote, unit, values in _rows(item.content, key):
                    opening, incoming, outgoing, closing = values
                    matches.append(BalanceRow(key, source.bundle.bundle_hash, item.evidence_id, scope,
                                              quote, unit, (opening, incoming, outgoing), closing))
    if len(matches) != 1:
        raise ValueError("need one exact inventory row with same-version scope, period and formula")
    return matches[0]
