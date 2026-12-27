"""Literal, affirmative policy clauses in original source text, never search metadata."""

import re


def applicability_pattern(company: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?:^|[。；\n])(?:本(?:制度|办法|规定|政策|细则|标准))?(?:仅)?适用于{re.escape(company)}"
        r"(?!以外|之外|除外|子公司|客户|供应商)"
    )


def policy_text(text: str) -> str:
    return re.sub(r"[^\S\n]", "", text)
