"""Keep explicit user constraints when the supervisor shortens a search query."""

from __future__ import annotations

import re
from typing import Any

from agentic_rag.orchestration.period_comparison import planned_calculation
from agentic_rag.retrieval.query_compiler import preserve_company, single_company, single_identifier


def scoped_lookup(question: str) -> bool:
    """A named source or dated entity plus one literal lookup is enough to search."""
    text = re.sub(r"\s+", "", question)
    years = re.findall(r"\d{4}年", text)
    company = single_company(question)
    title = re.findall(r"《[^《》]+》", text)
    if len(years) > 1 or len(title) > 1 or text.count("公司") > 1:
        return False
    if not title and not (company and years):
        return False
    if re.search(
        r"这项|那项|这次|那次|上述|该项|比较|对比|相较|分别|分析|计算|推算|合计|增长|增加|差额|变化|下降|同比|环比",
        text,
    ):
        return False
    # Conjunctions in one document or one section title do not imply multiple tasks.
    if re.fullmatch(
        r"[^，,。？！?；;“”]+中[，,]?“[^“”]+”(?:有|是)?(?:哪些|什么)[^，,。？！?；;]{0,12}[？?]?", text
    ):
        return True
    # A value with its unit is one measurement.
    text = re.sub(r"[？?，,]单位(?:是什么|是多少|呢)[？?]?$", "", text)
    target = text.split(company, 1)[-1] if company else text
    if title:
        target = target.replace(title[0], "")
    return bool(
        re.fullmatch(
            r"[^？?。，,；;、和与及或]{3,}(?:多少|几|什么|哪些)[^？?。，,；;、和与及或]{0,6}[？?]?", target
        )
    )


_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_YEAR_ONLY = re.compile(r"(?:那|那么|换成|再看)?\s*((?:19|20)\d{2})\s*年?(?:的呢|呢|如何)?[？?。]?")
_DERIVATION = re.compile(
    r"相差|差额是?多少|差了多少|算[出下一]|(?:请|帮我)计算|(?:增长|增加|降低|下降|减少)了?多少|"
    r"\d\s*[+×÷*/−]\s*\d|\b(?:calculate|compute|difference between|how much more)\b",
    re.I,
)


def needs_analysis(question: str) -> bool:
    """An obligation on finish, never authority to choose a tool."""
    return bool(_DERIVATION.search(question) or planned_calculation(question))


def resolve_followup(question: str, history: tuple[dict[str, Any], ...]) -> str:
    """Only carry an unambiguous year substitution from the same user's question."""
    requested = _YEAR_ONLY.fullmatch(question.strip())
    if requested:
        for turn in reversed(history):
            if turn["role"] != "user":
                continue
            prior = turn["content"].strip()
            if _YEAR_ONLY.fullmatch(prior):
                continue
            if (
                not turn.get("truncated")
                and len(prior) <= 500
                and prior.count("公司") <= 1
                and len(_YEAR.findall(prior)) == 1
                and not re.search(r"\d", _YEAR.sub("", prior))
                and re.search(r"年报|报告|收入|营收|公司|《", prior)
            ):
                return _YEAR.sub(requested[1], prior)
            break
    return question


def bound_query(data: dict[str, Any], query: str) -> str:
    """Do not let a rewrite remove or change explicit lookup targets."""
    question = data.get("resolved_question", data["question"])
    years = set(_YEAR.findall(question))
    identifier = single_identifier(question)
    if (
        question != data["question"]
        or (years and years != set(_YEAR.findall(query)))
        or (identifier and identifier not in query)
        or ("公司" in question and "公司" not in query)
        or ("年报" in question and "年报" not in query)
    ):
        return question
    company = single_company(question)
    if company and "公司" in query and company not in query:
        return question
    return preserve_company(query, question)
