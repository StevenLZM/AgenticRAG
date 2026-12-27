"""Bind decimal literals to source text or independently verified arithmetic.

Subject attribution and numbers written in words still require semantic review.
"""
import re
from collections.abc import Iterator, Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from typing import Any

# Parse whole signed tokens in the original text before examining a quotation.
# Adjacent units, scientific notation, decimal fractions and grouping are valid.
NUMBER = re.compile(
    r"(?<![\d.])(?:[+\-−])?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+\-]?\d+)?"
    r"|(?<![\d.])(?:[+\-−])?\.\d+(?:[eE][+\-]?\d+)?"
)
PERCENT = re.compile(r"[ \t]*[%％]")


def _tokens(text: str) -> Iterator[tuple[re.Match[str], Decimal | None, bool]]:
    for match in NUMBER.finditer(text):
        literal = match[0].replace(",", "").replace("−", "-")
        try:
            number = Decimal(literal) if len(literal) <= 128 else None
        except InvalidOperation:
            number = None
        yield match, number, bool(PERCENT.match(text, match.end()))


def contains_operand(source: str, quote: str, value: Decimal, unit: str) -> bool:
    """Reject trimmed signs, decimal fragments, and quotes cut out of a larger number."""
    spans = [(m.start(), m.end()) for m, v, percent in _tokens(source)
             if v == value and (not percent or unit in {"%", "％"})]
    if not spans or not quote:
        return False
    # Work in source coordinates. Repeated passages may have different boundaries.
    offset = 0
    for start, end in spans:
        offset = source.find(quote, max(offset, end - len(quote), 0))
        if offset < 0:
            break
        if offset <= start:
            return True
    return False


def evidence_text(evidence: Mapping[str, Any]) -> str:
    """Use the same authorized heading context as operand verification."""
    return " ".join((evidence["content"], *evidence.get("heading_path", ())))


def rounded_value(value: Decimal, places: int) -> Decimal:
    with localcontext() as context:
        context.prec = max(28, len(value.as_tuple().digits) + abs(int(value.as_tuple().exponent)) + places + 1)
        return value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def unsupported_numbers(text: str, sources: Sequence[str], calculations: Sequence[Mapping[str, Any]]) -> list[str]:
    # A generated expression can contain structural constants. They do not
    # become evidence for unrelated claims just because a formula used them.
    known = {(value, percent) for source in sources for _, value, percent in _tokens(source) if value is not None}
    values: list[tuple[Decimal, Any]] = []
    for calculation in calculations:
        raw = str(calculation.get("value", ""))
        if len(raw) > 128:
            continue
        try:
            value = Decimal(raw)
        except InvalidOperation:
            continue
        if value.is_finite() and abs(int(value.as_tuple().exponent)) <= 128:
            values.append((value, calculation.get("unit")))
    text = re.sub(r"\[cite:[A-Za-z0-9_.:-]{1,80}\]", " ", text)
    text = re.sub(r"(?m)^([ \t]*(?:#{1,6}[ \t]+)?)\d+[.)][ \t]+", r"\1", text)
    unknown = set()
    for match, number, percent in _tokens(text):
        if number is None or abs(int(number.as_tuple().exponent)) > 128:
            unknown.add(match[0])
            continue
        places = max(0, -int(number.as_tuple().exponent))
        if (number, percent) not in known and not any(
            (unit is None or percent == (unit in {"%", "％"})) and number == rounded_value(value, places)
            for value, unit in values
        ):
            unknown.add(match[0])
    return sorted(unknown)
