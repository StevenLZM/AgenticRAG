"""A deliberately small arithmetic evaluator for research observations."""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import cast


class UnsafeExpression(ValueError):
    """Raised for syntax or arithmetic outside the safe numeric subset."""


@dataclass(frozen=True)
class BoundResult:
    value: Decimal
    unit: str
    expression: str


@dataclass(frozen=True)
class _Term:
    """Keep rational intermediates and opaque source units until display."""

    value: Fraction
    units: Counter[str]
    expression: str

    def factor(self) -> _Term:
        if self.units == {"%": 1}:
            return _Term(self.value / 100, Counter(), f"({self.expression}/100)")
        return self

    def combine(self, op: ast.operator, other: _Term) -> _Term:
        if isinstance(op, (ast.Add, ast.Sub)):
            if self.units != other.units:
                raise UnsafeExpression("addition and subtraction need matching units")
            subtract = isinstance(op, ast.Sub)
            value = self.value - other.value if subtract else self.value + other.value
            return _Term(value, self.units, f"({self.expression}{'-' if subtract else '+'}{other.expression})")
        left, right = self.factor(), other.factor()
        units = left.units.copy()
        if isinstance(op, ast.Mult):
            units.update(right.units)
            return _Term(left.value * right.value, units, f"({left.expression}*{right.expression})")
        if isinstance(op, ast.Div):
            if not right.value:
                raise UnsafeExpression("division by zero")
            units.subtract(right.units)
            return _Term(left.value / right.value, units, f"({left.expression}/{right.expression})")
        raise UnsafeExpression("formula operators must be +, -, * or /")

    def display_unit(self) -> str:
        def parts(sign: int) -> str:
            return "*".join(u if n == sign else f"{u}^{abs(n)}"
                            for u, n in sorted(self.units.items()) if n * sign > 0)
        numerator, denominator = parts(1), parts(-1)
        if not denominator:
            return numerator or "number"
        return f"{numerator or '1'}/({denominator})"


class SafeCalculator:
    """Two separate grammars for literal arithmetic and source-bound formulas."""

    def __init__(self, *, max_magnitude: float = 1_000_000_000_000) -> None:
        if not math.isfinite(max_magnitude) or max_magnitude <= 0:
            raise ValueError("max_magnitude must be positive")
        self._max_magnitude = max_magnitude

    @staticmethod
    def _parse(expression: str) -> ast.expr:
        if not isinstance(expression, str) or not expression.strip() or len(expression) > 1_000:
            raise UnsafeExpression("expression must be a bounded non-empty string")
        try:
            parsed = ast.parse(expression.strip(), mode="eval")
        except (SyntaxError, ValueError, RecursionError) as error:
            raise UnsafeExpression("invalid arithmetic syntax") from error
        if sum(1 for _ in ast.walk(parsed)) > 256:
            raise UnsafeExpression("expression exceeds complexity limit")
        return parsed.body

    def evaluate(self, expression: str) -> int | float:
        return self._number(self._visit(self._parse(expression)))

    def evaluate_bound(
        self, formula: str, operands: Sequence[tuple[Decimal, str]], *, as_percent: bool = False,
    ) -> BoundResult:
        """Use only v0, v1, ... from the caller. Even numeric literals are forbidden."""
        if not 1 <= len(operands) <= 32 or not re.fullmatch(r"[v0-9+*/() \t-]{1,512}", formula):
            raise UnsafeExpression("invalid bound formula or operand count")
        terms: dict[str, _Term] = {}
        for index, (number, unit) in enumerate(operands):
            if (not number.is_finite() or len(number.as_tuple().digits) > 48
                    or abs(int(number.as_tuple().exponent)) > 64 or not 0 < len(unit) <= 128):
                raise UnsafeExpression("invalid bound number or unit")
            unit = "%" if unit == "％" else unit
            units = Counter() if unit in {"number", "ratio"} else Counter({unit: 1})
            literal = format(number, "f")
            if "." in literal:
                literal = literal.rstrip("0").rstrip(".")
            terms[f"v{index}"] = _Term(Fraction(number), units, literal)
        used: set[str] = set()

        def visit(node: ast.expr) -> _Term:
            if isinstance(node, ast.Name) and node.id in terms:
                used.add(node.id)
                term = terms[node.id]
            elif isinstance(node, ast.BinOp):
                term = visit(node.left).combine(node.op, visit(node.right))
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                term = visit(node.operand)
                if isinstance(node.op, ast.USub):
                    term = _Term(-term.value, term.units, f"(-{term.expression})")
            else:
                raise UnsafeExpression("formula requires only references v0, v1, ... to bound operands")
            if (abs(term.value) > self._max_magnitude or term.value.denominator.bit_length() > 256
                    or len(term.expression) > 2000):
                raise UnsafeExpression("numeric result exceeds calculator bound")
            return term

        result = visit(self._parse(formula))
        if used != terms.keys():
            raise UnsafeExpression("formula must use all supplied operands")
        unit = result.display_unit()
        if as_percent:
            if unit != "number" or abs(result.value * 100) > self._max_magnitude:
                raise UnsafeExpression("percentage needs a bounded, dimensionless ratio")
            result = _Term(result.value * 100, Counter(), f"({result.expression}*100)")
            unit = "%"
        with localcontext() as context:
            context.prec = 40
            value = Decimal(result.value.numerator) / Decimal(result.value.denominator)
        return BoundResult(value=value, unit=unit, expression=result.expression)

    def _visit(self, node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return self._number(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = self._visit(node.operand)
            return self._number(operand if isinstance(node.op, ast.UAdd) else -operand)
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
        ):
            left, right = self._visit(node.left), self._visit(node.right)
            try:
                if isinstance(node.op, ast.Add):
                    result = left + right
                elif isinstance(node.op, ast.Sub):
                    result = left - right
                elif isinstance(node.op, ast.Mult):
                    result = left * right
                elif isinstance(node.op, ast.Div):
                    result = left / right
                elif isinstance(node.op, ast.FloorDiv):
                    result = left // right
                elif isinstance(node.op, ast.Mod):
                    result = left % right
                else:
                    if abs(right) > 100 or (abs(left) > 1 and right > 40):
                        raise UnsafeExpression("exponent exceeds calculator bound")
                    result = left**right
            except (ArithmeticError, OverflowError) as error:
                raise UnsafeExpression("arithmetic operation failed") from error
            return self._number(result)
        raise UnsafeExpression("only numeric literals and arithmetic operators are allowed")

    def _number(self, value: object) -> int | float:
        if type(value) not in (int, float):
            raise UnsafeExpression("numeric result exceeds calculator bound")
        number = cast(int | float, value)
        if abs(number) > self._max_magnitude or not math.isfinite(number):
            raise UnsafeExpression("numeric result exceeds calculator bound")
        return number
