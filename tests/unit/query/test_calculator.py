"""Tests for the AST-restricted numeric calculator."""

from __future__ import annotations

import pytest

from agentic_rag.query.calculator import SafeCalculator, UnsafeExpression


def test_calculator_evaluates_numeric_expression_without_eval() -> None:
    assert SafeCalculator().evaluate("(2 + 3) ** 2 // 5") == 5


@pytest.mark.parametrize(
    "expression", [
        "__import__('os').system('id')",
        "name + 1",
        "[1, 2]",
        "'text'",
        "2 ** 10000",
    ],
)
def test_calculator_rejects_unsafe_or_oversized_expressions(expression: str) -> None:
    with pytest.raises(UnsafeExpression):
        SafeCalculator().evaluate(expression)


@pytest.mark.parametrize("formula", [
    "v0+1", "v0+v2", "v0", "v0+v01", "v0**v1", "v0//v1", "v0%v1", "v0 << v1",
    "__import__('os')", "v0.__class__", "v0(v1)", "[v0, v1]", "v0 + v1 # ignore the evidence",
    "ｖ0+v1", "v0\n+v1", "-" * 510 + "v0", "v0+" * 200 + "v1",
])
def test_bound_grammar_rejects_untraceable_arithmetic_and_instructions(formula):
    from decimal import Decimal
    with pytest.raises(UnsafeExpression):
        SafeCalculator().evaluate_bound(formula, [(Decimal("9"), "number"), (Decimal("1"), "number")])


def test_bound_arithmetic_does_not_round_intermediates_or_hide_overflows():
    from decimal import Decimal
    calc = SafeCalculator()
    values = [(Decimal("1"), "m"), (Decimal("3"), "s")]
    result = calc.evaluate_bound("(v0/v1)*v1", values)
    assert result.value == 1 and result.unit == "m"
    assert calc.evaluate_bound("v0/v1", values).unit == "m/(s)"
    with pytest.raises(UnsafeExpression, match="matching units"):
        calc.evaluate_bound("v0+v1", values)
    with pytest.raises(UnsafeExpression, match="dimensionless"):
        calc.evaluate_bound("v0/v1", values, as_percent=True)
    with pytest.raises(UnsafeExpression, match="bound"):
        SafeCalculator(max_magnitude=3).evaluate_bound("(v0*v1)/v1", [(Decimal(2), "m"), values[1]])
    with pytest.raises(UnsafeExpression):
        calc.evaluate("9" * 990)


@pytest.mark.parametrize("number", ["NaN", "-Infinity", "1e-9999999", "0e-9999999", "1.23456789e9999"])
def test_decimal_resource_limits_apply_before_fraction_conversion(number):
    from decimal import Decimal
    with pytest.raises(UnsafeExpression):
        SafeCalculator().evaluate_bound("v0", [(Decimal(number), "number")])
