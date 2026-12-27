from agentic_rag.orchestration.numeric_grounding import unsupported_numbers


def test_new_difference_needs_a_verified_calculation_even_when_it_is_correct():
    assert unsupported_numbers("30% exceeds 20% by 10 percentage points", ["100 120 200 260"],
                               [{"value": 20, "expression": "(120-100)/100*100"}, {"value": 30, "expression": "(260-200)/200*100"}]) == ["10"]


def test_rounding_and_display_markers_do_not_create_new_numeric_claims():
    assert unsupported_numbers("1. Growth is 33.33% [cite:123456]", ["2025 revenue 3 and 4"],
                               [{"value": 100 / 3, "expression": "(4-3)/3*100"}]) == []


def test_half_up_rounding_and_numbered_markdown_headings_are_supported():
    assert unsupported_numbers("## 1. Result\nRounded value: 2.68", [],
                               [{"value": 2.675, "expression": "5.35/2"}]) == []


def test_decimal_lists_are_not_read_as_thousands_separators():
    assert unsupported_numbers("Inputs: 1,2", ["Inputs: 1 and 2"], []) == []


def test_decimal_literals_without_an_integer_part_still_need_support():
    assert unsupported_numbers("Increase .1 percentage points", [], []) == [".1"]
    assert unsupported_numbers("Change -.1", ["-0.1"], []) == []


def test_quoted_fragments_never_turn_another_number_into_an_operand():
    from decimal import Decimal
    from agentic_rag.orchestration.numeric_grounding import contains_operand

    for source, quote in (("145", "45"), ("-45", "45"), ("45.9", "45"), ("0.45", "45"),
                          ("3,045", "45"), ("45e3", "45"), ("45%", "45")):
        assert not contains_operand(source, quote, Decimal(45), "number")
    assert contains_operand("145, then 45kg", "45", Decimal(45), "kg")
    assert contains_operand("145%, then 45%", "45", Decimal(45), "%")
    assert contains_operand("−0.34kg", "−0.34", Decimal("-0.34"), "kg")
    assert contains_operand("4.5e1", "4.5e1", Decimal(45), "number")


def test_unit_adjacent_literals_and_unsupported_percentages_are_checked():
    assert unsupported_numbers("共 25kg，收益 12%。", ["共 25kg，单价 12"], []) == ["12"]
    assert unsupported_numbers("0.02", ["2%"], []) == ["0.02"]
    assert unsupported_numbers("1.9e2kWh", ["190 kWh"], []) == []
    assert unsupported_numbers("50%", [], [{"unit": "kg", "value": 50}]) == ["50"]
    assert unsupported_numbers("50%", [], [{"unit": "%", "value": "49.99"}]) == []
    assert unsupported_numbers("7kg", ["-7kg"], []) == ["7"]


def test_expression_constants_invalid_citations_and_bad_records_do_not_authorize_numbers():
    assert unsupported_numbers("100", [], [{"value": 10, "expression": "(1/10)*100"}]) == ["100"]
    assert unsupported_numbers("[cite:irrelevant 42]", [], []) == ["42"]
    assert unsupported_numbers("2[cite:valid]3", ["23"], []) == ["2", "3"]
    assert unsupported_numbers("5", [], [{"value": "NaN"}, {"value": "1e9999999999"}, {"value": "abc"}]) == ["5"]
    assert unsupported_numbers("1e99999999999999999999", [], []) == ["1e99999999999999999999"]


def test_claim_precision_is_not_relaxed_by_an_unrelated_rounding():
    calc = {"value": "3.141592653589793238462643383279502884197"}
    assert unsupported_numbers("3.14159265358979323846", [], [calc]) == []
    assert unsupported_numbers("3.14159265358979323840", [], [calc]) == ["3.14159265358979323840"]
