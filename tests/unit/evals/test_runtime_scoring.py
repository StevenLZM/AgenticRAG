"""The same published answer and evidence must receive the same formal score."""

import pytest

from evals.formal_command import score_case
from evals.report_v2 import scoring_complete
from evals.runtime_scoring import score_outcome, should_judge
from tests.unit.evals.test_formal_eval_command import cases


def trace(version, **overrides):
    return {
        "execution_version": version,
        "answer_protocol_version": {"supervisor-v1": "answer-v2", "supervisor-v2": "answer-v3"}.get(version, "answer-v1"),
        "answer_mode": "full",
        "quality_status": "passed",
        "run_status": "completed",
        "terminal_status": "completed",
        "run_id": "r",
        "answer": "470元/人/晚",
        "answer_origin": "model",
        "context_items": [],
        "retrieval_rounds": [],
        "research_rounds": None,
        "retrieval_calls": 0,
        "route": "research",
        "outcome": "completed",
        **overrides,
    }


class Judge:
    metadata_v2 = {}

    def __init__(self):
        self.answers = []

    async def verdict(self, case, answer):
        self.answers.append(answer)
        return {"fully_correct": True, "contradictions": [], "missing_facts": []}

    async def evaluate_v2(self, **kwargs):
        return {"metrics": {"answer_correctness": {"status": "available", "value": 1.0}}}


@pytest.mark.parametrize("version", ["query-v2", "supervisor-v1", "supervisor-v2"])
async def test_shared_independent_answer_verdict_and_delivery_fields(tmp_path, version):
    case = cases()[0].model_copy(update={"critical_fields": []})
    judge = Judge()
    source = trace(version)
    row = await score_case(case, source, judge, tmp_path, "binding")
    assert judge.answers == ["470元/人/晚"]
    assert row["task_success"]["value"] == 1
    assert row["failure_class"] is None and row["failure_stage"] is None
    for name in ("execution_version", "answer_protocol_version", "run_status", "terminal_status",
                 "quality_status", "answer_mode"):
        assert row[name] == source[name]


@pytest.mark.parametrize("quality,expected", [
    ("passed", 1), ("failed", 0), ("unavailable", None), ("pending", None), (None, None),
])
async def test_stream_completion_does_not_override_quality(tmp_path, quality, expected):
    case = cases()[0].model_copy(update={"critical_fields": []})
    source = trace("supervisor-v1", quality_status=quality, answer_mode="partial")
    judge = Judge()
    row = await score_case(case, source, judge, tmp_path, "binding")
    assert judge.answers == [source["answer"]]
    assert row["ragas"]["metrics"]["answer_correctness"]["value"] == 1.0
    assert row["task_success"]["value"] == expected
    assert row["outcome"] == row["run_status"] == "completed"
    assert row["answer_mode"] == "partial"
    if quality != "passed":
        assert row["failure_stage"] == "quality"


@pytest.mark.parametrize("updates", [
    {"outcome": "cannot_answer", "run_status": "failed", "failure_stage": "retrieval"},
    {"terminal_status": "interrupted"},
    {"outcome": "model_unavailable", "terminal_status": "cannot_answer"},
    {"answer": "  "},
    {"answer_mode": "clarification"},
])
async def test_non_answers_do_not_earn_refusal_credit_or_judge_calls(tmp_path, updates):
    case = cases()[0].model_copy(update={"critical_fields": [], "answerable": False})
    judge = Judge()
    row = await score_case(case, trace("supervisor-v1", **updates), judge, tmp_path, "binding")
    assert not judge.answers
    assert row["task_success"]["value"] == 0
    assert row["verdict"] is None and row["ragas"]["metrics"] == {}
    assert scoring_complete(case, row)
    if "failure_stage" in updates:
        assert row["failure_stage"] == updates["failure_stage"]


@pytest.mark.parametrize("mode", ["chat", "clarification", "user_input"])
async def test_non_evidence_modes_do_not_earn_refusal_credit_or_trigger_paid_judge(tmp_path, mode):
    case = cases()[0].model_copy(update={"critical_fields": [], "answerable": False})
    judge = Judge()
    source = trace("supervisor-v2", answer_mode=mode, quality_status="not_applicable")
    row = await score_case(case, source, judge, tmp_path, "binding")
    assert not judge.answers and not should_judge(row)
    assert row["verdict"] is None and row["ragas"]["metrics"] == {}
    assert row["quality_status"] == "not_applicable"
    assert row["task_success"]["value"] == 0 and row["failure_stage"] == "answer"
    assert scoring_complete(case, row)


async def test_query_graph_controlled_response_is_not_a_model_refusal(tmp_path):
    case = cases()[0].model_copy(update={"critical_fields": [], "answerable": False})
    judge = Judge()
    source = trace("query-v2", outcome="cannot_answer", terminal_status="cannot_answer",
                   answer_origin="controlled_response", answer_mode="capability_unavailable")
    row = await score_case(case, source, judge, tmp_path, "binding")
    assert not judge.answers
    assert row["task_success"]["value"] == 0
    assert scoring_complete(case, row)


@pytest.mark.parametrize("reason,stage", [
    ("router_unavailable", "routing"), ("retrieval_unavailable", "retrieval"),
    ("evidence_grader_unavailable", "evidence"), ("audit_failed", "quality"),
])
def test_runtime_outage_uses_internal_cause_instead_of_public_terminal(reason, stage):
    source = trace("query-v2", outcome=reason, terminal_status="cannot_answer",
                   answer_origin="controlled_response")
    result = score_outcome(cases()[0], source, None, {})
    assert result["failure_stage"] == stage
    assert result["failure_class"] == ("quality_failed" if stage == "quality" else "system_failure")
    assert result["task_success"]["value"] == 0


def test_missing_internal_quality_does_not_hide_independent_incorrect_answer():
    source = trace("supervisor-v1", quality_status="unavailable")
    case = cases()[0].model_copy(update={"critical_fields": []})
    verdict = {"fully_correct": False, "contradictions": ["incorrect amount"]}
    result = score_outcome(case, source, verdict, {})
    assert result["task_success"]["value"] == 0
    assert result["failure_class"] == "answer_incorrect"


async def test_legacy_trace_and_scored_row_use_the_same_judge_eligibility(tmp_path):
    source = trace("query-v2")
    for name in ("quality_status", "execution_version", "run_status", "terminal_status"):
        del source[name]
    case = cases()[0].model_copy(update={"critical_fields": []})
    row = await score_case(case, source, Judge(), tmp_path, "binding")
    assert should_judge(source) and should_judge(row)
    assert row["task_success"]["value"] == 1
    assert not scoring_complete(case, row)  # The test judge omitted required metrics.
