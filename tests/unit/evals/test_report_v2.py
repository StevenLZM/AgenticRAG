import pytest

from evals.agent_metrics_v2 import agent_metrics
from evals.report_v2 import build_formal_summary, write_formal_report
from tests.unit.evals.test_formal_eval_command import cases


def row(case, success=1, accuracy=.8):
    return {"case_id": case.case_id, "task_success": {"value": success}, "fields": {},
            "ragas": {"metrics": {"answer_correctness": {"status": "available", "value": accuracy}}},
            "context": {"fact_recall": .5}, "retrieval": {"union": {}}, "total_seconds": 3,
            "route": "research", "outcome": "completed", "research_rounds": 4, "retrieval_calls": 2}


def test_failures_remain_in_denominator_and_unknown_is_null():
    selected = cases()[:3]
    result = build_formal_summary(selected, [row(selected[0])], {selected[1].case_id: {"reason": "TimeoutError"}}, {})
    assert result["requested_cases"] == 3
    assert result["metrics"]["answer_correctness"]["evaluated"] == 1
    assert result["metrics"]["answer_correctness"]["total"] == 3
    assert result["conservative_task_success_rate"] == pytest.approx(1 / 3)
    assert result["metrics"]["context_recall"]["value"] is None
    assert result["pending_cases"] == 1
    assert result["production_release_accepted"] is False


def test_unscored_judge_never_turns_into_zero_or_success():
    selected = cases()[:1]
    value = row(selected[0], success=None)
    value["ragas"]["metrics"]["answer_correctness"] = {"status": "failed", "value": None}
    result = build_formal_summary(selected, [value], {}, {})
    assert result["metrics"]["answer_correctness"]["value"] is None
    assert result["metrics"]["task_success"]["value"] is None
    assert result["scoring_complete"] is False


def test_grounded_scores_and_judge_errors_have_separate_denominators():
    selected = cases()[:2]
    good, bad = row(selected[0]), row(selected[1], success=None)
    good["grounded"] = {"status": "available", "precision": 1, "recall": .5, "f1": 2 / 3}
    bad["grounded"] = {"status": "failed"}
    bad["failure_class"] = "judge_error"
    result = build_formal_summary(selected, [good, bad], {}, {})
    assert result["metrics"]["grounded_factual_precision"]["evaluated"] == 1
    assert result["metrics"]["grounded_factual_precision"]["total"] == 2
    assert result["failure_classes"] == {"judge_error": 1}
    assert result["eligible_for_tuning"] is False


def test_field_only_judge_failure_is_visible_in_scoring_failures():
    selected = cases()[:1]
    value = row(selected[0], success=None)
    value["fields"] = {"status": "failed", "reason": "unit_not_supported_by_quote", "all_critical_fields_pass": None}
    value["grounded"] = {"status": "available", "precision": 1, "recall": 1, "f1": 1}
    result = build_formal_summary(selected, [value], {}, {})
    assert result["scoring_failures"][selected[0].case_id]["critical_fields"]["reason"] == "unit_not_supported_by_quote"


@pytest.mark.parametrize("metrics", [{}, {"answer_correctness": {"status": "available", "value": .8}}])
def test_omitted_expected_metrics_are_not_scoring_complete(metrics):
    selected = cases()[:1]
    value = row(selected[0])
    value["ragas"]["metrics"] = metrics
    assert build_formal_summary(selected, [value], {}, {})["scoring_complete"] is False


def test_wall_budget_pending_separate_from_failure_and_conservative_macro():
    selected = [cases()[0], cases()[6]]
    value = row(selected[0])
    result = build_formal_summary(selected, [value], {selected[1].case_id: {"status": "pending", "reason": "wall_budget"}}, {})
    assert result["pending_cases"] == 1
    assert result["failed_cases"] == 0
    assert result["category_macro_coverage"]["task_success"] == {"evaluated_categories": 1, "total_categories": 2}
    assert result["conservative_category_task_success"] == .5


def test_dag_violations_and_rounds_are_not_retrieval_calls():
    trace = {"research_rounds": 5, "retrieval_calls": 2, "todos": [], "actions": [], "outcome": "completed",
             "todo_history": [{"todos": [{"id": "a", "status": "pending", "blocked_by": []},
                                           {"id": "b", "status": "in_progress", "blocked_by": ["a"]}]}],
             "retrieval_rounds": [{"query": "q", "target_ids": ["a"], "stages": {"rerank": ["x"]}},
                                  {"query": "q", "target_ids": ["b"], "stages": {"rerank": ["x"]}}]}
    metrics = agent_metrics(trace)
    assert metrics["dependency_violations"] == 1
    assert metrics["research_rounds"] == 5
    assert metrics["retrieval_calls"] == 2
    assert metrics["repeated_retrieval_rate"] == .5


def test_runtime_coverage_tracks_collection_and_judging_separately():
    selected = cases()[:6]
    good, bad = row(selected[0]), row(selected[1], 0)
    good.update(run_id="r1", ttft_seconds=.4, quality_status="passed", run_status="completed",
                execution_version="supervisor-v1", answer_mode="full", query_cost={"value": 1.0, "known_subtotal": 1.0})
    bad.update(run_id="r2", quality_status="failed", run_status="completed", execution_version="supervisor-v1",
               failure_class="quality_failed", failure_stage="quality", answer_mode="partial")
    failures = {
        selected[2].case_id: {"run_id": "r3", "failure_stage": "scoring", "trace_observed": True},
        selected[3].case_id: {"run_id": "r4", "failure_stage": "collection"},
        selected[4].case_id: {"query_status": "submitting", "failure_stage": "submission"},
        selected[5].case_id: {"status": "pending", "reason": "collection_circuit_open"},
    }
    summary = build_formal_summary(selected, [good, bad], failures, {"execution_version": "supervisor-v1"})
    assert summary["requested_cases"] == 6
    assert summary["submitted_cases"] == 4
    assert summary["observed_cases"] == 3
    assert summary["evaluated_cases"] == 2
    assert summary["unknown_cases"] == 4
    assert summary["observed_unknown_cases"] == 1
    assert summary["confirmed_successes"] == 1
    assert summary["conservative_task_success_rate"] == pytest.approx(1 / 6)
    assert summary["metrics"]["task_success"]["value"] == .5
    assert summary["uncertain_submissions"] == 1
    assert summary["failure_stages"] == {"quality": 1, "scoring": 1, "collection": 1, "submission": 1}
    assert summary["quality_statuses"] == {"passed": 1, "failed": 1}
    assert summary["run_statuses"] == {"completed": 2}
    assert summary["groups"]["execution_version"]["supervisor-v1"]["task_success"]["total"] == 6
    assert summary["ttft_seconds"]["p50"] == .4
    assert summary["ttft_seconds"]["p95"] == .4
    assert summary["ttft_seconds"]["evaluated"] == 1 and summary["ttft_seconds"]["total"] == 6
    assert summary["cost"]["value"] is None and summary["cost"]["evaluated"] == 1


@pytest.mark.parametrize("version", ["supervisor-v1", "supervisor-v2"])
def test_missing_supervisor_history_and_budget_are_unknown(version):
    result = agent_metrics({
        "execution_version": version, "outcome": "completed", "todo_history": None,
        "retrieval_rounds": [{"query": None, "stages": {"rerank": None}, "target_ids": ["a"]}],
    })
    assert result["budget_exhausted"] is None
    assert result["action_count"] is None
    assert result["dependency_violations"] is None
    assert result["repeated_retrieval_rate"] is None
    assert result["subagent_chunk_overlap"] is None
    assert result["supervisor_decisions"] is result["tool_call_count"] is result["model_operations"] is None


def test_tool_count_is_distinct_from_supervisor_decisions_and_model_operations():
    selected = cases()[:1]
    value = row(selected[0])
    value["agent_metrics"] = agent_metrics({
        "execution_version": "supervisor-v2", "supervisor_decisions": 1, "model_operations": 4,
        "tool_calls": [{"name": "todo_write"}, {"name": "spawn_agents"}],
    })
    metrics = build_formal_summary(selected, [value], {}, {})["agent_diagnostics"]
    assert metrics["tool_call_count"]["value"] == 2
    assert metrics["supervisor_decisions"]["value"] == 1
    assert metrics["model_operations"]["value"] == 4


def test_runtime_report_preserves_unknown_usage_and_true_zero(tmp_path):
    selected = cases()[:2]
    good, missing = row(selected[0]), row(selected[1])
    good.update(ttft_seconds=0.0, provider_requests={"status": "available", "requests": [
        {"input_tokens": 50, "output_tokens": 0, "status": "completed"}]})
    missing.update(provider_requests={"status": "incomplete", "requests": [
        {"input_tokens": 700, "output_tokens": None, "status": "unknown"}]})
    result = write_formal_report(tmp_path, selected, [good, missing], {}, {}, {}, verified=True)
    assert result["ttft_seconds"]["p95"] == 0.0
    assert result["provider_usage"]["evaluated"] == 1
    assert result["provider_usage"]["total"] == 2
    assert result["provider_usage"]["missing_rate"] == .5
    assert result["provider_usage"]["known_subtotal"] == {"input_tokens": 50, "output_tokens": 0, "requests": 1}
    assert result["provider_usage"]["value"] is None
    assert result["judge_cost"]["value"] == 0


def test_usage_and_cost_per_confirmed_success_include_failed_runs():
    selected = cases()[:2]
    good, bad = row(selected[0]), row(selected[1], 0)
    for sample in (good, bad):
        sample.update(query_cost={"value": .1, "known_subtotal": .1},
                      provider_requests={"status": "available", "requests": [
                          {"input_tokens": 10, "output_tokens": 2, "status": "completed"}]})
    result = build_formal_summary(selected, [good, bad], {}, {})
    assert result["cost"]["per_confirmed_success"] == .2
    assert result["provider_usage"]["missing_rate"] == 0
    assert result["provider_usage"]["value"] == {"input_tokens": 20, "output_tokens": 4, "requests": 2}


def test_verified_real_queries_include_reused_runs_but_do_not_count_new_posts_twice(tmp_path):
    selected = cases()[:5]
    old, new = row(selected[0]), row(selected[1], 0)
    old.update(run_id="old", run_status="completed", terminal_status="completed", answer_origin="model")
    new.update(run_id="new", run_status="completed", terminal_status="cannot_answer",
               answer_origin="controlled_response")
    failures = {
        selected[2].case_id: {"run_id": "lost", "failure_stage": "collection"},
        selected[3].case_id: {"query_status": "submitting", "failure_stage": "submission"},
        selected[4].case_id: {"run_id": "waiting", "status": "pending", "reason": "collection_circuit_open"},
    }
    posted = {selected[1].case_id, selected[2].case_id}
    args = tmp_path, selected, [old, new], failures, {}, {}
    running = write_formal_report(*args, new_submission_ids=posted)
    assert running["real_query_count"] == 0
    result = write_formal_report(*args, verified=True, new_submission_ids=posted)
    assert result["real_query_count"] == 2
    assert result["submitted_cases"] == 4 and result["uncertain_submissions"] == 1
    assert result["pending_cases"] == 1 and result["failed_cases"] == 2
    assert result["new_submissions"] == 2 and result["reused_runs"] == 2
    assert result["terminal_statuses"] == {"completed": 1, "cannot_answer": 1}
    assert result["answer_origins"] == {"model": 1, "controlled_response": 1}
    replay = write_formal_report(*args, verified=True, new_submission_ids=set())
    assert replay["real_query_count"] == 2
    assert replay["new_submissions"] == 0 and replay["reused_runs"] == 4
