"""Offline audit fixtures use the production scorer and report writer."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pytest

from agentic_rag.safety.context import DataEnvelope
from evals.answer_judge import answer_requests
from evals.corpus_snapshot import compare_live_snapshot, experiment_fingerprint
from evals.costs_v2 import Pricing, provider_requests
from evals.formal_command import read_json, score_case, write_json
from evals.gold_v2_models import CorpusSnapshot, canonical_hash
from evals.gold_v2_validation import load_gold_v2
from evals.report_v2 import write_formal_report
from evals.runtime_protocol import QUERY, SUPERVISOR, SUPERVISOR_V2
from tests.unit.evals.test_gold_v2_validation import gold_payload, snapshot_payload


class Judge:
    metadata_v2 = {}

    async def verdict(self, case, answer):
        return {"fully_correct": case.case_id == "one", "missing_facts": [], "contradictions": []}

    async def evaluate_v2(self, **kwargs):
        metrics = {}
        for name in answer_requests(kwargs["question"], kwargs["answer"], [], kwargs["reference_answer"], True):
            metrics[name] = {"status": "available", "value": 1.0}
            kwargs["on_metric"](name, metrics[name])
        return {"metrics": metrics}


@pytest.fixture
async def pair(tmp_path, request):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    corpus = inputs / "snapshot.json"
    write_json(corpus, snapshot_payload())
    snapshot = CorpusSnapshot.model_validate(read_json(corpus))
    dataset = inputs / "gold.jsonl"
    dataset.write_text("".join(json.dumps(dict(gold_payload(), case_id=key, critical_fields=[], derivation=None,
                                                 question="private-" + key)) + "\n" for key in ["one", "two"]))
    cases = load_gold_v2(dataset, snapshot)
    tariff = Path("evals/pricing/2026-10-01-peak-cny.json").resolve()
    pricing = Pricing.model_validate(read_json(tariff))
    for i, protocol in enumerate((QUERY, getattr(request, "param", SUPERVISOR))):
        root = tmp_path / str(i)
        fields = asdict(protocol)
        pre = {**compare_live_snapshot(snapshot, snapshot.model_dump()), **fields,
               "original_documents_verified": 1, "original_cases_verified": 2}
        snap = "runtime-" + str(i)
        gold = hashlib.sha256(dataset.read_bytes()).hexdigest()
        ids = [case.case_id for case in cases]
        fp = experiment_fingerprint(gold, snapshot.snapshot_id, str(i), "judge", ids, implementation_hash="impl",
            budget=None, live_fingerprint=pre["live_fingerprint"], mode="strict", source=None,
            answer_spec_sha256=None, runtime_protocol=fields, pricing_fingerprint=pricing.fingerprint)
        binding = {**fields, "schema_version": 2, "dataset": str(dataset), "corpus_snapshot": str(corpus),
                   "gold_sha256": gold, "corpus_snapshot_id": snapshot.snapshot_id, "split": "dev",
                   "case_ids": ids, "session_id": str(i), "provider_config_fingerprint": "models",
                   "pricing_path": str(tariff), "pricing_fingerprint": pricing.fingerprint, "answer_spec_sha256": None,
                   "implementation_hash": "impl", "judge_fingerprint": "judge", "retrieval_budget": None,
                   "snapshot_mode": "strict", "fingerprint": fp, "base_runtime_snapshot_id": str(i),
                   "runtime_config_snapshot_id": snap}
        write_json(root / "experiment.json", binding)
        write_json(root / "preflight.json", pre)
        rows, receipts = [], []
        for n, case in enumerate(cases):
            key = case.case_id
            raw = case.model_dump(mode="json")
            run_id = f"run{i}-{n}"
            write_json(root / "queries" / f"{key}.json", dict(run_id=run_id, thread_id=f"eval-v2-{i}-{n}",
                status="completed", binding=canonical_hash({"snapshot": snap, "case": raw})))
            case_binding = canonical_hash({"experiment": fp, "case": raw})
            usage = dict(input_tokens=1000, output_tokens=10, cached_input_tokens=0, actual_model="deepseek-v4-pro")
            attrs = dict(provider_request_id="req", operation="llm")
            timeline = [dict(event_type="PROVIDER_REQUEST_STARTED", attributes=attrs),
                        dict(event_type="PROVIDER_REQUEST_COMPLETED", attributes={**attrs, **usage})]
            public = (dict(protocol_version=protocol.wire_version, epoch=1, seq=3, text="private response[cite:e]",
                           stream_status="completed", faithfulness="passed", mode="full", evidence_assessments=[],
                           analysis_assessments=[], evidence_ids=["e"], limitations=[]) if i else
                      dict(runtime_config_snapshot_id=snap, route="research", audited=True,
                           segments=[dict(kind="content", text="private response", evidence_ids=["e"])]))
            item = dict(evidence_id="e", document_id="d", document_version_id="v", parent_id="p",
                        content="private 410 470", heading_path=[])
            rendered = DataEnvelope(source_label="document:d", evidence_id="e", content=item["content"]).render()
            stages = {k: ["c1", "c2"] for k in ("dense", "bm25", "rrf", "rerank")}
            call = dict(ordinal=0, stages=stages, stage_status={k: "available" for k in (*stages, "parent")},
                        parent_ids=["p"], observation=dict(snapshot_id=snap, user_id="u", stages={
                            k: [dict(user_id="u", child_id=c, parent_id="p", document_id="d", document_version_id="v")
                                for c in ids] for k, ids in stages.items()}))
            trace = dict(schema_version=2, user_id="u", question=case.question,
                execution_version=protocol.execution_version, answer_protocol_version=protocol.answer_protocol_version,
                runtime_config_snapshot_id=snap, run_id=run_id, route="research", memory_policy="disabled",
                run_status="completed", terminal_status="completed", outcome="completed", answer="private response",
                public_answer=public, cited_evidence_ids=["e"],
                answer_origin="model", answer_mode="full", quality_status="passed", context_items=[item],
                rendered_context=rendered, context_source="frozen_answer_input" if i else "query_checkpoint",
                research_rounds=None if i else 0, retrieval_calls=1, retrieval_rounds=[call],
                todo_history=[], tasks=[], grades=[], work_items=[], actions=[], timeline=timeline,
                provider_requests=provider_requests(timeline), total_seconds=10 + i + n, ttft_seconds=2 if i else None)
            write_json(root / "traces" / f"{key}.json", {"binding": case_binding, "trace": trace})
            row = await score_case(case, trace, Judge(), root, case_binding, pricing=pricing)
            write_json(root / "cases" / f"{key}.json", row)
            rows.append(row)
            for name in ["verdict", *row["ragas"]["metrics"]]:
                receipts.append(dict(kind="llm", operation=key + ":" + name, status="completed",
                                     model="deepseek-v4-flash", input_tokens=1000, output_tokens=10, cached_input_tokens=0))
        write_json(root / "judge-requests.json", {"binding": fp, "requests": receipts})
        write_json(root / "failures.json", {})
        write_formal_report(root, cases, rows, {}, binding, pre, verified=True, pricing=pricing, new_submission_ids=set(ids))
    return tmp_path / "0", tmp_path / "1"


@pytest.mark.parametrize("pair", [SUPERVISOR, SUPERVISOR_V2], indirect=True)
def test_exact_pairs_use_only_common_observations_and_separate_judge_spend(pair):
    from scripts.compare_formal_pair import compare, markdown
    data = compare(*pair, cases=2, case_ids=["two", "one"])
    assert data["status"] == "complete"
    assert data["paired"]["task_success"]["n"] == 2
    assert data["paired"]["task_success"]["querygraph"] == .5
    assert data["paired"]["total_seconds"]["delta"] == 1
    assert data["paired"]["ttft_seconds"]["n"] == 0
    assert data["paired"]["ttft_seconds"]["delta"] is None
    q = data["arms"]["querygraph"]
    assert q["traces"] == 2 and q["query_cost"] == pytest.approx(2 * 9270 / 1e6)
    assert q["judge_cost"] > 0 and q["evaluation_cost"] == pytest.approx(q["query_cost"] + q["judge_cost"])
    assert "private" not in json.dumps(data) + markdown(data)


@pytest.mark.parametrize("key", ["provider_config_fingerprint", "judge_fingerprint", "pricing_fingerprint",
                                 "gold_sha256", "corpus_snapshot_id", "retrieval_budget", "execution_version",
                                 "snapshot_mode", "replay_from", "case_ids", "trace_source", "answer_protocol_version"])
def test_anchor_mismatch_never_produces_a_comparison(pair, key):
    from scripts.compare_formal_pair import compare
    path = pair[1] / "experiment.json"
    write_json(path, {**read_json(path), key: ["one", "one"] if key == "case_ids" else "wrong"})
    with pytest.raises(ValueError):
        compare(*pair, cases=2)


def test_unfinished_or_missing_runtime_never_claims_a_zero(pair, tmp_path):
    from scripts.compare_formal_pair import compare
    data = compare(pair[0], tmp_path / "absent", cases=2)
    assert data["status"] == "incomplete"
    assert data["arms"]["supervisor"]["query_cost"] is None
    assert data["paired"]["task_success"]["n"] == 0
    assert data["paired"]["task_success"]["delta"] is None
    path = pair[1] / "report.json"
    write_json(path, {**read_json(path), "snapshot_verified": False})
    data = compare(*pair, cases=2)
    assert data["status"] == "incomplete" and data["paired"]["total_seconds"]["n"] == 0


@pytest.mark.parametrize("folder,key", [("traces", "binding"), ("queries", "run_id"), ("cases", "answer")])
def test_mixed_artifacts_are_rejected(pair, folder, key):
    from scripts.compare_formal_pair import compare
    path = pair[1] / folder / "two.json"
    write_json(path, {**read_json(path), key: "wrong"})
    with pytest.raises(ValueError):
        compare(*pair, cases=2)


def test_no_artifacts_cli_is_explicitly_incomplete_and_does_not_create_runtime_directories(tmp_path):
    from scripts.compare_formal_pair import main
    out = tmp_path / "out"
    args = ["--querygraph", str(tmp_path / "none-q"), "--supervisor", str(tmp_path / "none-s"), "--output", str(out)]
    assert main(args) == 1
    assert not (tmp_path / "none-q").exists()
    assert read_json(out / "pair.json")["status"] == "incomplete"
    assert "未完成" in (out / "pair.md").read_text()


def test_result_and_summary_are_cross_checked(pair):
    from scripts.compare_formal_pair import compare
    path = pair[0] / "report.json"
    report = read_json(path)
    report["confirmed_successes"] = 2
    write_json(path, report)
    with pytest.raises(ValueError):
        compare(*pair, cases=2)


def test_unknown_judge_spend_reduces_only_cost_coverage(pair):
    from scripts.compare_formal_pair import compare
    path = pair[1] / "judge-requests.json"
    ledger = read_json(path)
    ledger["requests"][0]["input_tokens"] = None
    write_json(path, ledger)
    report_path = pair[1] / "report.json"
    report = read_json(report_path)
    report["judge_cost"].update(status="unknown", value=None)
    report["evaluation_cost"]["value"] = None
    write_json(report_path, report)
    data = compare(*pair, cases=2)
    assert data["paired"]["query_cost"]["n"] == 2 and data["paired"]["judge_cost"]["n"] == 1
    assert data["arms"]["supervisor"]["judge_cost"] is None
    assert data["arms"]["supervisor"]["judge_cost_known_subtotal"] > 0
    assert data["outcomes"] == {"both_pass": 1, "both_fail": 1, "querygraph_only": 0, "supervisor_only": 0, "unknown": 0}


def test_failed_collection_has_no_score_and_no_cost(pair):
    from scripts.compare_formal_pair import compare
    root = pair[1]
    report = read_json(root / "report.json")
    report.update(scoring_complete=False, observed_cases=1, evaluated_cases=1, failed_cases=1, confirmed_successes=1)
    write_json(root / "report.json", report)
    write_json(root / "failures.json", {"two": {"status": "failed", "reason": "TraceProtocolError",
                                                "trace_observed": False, "failure_stage": "collection"}})
    (root / "results.jsonl").write_text(json.dumps(read_json(root / "cases/one.json")) + "\n")
    data = compare(*pair, cases=2)
    assert data["status"] == "incomplete"
    assert data["outcomes"]["unknown"] == 1
    assert data["paired"]["task_success"]["n"] == 1 and data["paired"]["task_success"]["supervisor"] == 1
    assert data["arms"]["supervisor"]["query_cost"] is None
    assert data["arms"]["supervisor"]["traces"] == 1


@pytest.mark.parametrize("change", ["public_answer", "foreign_user", "foreign_parent"])
def test_trace_evidence_must_still_match_the_frozen_output(pair, change):
    from scripts.compare_formal_pair import compare
    path = pair[1] / "traces/one.json"
    saved = read_json(path)
    trace = saved["trace"]
    if change == "public_answer":
        trace["public_answer"]["text"] = "another answer"
    else:
        hit = trace["retrieval_rounds"][0]["observation"]["stages"]["rerank"][0]
        hit["user_id" if change == "foreign_user" else "parent_id"] = "another"
    write_json(path, saved)
    with pytest.raises(ValueError):
        compare(*pair, cases=2)
