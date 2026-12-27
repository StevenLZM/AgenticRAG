"""Read the paused dev experiment and test an alternative first-round selection.

Run from the project root with PYTHONPATH=src:. and the eval environment.
Only reads local, frozen files. No service clients, model calls or writes.
"""

import argparse
import asyncio
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path

from agentic_rag.domain.models import UserScope
from agentic_rag.query.evidence_builder import EvidenceBuilder, EvidenceCoverageTarget
from agentic_rag.retrieval.models import ChildHit, EvidenceBatch, RetrievalRequest
from agentic_rag.retrieval.parents import aggregate_parents
from agentic_rag.retrieval.query_compiler import QueryCompiler
from agentic_rag.runtime.models import RuntimeConfigSnapshot
from evals.gold_v2_models import CorpusSnapshot, canonical_hash
from evals.gold_v2_validation import load_gold_v2, strict_json
from evals.retrieval_metrics_v2 import covered_facts, evidence_sets, score_context


def document(row):
    return row["user_id"], row["document_id"], row["document_version_id"]


def checked(value, message):
    if not value:
        raise ValueError(message)


def pack(ids, children, parents, query, config, plan=None):
    # Keep the supplied rank order. These ordinal weights are NOT model scores.
    hits = [
        ChildHit(
            **{**children[key], "ast_locator": json.dumps(children[key]["ast_locator"])},
            lane="bm25",
            lane_rank=i,
            retrieval_score=1 / i,
        )
        for i, key in enumerate(ids, 1)
    ]
    owner = hits[0].user_id
    selected = aggregate_parents(hits, limit=6)
    hydrated = []
    for hit in selected:
        parent = parents[hit.parent_id]
        checked(
            parent["status"] == "active"
            and document(parent) == (owner, hit.document_id, hit.document_version_id),
            "parent identity mismatch",
        )
        hydrated.append(
            hit.model_copy(
                update={
                    "content": parent["content"],
                    "ast_locator": parent["ast_locator"],
                    "heading_path": tuple(parent["heading_path"]),
                }
            )
        )
    batch = EvidenceBatch(query=query, parents=tuple(hydrated), target_ids=("query",), query_plan=plan)
    targets = [EvidenceCoverageTarget(target_id="query", description=query)]
    packed = EvidenceBuilder().build([batch], targets, UserScope(user_id=owner), config)
    return [item.model_dump(mode="json") for item in packed.items]


async def replay(root):
    experiment = root / "system-rag-baseline-100-20261005-recovery"
    frozen = root / "formal-v4-rebound-20261003"
    meta = strict_json((experiment / "experiment.json").read_text())
    snapshot = CorpusSnapshot.model_validate_json((frozen / "snapshot.json").read_bytes())
    gold, specs = frozen / "gold.v2.2.jsonl", frozen / "answer-spec.jsonl"
    checked(
        snapshot.snapshot_id == meta["corpus_snapshot_id"]
        and meta["split"] == "dev"
        and sha256(gold.read_bytes()).hexdigest() == meta["gold_sha256"]
        and sha256(specs.read_bytes()).hexdigest() == meta["answer_spec_sha256"],
        "wrong frozen corpus, split, gold or scoring draft",
    )
    cases = {c.case_id: c for c in load_gold_v2(gold, snapshot)}
    spec = {s["case_id"]: s for s in map(strict_json, specs.read_text().splitlines())}
    children = {x["child_id"]: x for x in snapshot.children}
    parents = {x["id"]: x for x in snapshot.parents}
    (generation,) = {c["index_generation"] for c in snapshot.children}
    # Local packing configurations only. No attempt to reconstruct historical providers.
    config = RuntimeConfigSnapshot(
        app_version="offline",
        graph_version="query-v2",
        prompt_version="offline",
        main_model_id="unused",
        light_model_id="unused",
        embedding_model="unused",
        embedding_dimensions=1024,
        reranker_version="unused",
        retrieval_config_version="offline",
        index_generation=generation,
        memory_config_version="unused",
    )
    scoped = config.model_copy(update={"query_context_version": "business-v1"})
    probe = RetrievalRequest(query="查阅原文")
    scope = UserScope(user_id=snapshot.scope["user_id"])
    compiler = QueryCompiler()
    plan = await compiler.compile(probe, scope, scoped, None)
    checked(plan.resolution_status == "resolved" and not plan.effective_business_scope, "non-neutral query")
    by_doc, checks = defaultdict(list), defaultdict(Counter)
    for child in sorted(snapshot.children, key=lambda x: (x["parent_ordinal"], x["child_id"])):
        key = child["child_id"]
        by_doc[document(child)].append(key)
        check = checks[child["content_type"]]
        check["tested"] += 1
        check["non_literal"] += child["content"] not in parents[child["parent_id"]]["content"]
        check["default_pack"] += len(pack([key], children, parents, probe.query, config))
        check["with_query_plan"] += len(pack([key], children, parents, probe.query, scoped, plan))

    rows = list(map(strict_json, (experiment / "results.jsonl").read_text().splitlines()))
    checked(len(rows) == len({r["case_id"] for r in rows}) == 83, "expected 83 distinct results")
    summary, totals, times = defaultdict(Counter), Counter(), []
    for row in rows:
        key = row["case_id"]
        case = cases[key]
        checked(key in meta["case_ids"] and case.split == "dev", "foreign case")
        record = strict_json((experiment / "traces" / (key + ".json")).read_text())
        trace = record["trace"]
        binding = canonical_hash({"experiment": meta["fingerprint"], "case": case.model_dump(mode="json")})
        checked(
            record["binding"] == binding
            and row["binding"] == canonical_hash({"case_binding": binding, "answer_spec": spec[key]})
            and trace["run_id"] == row["run_id"]
            and trace["question"] == case.question
            and trace["user_id"] == case.user_id
            and trace["runtime_config_snapshot_id"] == meta["runtime_config_snapshot_id"],
            "case, trace or scoring identity mismatch",
        )

        stats = summary[case.category]
        stats["cases"] += 1
        stats["passed"] += row["task_success"]["value"] == 1
        stats["unknown"] += row["task_success"]["value"] is None
        for stage, result in row["retrieval"]["union"].items():
            checked(result["complete_evidence"] in (0, 1), "unmapped retrieval stage")
            stats[stage] += int(result["complete_evidence"])
        stats["final_context"] += int(row["context"]["complete_evidence"])
        stats["fast_missing_facts"] += any(
            e["event_type"] == "FAST_RAG_COMPLETED" and e["attributes"].get("gap_type") == "missing_facts"
            for e in trace["timeline"]
        )
        stats["only_tax_missing"] += bool(
            (row["fields"] or {}).get("all_critical_fields_pass")
            and (row["verdict"] or {}).get("missing_facts") == ["含税"]
        )
        gains = row["retrieval"]["new_fact_gain"]["parent"]
        checked(len(gains) == row["retrieval_calls"] > 0, "incomplete retrieval trace")
        times.append(row["total_seconds"])
        requests = row["provider_requests"]["requests"]
        for name in ("all", row["outcome"]):
            totals[name] += 1
            totals[name + "_later_calls"] += len(gains) - 1
            totals[name + "_added_parent_facts"] += sum(gains[1:])
            for req in requests:
                if req["kind"] == "llm" and req["status"] == "completed":
                    totals[name + "_llm_input_observed"] += req["input_tokens"]
                elif req["kind"] == "llm":
                    totals[name + "_llm_unconfirmed"] += 1
        if row["outcome"] == "research_round_limit":
            stats["at_limit"] += 1
            stats["complete_at_limit"] += int(row["context"]["complete_evidence"])
            totals["last_" + trace["actions"][-1]["kind"]] += 1

        first = trace["retrieval_rounds"][0]
        ranked = first["stages"]["rerank"]
        observed = first["observation"]["stages"]["rerank"]
        checked(
            0 < len(ranked) <= 10
            and ranked == [h["child_id"] for h in observed]
            and all(
                document(children[h["child_id"]]) == document(h) and h["user_id"] == case.user_id
                for h in observed
            ),
            "unexpected first retrieval",
        )
        docs = list(dict.fromkeys(document(children[c]) for c in ranked))[:2]
        expanded = [c for doc in docs for c in by_doc[doc]]
        # Select without reading question category, expected documents or labels.
        small_tables = len(docs) == 2 and all(
            len(by_doc[d]) <= 3 and all(children[c]["content_type"] == "table" for c in by_doc[d])
            for d in docs
        )
        chosen = expanded if small_tables else ranked
        stats["expanded"] += small_tables
        # Isolate the packing stage. No new search, support artifacts or entity directory.
        first_plan = await compiler.compile(RetrievalRequest(query=case.question), scope, scoped, None)
        scoped_items = pack(ranked, children, parents, case.question, scoped, first_plan)
        stats["question_plan_packed"] += int(score_context(case, scoped_items)["complete_evidence"])
        stats["question_plan_empty"] += not scoped_items
        expected = {(case.user_id, d.document_id, d.document_version_id) for d in case.source_documents}
        stats["first_document"] += expected <= set(docs[:1])
        stats["first_two_documents"] += expected <= set(docs)
        stats["all_docs_final"] += expected <= {
            document({"user_id": case.user_id, **i}) for i in trace["context_items"] or []
        }
        outcomes = {}
        for name, ids in (("original", ranked), ("blind_top2", expanded), ("small_tables", chosen)):
            stats[name + "_child"] += covered_facts(case, ids) == set(evidence_sets(case, "child"))
            if name != "blind_top2":
                items = pack(ids, children, parents, first["query"], config)
                outcomes[name] = int(score_context(case, items)["complete_evidence"])
                stats[name + "_packed"] += outcomes[name]
        stats["packed_gains"] += outcomes["small_tables"] > outcomes["original"]
        stats["packed_losses"] += outcomes["small_tables"] < outcomes["original"]

    dev = {
        c.reference_answer
        for c in cases.values()
        if c.split == "dev" and c.category == "section_comprehension"
    }
    test = [
        c.reference_answer
        for c in cases.values()
        if c.split == "test" and c.category == "section_comprehension"
    ]
    return {
        "scope": "paused dev only, offline first retrieval simulation, no generated answers",
        "by_category": summary,
        "totals": totals,
        "latency_seconds": {str(q): sorted(times)[ceil(q * len(times)) - 1] for q in (0.5, 0.95)},
        "individual_child_pack_probe": checks,
        "gold_categories": Counter(c.category for c in cases.values()),
        "multi_hop_deltas": Counter(
            c.derivation.inputs["2026"] - c.derivation.inputs["2025"]
            for c in cases.values()
            if c.category == "multi_hop"
        ),
        "test_section_references_also_in_dev": [sum(ref in dev for ref in test), len(test)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_artifacts", type=Path)
    print(json.dumps(asyncio.run(replay(parser.parse_args().eval_artifacts)), ensure_ascii=False, indent=2))
