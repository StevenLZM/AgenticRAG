"""Compare two explicit formal-v2 directories without submitting or scoring anything."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean

from agentic_rag.orchestration.streaming import PublicSupervisorAnswer
from agentic_rag.query.answer_sources import cited_ids
from agentic_rag.query.public_answer import PublicAnswer
from evals.corpus_snapshot import experiment_fingerprint
from evals.costs_v2 import Pricing, price_requests, provider_requests, stage_usage
from evals.formal_command import actual_contexts, read_json
from evals.gold_answer_spec import load_gold_answer_specs
from evals.gold_v2_models import CorpusSnapshot, canonical_hash
from evals.gold_v2_validation import load_gold_v2, strict_json
from evals.judge_requests import reconcile_judge_requests
from evals.report import atomic_write_text
from evals.report_v2 import _latency, scoring_complete
from evals.retrieval_metrics_v2 import score_context, score_rounds
from evals.runtime_protocol import QUERY, SUPERVISOR_PROTOCOLS
from evals.runtime_scoring import score_outcome, should_judge

COMMON = ("gold_sha256", "corpus_snapshot_id", "split", "provider_config_fingerprint", "judge_fingerprint",
          "pricing_fingerprint", "implementation_hash", "retrieval_budget", "answer_spec_sha256",
          "scoring_policy_version")
METRICS = {"task_success": "整题成功率", "answer_correctness": "回答正确性", "fact_recall": "最终证据覆盖率",
           "retrieval_calls": "检索次数", "total_seconds": "查询耗时（秒）", "ttft_seconds": "首字耗时（秒）",
           "query_cost": "每题查询费用", "judge_cost": "每题裁判费用", "evaluation_cost": "每题总费用"}


def require(valid, detail):
    if not valid:
        raise ValueError(f"配对核验失败，{detail}")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _manifest(root, protocols, count):
    path = root / "experiment.json"
    if not path.exists():
        return None, None
    meta = read_json(path)
    require(meta.get("schema_version") == 2 and meta.get("snapshot_mode") == "strict", "需要严格模式 formal-v2")
    protocol = next((p for p in protocols if all(meta.get(k) == v for k, v in asdict(p).items())), None)
    require(protocol is not None, "运行时、回答协议或评分策略不匹配")
    require(not any(meta.get(k) for k in ("replay_from", "continue_from", "source_experiment_sha256")), "不能混入历史重放")
    require(len(meta["case_ids"]) == len(set(meta["case_ids"])) == count, "题数错误或存在重复题号")
    require(all(meta.get(k) for k in ("provider_config_fingerprint", "judge_fingerprint", "implementation_hash",
            "fingerprint", "runtime_config_snapshot_id", "base_runtime_snapshot_id", "session_id")), "实验身份缺失")
    return meta, protocol


@dataclass(frozen=True)
class Inputs:
    cases: dict
    specs: dict
    pricing: Pricing | None
    children: dict
    parents: dict


def _inputs(meta):
    snapshot = CorpusSnapshot.model_validate(read_json(Path(meta["corpus_snapshot"])))
    dataset = Path(meta["dataset"])
    require(snapshot.snapshot_id == meta["corpus_snapshot_id"] and _sha(dataset) == meta["gold_sha256"], "冻结输入变化")
    cases = load_gold_v2(dataset, snapshot)
    specs = {}
    if meta["answer_spec_sha256"]:
        path = Path(meta["answer_spec_path"])
        require(_sha(path) == meta["answer_spec_sha256"], "答案规范变化")
        specs = load_gold_answer_specs(path, cases, snapshot)
    pricing = Pricing.model_validate(read_json(Path(meta["pricing_path"]))) if meta.get("pricing_path") else None
    require((pricing.fingerprint if pricing else None) == meta["pricing_fingerprint"], "计费表变化")
    selected = {c.case_id: c for c in cases if c.case_id in meta["case_ids"]}
    require(len(selected) == len(meta["case_ids"]), "金标中找不到选题")
    return Inputs(selected, specs, pricing, {c["child_id"]: c for c in snapshot.children},
                  {p["id"]: p for p in snapshot.parents})


def _final(root, meta, protocol):
    if not (root / "report.json").exists():
        return None
    report = read_json(root / "report.json")
    pre = read_json(root / "preflight.json")
    require(report["experiment"] == meta and report["preflight"] == pre, "报告和实验清单不一致")
    require(pre["status"] == "matched" and not pre["differences"] and pre["live_fingerprint"]
            and all(pre[k] == v for k, v in asdict(protocol).items()), "预检快照或协议不匹配")
    expected = experiment_fingerprint(meta["gold_sha256"], meta["corpus_snapshot_id"], meta["base_runtime_snapshot_id"],
        meta["judge_fingerprint"], meta["case_ids"], implementation_hash=meta["implementation_hash"],
        budget=meta["retrieval_budget"], live_fingerprint=pre["live_fingerprint"], mode=meta["snapshot_mode"],
        source=None, answer_spec_sha256=meta["answer_spec_sha256"], runtime_protocol=asdict(protocol),
        pricing_fingerprint=meta["pricing_fingerprint"])
    require(expected == meta["fingerprint"], "实验指纹不匹配")
    return report if report["snapshot_verified"] is True else None


def _check_trace(trace, ledger, meta, case, inputs):
    """Reconcile saved observations only, without access to the running deployments."""
    key = case.case_id
    require(trace["schema_version"] == 2 and trace["run_id"] == ledger["run_id"]
            and trace["question"] == case.question and trace["user_id"] == case.user_id
            and trace["memory_policy"] == "disabled" and trace["run_status"] == ledger["status"]
            and trace["run_status"] in {"completed", "failed", "cancelled"}
            and all(trace[k] == meta[k] for k in ("runtime_config_snapshot_id", "execution_version", "answer_protocol_version")),
            f"{key} 轨迹与 Run 不一致")
    actual_contexts(trace)
    items = trace["context_items"] or []
    is_sql = meta["trace_source"] == "supervisor_sql"
    for item in items:
        if item.get("parent_id") is not None:
            parent = inputs.parents.get(item["parent_id"])
            require(parent and parent["user_id"] == case.user_id and all(parent[k] == item[k] for k in
                    ("document_id", "document_version_id")), f"{key} 最终证据来源不匹配")
    raw = trace["public_answer"]
    public = (PublicSupervisorAnswer if is_sql else PublicAnswer).model_validate(raw) if raw is not None else None
    cited = cited_ids(public)
    require(list(cited) == trace["cited_evidence_ids"] and set(cited) <= {i["evidence_id"] for i in items},
            f"{key} 引用越界")
    if isinstance(public, PublicSupervisorAnswer):
        require(public.protocol_version == meta["answer_protocol_version"], f"{key} 公开回答协议不匹配")
        text = re.sub(r"\[cite:([^\]]{1,80})\]", lambda m: "" if m[1] in cited else m[0], public.text).strip()
        require((public.mode, public.faithfulness, public.stream_status) ==
                (trace["answer_mode"], trace["quality_status"], trace["terminal_status"]), f"{key} 流式终态变化")
    else:
        text = "\n".join(s.text for s in public.segments) if public else ""
    require(trace["answer"] == text, f"{key} 评分正文与公开回答不一致")
    calls = trace["retrieval_rounds"]
    require(len(calls) == trace["retrieval_calls"] or not calls and trace["retrieval_calls"] is None,
            f"{key} 检索次数不一致")
    for i, batch in enumerate(calls):
        observed = batch["observation"]
        for hits in observed["stages"].values():
            for hit in hits:
                child = inputs.children.get(hit["child_id"])
                require(child and hit["user_id"] == case.user_id and all(hit[k] == child[k] for k in
                        ("user_id", "document_id", "document_version_id", "parent_id")), f"{key} 检索来源不匹配")
        require(batch["ordinal"] == i and observed["snapshot_id"] == meta["runtime_config_snapshot_id"]
                and observed["user_id"] == case.user_id and set(batch["stages"]) == {"dense", "bm25", "rrf", "rerank"}
                and set(batch["stage_status"]) == {*batch["stages"], "parent"}
                and all(ids == [h["child_id"] for h in observed["stages"][stage]]
                        for stage, ids in batch["stages"].items()), f"{key} 检索观测不一致")
    require(provider_requests(trace["timeline"]) == trace["provider_requests"], f"{key} 请求账本不一致")
    if trace["run_status"] == "completed":
        expected = "frozen_answer_input" if is_sql else "query_checkpoint"
        require(trace["public_answer"] is not None and trace["context_source"] == expected
                and all(k in trace for k in (("tasks", "grades", "work_items") if is_sql else ("todo_history",))),
                f"{key} 终态轨迹缺失")
    for name in ("total_seconds", "ttft_seconds"):
        value = trace[name]
        require(value is None or math.isfinite(value) and value >= 0, f"{key} 耗时无效")


def _case(root, meta, key, inputs, requests, ledger, row):
    case, spec, pricing = inputs.cases[key], inputs.specs.get(key), inputs.pricing
    raw = case.model_dump(mode="json")
    bound = canonical_hash({"case": raw, "snapshot": meta["runtime_config_snapshot_id"]})
    require(ledger["binding"] == bound and ledger["thread_id"].startswith("eval-v2-") and not ledger.get("source_ledger"),
            f"{key} 查询身份或来源不一致")
    saved = read_json(root / "traces" / (key + ".json"))
    binding = canonical_hash({"experiment": meta["fingerprint"], "case": raw})
    require(saved["binding"] == binding, f"{key} 轨迹指纹变化")
    trace = saved["trace"]
    _check_trace(trace, ledger, meta, case, inputs)
    provider = trace["provider_requests"]
    cost = price_requests(provider["requests"], pricing)
    if provider["status"] != "available":
        cost.update(value=None, status="unknown")
    judge_cost = price_requests(requests, pricing)["value"] if requests or should_judge(trace) else 0.0
    total = cost["value"] + judge_cost if cost["value"] is not None and judge_cost is not None else None
    result = {k: trace[k] for k in ("run_status", "outcome", "route", "quality_status", "retrieval_calls",
                                     "total_seconds", "ttft_seconds")}
    result.update(query_cost=cost["value"], judge_cost=judge_cost, evaluation_cost=total,
                  provider_count=len(provider["requests"]) if provider["status"] == "available" else None,
                  judge_count=len(requests) if requests or not should_judge(trace) else None,
                  usage_observed=provider["status"] == "available", context_observed=trace["context_items"] is not None,
                  citations=len(trace["cited_evidence_ids"]), unknown_stages=sum(
                      s == "unknown" for r in trace["retrieval_rounds"] for s in r["stage_status"].values()))
    if row is None:
        return result
    if "stage_usage" in row:
        require(row["stage_usage"] == stage_usage(trace["timeline"], pricing), f"{key} 分阶段模型用量不匹配")
    if spec:
        binding = canonical_hash({"case_binding": binding, "answer_spec": spec.model_dump(mode="json")})
    require(read_json(root / "cases" / (key + ".json")) == row and row["binding"] == binding
            and row["query_cost"] == cost and all(row[k] == trace[k] for k in (
                "run_id", "answer", "execution_version", "answer_protocol_version", "run_status", "terminal_status",
                "quality_status", "outcome", "answer_mode", "route", "retrieval_calls", "total_seconds", "ttft_seconds",
                "provider_requests")), f"{key} 评分和轨迹不一致")
    folder = root / "judges" / key
    require(canonical_hash({p.name: _sha(p) for p in folder.glob("*.json")}) == row["scoring_evidence_sha256"],
            f"{key} 评分证据已变化")
    check = score_outcome(case, trace, row["verdict"], row["fields"],
                          grounded=row["grounded"] if spec and case.answerable else None)
    require(all(row[k] == v for k, v in check.items()), f"{key} 整题判定不一致")
    require(row["retrieval"] == score_rounds(case, trace["retrieval_rounds"]), f"{key} 检索评分不一致")
    if trace["context_items"] is not None:
        require(score_context(case, trace["context_items"]) == row["context"], f"{key} 最终上下文评分不一致")
    correctness = row["ragas"]["metrics"].get("answer_correctness", {})
    result.update(task_success=row["task_success"]["value"], failure_stage=row["failure_stage"],
                  answer_correctness=correctness.get("value") if correctness.get("status") == "available" else None,
                  fact_recall=row["context"]["fact_recall"])
    return result


def _arm(root, meta, report, inputs, seen):
    cases = inputs.cases
    results, failures = {}, {}
    if report:
        rows = [strict_json(line) for line in (root / "results.jsonl").read_text().splitlines()]
        by_id = {row["case_id"]: row for row in rows}
        failures = read_json(root / "failures.json")
        require(len(by_id) == len(rows) and not by_id.keys() & failures.keys()
                and by_id.keys() | failures.keys() == cases.keys(), "报告题号不匹配")
        complete = not failures and all(scoring_complete(cases[k], row) for k, row in by_id.items())
        require(report["requested_cases"] == len(cases) and report["scoring_complete"] is complete, "评分覆盖不一致")
        requests = defaultdict(list)
        for request in reconcile_judge_requests(root, meta["fingerprint"]):
            key = request["operation"].rsplit(":", 1)[0]
            require(key in cases, "裁判请求来自其他题目")
            requests[key].append(request)
        for key in cases:
            if key in failures and not failures[key].get("trace_observed"):
                continue
            ledger = read_json(root / "queries" / (key + ".json"))
            require(ledger["run_id"] and ledger["run_id"] not in seen, "重复的 Run")
            seen.add(ledger["run_id"])
            results[key] = _case(root, meta, key, inputs, requests[key], ledger, by_id.get(key))
        require(len(results) == report["observed_cases"], "轨迹覆盖数和报告不一致")
    rows = list(results.values())
    scores = [r["task_success"] for r in rows if r.get("task_success") is not None]
    if report:
        require(len(scores) == report["evaluated_cases"] and sum(scores) == report["confirmed_successes"],
                "报告判定数或通过数不一致")
    summary = dict(snapshot_verified=bool(report), traces=len(rows), evaluated=len(scores), passed=sum(scores) if scores else None,
                   session_id=meta["session_id"] if meta else None, fingerprint=meta["fingerprint"] if meta else None,
                   usage_observed=sum(r["usage_observed"] for r in rows), contexts=sum(r["context_observed"] for r in rows),
                   unknown_stages=sum(r["unknown_stages"] for r in rows), quality=dict(Counter(r["quality_status"] or "unknown" for r in rows)),
                   latency=_latency(rows, "total_seconds", len(cases)), ttft=_latency(rows, "ttft_seconds", len(cases)),
                   failures={k: f.get("reason") for k, f in failures.items()})
    for name in ("query_cost", "judge_cost", "evaluation_cost"):
        values = [r[name] for r in rows if r[name] is not None]
        summary[name + "_known_subtotal"] = math.fsum(values) if values else None
        summary[name] = summary[name + "_known_subtotal"] if len(values) == len(cases) else None
        summary[name + "_observed"] = len(values)
        if summary[name] is not None and not failures:
            reported = report["cost" if name == "query_cost" else name]["value"]
            require(reported is not None and math.isclose(reported, summary[name], abs_tol=1e-10), "费用总额不一致")
    return summary, results


def compare(querygraph, supervisor, *, cases=20, case_ids=None):
    roots = {"querygraph": querygraph, "supervisor": supervisor}
    configs = {"querygraph": _manifest(querygraph, (QUERY,), cases),
               "supervisor": _manifest(supervisor, SUPERVISOR_PROTOCOLS, cases)}
    source = configs["querygraph"][0] or configs["supervisor"][0]
    ids = list(case_ids) if case_ids is not None else source["case_ids"] if source else []
    require(cases > 0 and (not ids and not source or len(set(ids)) == len(ids) == cases), "计划题数不一致")
    inputs = _inputs(source) if source else Inputs({}, {}, None, {}, {})
    shared = {k: source[k] for k in COMMON} if source else {}
    arms, results, seen, fingerprints = {}, {}, set(), set()
    complete = True
    for name, root in roots.items():
        meta, protocol = configs[name]
        if meta:
            require(set(meta["case_ids"]) == set(ids), "两侧选题不一致")
            for field in COMMON:
                require(meta[field] == shared[field], f"{field} 不匹配")
        report = _final(root, meta, protocol) if meta else None
        if report:
            fingerprints.add(report["preflight"]["live_fingerprint"])
        arms[name], results[name] = _arm(root, meta, report, inputs, seen)
        if not report or not report["scoring_complete"] or arms[name]["traces"] != cases:
            complete = False
    require(len(fingerprints) <= 1, "两侧实时语料快照不一致")
    pairs = [{"case_id": key, "category": inputs.cases[key].category if key in inputs.cases else None,
              **{k: rows.get(key) for k, rows in results.items()}} for key in ids]
    outcomes = {"both_pass": 0, "both_fail": 0, "querygraph_only": 0, "supervisor_only": 0, "unknown": cases}
    metrics = {}
    for field in METRICS:
        data = [((p["querygraph"] or {}).get(field), (p["supervisor"] or {}).get(field)) for p in pairs]
        valid = [(a, b) for a, b in data if a is not None and b is not None]
        if field == "task_success":
            outcomes["unknown"] -= len(valid)
            for a, b in valid:
                outcomes[{(1, 1): "both_pass", (0, 0): "both_fail", (1, 0): "querygraph_only",
                          (0, 1): "supervisor_only"}[a, b]] += 1
        metrics[field] = {"n": len(valid), "querygraph": fmean(a for a, b in valid) if valid else None,
                          "supervisor": fmean(b for a, b in valid) if valid else None,
                          "delta": fmean(b - a for a, b in valid) if valid else None}
    return {"status": "complete" if complete else "incomplete", "planned": cases,
            "currency": inputs.pricing.currency if inputs.pricing else None, "shared": shared, "arms": arms,
            "paired": metrics, "outcomes": outcomes, "cases": pairs}


def _fmt(x):
    return "—" if x is None else f"{x:.6f}".rstrip("0").rstrip(".")


def markdown(data):
    status = "评分完成" if data["status"] == "complete" else "未完成"
    unit = data["currency"] or "费率未知"
    n = data["planned"]
    outcomes = data["outcomes"]
    lines = [f"# QueryGraph 与 Supervisor 配对评测 · {status}", "",
             f"两边都通过 {outcomes['both_pass']} 题，仅 QueryGraph 通过 {outcomes['querygraph_only']} 题，"
             f"仅 Supervisor 通过 {outcomes['supervisor_only']} 题，两边都未通过 {outcomes['both_fail']} 题，"
             f"缺少配对判定 {outcomes['unknown']} 题。", "",
             f"每侧计划 {n} 题。各项均值只使用两侧均有有效观测的同题。差值为 Supervisor 减 QueryGraph，空缺以 — 表示。",
             "", "| 指标 | 有效配对数 | QueryGraph | Supervisor | 差值 |", "|---|---:|---:|---:|---:|"]
    for field, label in METRICS.items():
        metric = data["paired"][field]
        lines.append(f"| {label} | {metric['n']} | {_fmt(metric['querygraph'])} | {_fmt(metric['supervisor'])} | {_fmt(metric['delta'])} |")
    lines += ["", "## 轨迹与费用", "", f"费用以 {unit} 列出，按冻结单价估算。总额仅在计划内全部题目费用可核算时显示。"
              "查询耗时从 Run 创建计至 SQL 终态，包含排队时间。P50 和 P95 各按该侧实际记录计算。", "",
              "| 运行时 | 末尾快照核验 | 轨迹 | 有效判定 | 通过 | 上下文 | 未知检索阶段数 | 请求用量 | 查询费用 | 裁判费用 | 合计 | P50 秒 | P95 秒 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, arm in data["arms"].items():
        values = [arm[f] for f in ("traces", "evaluated", "passed", "contexts", "unknown_stages", "usage_observed",
                                    "query_cost", "judge_cost", "evaluation_cost")]
        values += [arm["latency"][p] for p in ("p50", "p95")]
        lines.append(f"| {k} | {'已核验' if arm['snapshot_verified'] else '未核验'} | " + " | ".join(map(_fmt, values)) + " |")
    lines += ["", "## 逐题记录", "", "各格按 QueryGraph / Supervisor 排列。整题判定中 1 为通过，0 为未通过。", "",
              "| 题号 | 整题判定 | 查询耗时（秒） | 查询费用 | 裁判费用 | 失败阶段 |", "|---|---|---|---|---|---|"]
    for pair in data["cases"]:
        a, b = pair["querygraph"] or {}, pair["supervisor"] or {}
        values = [f"{_fmt(a.get(k))} / {_fmt(b.get(k))}" for k in ("task_success", "total_seconds", "query_cost", "judge_cost")]
        lines.append(f"| {pair['case_id']} | " + " | ".join(values) + f" | {a.get('failure_stage') or '—'} / {b.get('failure_stage') or '—'} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--querygraph", type=Path, required=True)
    parser.add_argument("--supervisor", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=20)
    parser.add_argument("--case-ids", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output.resolve()
    if any(out.is_relative_to(p.resolve()) for p in (args.querygraph, args.supervisor)):
        parser.error("汇总目录不能位于实验目录中")
    ids = None
    if args.case_ids:
        raw = args.case_ids.read_text().strip()
        ids = strict_json(raw) if raw.startswith(("[", "{")) else raw.splitlines()
        if isinstance(ids, dict):
            ids = ids.get("case_ids")
        if not isinstance(ids, list) or not ids or not all(isinstance(key, str) and key for key in ids):
            parser.error("选题清单需要非空的题号列表")
    data = compare(args.querygraph, args.supervisor, cases=args.cases, case_ids=ids)
    atomic_write_text(out / "pair.json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    atomic_write_text(out / "pair.md", markdown(data))
    print(out / "pair.md")
    return 0 if data["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
