"""Freeze accepted immutable inputs before any public model token is emitted."""
from typing import Any
import json

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from agentic_rag.orchestration import schema
from agentic_rag.orchestration.contracts import GradeResult, PreparedBundle, content_hash
from agentic_rag.orchestration.store_sql import enqueue
from agentic_rag.query.evidence_builder import EvidenceItem, merge_evidence_items, support_links as packed_support_links, expand_support_ids


def non_document_input(data: dict[str, Any], mode: str, clarification: str = "") -> dict[str, Any]:
    """Never transfer document data, prior turns or a tool's free-form text into an ungraded answer."""
    if data["snapshot"].get("answer_protocol_version") != "answer-v3":
        raise ValueError("non-document responses require answer-v3")
    if mode not in ("chat", "user_input", "clarification"):
        raise ValueError("unsupported non-document response")
    if mode != "clarification" and (data["tasks"] or data["groups"] or data["accepted"] or data.get("requires_analysis")):
        raise ValueError("cannot replace factual work with a non-document answer")
    return {"question": data["question"], "mode": mode, "clarification": clarification,
            "evidence": [], "analyses": [], "assessments": [], "limitations": [],
            "support_links": {}, "evidence_requirements": []}


async def cancel_outstanding(db: AsyncSession, run_id: str) -> None:
    await db.execute(update(schema.work_items).where(
        schema.work_items.c.run_id == run_id, schema.work_items.c.status.in_(("queued", "running", "retry_wait")),
    ).values(status="cancelled", lease_until=None))


def _superseded_fast(data: dict[str, Any], key: str) -> bool:
    return (data["snapshot"].get("answer_protocol_version") == "answer-v3"
            and (key != data.get("active_fast") or bool(data["tasks"]))
            and data["groups"][key].get("origin") == "fast_pipeline")


def bound_inputs(evidence: list[dict[str, Any]], analyses: list[dict[str, Any]], assessments: list[dict[str, Any]],
                 groups: dict[str, list[str]], *, budget: int, mode: str, support_links=None):
    """Keep complete supporting units; never trim a quote under an old grade."""
    def cost(items, reports):
        return len(json.dumps({"evidence": items, "analyses": reports}, ensure_ascii=False))
    if cost(evidence, analyses) <= budget:
        return evidence, analyses, assessments, []
    if mode == "full":
        raise ValueError("accepted inputs exceed the answer context budget; select a partial answer or narrow the task")
    selected: dict[str, dict[str, Any]] = {}
    reports: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    indexed = {item["evidence_id"]: item for item in evidence}
    support_links = support_links or {}
    # A verified computation is indivisible: its whole source excerpts travel
    # with it, or the computation is explicitly omitted.
    for report in analyses:
        result = report["result"]
        refs = {r for f in result["findings"] for r in f["evidence_refs"] if r != "query"}
        refs.update(o["evidence_ref"] for c in result["calculations"] for o in c["operands"] if o["source_kind"] == "evidence")
        refs = expand_support_ids(refs, support_links)
        combined = {**selected, **{key: indexed[key] for key in refs if key in indexed}}
        if refs <= indexed.keys() and cost(list(combined.values()), [*reports, report]) <= budget:
            selected, reports = combined, [*reports, report]
        else:
            gaps.append({"missing_analysis": report["task_key"], "reason": "answer_context_budget"})
    for key, group_refs in groups.items():
        group_refs = expand_support_ids(group_refs, support_links)
        combined = {**selected, **{ref: indexed[ref] for ref in group_refs if ref in indexed}}
        if group_refs <= indexed.keys() and cost(list(combined.values()), reports) <= budget:
            selected = combined
        else:
            gaps.append({"partial_group": key, "reason": "answer_context_budget"})
    assessments = [{**a, "acceptance": a["acceptance"] if set(groups[a["group_key"]]) <= selected.keys() else "partial"} for a in assessments]
    return list(selected.values()), reports, assessments, gaps


async def freeze_answer(db: AsyncSession, run: dict[str, Any], *, mode: str = "full", clarification: str = "", context_sources=None) -> None:
    data = run["data"]
    if data.get("answer") is not None:
        return
    if mode not in ("full", "partial", "user_input"):
        raise ValueError("unsupported answer mode")
    if clarification and (mode == "user_input" or data["snapshot"].get("answer_protocol_version") == "answer-v3"):
        raise ValueError("publish answer-v3 clarifications directly")
    if mode == "user_input":
        frozen_input = non_document_input(data, mode)
    else:
        frozen_input = await _grounded_input(db, data, mode, clarification)
        from agentic_rag.orchestration.authorization import authorize_sources
        from agentic_rag.orchestration.streaming import missing_verified_calculation
        await authorize_sources(db, run, frozen_input["evidence"], context_sources=context_sources)
        if missing_verified_calculation(data, frozen_input):
            if mode == "full":
                raise ValueError("full answer requires a verified calculation")
            # Keep the accepted results and limitations for diagnostics. Never
            # give the answer model raw operands to compute a missing result.
            frozen_input.update(evidence=[], analyses=[], support_links={}, evidence_requirements=[])
            frozen_input.pop("required_citation_groups", None)
    data["answer"] = {"input": frozen_input, "input_hash": content_hash(frozen_input), "epoch": 1,
                      "seq": 0, "text": "", "status": "frozen", "faithfulness": "pending"}
    data["phase"] = "answering"
    await cancel_outstanding(db, run["id"])
    if (mode == "partial" and (data["snapshot"].get("answer_protocol_version") == "answer-v3"
                               or data.get("requires_calculation")) and not clarification
            and not frozen_input["evidence"] and not frozen_input["analyses"]):
        from agentic_rag.orchestration.streaming import publish_insufficient
        await publish_insufficient(db, run)
        return
    await enqueue(db, run["id"], "answer", "answer:1", {"epoch": 1, "input_hash": data["answer"]["input_hash"]})


async def _grounded_input(db: AsyncSession, data: dict[str, Any], mode: str, clarification: str) -> dict[str, Any]:
    if mode == "full":
        if data["snapshot"].get("answer_protocol_version") == "answer-v3" and data["route"] == "fast":
            active = data.get("active_fast")
            if (data["groups"].get(active, {}).get("origin") != "fast_pipeline"
                    or data["accepted"].get(active, {}).get("acceptance") != "accepted"):
                raise ValueError("full answer requires the current accepted fast group")
        has_analysis = any(t["spec"]["agent_type"] == "analysis" and t["acceptance"] == "accepted" for t in data["tasks"].values())
        if (not data["accepted"] and not has_analysis) or any(t["spec"]["required_for_answer"] and t["acceptance"] != "accepted" for t in data["tasks"].values()):
            raise ValueError("full answer requires all required accepted tasks")
        if any(g.get("acceptance") != "accepted" for key, g in data["groups"].items()
               if g.get("origin") != "fast_pipeline" or (data["route"] == "fast" and not _superseded_fast(data, key))):
            raise ValueError("full answer cannot hide partial evidence collection")
        if data.get("requires_analysis") and not any(t["spec"]["agent_type"] == "analysis" and t["acceptance"] == "accepted" for t in data["tasks"].values()):
            raise ValueError("analytical query requires accepted analysis")
    evidence: dict[str, dict[str, Any]] = {}
    analyses: list[dict[str, Any]] = []
    assessments: list[dict[str, Any]] = []
    limitations: list[dict[str, Any]] = []
    group_evidence: dict[str, list[str]] = {}
    citation_groups: list[list[str]] = []
    links: dict[str, tuple[str, ...]] = {}
    requirements = {}
    for key, accepted in data["accepted"].items():
        if _superseded_fast(data, key):
            continue
        grade_raw = (await db.execute(select(schema.results.c.payload).where(schema.results.c.id == accepted["grade_ref"]))).scalar_one()
        grade = GradeResult.model_validate(grade_raw)
        bundle_raw = (await db.execute(select(schema.results.c.payload).where(schema.results.c.id == accepted["bundle_ref"]))).scalar_one()
        bundle = PreparedBundle.model_validate(bundle_raw)
        from agentic_rag.orchestration.assessment import validate_grade
        validate_grade(grade, bundle)
        support = dict(bundle.policy_support)  # Old immutable bundles can carry pre-bound context.
        for link in grade.context_links:
            support[link.evidence_ref] = tuple(dict.fromkeys((*support.get(link.evidence_ref, ()), *link.context_refs)))
        allowed = {ref for c in grade.coverage if c.status == "supported" for ref in c.evidence_refs}
        if (mode == "full" and data["snapshot"].get("answer_protocol_version") == "answer-v3"
                and accepted["acceptance"] == "accepted"):
            required = {c.id for c in bundle.criteria if c.required}
            for coverage in grade.coverage:
                if coverage.criterion_id in required and coverage.status == "supported":
                    # A scope citation alone cannot substantiate a clause.
                    scopes = {dep for ref in coverage.evidence_refs for dep in support.get(ref, ())}
                    refs = sorted((set(coverage.evidence_refs) - scopes) or coverage.evidence_refs)
                    if refs and refs not in citation_groups:
                        citation_groups.append(refs)
        for body_id, dependencies in (*packed_support_links(bundle.packed).items(), *support.items()):
            if body_id in allowed:
                links[body_id] = tuple(dict.fromkeys((*links.get(body_id, ()), *dependencies)))
        allowed = expand_support_ids(allowed, links)
        group_evidence[key] = sorted(allowed)
        for requirement in bundle.packed.evidence_requirements:
            requirements[requirement.id] = requirement.model_dump(mode="json")
        for item in bundle.packed.items:
            if item.evidence_id in allowed:
                previous = evidence.get(item.evidence_id)
                raw = item.model_dump(mode="json")
                if previous is not None and item.schema_version == 2:
                    evidence[item.evidence_id] = merge_evidence_items(EvidenceItem.model_validate(previous), item).model_dump(mode="json")
                    continue
                if previous is not None and {k: v for k, v in previous.items() if k not in ("covered_target_ids", "content")} != {k: v for k, v in raw.items() if k not in ("covered_target_ids", "content")}:
                    # IDs are local to a pack. Preserve an unambiguous global
                    # locator rather than silently conflating two evidence items.
                    raise ValueError("conflicting evidence IDs across accepted bundles")
                if previous is not None:
                    raw["covered_target_ids"] = sorted(set(previous["covered_target_ids"]) | set(raw["covered_target_ids"]))
                    if raw["content"] in previous["content"]:
                        raw["content"] = previous["content"]
                    elif previous["content"] not in raw["content"]:
                        # Different excerpts of the same immutable source both
                        # retain attribution; neither may overwrite the other.
                        raw["content"] = previous["content"] + "\n" + raw["content"]
                evidence[item.evidence_id] = raw
        assessments.append({"group_key": key, "grade_ref": accepted["grade_ref"], "bundle_hash": bundle.bundle_hash, "acceptance": accepted["acceptance"]})
        limitations.extend(g.model_dump(mode="json") for g in grade.gaps)
        frozen = (await db.execute(select(schema.snapshots.c.data).where(schema.snapshots.c.id == accepted["snapshot_id"]))).scalar_one()
        limitations.extend({"missing_task": k} for k in frozen["missing_members"])
    for key, task in data["tasks"].items():
        if task["spec"]["agent_type"] == "analysis" and task["acceptance"] == "accepted":
            current = {d["task_key"]: data["tasks"][d["task_key"]].get("accepted_ref") for d in task["spec"]["dependencies"]}
            if current != task.get("dependency_results", {}) or not all(current.values()):
                if mode == "full":
                    raise ValueError("analysis is based on superseded dependencies")
                limitations.append({"missing_analysis": key, "reason": "superseded_dependencies"})
                continue
            row = (await db.execute(select(schema.results).where(schema.results.c.id == task["analysis_result_ref"]))).mappings().one()
            raw = row["payload"]
            if row["stage"] != "analysis" or row["content_hash"] != content_hash(raw):
                raise ValueError("analysis result identity or hash changed")
            report = {k: v for k, v in raw.items() if k in ("status", "findings", "calculations", "gaps")}
            analyses.append({"task_key": key, "result_ref": task["analysis_result_ref"], "assessment_ref": task["accepted_ref"], "result": report})
        elif task["spec"]["required_for_answer"] and task["acceptance"] != "accepted":
            limitations.append({"missing_task": key, "state": task["state"]})
    selected, analyses, assessments, omissions = bound_inputs(list(evidence.values()), analyses, assessments, group_evidence,
        # Preserve the historical limit for existing Runs; initialization must
        # never backfill or reset a persisted run's execution boundaries.
        budget=data.get("answer_input_char_limit", data["snapshot"]["max_evidence_tokens"]), mode=mode, support_links=links)
    limitations.extend(omissions)
    if data["snapshot"].get("answer_protocol_version") == "answer-v3":
        for report in analyses:
            result = report["result"]
            calculation_refs = {r for f in result["findings"] if f.get("kind") == "calculation" for r in f["evidence_refs"]}
            calculation_refs.update(o["evidence_ref"] for c in result["calculations"] for o in c.get("operands", []))
            for ref in sorted(calculation_refs - {"query"}):
                if ref not in {item["evidence_id"] for item in selected}:
                    raise ValueError("calculation cannot outlive its source")
                if [ref] not in citation_groups:
                    citation_groups.append([ref])
    resolved = data.get("resolved_question", data["question"])
    return {"question": data["question"], "mode": "clarification" if clarification else mode,
                    **({"resolved_question": resolved} if resolved != data["question"] else {}),
                    **({"required_citation_groups": citation_groups} if citation_groups else {}),
                    "clarification": clarification, "evidence": selected, "analyses": analyses,
                    "assessments": assessments, "limitations": limitations,
                    "support_links": {key: value for key, value in links.items() if key in {e["evidence_id"] for e in selected}},
                    "evidence_requirements": [r for r in requirements.values() if r["child_id"] in {cid for e in selected for cid in e.get("source_child_ids", ())}]}
