"""Transactional ReAct rounds over the existing work leases, inbox and outbox."""

from __future__ import annotations

import re
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from agentic_rag.orchestration import schema
from agentic_rag.orchestration.authorization import authorize_sources
from agentic_rag.orchestration.contracts import CandidateResult, PreparedBundle, content_hash
from agentic_rag.orchestration.react_tools import (
    MAX_ROUNDS,
    Ask,
    Calculate,
    Delegate,
    Read,
    Todo,
    parse_call,
)
from agentic_rag.orchestration.store_sql import enqueue
from agentic_rag.orchestration.streaming import _publish, append_event
from agentic_rag.query.evidence_builder import (
    EvidenceItem,
    merge_evidence_items,
    expand_support_ids,
    support_links,
)
from agentic_rag.runtime.model_gateway import ToolTurn


def register(sources: dict[str, dict], bundle: PreparedBundle) -> list[str]:
    """Assign run-local handles without changing the underlying citation IDs."""
    ids = {item["evidence_id"]: key for key, item in sources.items()}
    used = sum(len(item["content"]) for item in sources.values())
    refs = []
    packed = bundle.packed
    # Keep a previously published handle stable if another search crops the
    # same Parent differently. Never merge across a document/version boundary.
    indexed = {i.evidence_id: i for i in packed.items}
    try:
        links = support_links(packed)
    except ValueError:
        # An incomplete dependency set has to be disclosed to the supervisor.
        links = {}
    for item in packed.items:
        group = expand_support_ids([item.evidence_id], links)
        if used + sum(len(indexed[k].content) for k in group if k not in ids) > 64000:
            continue
        for k in sorted(group):
            entry = indexed[k]
            alias = ids.get(k)
            if alias is None:
                alias = ids[k] = f"s{len(sources) + 1}"
                used += len(entry.content)
            else:
                previous = EvidenceItem.model_validate(sources[alias])
                if (
                    previous.document_id,
                    previous.document_version_id,
                    previous.source_kind,
                    previous.parent_id,
                    previous.ast_locator,
                    previous.source_ref,
                ) != (
                    entry.document_id,
                    entry.document_version_id,
                    entry.source_kind,
                    entry.parent_id,
                    entry.ast_locator,
                    entry.source_ref,
                ):
                    raise ValueError("source identity collision")
                if previous.content != entry.content:
                    if alias not in refs:
                        refs.append(alias)
                    continue
                entry = merge_evidence_items(previous, entry)
            sources[alias] = entry.model_dump(mode="json")
            if alias not in refs:
                refs.append(alias)
    return refs


def resolve_citations(text: str, sources: dict[str, dict]) -> str:
    """Only references registered for this run can become clickable citations."""

    def render(match: re.Match[str]) -> str:
        keys = re.split(r"[,，\s]+", match[1].strip())
        return "".join("[cite:" + sources[k]["evidence_id"] + "]" for k in keys if k in sources)

    return re.sub(r"\[cite:([^\]\n]*)(?:\]|$)", render, text, flags=re.MULTILINE).strip()


def reports(data: dict) -> list[dict]:
    return [
        {
            "task_key": call["call_id"],
            "result_ref": call["result_ref"],
            "result": {"calculations": [call["output"]]},
        }
        for call in data["tool_calls"]
        if call["name"] == "calculate" and call["status"] == "succeeded"
    ]


async def publish(db: AsyncSession, run: dict, raw: str, context_sources: Any, *, clarify: bool = False) -> None:
    data = run["data"]
    sources = data["react"]["sources"]
    evidence = [sources[k] for k in sorted(sources, key=lambda k: int(k[1:]))]
    await authorize_sources(db, run, evidence, context_sources=context_sources)
    text = resolve_citations(raw, sources)
    if not text:
        data["react"]["notes"].append("No answer text. Supply the answer or call a tool.")
        return
    analyses = reports(data)
    looked_up = any(
        call["name"] in ("search_knowledge", "read_document", "spawn_agent") for call in data["tool_calls"]
    )
    if sources or analyses or looked_up:
        mode = "partial" if clarify or (looked_up and not evidence) else "full"
        quality = "unreviewed"
    else:
        mode = "clarification" if clarify else "chat"
        quality = "not_applicable"
    frozen = {
        "question": data["question"],
        "mode": mode,
        "evidence": evidence,
        "analyses": analyses,
        "assessments": [],
        "limitations": [{"reason": "clarification"}] if clarify else [],
    }
    data["answer"] = {
        "input": frozen,
        "input_hash": content_hash(frozen),
        "epoch": 1,
        "seq": 0,
        "text": "",
        "answer_hash": content_hash({"text": text}),
        "status": "completed",
        "faithfulness": quality,
    }
    data["route"] = "research" if quality == "unreviewed" else "chat"
    run["status"] = data["phase"] = "completed"
    await _publish(db, run, text)
    for kind in ("answer.text_completed", "answer.completed"):
        await append_event(db, run, kind, {"faithfulness": quality})


async def dispatch(db: AsyncSession, run: dict, result_id: str, turn: ToolTurn, context_sources: Any) -> None:
    data = run["data"]
    state = data["react"]
    if not turn.calls:
        await publish(db, run, turn.text, context_sources)
        return
    for i, call in enumerate(turn.calls):
        key = f"{result_id}:{i}"
        args, error = parse_call(call)
        receipt: dict[str, Any] = {
            "call_id": key,
            "name": call.name,
            "status": "succeeded",
            "args": args.model_dump(mode="json") if args else {},
        }
        data["tool_calls"].append(receipt)
        if args is None:
            receipt.update(status="failed", output={"error": error})
            state["notes"].append(error)
        elif isinstance(args, Ask):
            receipt["output"] = {"question": args.question}
            if len(turn.calls) == 1:
                await publish(db, run, args.question, context_sources, clarify=True)
                return
            receipt["output"]["pending"] = "Review other results first. Ask again if still needed."
        elif isinstance(args, Todo):
            data["todos"] = args.steps
            data["todo_revision"] += 1
            receipt["output"] = {"saved": True}
        else:
            if isinstance(args, Delegate):
                stage: str = args.role
            elif isinstance(args, Calculate):
                stage = "analysis"
            else:
                stage = "fast_retrieval"
            if isinstance(args, Read) and args.source not in state["sources"]:
                receipt.update(status="failed", output={"error": "Choose a registered source ID."})
                continue
            if (
                stage in ("retrieval", "fast_retrieval")
                and data["budget"]["queries"]["used"] >= data["budget"]["queries"]["limit"]
            ):
                receipt.update(
                    status="failed", output={"error": "Search budget exhausted. Use available results."}
                )
                continue
            payload = {k: receipt[k] for k in ("call_id", "name", "args")}
            work_id = await enqueue(db, run["id"], stage, f"tool:{key}", payload)
            receipt.update(status="waiting", work_id=work_id)
            state["waiting"][work_id] = len(data["tool_calls"]) - 1


def observe(data: dict, row: Any) -> None:
    state = data["react"]
    receipt = data["tool_calls"][state["waiting"].pop(row["work_id"])]
    payload = row["payload"]
    receipt["result_ref"] = row["id"]
    if "error" in payload:
        receipt.update(
            status="failed",
            output={
                "error": payload["error"],
                "hint": payload.get("hint", "Tool unavailable. Try a different approach or state the limitation."),
            },
        )
        return
    if row["stage"] in ("fast_retrieval", "retrieval"):
        candidate = CandidateResult.model_validate_json(payload["candidate"])
        bundle = PreparedBundle.model_validate(payload["bundle"])
        if (
            candidate.origin_key != receipt["call_id"]
            or bundle.input_hash != content_hash([candidate.model_dump(mode="json")])
            or bundle.packed.index_generation != data["snapshot"]["index_generation"]
        ):
            raise ValueError("mismatched search results")
        refs = register(state["sources"], bundle)
        observation: dict[str, Any] = {
            "sources": refs,
            "queries": candidate.queries,
            "degraded": [reason for batch in candidate.candidates for reason in batch.degraded_components],
        }
        if len(refs) < len(bundle.packed.items) or bundle.packed.scope_evidence_missing:
            observation["warning"] = (
                "Some excerpts or scope context omitted. Check applicability before using them."
            )
        if not refs:
            if bundle.packed.items:
                observation["hint"] = "Context full. Use the registered originals."
            elif any(b.hits for b in candidate.candidates):
                observation["hint"] = "Matches found but no readable excerpt. Refine the query."
            else:
                observation["hint"] = "No results. Try another term or search mode. Absence is not proven."
    else:
        observation = payload
    receipt.update(status="succeeded", output=observation)


async def advance(db: AsyncSession, run: dict, context_sources: Any) -> None:
    """Apply a complete batch exactly once, even if messages arrive out of order."""
    from agentic_rag.orchestration.coordinator import decision_hash

    data = run["data"]
    pending, state = data["pending_results"], data["react"]
    if not pending:
        return
    rows = (
        (
            await db.execute(
                select(schema.results).where(
                    schema.results.c.run_id == run["id"], schema.results.c.id.in_(pending)
                )
            )
        )
        .mappings()
        .all()
    )
    if len(rows) != len(pending) or any(row["content_hash"] != content_hash(row["payload"]) for row in rows):
        raise ValueError("corrupt or foreign result")
    if any(row["payload"].get("error") == "SourceAccessRevoked" for row in rows):
        from agentic_rag.orchestration.authorization import SourceAccessRevoked

        raise SourceAccessRevoked("source access changed")
    waiting = state["waiting"]
    if waiting:
        if not set(waiting) <= {row["work_id"] for row in rows}:
            return
        for row in sorted(rows, key=lambda r: waiting[r["work_id"]]):
            observe(data, row)
    else:
        if len(rows) != 1 or rows[0]["stage"] != "supervisor":
            raise ValueError("unexpected decision workflow")
        payload = rows[0]["payload"]
        if "error" in payload:
            state["attempts"] += 1
            state["notes"].append(payload["error"])
        elif payload["input_hash"] != decision_hash(data):
            raise ValueError("stale decision")
        else:
            state["attempts"] = 0
            await dispatch(db, run, rows[0]["id"], ToolTurn.model_validate(payload["turn"]), context_sources)
    pending.clear()
    if data["answer"] or waiting:
        return
    if data["decision_count"] >= MAX_ROUNDS or state["attempts"] >= 2:
        run["status"] = "failed"
        data["termination_reason"] = "decision_limit" if state["attempts"] < 2 else "supervisor_unavailable"
        return
    data["decision_count"] += 1
    await enqueue(
        db, run["id"], "supervisor", f"supervisor:{data['decision_count']}", {"input_hash": decision_hash(data)}
    )
