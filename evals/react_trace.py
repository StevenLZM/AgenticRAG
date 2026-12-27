"""Replay native tool receipts without granting semantic review credit."""

from agentic_rag.orchestration.contracts import CandidateResult, PreparedBundle, content_hash
from agentic_rag.orchestration.react_loop import register, resolve_citations
from agentic_rag.orchestration.react_tools import arithmetic, parse_call
from agentic_rag.runtime.model_gateway import ToolTurn


def react_stages(results, work, row, snapshot):
    from evals.supervisor_trace import _rounds

    data = row["data"]
    candidates, parents, requests, registry = {}, {}, {}, {}
    actions, errors, calls, final = [], [], [], []
    completed = set()
    for key, result in results.items():
        item = work[result["work_id"]]
        stage, payload = result["stage"], result["payload"]
        if stage != item["stage"] or result["content_hash"] != content_hash(payload) or item["id"] in completed:
            raise ValueError("native work/result mismatch")
        completed.add(item["id"])
        if "error" in payload:
            errors.append({"stage": stage, "code": payload["error"]})
        elif stage == "supervisor":
            if payload["input_hash"] != item["payload"]["input_hash"]:
                raise ValueError("native turn input mismatch")
            turn = ToolTurn.model_validate(payload["turn"])
            if not turn.calls:
                final.append(turn.text)
                actions.append({"kind": stage, "action": "finish"})
            for i, proposal in enumerate(turn.calls):
                args, _ = parse_call(proposal)
                arguments = args.model_dump(mode="json") if args else {}
                requests[f"{key}:{i}"] = (proposal.name, arguments)
                actions.append({"kind": stage, "action": proposal.name})
                if proposal.name == "ask_user" and len(turn.calls) == 1 and arguments:
                    final.append(arguments["question"])
        elif stage not in ("fast_retrieval", "retrieval", "analysis"):
            raise ValueError("unexpected ReAct stage")
    if any(w["status"] == "succeeded" and w["id"] not in completed for w in work.values()):
        raise ValueError("missing native result")
    consumed = set()
    for receipt in data["tool_calls"]:
        identity = receipt["call_id"]
        if requests.pop(identity, None) != (receipt["name"], receipt["args"]):
            raise ValueError("unbound native tool call")
        calls.append({k: receipt[k] for k in ("call_id", "name", "status")})
        key = receipt.get("result_ref")
        if not key:
            if receipt["status"] == "failed":
                errors.append({"stage": "supervisor", "code": "invalid_tool_request"})
            elif receipt["name"] not in ("todo_write", "ask_user") and row["status"] == "completed":
                raise ValueError("missing worker result")
            if row["status"] == "completed" and (receipt["status"] == "waiting" or receipt.get("work_id")):
                raise ValueError("missing tool receipt")
            continue
        result = results[key]
        item = work[result["work_id"]]
        if item["id"] != receipt["work_id"] or any(
            item["payload"][k] != receipt[k] for k in ("name", "args", "call_id")
        ):
            raise ValueError("tool dispatch mismatch")
        payload = result["payload"]
        if key in consumed or receipt["status"] != ("failed" if "error" in payload else "succeeded"):
            raise ValueError("inconsistent tool execution")
        consumed.add(key)
        if "error" in payload:
            continue
        if item["stage"] == "analysis":
            if payload != receipt["output"] or (
                receipt["name"] == "calculate"
                and (
                    payload["expression"] != receipt["args"]["expression"]
                    or payload["sources"] != receipt["args"]["sources"]
                    or not set(payload["sources"]) <= registry.keys()
                    or arithmetic(payload["expression"]) != payload["value"]
                )
            ):
                raise ValueError("tool result changed")
            continue
        candidate = CandidateResult.model_validate_json(payload["candidate"])
        if receipt["name"] in ("search_knowledge", "read_document"):
            if candidate.queries != (receipt["args"]["query"],):
                raise ValueError("tool query changed")
            if receipt["name"] == "read_document":
                doc = registry[receipt["args"]["source"]]["document_id"]
                if any(
                    b.document_ids != (doc,) or any(h.document_id != doc for h in b.hits)
                    for b in candidate.candidates
                ):
                    raise ValueError("read widened document scope")
        bundle = PreparedBundle.model_validate(payload["bundle"])
        if (
            candidate.origin_key != identity
            or bundle.input_hash != content_hash([candidate.model_dump(mode="json")])
            or bundle.packed.index_generation != snapshot.index_generation
            or register(registry, bundle) != receipt["output"]["sources"]
        ):
            raise ValueError("native retrieval source binding mismatch")
        candidates[key] = candidate
        for i, (batch, obs) in enumerate(zip(candidate.candidates, bundle.parent_observations, strict=True)):
            if (
                obs.candidate_hash != content_hash(candidate)
                or obs.batch_index != i
                or obs.selected_parent_ids != obs.hydrated_parent_ids
                or batch.query != candidate.queries[i]
            ):
                raise ValueError("retrieval and hydration mismatch")
            parents[key, i] = (list(obs.hydrated_parent_ids), list(obs.target_ids))
    if row["status"] == "completed" and (
        consumed != {r for r, result in results.items() if result["stage"] != "supervisor"}
        or requests
        or registry != data["react"]["sources"]
        or not final
        or data["answer"]["text"] != resolve_citations(final[-1], registry)
    ):
        raise ValueError("unbound ReAct answer")
    return (
        _rounds(candidates, parents, row["user_id"], snapshot),
        [],
        {},
        actions,
        errors,
        {
            "tool_calls": calls,
            "todo_revision": data["todo_revision"],
            "todos": [],
        },
    )
