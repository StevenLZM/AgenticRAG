"""The public answer stage cannot replace a missing verified calculation."""

from types import SimpleNamespace

import pytest
from sqlalchemy import insert

from agentic_rag.orchestration import schema, streaming
from agentic_rag.orchestration.contracts import content_hash
from agentic_rag.orchestration.finalization import freeze_answer
from agentic_rag.orchestration.store_sql import lock_run, now, save_run
from agentic_rag.runtime.model_stream import ModelStreamEvent
from tests.unit.orchestration.test_output_v3 import use_v3
from tests.unit.orchestration.test_streaming import frozen
from tests.unit.orchestration.test_tool_supervisor import Provider, drive, invoke, start

QUESTION = "远航物流公司2026年相较2025年的每人每晚住宿报销上限增加多少元？列出两年的标准。"


async def test_even_an_accepted_lookup_cannot_let_answer_fill_in_missing_arithmetic(store):
    class InventedDelta(Provider):
        async def stream(self, call):
            self.calls.append(("Answer", "main"))
            yield ModelStreamEvent(kind="delta", text="增加了 6")
            yield ModelStreamEvent(kind="delta", text="0 元。")
            yield ModelStreamEvent(kind="completed", output_tokens=15)

    await start(store, QUESTION)
    provider = InventedDelta(
        {"requires_calculation": True, "calls": [invoke("fast_retrieval", query=QUESTION)]},
        {"action": "finish", "mode": "partial"},
    )
    state = await drive(store, provider)
    assert state["accepted"]
    assert not any(name in {"Answer", "QualityResult"} for name, _ in provider.calls)
    answer = state["answer"]
    assert answer["input"]["mode"] == "partial" and answer["faithfulness"] == "unavailable"
    assert answer["input_hash"] == content_hash(answer["input"])
    assert {"reason": "missing_analysis"} in answer["input"]["limitations"]
    assert not answer["input"]["evidence"] and not answer["input"]["analyses"]
    chunks = await streaming.read_chunks(store, "v2", "user-1", 1, 0)
    assert [row["event_type"] for row in chunks] == [
        "answer.delta",
        "answer.text_completed",
        "answer.completed",
    ]
    assert chunks[0]["data"]["text"] == answer["text"] == streaming.insufficient_message(state)[1]


@pytest.mark.parametrize("problem", ["prose", "stale", "omitted", "qualitative"])
async def test_arithmetic_requires_current_calculation_within_budget(store, problem):
    await frozen(store)
    async with store.session_factory.begin() as db:
        run = await lock_run(db, "run-1")
        data = use_v3(run)
        data.update(
            answer=None,
            question=QUESTION if problem != "qualitative" else "分析新员工制度调整的原因。",
            requires_analysis=True, requires_calculation=problem != "qualitative",
            route="research",
        )
        data["groups"]["fast"]["origin"] = "agent_task"
        data["tasks"] = {
            "lookup": {
                "spec": {"agent_type": "retrieval", "required_for_answer": True},
                "acceptance": "accepted",
                "accepted_ref": "grade",
            },
            "difference": {
                "spec": {
                    "agent_type": "analysis",
                    "required_for_answer": True,
                    "dependencies": [{"task_key": "lookup"}],
                },
                "acceptance": "accepted",
                "analysis_result_ref": "report",
                "accepted_ref": "review",
                "dependency_results": {"lookup": "old" if problem == "stale" else "grade"},
            },
        }
        result = {"status": "completed", "findings": [], "calculations": [], "gaps": []}
        if problem == "omitted":
            data["answer_input_char_limit"] = 1000
            result["calculations"] = [{"operands": [], "expression": "x" * 2000}]
        await db.execute(
            insert(schema.results).values(
                run_id="run-1",
                id="report",
                work_id="old-analysis",
                stage="analysis",
                payload=result,
                content_hash=content_hash(result),
                created_at=await now(db),
            )
        )
        if problem == "prose":
            with pytest.raises(ValueError, match="verified calculation"):
                await freeze_answer(db, run)
            assert data["answer"] is None
        await freeze_answer(db, run, mode="partial")
        await save_run(db, run)
    if problem == "qualitative":
        assert data["answer"]["status"] == "frozen"
        assert data["answer"]["input"]["evidence"] and data["answer"]["input"]["analyses"]
    else:
        assert not await store.list_ready("answer")
        assert data["answer"]["faithfulness"] == "unavailable"
        assert {"reason": "missing_analysis"} in data["answer"]["input"]["limitations"]


async def test_restored_unverified_answer_lease_cannot_send_first_token(store):
    claim = await frozen(store)
    async with store.session_factory.begin() as db:
        run = await lock_run(db, "run-1")
        data = use_v3(run)
        data.update(requires_analysis=True)
        data.pop("requires_calculation", None)  # restored pre-upgrade lease
        answer = data["answer"]
        answer["input"].update(question=QUESTION, mode="partial")
        answer["input_hash"] = content_hash(answer["input"])
        await save_run(db, run)
    claim.state.clear()
    claim.state.update(data)
    claim.payload["input_hash"] = answer["input_hash"]
    with pytest.raises(ValueError, match="calculation"):
        await streaming.execute_output(store, claim, SimpleNamespace())
    with pytest.raises(ValueError, match="calculation"):
        await streaming.append_delta(store, claim, "增加 60 元")
    assert not await streaming.read_chunks(store, "run-1", "user-1", 1, 0)


@pytest.mark.parametrize("omit", [None, 0, 1, 2, 3])
async def test_any_calculation_requires_every_source_even_if_quality_passes(store, omit):
    from agentic_rag.orchestration.contracts import Criterion
    from agentic_rag.orchestration.evidence import EvidencePreparer
    from tests.unit.orchestration.test_evidence import Hydrator, SNAPSHOT, SCOPE, candidate, ranked

    bundle = await EvidencePreparer(Hydrator()).prepare(
        [candidate("r", "year", ranked(str(i))) for i in range(4)],
        [Criterion(id="year", description="Both years and populations")],
        SCOPE,
        SNAPSHOT,
    )
    ids = list(bundle.packed.manifest)
    assert len(ids) == 4
    grade = {
        "decision": "sufficient",
        "bundle_hash": bundle.bundle_hash,
        "coverage": [
            {"criterion_id": "year", "status": "supported", "evidence_refs": ids},
        ],
    }
    result = {
        "status": "completed",
        "findings": [
            {"kind": "calculation", "evidence_refs": ids, "calculation_refs": ["arbitrary-result"]},
        ],
        "calculations": [{"id": "arbitrary-result", "operation": "difference", "value": 60}],
    }
    async with store.session_factory.begin() as db:
        run = await lock_run(db, "run-1")
        data = use_v3(run)
        data.update(question=QUESTION, route="research", requires_analysis=True)
        data["tasks"]["period-difference"] = {
            "spec": {"agent_type": "analysis", "required_for_answer": True, "dependencies": []},
            "acceptance": "accepted",
            "accepted_ref": "review",
            "analysis_result_ref": "analysis",
        }
        data["groups"]["g"] = {"acceptance": "accepted"}
        data["accepted"]["g"] = {
            "acceptance": "accepted",
            "grade_ref": "grade",
            "bundle_ref": "prepare",
            "snapshot_id": "snapshot",
        }
        for stage, payload in [
            ("grade", grade),
            ("prepare", bundle.model_dump(mode="json")),
            ("analysis", result),
        ]:
            await db.execute(
                insert(schema.results).values(
                    run_id="run-1",
                    id=stage,
                    work_id=stage,
                    stage=stage,
                    payload=payload,
                    content_hash=content_hash(payload),
                    created_at=await now(db),
                )
            )
        await db.execute(
            insert(schema.snapshots).values(
                run_id="run-1",
                group_key="g",
                id="snapshot",
                group_revision=1,
                aggregation_version=1,
                data={"missing_members": []},
            )
        )
        await freeze_answer(db, run)
        await save_run(db, run)

    claim = await store.claim((await store.list_ready("answer"))[0]["id"], "answer")
    await streaming.append_delta(
        store, claim, "增加 60 元。" + "".join(f"[cite:{key}]" for i, key in enumerate(ids) if i != omit)
    )
    await streaming.complete_text(store, claim)
    review = await store.claim((await store.list_ready("quality"))[0]["id"], "review")
    answer = review.state["answer"]
    await streaming.complete_quality(
        store,
        review,
        streaming.QualityResult(
            input_hash=answer["input_hash"],
            answer_hash=answer["answer_hash"],
            faithfulness="passed",
        ),
    )
    final = streaming.public_answer(await store.read_run("run-1"))
    assert final.faithfulness == ("passed" if omit is None else "failed")
