"""The model judges support. SQL binds a judgment to exactly one analytical result."""
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from agentic_rag.orchestration.agents import AnalysisAgent
from agentic_rag.orchestration.analysis_assessment import AnalysisAssessment, assess, validate_assessment
from agentic_rag.orchestration.contracts import content_hash
from agentic_rag.orchestration.execution import ModelExecution
from agentic_rag.runtime.model_gateway import ModelGateway, StructuredOutputValidationError
from tests.unit.orchestration.test_agents import Execution, analysis_task, inputs
from tests.unit.orchestration.test_store import dispatch


async def report():
    evidence, ref = await inputs()
    task = analysis_task()
    proposal = {"findings": [{"statement": "ACME revenue", "evidence_refs": [ref], "criterion_ids": ["revenue"]}]}
    result = await AnalysisAgent().execute(task, [evidence], {}, Execution(proposal), dependency_results={"r1": "grade-1"})
    return task, result, [evidence]


async def test_model_does_not_have_to_copy_hash_but_stored_reviews_require_it():
    task, result, evidence = await report()
    review = {"decision": "accepted", "supported_criteria": ["revenue"]}

    class Inspect(Execution):
        async def structured(self, role, payload, schema, *, light=False):
            assert role == "analysis_assessment" and light
            assert "result_hash" not in schema.model_json_schema()["properties"]
            assert payload["review_criteria"] == ["revenue"]
            return schema.model_validate(review)

    bound = await assess(task, result, evidence, Inspect())
    assert bound.result_hash == content_hash(result)
    durable = AnalysisAssessment.model_validate(bound.model_dump(mode="json"))
    validate_assessment(task, result, durable)
    with pytest.raises(ValidationError):
        AnalysisAssessment.model_validate(review)
    with pytest.raises(ValueError, match="input mismatch"):
        validate_assessment(task, result.model_copy(update={"input_version": 2}), durable)


class Client:
    def __init__(self, *replies):
        self.chat = SimpleNamespace(completions=self)
        self.replies = iter(replies)
        self.requests = []

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        return {"model": "test", "choices": [{"message": {"content": json.dumps(next(self.replies))}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 10}}


@pytest.mark.parametrize(("invalid", "diagnostic"), [
    ({"result_hash": "wrong", "decision": "accepted", "supported_criteria": ["revenue"]}, "input mismatch"),
    ({"decision": "accepted", "supported_criteria": ["source-criterion"]}, "criterion scope"),
    ({"decision": "needs_input", "gaps": [{"criterion_id": "other", "description": "missing"}]}, "criterion scope"),
    ({"decision": "accepted"}, "supported criteria"),
])
async def test_bad_review_is_repaired_inside_one_reserved_gateway_operation(store, invalid, diagnostic):
    task, result, evidence = await report()
    client = Client(invalid, {"decision": "accepted", "supported_criteria": ["revenue"]})
    claim = await store.claim((await dispatch(store))[0], "review-worker")
    execution = ModelExecution(store, claim, ModelGateway(client, max_retries=0))
    bound = await assess(task, result, evidence, execution)
    assert bound.result_hash == content_hash(result)
    assert len(client.requests) == 2
    assert diagnostic in client.requests[-1]["messages"][-1]["content"]
    state = (await store.read_run("run-1"))["data"]
    assert state["budget"]["model_calls"]["used"] == 2
    assert not state["reservations"]


async def test_repair_exhaustion_cannot_accept_incomplete_analysis(store):
    task, result, evidence = await report()
    incomplete = result.model_copy(update={"status": "needs_input"})
    reply = {"decision": "accepted", "supported_criteria": ["revenue"], "result_hash": content_hash(incomplete)}
    client = Client(reply, reply)
    claim = await store.claim((await dispatch(store))[0], "review-worker")
    execution = ModelExecution(store, claim, ModelGateway(client, max_retries=0))
    with pytest.raises(StructuredOutputValidationError):
        await assess(task, incomplete, evidence, execution)
    assert len(client.requests) == 2


async def test_negative_review_is_never_upgraded():
    task, result, evidence = await report()
    gap = {"criterion_id": "revenue", "description": "Different measurement bases"}
    bound = await assess(task, result, evidence, Execution({"decision": "needs_input", "gaps": [gap]}))
    assert bound.decision == "needs_input" and not bound.supported_criteria
    assert bound.gaps[0].description == gap["description"]


@pytest.mark.parametrize("stage", ["prepare", "grade"])
async def test_analysis_dependencies_reject_foreign_runs_and_mutated_sql_inputs(store, stage):
    from sqlalchemy import update
    from agentic_rag.orchestration import schema
    from agentic_rag.orchestration.analysis_assessment import load_inputs
    from tests.unit.orchestration.test_store import finish_candidate, prepare_and_grade

    first, second = await dispatch(store)
    await finish_candidate(store, first, "r1")
    await finish_candidate(store, second, "r2")
    grade = await prepare_and_grade(store)
    await store.accept_grade("run-1", "g1", grade)
    dependencies = {"r1": grade, "r2": grade}
    async with store.session_factory.begin() as db:
        original, = await load_inputs(db, dependencies, run_id="run-1")
        assert original.grade.bundle_hash == original.bundle.bundle_hash
        with pytest.raises(ValueError, match="analysis dependencies"):
            await load_inputs(db, dependencies, run_id="another-run")
        await db.execute(update(schema.results).where(schema.results.c.stage == stage).values(content_hash="a" * 64))
        with pytest.raises(ValueError, match="content mismatch"):
            await load_inputs(db, dependencies, run_id="run-1")


def test_original_general_arithmetic_record_keeps_review_hash_after_reload():
    from agentic_rag.orchestration.agents import AnalysisResult

    operand = {"source_kind": "user_input", "evidence_ref": "query", "bundle_hash": "saved",
               "quote": "3.1", "unit": "number", "entity": "user_input", "period": "unspecified", "value": 3.1}
    raw = {
        "task_key": "a", "task_revision": 1, "round_id": 1, "input_version": 1, "dependency_results": {},
        "status": "completed", "findings": [], "gaps": [], "context": {},
        "calculations": [{"id": "s", "criterion_ids": ["c"], "operands": [operand], "operation": "sum",
                          "expression": "3.1", "value": 3.1, "unit": "number"}],
    }
    assert content_hash(AnalysisResult.model_validate(raw)) == content_hash(raw)


async def test_incompatible_saved_analysis_is_consumed_once_and_never_released(store, monkeypatch):
    """Simulate an upgrade between a legacy review commit and its inbox receipt."""
    from sqlalchemy import select, update
    from agentic_rag.orchestration import analysis_assessment, schema
    from tests.unit.orchestration.test_tool_supervisor import Provider, drive, invoke, start

    await start(store, "请合并 100 和 120。")
    accept = analysis_assessment.accept_analysis

    async def restore_retired_record(db, run, result_id, payload):
        table = schema.results
        key = run["data"]["tasks"]["total"]["analysis_result_ref"]
        old = await db.scalar(select(table.c.payload).where(table.c.id == key))
        old["calculations"][0]["operation"] = "retired_operation"
        old_review = {**payload, "result_hash": content_hash(old)}
        for rid, raw in ((key, old), (result_id, old_review)):
            await db.execute(update(table).where(table.c.id == rid).values(payload=raw, content_hash=content_hash(raw)))
        await accept(db, run, result_id, old_review)

    monkeypatch.setattr(analysis_assessment, "accept_analysis", restore_retired_record)
    provider = Provider({"calls": [invoke("spawn_agents", tasks=[
        {"key": "total", "role": "analysis", "objective": "Sum", "calculation_required": True}])]},
        {"action": "finish", "mode": "partial"})
    data = await drive(store, provider)
    assert not data["pending_results"] and not data["tasks"]["total"]["accepted_ref"]
    assert data["tasks"]["total"]["usage"]["model_calls"] == 2
    assert sum(f.get("error") == "incompatible_analysis_record" for f in data["feedback"]) == 1
    assert data["answer"]["faithfulness"] == "unavailable" and "220" not in data["answer"]["text"]
