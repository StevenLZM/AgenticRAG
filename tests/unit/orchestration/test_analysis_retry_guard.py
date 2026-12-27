"""Analysis retries are proposed only for spendable, unchanged task inputs."""

import json

import pytest

from agentic_rag.orchestration.supervisor_tools import analysis_retries_exhausted, choose
from agentic_rag.orchestration.tool_dispatch import apply_decision
from tests.unit.orchestration.test_tool_supervisor import Provider, drive, invoke, start

SPAWN = invoke(
    "spawn_agents",
    tasks=[
        {"key": "source", "role": "retrieval", "objective": "Look up annual revenue"},
        {"key": "delta", "role": "analysis", "objective": "Compare values", "depends_on": ["source"]},
    ],
)
RETRY = {"calls": [invoke("spawn_agents", operation="retry_analysis", task_keys=["delta"])]}
PARTIAL = {"action": "finish", "mode": "partial"}


class RepeatedFailure(Provider):
    def __init__(self, *steps):
        super().__init__(*steps)
        self.attempts = 0
        self.schemas = []

    async def complete_structured(self, call, schema):
        if schema.__name__ == "BoundedAnalysisDraft":
            self.attempts += 1
            raise ValueError("Invalid analysis structure")
        if schema.__name__ == "ToolDecision":
            self.schemas.append(schema)
        return await super().complete_structured(call, schema)


async def test_analysis_exhaustion_closes_partial_without_invalid_supervisor_decisions(store):
    await start(store, "Analyze annual revenue")
    provider = RepeatedFailure({"calls": [SPAWN]}, RETRY, RETRY, RETRY)
    state = await drive(store, provider)
    assert provider.attempts == 2
    assert len(provider.inputs) == state["decision_count"] == 2
    assert not any("decision_rejected" in item for item in state["feedback"])
    assert [t["operation"] for t in state["tool_calls"]] == ["create", "retry_analysis"]
    assert state["answer"]["input"]["mode"] == "partial"
    assert state["answer"]["faithfulness"] != "passed"
    assert "retry_analysis" not in json.dumps(provider.schemas[0].model_json_schema())
    assert "retry_analysis" in json.dumps(provider.schemas[1].model_json_schema())
    assert provider.inputs[1]["retryable_analysis_keys"] == ["delta"]


async def test_undispatched_todo_keeps_supervisor_but_hides_exhausted_operation(store):
    await start(store, "Analyze annual revenue and find other sources")
    write = invoke("todo_write", steps=[{"key": k, "title": k} for k in ("source", "delta", "other")])
    provider = RepeatedFailure({"calls": [write, SPAWN]}, RETRY, PARTIAL)
    state = await drive(store, provider)
    assert len(provider.inputs) == 3
    assert provider.inputs[-1]["retryable_analysis_keys"] == []
    assert "retry_analysis" not in provider.inputs[-1]["tools"]["spawn_agents"]
    assert "retry_analysis" not in json.dumps(provider.schemas[-1].model_json_schema())
    assert "continue" in json.dumps(provider.schemas[-1].model_json_schema())
    assert state["answer"]["faithfulness"] != "passed"


class Capture:
    async def structured(self, role, payload, schema):
        self.retryable = payload["retryable_analysis_keys"]
        self.schema = schema
        return schema.model_validate(PARTIAL)


async def test_changed_inputs_and_open_evidence_gaps_keep_supplementation_available(store):
    await start(store, "Analyze annual revenue")
    state = await drive(store, RepeatedFailure({"calls": [SPAWN]}, RETRY))
    assert analysis_retries_exhausted(state)
    state["groups"]["source"]["acceptance"] = "partial"
    assert not analysis_retries_exhausted(state)
    state["groups"]["source"]["acceptance"] = "accepted"
    state["tasks"]["source"]["accepted_ref"] = "new-evidence"
    assert not analysis_retries_exhausted(state)


@pytest.mark.parametrize("reason", ["stale", "round_limit", "call_limit", "output_limit", "stage"])
async def test_unavailable_retry_is_hidden_and_revalidated_under_lock(store, reason):
    await start(store, "Analyze annual revenue")
    state = await drive(store, RepeatedFailure({"calls": [SPAWN]}, PARTIAL))
    task = state["tasks"]["delta"]
    assert task["round_id"] == 1
    if reason == "stale":
        state["tasks"]["source"]["accepted_ref"] = "changed"
    elif reason == "stage":
        task["failure_stage"] = "analysis_grade"
    elif reason == "round_limit":
        task["spec"]["budget"]["max_rounds"] = 1
    elif reason == "call_limit":
        task["usage"]["model_calls"] = task["spec"]["budget"]["max_model_calls"]
    elif reason == "output_limit":
        task["usage"]["output_tokens"] = task["spec"]["budget"]["max_output_tokens"]
    execution = Capture()
    await choose(state, execution)
    assert not execution.retryable
    assert "retry_analysis" not in json.dumps(execution.schema.model_json_schema())
    with pytest.raises(ValueError, match="analysis"):
        await apply_decision(None, {"data": state, "id": "v2"}, "stale-decision", RETRY)
    assert task["round_id"] == 1
