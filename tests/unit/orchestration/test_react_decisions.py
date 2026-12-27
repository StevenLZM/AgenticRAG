"""Verify that no mandatory planning or grading phase gates native decisions."""

import pytest

from tests.unit.evals.test_supervisor_trace import collect, public_run, supervisor  # noqa: F401
from tests.unit.orchestration.test_react_runtime import CONFIG, Client, drive, request


@pytest.mark.parametrize("supervisor", [(CONFIG, "Can you help with this?")], indirect=True)
@pytest.mark.parametrize(
    ("turn", "text", "mode"),
    [
        ("Of course.", "Of course.", "chat"),
        ([request("ask_user", question="Which file?")], "Which file?", "clarification"),
    ],
)
async def test_direct_answer_and_clarification_do_not_require_search(supervisor, turn, text, mode):  # noqa: F811
    engine, store = supervisor
    client = Client(turn)
    run = await drive(store, client)
    answer = run["data"]["answer"]
    assert answer["text"] == text
    assert answer["input"]["mode"] == mode
    assert answer["faithfulness"] == "not_applicable"
    assert len(client.requests) == 1
    trace = await collect(engine, await public_run(store, CONFIG), CONFIG)
    assert trace["retrieval_calls"] == 0
    assert trace["grades"] == []


@pytest.mark.parametrize("supervisor", [(CONFIG, "Help me identify the source.")], indirect=True)
async def test_clarification_waits_for_sibling_search_and_keeps_source_binding(supervisor):  # noqa: F811
    engine, store = supervisor
    client = Client(
        [request("ask_user", question="Which file?"), request("search_knowledge", query="source")],
        [request("ask_user", question="Do you mean this source [cite:s1]?")],
    )
    run = await drive(store, client)
    answer = run["data"]["answer"]
    assert len(client.requests) == 2
    assert answer["input"]["mode"] == "partial"
    assert answer["faithfulness"] == "unreviewed"
    evidence_id = answer["input"]["evidence"][0]["evidence_id"]
    assert answer["text"] == f"Do you mean this source [cite:{evidence_id}]?"
    trace = await collect(engine, await public_run(store, CONFIG), CONFIG)
    assert trace["retrieval_calls"] == 1
    assert trace["cited_evidence_ids"] == [evidence_id]


@pytest.mark.parametrize("supervisor", [(CONFIG, "Look up both related topics.")], indirect=True)
async def test_delegated_retrieval_uses_real_queries_without_prescribed_tasks(supervisor):  # noqa: F811
    engine, store = supervisor
    client = Client(
        [request("spawn_agent", role="retrieval", objective="Find supporting text")],
        '{"queries": ["first source", "second source"], "strategy": "hybrid"}',
        "See [cite:s1].",
    )
    run = await drive(store, client)
    receipt, = run["data"]["tool_calls"]
    assert receipt["output"]["queries"] == ["first source", "second source"]
    assert run["data"]["budget"]["queries"]["used"] == 2
    trace = await collect(engine, await public_run(store, CONFIG), CONFIG)
    assert trace["retrieval_calls"] == 2
    assert not trace["grades"]
