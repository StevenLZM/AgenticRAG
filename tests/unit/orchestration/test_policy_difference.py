"""Run the comparative policy calculation against approved originals, without an AnalysisDraft call."""

import json

import pytest

from agentic_rag.orchestration import analysis_assessment
from agentic_rag.orchestration.agents import AnalysisAgent, EvidenceInput
from agentic_rag.orchestration.contracts import CandidateResult, GradeResult
from agentic_rag.orchestration.evidence import EvidencePreparer
from agentic_rag.orchestration.period_comparison import planned_calculation
from agentic_rag.runtime.model_gateway import ModelResponse
from agentic_rag.runtime.model_stream import ModelStreamEvent
from tests.unit.orchestration.test_agents import Execution
from tests.unit.orchestration.test_evidence import Hydrator, SCOPE, SNAPSHOT, ranked
from tests.unit.orchestration.test_tool_supervisor import Provider, drive, invoke, start

QUESTION = "远航物流公司2025年相较2023年的每人每晚住宿报销上限增加多少元？列出两年的标准。"
STANDARD = "2025年成都住宿报销上限为每人每晚515元人民币，含税，以票据为准。"
SCOPE_TEXT = "本制度适用于远航物流公司成都办公点的正式员工，自2025年1月1日起执行，覆盖项目出差。"


def source(*, standard=STANDARD, scope=SCOPE_TEXT, scope_doc="current", scope_version="new", extra=None):
    batch = ranked()
    rows = [
        ("latest", "current", "new", standard),
        ("region", scope_doc, scope_version, scope),
        ("previous", "earlier", "old", STANDARD.replace("2025", "2023").replace("515", "375")),
        ("prior-region", "earlier", "old", SCOPE_TEXT.replace("2025", "2023")),
        ("noise", "noise", "foreign", STANDARD.replace("515", "880")),
    ]
    if extra:
        rows.append(("other", "current", "new", extra))
    hits = tuple(
        ranked(k, content=t).hits[0].model_copy(update={"document_id": d, "document_version_id": v})
        for k, d, v, t in rows
    )
    return batch.model_copy(update={"query": QUESTION, "hits": hits})


async def approved(*, dropped=None, swapped=False, **opts):
    lookup = planned_calculation(QUESTION).tasks[0]
    candidate = CandidateResult(
        origin_key=lookup.key, criterion_ids=tuple(c.id for c in lookup.criteria), candidates=(source(**opts),)
    )
    bundle = await EvidencePreparer(Hydrator()).prepare(
        [candidate], lookup.criteria, SCOPE, SNAPSHOT, question=QUESTION
    )
    by_parent = {p.parent_id: p.evidence_id for p in bundle.packed.items}
    refs = [["previous", "prior-region"], ["latest", "region", "other"]]
    if swapped:
        refs.reverse()
    grade = GradeResult.model_validate(
        {
            "decision": "sufficient",
            "bundle_hash": bundle.bundle_hash,
            "coverage": [
                {
                    "criterion_id": c.id,
                    "status": "supported",
                    "evidence_refs": [by_parent[k] for k in keys if k in by_parent and k != dropped],
                }
                for c, keys in zip(lookup.criteria, refs, strict=True)
            ],
        }
    )
    return EvidenceInput(result_ref="accepted", bundle=bundle, grade=grade)


async def compute(inp, question=QUESTION):
    lookup, task = planned_calculation(question).tasks
    execution = Execution()
    execution.question = question
    result = await AnalysisAgent().execute(
        task, [inp], {}, execution, dependency_results={lookup.key: inp.result_ref}
    )
    assert not execution.calls
    return result


@pytest.mark.parametrize("reverse", [False, True])
async def test_lodging_difference_preserves_order_and_both_versions(reverse):
    inp = await approved()
    q = QUESTION.replace("2025年相较2023年", "2023年比2025年") if reverse else QUESTION
    result = await compute(inp, q)
    assert result.status == "completed" and not result.gaps
    (calc,) = result.calculations
    assert calc.operation == "difference" and calc.id == "policy-difference"
    assert calc.unit == "元" and calc.value == (-140 if reverse else 140)
    assert [o.value for o in calc.operands] == ([515, 375] if reverse else [375, 515])
    assert all(
        o.quote in next(e.content for e in inp.bundle.packed.items if e.evidence_id == o.evidence_ref)
        and o.bundle_hash == inp.bundle.bundle_hash
        for o in calc.operands
    )
    assert set(result.findings[0].evidence_refs) == {ref for c in inp.grade.coverage for ref in c.evidence_refs}


@pytest.mark.parametrize(
    "opts",
    [
        {"dropped": "region"},
        {"dropped": "latest"},
        {"swapped": True},
        {"scope_doc": "unknown"},
        {"scope_version": "old"},
        {"scope": SCOPE_TEXT.replace("远航物流公司", "南方远航物流公司")},
        {"scope": SCOPE_TEXT.replace("适用", "不适用")},
        {"scope": SCOPE_TEXT.replace("2025年", "2024年")},
        {"scope": SCOPE_TEXT.replace("正式员工", "实习员工")},
        {"scope": SCOPE_TEXT.replace("成都", "杭州")},
        {"scope": SCOPE_TEXT.replace("成都", "杭州"), "standard": STANDARD.replace("成都", "杭州")},
        {"standard": STANDARD.replace("每人每晚", "每人每天")},
        {"standard": STANDARD.replace("含税", "不含税")},
        {"standard": STANDARD.replace("元人民币", "美元")},
        {"standard": STANDARD.replace("住宿报销", "餐费报销")},
        {"standard": STANDARD.replace("2025年", "2024年")},
        {"extra": STANDARD.replace("515", "650")},
        {"standard": STANDARD + STANDARD.replace("515", "650")},
    ],
)
async def test_incomparable_missing_or_ambiguous_sources_become_gaps(opts):
    result = await compute(await approved(**opts))
    assert result.status == "needs_input" and result.gaps and not result.calculations and not result.findings


@pytest.mark.parametrize("tamper", ["empty", "year_as_amount", "reversed", "sum", "drop_scope"])
async def test_sql_recomputes_template_instead_of_trusting_declared_operations(monkeypatch, tamper):
    inp = await approved()
    result = await compute(inp)
    spec = planned_calculation(QUESTION).tasks[1]
    mock_task = {"spec": spec.model_dump(mode="json"), "revision": 1, "input_version": 1, "round_id": 1}
    run = {"id": "r", "data": {"tasks": {spec.key: mock_task}, "question": QUESTION}}
    item = {
        "stage": "analysis",
        "payload": {"task_key": spec.key, "dependency_results": result.dependency_results},
    }
    raw = result.model_dump(mode="json")
    c = raw["calculations"][0]
    if tamper == "empty":
        raw.update(calculations=[], findings=[])
    elif tamper == "year_as_amount":
        c["operands"][0]["value"] = 2023
        c.update(expression="515.0-2023.0", value=-1508)
    elif tamper == "reversed":
        c["operands"].reverse()
        c.update(expression="375.0-515.0", value=-140)
    elif tamper == "sum":
        c.update(operation="sum", expression="375.0+515.0", value=890)
    else:
        raw["findings"][0]["evidence_refs"].pop()

    async def load(db, refs):
        return [inp]

    monkeypatch.setattr(analysis_assessment, "load_inputs", load)
    with pytest.raises(ValueError, match="policy"):
        await analysis_assessment.complete_analysis(None, run, item, "result", raw)
    assert "analysis_result_ref" not in mock_task


async def test_v2_uses_one_analysis_job_and_keeps_light_reviews(store):
    class Reviewer(Provider):
        async def retrieve_candidates(self, request, scope, snapshot, **kwargs):
            return source().model_copy(update={"snapshot_id": snapshot.snapshot_id})

        async def complete_structured(self, call, schema):
            if schema.__name__ == "AnalysisAssessment":
                self.calls.append((schema.__name__, call.requested_model))
                data = json.loads(call.messages[1]["content"])
                assert data["result"]["calculations"][0]["value"] == 140
                return ModelResponse(
                    value=schema.model_validate({"decision": "accepted", "supported_criteria": ["difference"]}),
                    requested_model="flash",
                    actual_model="flash",
                    input_tokens=10,
                    output_tokens=10,
                    attempts=1,
                    latency_ms=1,
                )
            return await super().complete_structured(call, schema)

        async def stream(self, call):
            data = json.loads(call.messages[1]["content"])
            ids = data["analyses"][0]["result"]["findings"][0]["evidence_refs"]
            assert len(ids) == 4
            yield ModelStreamEvent(
                kind="delta", text="515 - 375 = 140元。" + "".join(f"[cite:{i}]" for i in ids)
            )
            yield ModelStreamEvent(kind="completed", output_tokens=16)

    await start(store, QUESTION)
    reviewer = Reviewer({"calls": [invoke("spawn_agents", operation="calculation")]}, {"action": "finish"})
    state = await drive(store, reviewer)
    assert state["answer"]["faithfulness"] == "passed"
    assert state["tasks"]["period-difference"]["round_id"] == 1
    assert state["tasks"]["period-difference"]["acceptance"] == "accepted"
    assert not any(c[0] == "AnalysisDraft" for c in reviewer.calls)
    for role in ("GradeResult", "AnalysisAssessment", "QualityResult"):
        assert reviewer.calls.count((role, "flash")) == 1
