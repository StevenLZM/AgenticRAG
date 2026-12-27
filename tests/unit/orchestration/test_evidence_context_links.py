"""Use graded context links across original, versioned passages."""

import json

import pytest

from agentic_rag.orchestration.contracts import Criterion, PreparedBundle
from agentic_rag.orchestration.evidence import EvidencePreparer
from agentic_rag.runtime.model_stream import ModelStreamEvent
from tests.unit.orchestration.test_evidence import SNAPSHOT, SCOPE, Hydrator, candidate, ranked
from tests.unit.orchestration.test_tool_supervisor import Provider, drive, invoke, start

QUESTION = "远航物流公司2026年深圳住宿报销上限是多少？单位是什么？"
SCOPE_TEXT = "本制度适用于远航物流公司深圳办公点的正式员工，自2026年1月1日起执行。"


def policy(*rows):
    hits = tuple(
        ranked(key, content=text)
        .hits[0]
        .model_copy(update={"document_id": doc, "document_version_id": version})
        for key, doc, version, text in rows
    )
    return ranked().model_copy(update={"hits": hits, "query": "远航物流公司 2026 深圳 住宿报销上限 单位"})


SIX = policy(
    ("amount", "d", "now", "2026年深圳住宿报销上限为每人每晚500元人民币。"),
    ("scope", "d", "now", SCOPE_TEXT),
    ("old", "d", "old", "2025年深圳住宿报销上限为每人每晚440元人民币。"),
    ("old-scope", "d", "old", SCOPE_TEXT.replace("2026", "2025")),
    ("unknown", "e", "now", "2026年深圳住宿报销上限为每人每晚700元人民币。"),
    ("unbound", "f", "v3", "2026年深圳住宿报销上限为每人每晚800元人民币。"),
)


async def prepare(batch, question=QUESTION, snapshot=SNAPSHOT):
    return await EvidencePreparer(Hydrator()).prepare(
        [candidate("retrieval", "standard", batch.model_copy(update={"snapshot_id": snapshot.snapshot_id}))],
        [Criterion(id="standard", description="Find lodging amount")],
        SCOPE,
        snapshot,
        question=question,
    )


async def test_competing_versions_survive_until_independent_review():
    bundle = await prepare(SIX)
    # Generic diversity caps can omit items but never apply a semantic filter.
    assert bundle.packed == (await prepare(SIX, "")).packed
    assert {"amount", "scope", "old", "unknown"} <= {i.parent_id for i in bundle.packed.items}
    assert {"c-amount", "c-old"} <= set(bundle.candidate_map)
    assert set(bundle.source_map) == set(bundle.packed.manifest)
    assert not bundle.policy_support
    assert PreparedBundle.model_validate_json(bundle.model_dump_json()).bundle_hash == bundle.bundle_hash


async def test_conflicts_negation_and_examples_are_visible_to_semantic_review():
    batch = policy(
        ("a", "a", "v1", SCOPE_TEXT + "上限500元。"),
        ("b", "b", "v2", SCOPE_TEXT.replace("适用", "适 用") + "上限600元。"),
        ("c", "c", "v3", SCOPE_TEXT.replace("适用", "不适用")),
        ("d", "d", "v4", SCOPE_TEXT.replace("公司", "公司以外")),
        ("e", "e", "v5", "客户举例：" + SCOPE_TEXT),
        ("f", "f", "v6", SCOPE_TEXT.replace("远航物流", "其他物流")),
    )
    bundle = await prepare(batch)
    assert {i.document_id for i in bundle.packed.items} == {"a", "b", "c", "d", "e", "f"}


@pytest.mark.parametrize(
    "question",
    [
        "远航物流公司2026年和2025年住宿报销上限差多少？",
        "远航物流公司和其他物流公司2026年住宿报销上限是多少？",
        "远航物流公司2026年营业收入是多少？",
        "深圳住宿报销上限是多少？",
    ],
)
async def test_search_rewrite_cannot_narrow_unrelated_or_multi_target_request(question):
    result = await prepare(SIX, question)
    assert result.packed == (await prepare(SIX, "")).packed
    assert "700元" in result.packed.rendered_context
    assert not result.policy_support


@pytest.mark.parametrize("context", ["missing", "old", "unknown", "scope"])
async def test_incomplete_or_cross_version_context_cannot_license_a_fact(context):
    from agentic_rag.orchestration.assessment import validate_grade
    from agentic_rag.orchestration.contracts import GradeResult

    bundle = await prepare(SIX)
    refs = {i.parent_id: i.evidence_id for i in bundle.packed.items}
    grade = GradeResult(bundle_hash=bundle.bundle_hash, decision="sufficient",
        coverage=[{"criterion_id": "standard", "status": "supported", "evidence_refs": list(refs.values())}],
        context_links=[{"evidence_ref": refs["amount"], "context_refs": [refs.get(context, context)]}])
    if context == "scope":
        validate_grade(grade, bundle)
    else:
        with pytest.raises(ValueError, match="context link"):
            validate_grade(grade, bundle)


async def test_no_positive_authority_or_explicit_selection_keeps_legacy_review():
    explicit = SIX.model_copy(update={"document_ids": ("d", "e", "f")})
    unknown = SIX.model_copy(update={"hits": (SIX.hits[0], SIX.hits[-1])})
    for batch in (explicit, unknown):
        assert (await prepare(batch)).packed == (await prepare(batch, "")).packed


async def test_hydrator_cannot_relabel_a_selected_parent_as_another_document():
    class WrongSource(Hydrator):
        async def hydrate(self, selected, scope):
            parents = await super().hydrate(selected, scope)
            return [p.model_copy(update={"document_id": "wrong"}) for p in parents]

    with pytest.raises(ValueError, match="authorized parent"):
        await EvidencePreparer(WrongSource()).prepare(
            [candidate("r", "standard", SIX)],
            [Criterion(id="standard", description=QUESTION)],
            SCOPE,
            SNAPSHOT,
            question=QUESTION,
        )


async def test_a_still_applicable_older_policy_quoting_current_year_is_not_silenced():
    batch = policy(
        ("a", "d", "now", SCOPE_TEXT + "上限500元。"),
        ("b", "e", "older", SCOPE_TEXT.replace("2026", "2025")),
        ("c", "e", "older", "2026年深圳住宿报销上限600元。"),
    )
    result = await prepare(batch)
    assert "500元" in result.packed.rendered_context and "600元" in result.packed.rendered_context


async def test_conflict_cannot_be_promoted_to_sufficient_even_with_references():
    from agentic_rag.orchestration.contracts import GradeResult
    from agentic_rag.orchestration.assessment import validate_grade

    bundle = await prepare(SIX)
    conflict = GradeResult(bundle_hash=bundle.bundle_hash, decision="sufficient",
        coverage=[{"criterion_id": "standard", "status": "conflict", "evidence_refs": list(bundle.packed.manifest)}])
    with pytest.raises(ValueError, match="conflict"):
        validate_grade(conflict, bundle)


async def test_multiple_populations_in_one_policy_do_not_assume_one_shared_scope():
    batch = policy(
        ("a", "d", "now", SCOPE_TEXT),
        ("b", "d", "now", SCOPE_TEXT.replace("深圳", "上海")),
        ("c", "d", "now", "2026年每人每晚500元。"),
    )
    result = await prepare(batch)
    assert len(result.packed.items) == 3 and not result.policy_support


@pytest.mark.parametrize("cite", [("amount",), ("scope",), ("amount", "scope")])
async def test_reviewer_selects_sources_and_publication_enforces_same_version_link(store, cite):
    class PolicyProvider(Provider):
        async def retrieve_candidates(self, request, scope, snapshot, **kwargs):
            return SIX.model_copy(update={"snapshot_id": snapshot.snapshot_id})

        async def complete_structured(self, call, schema):
            response = await super().complete_structured(call, schema)
            if schema.__name__ == "GradeResult":
                bundle = await prepare(SIX, snapshot=call.snapshot)
                refs = {i.parent_id: i.evidence_id for i in bundle.packed.items}
                choice = schema.model_validate({
                    "decision": "sufficient",
                    "coverage": [{"criterion_id": "answer", "status": "supported",
                                  "evidence_refs": [refs["amount"], refs["scope"]]}],
                    "context_links": [{"evidence_ref": refs["amount"], "context_refs": [refs["scope"]]}],
                })
                return response.model_copy(update={"value": choice})
            return response

        async def stream(self, call):
            frozen = json.loads(call.messages[1]["content"])
            refs = {item["parent_id"]: item["evidence_id"] for item in frozen["evidence"]}
            text = "每人每晚500元人民币。" + "".join(f"[cite:{refs[k]}]" for k in cite)
            yield ModelStreamEvent(kind="delta", text=text)
            yield ModelStreamEvent(kind="completed", output_tokens=16)

    await start(store, QUESTION)
    provider = PolicyProvider({"calls": [invoke("fast_retrieval", query=SIX.query, on_sufficient="finish")]})
    state = await drive(store, provider)
    request = json.loads(provider.requests["GradeResult"].messages[1]["content"])
    assert len(request["evidence_ids"]) == len((await prepare(SIX)).packed.items) and "700元" in request["evidence"]
    assert len(state["answer"]["input"]["evidence"]) == 2
    assert state["answer"]["faithfulness"] == ("passed" if len(cite) == 2 else "failed")


async def test_missing_required_document_demotes_context_links_and_reports_gap():
    from agentic_rag.orchestration.assessment import constrain_sources, validate_grade
    from agentic_rag.orchestration.contracts import GradeResult

    bundle = await prepare(SIX)
    refs = {i.parent_id: i.evidence_id for i in bundle.packed.items}
    grade = GradeResult(bundle_hash=bundle.bundle_hash, decision="sufficient",
        coverage=[{"criterion_id": "standard", "status": "supported", "evidence_refs": list(refs.values())}],
        context_links=[{"evidence_ref": refs["amount"], "context_refs": [refs["scope"]]}])

    class DB:
        async def execute(self, statement):
            return self

        def scalar_one(self):
            return bundle.model_dump(mode="json")

    run = {"data": {
        "groups": {"group": {"spec": {"members": [{"task_key": "lookup"}]}}},
        "tasks": {"lookup": {"spec": {"criteria": [{"id": "standard"}],
                                      "sources": {"required_document_ids": ["absent"]}}}},
    }}
    raw = await constrain_sources(DB(), run, {"payload": {"group_key": "group", "bundle_ref": "source"}},
                                  grade.model_dump(mode="json"))
    limited = GradeResult.model_validate(raw)
    validate_grade(limited, bundle)
    assert limited.decision == "insufficient" and not limited.context_links
    assert limited.gaps and "absent" in limited.gaps[0].description
