"""Rendered search hits must point to the original bytes shown to the reader."""

from dataclasses import replace

import pytest

from agentic_rag.ingestion.manifest import validate_context_artifacts
from agentic_rag.models.contextual import ContextArtifactRef, text_sha256
from agentic_rag.orchestration.contracts import CandidateResult, Criterion
from agentic_rag.orchestration.evidence import EvidencePreparer
from agentic_rag.persistence.artifacts import LocalArtifactStore
from agentic_rag.persistence.elasticsearch import ElasticsearchChildIndexStore
from agentic_rag.query.answer_sources import (
    build_answer_sources,
    source_snapshot_matches_verified,
)
from agentic_rag.query.evidence_builder import EvidenceBuilder
from agentic_rag.retrieval.adapters.elasticsearch import ElasticsearchBm25Index
from agentic_rag.retrieval.context_evidence import (
    ContextSourceHydrator,
    reconstruct_parent_excerpt,
)
from agentic_rag.retrieval.models import (
    ChildHit,
    EvidenceBatch,
    ParentEvidence,
    RankedCandidates,
    RetrievalRequest,
)
from agentic_rag.retrieval.query_compiler import QueryCompiler
from tests.unit.ingestion.test_chunker import _words
from tests.unit.ingestion.test_structured_sources import _chunks, _build
from tests.unit.persistence.test_elasticsearch_staging import (
    _Client,
    _Response,
    _context,
    _embedded_child,
)
from tests.unit.query.test_answer_sources import answer
from tests.unit.query.test_evidence_builder import SCOPE, SNAPSHOT


TABLE = "城市\t金额\t税额\n上海\t500\t15\n北京\t750\t22"


def _hit(child):
    return ChildHit(
        child_id=child.id,
        parent_id=child.parent_id,
        user_id=child.user_id,
        document_id=child.document_id,
        document_version_id=child.document_version_id,
        content=child.content,
        ast_locator=child.ast_locator.model_dump_json(),
        lane="bm25",
        lane_rank=1,
        score=1,
    )


def _parent(parent, *hits):
    return ParentEvidence(
        parent_id=parent.id,
        document_id=parent.document_id,
        document_version_id=parent.document_version_id,
        content=parent.content,
        ast_locator=parent.ast_locator.model_dump_json(),
        child_hits=hits,
    )


async def _plan():
    return await QueryCompiler().compile(
        RetrievalRequest(query="查阅原文"), SCOPE, SNAPSHOT, None
    )


@pytest.mark.parametrize(
    "kind,text",
    [
        ("table", TABLE),
        ("list_item", "上海 500"),
        ("code", "fee = 500"),
        ("paragraph", "上海 500"),
    ],
)
async def test_query_plan_packs_canonical_source_and_replays_exact_excerpt(kind, text):
    _, parent, _ = _chunks(kind, (text,))
    hit = _hit(parent.children[0])
    batch = EvidenceBatch(
        query="查阅原文", query_plan=await _plan(), parents=(_parent(parent, hit),)
    )
    packed = EvidenceBuilder().build([batch], (), SCOPE, SNAPSHOT)
    assert len(packed.items) == 1
    item = packed.items[0]
    assert item.content == text
    assert item.source_child_ids == (hit.child_id,)
    assert item.content_hash == text_sha256(text)
    proof = reconstruct_parent_excerpt(packed.manifest[item.evidence_id], parent)
    assert proof["verified_content"] == text


@pytest.mark.parametrize("with_plan", [False, True])
async def test_table_rejects_changed_value_swapped_columns_and_wrong_row(with_plan):
    _, parent, _ = _chunks("table", (TABLE,))
    hit = _hit(parent.children[0])
    span = parent.children[0].ast_locator.spans[0]
    wrong = parent.children[0].ast_locator.model_copy(
        update={"spans": (span.model_copy(update={"row_to": span.row_to - 1}),)}
    )
    for change in (
        {"content": hit.content.replace("500", "599")},
        {
            "content": hit.content.replace("金额", "中转")
            .replace("税额", "金额")
            .replace("中转", "税额")
        },
        {"content": "北京\t750\t22"},
        {"ast_locator": wrong.model_dump_json()},
        {"document_version_id": "other-version"},
    ):
        batch = EvidenceBatch(
            query="查阅原文",
            query_plan=await _plan() if with_plan else None,
            parents=(_parent(parent, hit.model_copy(update=change)),),
        )
        assert not EvidenceBuilder().build([batch], (), SCOPE, SNAPSHOT).items, change


async def test_context_index_table_body_requires_original_header_and_rechecks_access(
    tmp_path,
):
    rows = [f"地区{i}\t{i * 10}" for i in range(26)]
    table = "城市\t金额\n" + "\n".join(rows)
    ast, parent, tokenizer = _chunks("table", (table,))
    assert len(parent.children) > 1
    artifacts = LocalArtifactStore(tmp_path)
    manifest = await _build(artifacts, ast, parent, tokenizer)
    ref = artifacts.put_json("version.json", manifest.payload())
    (loaded,) = validate_context_artifacts(
        manifest,
        artifacts,
        (parent.user_id, parent.document_id, parent.document_version_id),
    )
    snapshot = SNAPSHOT.model_copy(
        update={"index_generation": manifest.index_generation}
    )
    es = ElasticsearchBm25Index(
        _Client(),
        index_generation=manifest.index_generation,
        expected_representation_version="context-v1",
    )
    document = ElasticsearchChildIndexStore._document(
        _context(index_generation=manifest.index_generation),
        replace(_embedded_child(), chunk=loaded.children[-1]),
    )
    (hit,) = es._hits(
        _Response({"hits": {"hits": [{"_source": document, "_score": 1.0}]}}),
        lane="bm25",
    )

    class Authority:
        revoked = False

        async def manifest(self, doc, version, scope, snapshot, *, build_fingerprint):
            if self.revoked or (doc, version) != ("document-1", "version-1"):
                raise ValueError("source revoked")
            return ContextArtifactRef(**ref.__dict__)

    authority = Authority()
    hydrator = ContextSourceHydrator(artifacts=artifacts, authority=authority)
    supporting = await hydrator.hydrate([hit], SCOPE, snapshot, None)
    batch = EvidenceBatch(
        query="查阅原文", parents=(_parent(parent, hit),), supporting_context=supporting
    )
    packed = EvidenceBuilder().build([batch], (), SCOPE, snapshot)
    assert len(packed.items) == 1
    item = packed.items[0]
    assert item.content == table
    entry = packed.manifest[item.evidence_id]
    verified = await hydrator.authorize_parent(entry, SCOPE, snapshot)
    public = build_answer_sources(
        answer((item.evidence_id,)),
        packed,
        run_id="r",
        snapshot_id=snapshot.snapshot_id,
    )
    assert source_snapshot_matches_verified(public.items[0], verified)
    # A smaller budget still fits the last row, but loses its header.
    assert (
        not EvidenceBuilder()
        .build([batch], (), SCOPE, snapshot, max_tokens=packed.token_count - 20)
        .items
    )
    suffix = "…" + table[20:]
    forged = entry.model_copy(
        update={
            "parent_excerpt_length": len(suffix),
            "content_hash": text_sha256(suffix),
        }
    )
    with pytest.raises(ValueError):
        await hydrator.authorize_parent(forged, SCOPE, snapshot)
    authority.revoked = True
    with pytest.raises(ValueError, match="revoked"):
        await hydrator.authorize_parent(entry, SCOPE, snapshot)


@pytest.mark.parametrize("with_plan", [False, True])
async def test_same_parent_crop_only_credits_surviving_children_and_origins(with_plan):
    _, parent, _ = _chunks("paragraph", (_words(0, 395),))
    first, last = _hit(parent.children[0]), _hit(parent.children[-1])
    snapshot = SNAPSHOT.model_copy(update={"max_evidence_tokens": 1600})
    plan = (
        await QueryCompiler().compile(
            RetrievalRequest(query="查阅原文"), SCOPE, snapshot, None
        )
        if with_plan
        else None
    )

    class Hydrator:
        async def hydrate(self, selected, scope):
            return [_parent(parent, *p.child_hits) for p in selected]

    candidates = [
        CandidateResult(
            origin_key=f"task-{key}",
            criterion_ids=(key,),
            candidates=(
                RankedCandidates(
                    user_id=SCOPE.user_id,
                    snapshot_id=snapshot.snapshot_id,
                    index_generation=snapshot.index_generation,
                    query="查阅原文",
                    query_plan=plan,
                    hits=(hit,),
                ),
            ),
        )
        for key, hit in (("a", first), ("b", last), ("c", first))
    ]
    bundle = await EvidencePreparer(Hydrator()).prepare(
        candidates, [Criterion(id=k, description=k) for k in "abc"], SCOPE, snapshot
    )
    assert len(bundle.packed.items) == 1
    item = bundle.packed.items[0]
    assert first.content in item.content and last.content not in item.content
    assert item.covered_target_ids == ("a", "c")
    assert bundle.uncovered_criteria == ("b",)
    assert bundle.source_map == {item.evidence_id: ("task-a", "task-c")}
    assert bundle.candidate_map == {first.child_id: (item.evidence_id,)}


async def test_parent_repository_type_prevents_disguising_paragraph_as_list():
    from types import SimpleNamespace
    from agentic_rag.retrieval.parents import ParentFetcher, aggregate_parents

    _, parent, _ = _chunks("paragraph", ("500",))
    hit = _hit(parent.children[0]).model_copy(update={"content": "- 500"})

    class Repository:
        async def get_many(self, parent_ids, scope):
            return [
                SimpleNamespace(
                    **parent.model_dump(exclude={"ast_locator"}),
                    ast_locator=parent.ast_locator.model_dump_json(),
                    status="active",
                )
            ]

    selected = await ParentFetcher(Repository()).hydrate(
        aggregate_parents([hit]), SCOPE
    )
    batch = EvidenceBatch(
        query="查阅原文", query_plan=await _plan(), parents=tuple(selected)
    )
    assert not EvidenceBuilder().build([batch], (), SCOPE, SNAPSHOT).items


@pytest.mark.parametrize("locator", [None, '{"spans":[]}'])
async def test_missing_or_corrupt_parent_coordinates_cannot_downgrade_structured_hit(
    locator,
):
    _, parent, _ = _chunks("table", (TABLE,))
    hit = _hit(parent.children[0])
    if locator:
        hit = hit.model_copy(update={"ast_locator": locator, "content": TABLE})
    source = _parent(parent, hit).model_copy(update={"ast_locator": locator})
    for plan in (None, await _plan()):
        batch = EvidenceBatch(query="查阅原文", query_plan=plan, parents=(source,))
        assert not EvidenceBuilder().build([batch], (), SCOPE, SNAPSHOT).items


async def test_opaque_crop_cannot_credit_another_hit_outside_excerpt():
    from agentic_rag.query.evidence_builder import (
        EvidenceCoverageTarget,
        packed_child_ids,
    )
    from tests.unit.query.test_evidence_builder import batch, child, parent

    text = "first" + " " * 1800 + "last"
    a = child("p", content="first", locator="first")
    b = child("p", content="last", locator="last").model_copy(
        update={"child_id": "other"}
    )
    batches = [
        batch(parent("p", content=text, child_hit=h), target_ids=(key,))
        for key, h in (("a", a), ("b", b))
    ]
    targets = [EvidenceCoverageTarget(target_id=k, description=k) for k in "ab"]
    (item,) = EvidenceBuilder().build(batches, targets, SCOPE, SNAPSHOT).items
    assert item.covered_target_ids == ("a",)
    assert packed_child_ids(item, batches[1].parents[0]) == ()


def test_restored_batch_can_merge_with_newly_hydrated_type_without_downgrading_it():
    _, parent, _ = _chunks("paragraph", ("500",))
    hit = _hit(parent.children[0])
    source = _parent(parent, hit)
    hydrated = source.model_copy(update={"content_type": "paragraph"})
    current = EvidenceBatch(query="current", parents=(hydrated,))
    old = EvidenceBatch(query="old", parents=(source,))
    packed = EvidenceBuilder().build([old, current], (), SCOPE, SNAPSHOT)
    assert [item.content for item in packed.items] == ["500"]
    forged = hit.model_copy(update={"child_id": "extra", "content": "- 500"})
    corrupt = old.model_copy(update={"parents": (_parent(parent, forged),)})
    assert not EvidenceBuilder().build([corrupt, current], (), SCOPE, SNAPSHOT).items
