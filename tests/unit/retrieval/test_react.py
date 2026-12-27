"""ReAct can diversify one query without fetching, scoring, or authorizing again."""

from unittest.mock import AsyncMock

import pytest

from agentic_rag.retrieval.graph import RetrievalDependencies, RetrievalService
from agentic_rag.retrieval.models import RankedHitRef, RetrievalRequest
from agentic_rag.retrieval.parents import aggregate_parents
from agentic_rag.retrieval.query_context import QueryBusinessContext
from agentic_rag.retrieval.react import retrieve_candidates
from agentic_rag.retrieval.reranker import RerankResult
from agentic_rag.runtime.models import EvaluationMetadata, RetrievalBudget
from tests.unit.retrieval.test_graph import (
    REQUEST,
    SCOPE,
    SNAPSHOT,
    FakeEmbedding,
    FakeLexical,
    FakeParentFetcher,
    FakeVector,
    hit,
)


def snapshot_for(*, parents=3, children=4):
    budget = RetrievalBudget(dense_k=6, bm25_k=5, rrf_k=6, rerank_k=children, parent_k=parents)
    return SNAPSHOT.model_copy(update={"evaluation": EvaluationMetadata(
        session_id="test", dataset_sha256="0" * 64, corpus_snapshot_id="1" * 64,
        retrieval_budget=budget,
    )})


def sources(*parents):
    return [
        hit(str(i)).model_copy(update={"parent_id": parent, "lane_rank": i})
        for i, parent in enumerate(parents, 1)
    ]


class ReversedRanking:
    """Put the fusion leader below the cross-encoder cutoff."""

    def __init__(self, *, degraded=False):
        self.degraded = degraded
        self.limits = []

    async def rerank(self, query, candidates, *, limit):
        self.limits.append(limit)
        if self.degraded:
            return RerankResult(list(candidates[:limit]), True, "test")
        ranked = [
            h.model_copy(update={"rerank_score": float(-i)})
            for i, h in enumerate(reversed(candidates))
        ]
        return RerankResult(ranked[:limit], False, "test", window_counts=(1,) * len(candidates))


def dependencies(hits, *, degraded=False):
    return RetrievalDependencies(
        embedding=FakeEmbedding(), vector=FakeVector(hits), lexical=FakeLexical([]),
        reranker=ReversedRanking(degraded=degraded), parent_fetcher=FakeParentFetcher(),
    )


async def test_preserves_fusion_leader_inside_fixed_budget_and_reports_actual_final_hits():
    deps = dependencies(sources("a", "b", "c", "d", "e", "f"))
    service = RetrievalService(deps)
    snapshot = snapshot_for()
    batch = await retrieve_candidates(service, REQUEST, SCOPE, snapshot)
    assert [h.parent_id for h in batch.hits] == ["f", "e", "a"]
    assert batch.hits[-1].rerank_score is None
    assert batch.hits[-1].rrf_score is not None
    assert len(deps.vector.calls) == len(deps.lexical.calls) == 1
    assert deps.vector.calls[0][2] == 6 and deps.lexical.calls[0][2] == 5
    assert deps.reranker.limits == [4]
    assert not deps.parent_fetcher.calls
    obs = batch.observation
    assert obs.candidate_counts["rerank_pairs"] == 6
    assert obs.candidate_counts["cross_encoder_returned"] == 4
    assert obs.candidate_counts["reranker"] == len(batch.hits)
    assert obs.candidate_counts["rrf_supplements"] == 1
    assert obs.stages["rerank"] == tuple(RankedHitRef.model_validate(h, from_attributes=True) for h in batch.hits)
    assert [h.parent_id for h in obs.stages["rrf"]] == list("abcdef")
    # The same service still exposes the unchanged legacy path.
    legacy = await service.retrieve_candidates(REQUEST, SCOPE, snapshot)
    assert [h.parent_id for h in legacy.hits] == ["f", "e", "d", "c"]
    assert "rrf_supplements" not in legacy.observation.candidate_counts


async def test_fills_duplicate_parent_slots_and_preserves_extra_scored_child():
    deps = dependencies(sources("a", "b", "c", "c", "c", "c"))
    batch = await retrieve_candidates(RetrievalService(deps), REQUEST, SCOPE, snapshot_for())
    assert [h.child_id for h in batch.hits] == ["6", "5", "1", "2"]
    assert {p.parent_id for p in aggregate_parents(batch.hits, limit=3)} == {"a", "b", "c"}
    assert batch.observation.candidate_counts["rrf_supplements"] == 2


@pytest.mark.parametrize("degraded,parents", [(True, 3), (False, 1)])
async def test_keeps_fallback_and_single_parent_winner(degraded, parents):
    deps = dependencies(sources("a", "b", "c", "d", "e", "f"), degraded=degraded)
    service = RetrievalService(deps)
    snapshot = snapshot_for(parents=parents)
    raw = await service.retrieve_candidates(REQUEST, SCOPE, snapshot)
    actual = await retrieve_candidates(service, REQUEST, SCOPE, snapshot)
    assert actual.hits == raw.hits
    assert actual.degraded_components == raw.degraded_components


@pytest.mark.parametrize("bad", [{"user_id": "another"}, {"document_id": "another"}])
async def test_supplement_cannot_bypass_scope(bad):
    pool = sources("a", "b", "c", "d", "e", "f")
    pool[0] = pool[0].model_copy(update=bad)
    request = RetrievalRequest(query=REQUEST.query, document_ids=("document-1",))
    with pytest.raises(ValueError, match="scope"):
        await retrieve_candidates(RetrievalService(dependencies(pool)), request, SCOPE, snapshot_for())


async def test_custom_port_only_receives_its_original_contract():
    service = AsyncMock(spec=RetrievalService)
    actual = await retrieve_candidates(service, REQUEST, SCOPE, SNAPSHOT)
    service.retrieve_candidates.assert_awaited_once_with(REQUEST, SCOPE, SNAPSHOT)
    assert actual is service.retrieve_candidates.return_value
    context = QueryBusinessContext(owner_id=SCOPE.user_id, source_question=REQUEST.query)
    await retrieve_candidates(service, REQUEST, SCOPE, SNAPSHOT, business_context=context)
    service.retrieve_candidates.assert_awaited_with(REQUEST, SCOPE, SNAPSHOT, business_context=context)


async def test_spare_slots_cannot_evict_a_lower_ranked_distinct_parent():
    deps = dependencies(sources("a", "b", "d", "c", "c", "c"))
    batch = await retrieve_candidates(RetrievalService(deps), REQUEST, SCOPE, snapshot_for())
    assert [h.parent_id for h in batch.hits] == ["c", "c", "d", "a"]
    assert batch.hits[2].rerank_score == -3
    assert batch.hits[3].rerank_score is None


async def test_empty_query_result_cannot_borrow_from_a_previous_invocation():
    deps = dependencies(sources("a", "b", "c", "d", "e", "f"))
    service = RetrievalService(deps)
    assert (await retrieve_candidates(service, REQUEST, SCOPE, SNAPSHOT)).hits
    other = RetrievalRequest(query="another query", strategy="keyword")
    result = await retrieve_candidates(service, other, SCOPE, SNAPSHOT)
    assert result.query == other.query and result.hits == ()
    assert result.observation.strategy == "keyword"
    assert len(deps.vector.calls) == 1


async def test_conflicting_parent_provenance_is_not_hidden_by_deduplication():
    pool = sources("a", "b", "c", "a", "d", "e")
    pool[0] = pool[0].model_copy(update={"document_version_id": "another-version"})
    with pytest.raises(ValueError, match="provenance"):
        await retrieve_candidates(RetrievalService(dependencies(pool)), REQUEST, SCOPE, snapshot_for())
