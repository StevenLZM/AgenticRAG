"""Lexical hints may not override tenant filters, model scores, or provenance."""

from types import SimpleNamespace

import pytest

from agentic_rag.retrieval.adapters.elasticsearch import ElasticsearchBm25Index
from agentic_rag.retrieval.fusion import rrf_fuse
from agentic_rag.retrieval.graph import RetrievalDependencies, RetrievalService
from agentic_rag.retrieval.models import ChildHit, RetrievalRequest
from agentic_rag.retrieval.parents import ParentScopeViolation, aggregate_parents
from agentic_rag.retrieval.reranker import Reranker
from tests.unit.retrieval.test_graph import FakeParentFetcher, FakeVector, SCOPE, SNAPSHOT, hit


def chunk(name, document, version, content):
    return hit(name).model_copy(update=dict(document_id=document, document_version_id=version, content=content))


class Client:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    async def search(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(body={"hits": {"hits": [
            {"_source": {**h.model_dump(), "id": h.child_id}, "_score": 1} for h in self.hits[:kwargs["size"]]
        ]}})


class Embedding:
    async def embed_query(self, text):
        return [1.0] * 1024


class Encoder:
    def predict(self, pairs):
        return [2.0 if "high relevance" in text else 1.0 for _, text in pairs]


@pytest.mark.parametrize("candidate_only", [True, False])
@pytest.mark.parametrize("query", [
    "远航物流公司两年的培训费用分别是多少？",
    "是谁发明了雨量计？",
    "What changes in the instructions for field measurements?",
])
async def test_one_lexical_vote_with_correct_filters_and_budget_across_domains(candidate_only, query):
    items = [
        chunk("other", "d1", "old", "本办法适用于远航物流公司。"),
        chunk("target", "d1", "new", "high relevance"),
        *[chunk(str(i), "d2", "v", "support") for i in range(40)],
    ]
    client = Client(items)
    lexical = ElasticsearchBm25Index(client, index_generation=SNAPSHOT.index_generation)
    vector = FakeVector([h.model_copy(update={"lane_rank": i}) for i, h in enumerate(items[:20], 1)])
    reranker = Reranker(Encoder(), model_version="local")
    try:
        engine = RetrievalService(RetrievalDependencies(Embedding(), vector, lexical, reranker, FakeParentFetcher()))
        request = RetrievalRequest(query=query, document_ids=("d1", "d2"), content_types=("paragraph",))
        if candidate_only:
            result = await engine.retrieve_candidates(request, SCOPE, SNAPSHOT)
            parents = aggregate_parents(result.hits)
        else:
            result = await engine.retrieve(request, SCOPE, SNAPSHOT)
            parents = result.parents
    finally:
        await reranker.aclose()
    assert parents[0].parent_id == "parent-target"
    assert parents[0].document_version_id == "new"
    assert len(client.calls) == 1
    clause = client.calls[0]["query"]["bool"]
    assert clause["must"] == {"match": {"contextualized_content": query}}
    assert "should" not in clause
    assert {"terms": {"document_id": ["d1", "d2"]}} in clause["filter"]
    assert {"terms": {"content_type": ["paragraph"]}} in clause["filter"]
    assert {"term": {"user_id": SCOPE.user_id}} in clause["filter"]
    assert {"term": {"is_active": True}} in clause["filter"]
    assert {"term": {"index_generation": SNAPSHOT.index_generation}} in clause["filter"]
    assert client.calls[0]["size"] == 40
    assert len(vector.calls) == 1
    assert len(result.observation.stages["rrf"]) == 30
    assert len(result.observation.stages["rerank"]) == 10
    assert len(parents) == 6


async def test_legacy_priority_is_readable_but_never_overrides_rrf_rerank_or_parent_selection():
    hits = [
        ChildHit.model_validate({**hit(str(i)).model_dump(), "scope_priority": i, "lane_rank": i + 1})
        for i in range(4)
    ]
    hits[0] = hits[0].model_copy(update={"content": "high relevance"})
    assert hits[-1].model_dump()["scope_priority"] == 3
    assert "scope_priority" not in ChildHit.model_json_schema()["properties"]
    fused = rrf_fuse([hits])
    assert [h.child_id for h in fused] == ["0", "1", "2", "3"]
    reranker = Reranker(Encoder(), model_version="local")
    try:
        ranked = await reranker.rerank("query", fused, limit=4)
    finally:
        await reranker.aclose()
    assert ranked.hits[0].child_id == "0"
    assert aggregate_parents(ranked.hits, limit=1)[0].parent_id == "parent-0"


@pytest.mark.parametrize("field", ["user_id", "document_id", "document_version_id"])
def test_parent_never_combines_different_source_identities(field):
    original = hit("one")
    changed = original.model_copy(update={"child_id": "two", field: "different"})
    with pytest.raises(ParentScopeViolation, match="provenance"):
        aggregate_parents([original, changed], max_children_per_parent=1)


async def test_research_delegation_preserves_model_search_without_inventing_a_subject():
    from agentic_rag.query.research_loop import ResearchAgentLoop
    from tests.unit.query.test_research_loop import _deps, _recording_dispatcher, _state

    state = _state()
    state["request"]["question"] = "远航物流公司采用哪份国际规范？"
    received = {}

    class Recording:
        async def delegate(self, items, context, **options):
            received.update(options["queries"])
            return await _recording_dispatcher().delegate(items, context, **options)

    queries = {"todo-1": "ISO 14001 概述"}
    loop = ResearchAgentLoop(_deps([{
        "action": "delegate_research", "todo_ids": ["todo-1"], "queries": queries,
    }], dispatcher=Recording()))
    await loop.ainvoke(state)
    assert received == queries
