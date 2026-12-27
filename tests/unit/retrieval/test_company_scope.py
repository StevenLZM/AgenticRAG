"""Two companies share a city and the newer policy lives in a separate version."""

from types import SimpleNamespace

import pytest

from agentic_rag.retrieval.adapters.elasticsearch import ElasticsearchBm25Index
from agentic_rag.retrieval.graph import RetrievalDependencies, RetrievalService
from agentic_rag.retrieval.models import RetrievalRequest
from agentic_rag.retrieval.parents import aggregate_parents
from agentic_rag.retrieval.reranker import Reranker
from tests.unit.retrieval.test_graph import FakeParentFetcher, FakeVector, SCOPE, SNAPSHOT, hit

COMPANY = "远航物流公司"
QUESTION = "远航物流公司两年的培训费用分别是多少？"


def chunk(name, document, version, content):
    return hit(name).model_copy(update=dict(document_id=document, document_version_id=version, content=content))


def response(hits):
    return SimpleNamespace(body={"hits": {"hits": [
        {"_source": {**h.model_dump(), "id": h.child_id}, "_score": 1} for h in hits
    ]}})


class Client:
    def __init__(self, anchors, topics):
        self.anchors = anchors
        self.topics = topics
        self.calls = []

    async def search(self, **kwargs):
        self.calls.append(kwargs)
        query = kwargs["query"]["bool"]
        hits = self.anchors if "match_phrase" in query["must"] else self.topics
        return response(hits[:kwargs["size"]])


class Embedding:
    async def embed_query(self, text):
        return [1.0] * 1024


class Encoder:
    def predict(self, pairs):
        # Irrelevant documents beat both eligibility clauses without version-aware ranking.
        return [100.0 if "无关" in text else -2.0 if "适用" in text else 1.0 for _, text in pairs]


@pytest.mark.parametrize("candidate_only", [True, False])
async def test_scope_and_terms_survive_fusion_rerank_and_both_parent_paths(candidate_only):
    anchors = [chunk(f"scope{i}", f"d{i}", f"v{i}", f"本办法适用于{COMPANY}华北地区员工。") for i in (1, 2)]
    terms = [chunk(f"term{i}", f"d{i}", f"v{i}", f"年度培训费用{i}千元。") for i in (1, 2)]
    distractors = [chunk(str(i), "d1", "other-version", "无关公司培训费用") for i in range(35)]
    client = Client(anchors, [*terms, *distractors])
    lexical = ElasticsearchBm25Index(client, index_generation=SNAPSHOT.index_generation)
    vector = FakeVector([h.model_copy(update={"lane_rank": i}) for i, h in enumerate(distractors, 1)])
    reranker = Reranker(Encoder(), model_version="local")
    try:
        engine = RetrievalService(RetrievalDependencies(Embedding(), vector, lexical, reranker, FakeParentFetcher()))
        request = RetrievalRequest(query=QUESTION, document_ids=("d1", "d2"), content_types=("paragraph",))
        if candidate_only:
            result = await engine.retrieve_candidates(request, SCOPE, SNAPSHOT)
            parents = aggregate_parents(result.hits)
        else:
            result = await engine.retrieve(request, SCOPE, SNAPSHOT)
            parents = result.parents
    finally:
        await reranker.aclose()
    assert {p.parent_id for p in parents[:4]} == {"parent-" + h.child_id for h in [*anchors, *terms]}
    assert len(client.calls) == 2
    lookup, topic = (c["query"]["bool"] for c in client.calls)
    assert lookup["filter"] == topic["filter"]
    assert {"terms": {"document_id": ["d1", "d2"]}} in lookup["filter"]
    assert {"terms": {"content_type": ["paragraph"]}} in lookup["filter"]
    assert {"term": {"user_id": SCOPE.user_id}} in lookup["filter"]
    assert {"term": {"is_active": True}} in lookup["filter"]
    assert {"term": {"index_generation": SNAPSHOT.index_generation}} in lookup["filter"]
    assert "v1" in str(topic["should"]) and "v2" in str(topic["should"])
    assert sum(c["size"] for c in client.calls) <= 40
    assert len(vector.calls) == 1
    assert len(result.observation.stages["rrf"]) == 30
    assert len(result.observation.stages["rerank"]) == 10
    assert len(parents) == 6


@pytest.mark.parametrize("text", [
    "本制度不适用于远航物流公司", "举例：远航物流公司", "本制度适用于远航物流公司以外的单位",
    "本制度适用于远航物流公司子公司", "本制度适用于其他公司。远航物流公司是客户。",
])
async def test_neighbor_mentions_and_exclusions_do_not_promote_other_versions(text):
    client = Client([chunk("scope", "d", "v", text)], [chunk("topic", "d", "v", "培训费用")])
    lexical = ElasticsearchBm25Index(client, index_generation=SNAPSHOT.index_generation)
    from agentic_rag.retrieval.filters import FilterBuilder
    selector = FilterBuilder().build(RetrievalRequest(query=QUESTION), SCOPE, SNAPSHOT)
    hits = await lexical.search(QUESTION, selector, 20)
    assert "should" not in client.calls[-1]["query"]["bool"]
    assert [h.child_id for h in hits] == ["topic"]
    assert client.calls[-1]["size"] + 1 <= 20


async def test_empty_lookup_leaves_the_entire_topic_budget_available():
    from agentic_rag.retrieval.filters import FilterBuilder
    client = Client([], [chunk(str(i), "d", "v", "培训费用") for i in range(40)])
    lexical = ElasticsearchBm25Index(client, index_generation=SNAPSHOT.index_generation)
    selector = FilterBuilder().build(RetrievalRequest(query=QUESTION), SCOPE, SNAPSHOT)
    hits = await lexical.search(QUESTION, selector, 40)
    assert len(client.calls) == 2
    assert client.calls[-1]["size"] == len(hits) == 40


@pytest.mark.parametrize("query", ["哪家公司", "我们公司的政策", "远航物流公司和星光信息公司的差异", "如何报销"])
async def test_ambiguous_or_missing_company_keeps_original_search(query):
    from agentic_rag.retrieval.filters import FilterBuilder
    client = Client([], [])
    lexical = ElasticsearchBm25Index(client, index_generation=SNAPSHOT.index_generation)
    await lexical.search(query, FilterBuilder().build(RetrievalRequest(query=query), SCOPE, SNAPSHOT), 20)
    assert len(client.calls) == 1
    assert client.calls[0]["size"] == 20


async def test_supervisor_search_keeps_user_company_after_model_abbreviation():
    from agentic_rag.orchestration.agents import RetrievalAgent
    from agentic_rag.orchestration.contracts import TaskSpec
    from tests.unit.orchestration.test_agents import Execution, Retrieval
    from tests.unit.orchestration.test_contracts import task_payload
    execution = Execution({"queries": ["物流公司 培训费用"], "reason": "query"}, {"findings": [], "gaps": []})
    execution.question = QUESTION
    retrieval = Retrieval()
    raw = task_payload()
    raw["sources"]["document_ids"] = ["d-p1"]
    result = await RetrievalAgent(retrieval).execute(TaskSpec.model_validate(raw), {}, execution)
    assert retrieval.requests[0].query == f"{COMPANY} 培训费用"
    assert result.queries == (retrieval.requests[0].query,)


async def test_research_delegate_keeps_user_company_when_query_omits_it():
    from agentic_rag.query.research_loop import ResearchAgentLoop
    from tests.unit.query.test_research_loop import _deps, _recording_dispatcher, _state
    state = _state()
    state["request"]["question"] = QUESTION
    state["research"]["todos"][0]["title"] = "上一年培训费用"
    received = {}

    class Recording:
        async def delegate(self, items, context, **options):
            received.update(options["queries"])
            return await _recording_dispatcher().delegate(items, context, **options)

    loop = ResearchAgentLoop(_deps([{"action": "delegate_research", "todo_ids": ["todo-1"]}], dispatcher=Recording()))
    await loop.ainvoke(state)
    assert received == {"todo-1": f"{COMPANY} 上一年培训费用"}


async def test_a_valid_scope_cannot_promote_unrelated_policy_or_a_different_version():
    from agentic_rag.retrieval.filters import FilterBuilder
    scope = chunk("scope", "d", "one", f"本规定适用于{COMPANY}员工。")
    wrong_topic = chunk("travel", "d", "one", "去年差旅报销基准已调整。")
    other_version = chunk("training", "d", "two", "培训费用按季度支付。")
    client = Client([scope], [other_version, wrong_topic])
    lexical = ElasticsearchBm25Index(client, index_generation=SNAPSHOT.index_generation)
    selector = FilterBuilder().build(RetrievalRequest(query=QUESTION), SCOPE, SNAPSHOT)
    hits = await lexical.search(QUESTION, selector, 20)
    assert all(not h.scope_priority for h in hits)


def test_query_focus_keeps_prefix_qualifiers_and_does_not_rewrite_another_entity():
    from agentic_rag.retrieval.query_compiler import preserve_company
    focused = preserve_company("去年远航物流公司油费规定", QUESTION)
    assert "去年" in focused and "油费规定" in focused and COMPANY in focused
    assert preserve_company("晴空技术公司费用", QUESTION) == "晴空技术公司费用"


async def test_many_versions_cannot_spend_every_parent_slot_on_scope():
    from agentic_rag.retrieval.fusion import rrf_fuse
    from agentic_rag.retrieval.filters import FilterBuilder

    anchors = [chunk(f"a{i}", f"d{i}", f"v{i}", f"本制度适用于{COMPANY}员工。") for i in range(6)]
    terms = [chunk(f"t{i}", f"d{i}", f"v{i}", "培训费用") for i in range(6)]
    client = Client(anchors, terms)
    lexical = ElasticsearchBm25Index(client, index_generation=SNAPSHOT.index_generation)
    selector = FilterBuilder().build(RetrievalRequest(query=QUESTION), SCOPE, SNAPSHOT)
    batch = await lexical.search(QUESTION, selector, 40)
    reranker = Reranker(Encoder(), model_version="local")
    try:
        ranked = await reranker.rerank(QUESTION, rrf_fuse([batch]), limit=10)
    finally:
        await reranker.aclose()
    parents = aggregate_parents(ranked.hits, limit=6)
    assert len({p.document_version_id for p in parents}) == 3
    for i in range(0, 6, 2):
        term, clause = parents[i:i+2]
        assert term.document_version_id == clause.document_version_id
        assert term.child_hits[0].content == "培训费用"
        assert "适用于" in clause.child_hits[0].content
