"""Literal identifiers, dates and quotations are optional BM25 terms across domains."""

import pytest

from agentic_rag.retrieval.adapters.elasticsearch import ElasticsearchBm25Index
from agentic_rag.retrieval.filters import FilterBuilder
from agentic_rag.retrieval.models import RetrievalRequest
from tests.unit.retrieval.test_company_scope import Client, chunk
from tests.unit.retrieval.test_graph import SCOPE, SNAPSHOT


async def search(client, query):
    index = ElasticsearchBm25Index(client, lexical_analysis="ik", index_generation=SNAPSHOT.index_generation)
    selector = FilterBuilder().build(RetrievalRequest(query=query, content_types=("table",)), SCOPE, SNAPSHOT)
    return await index.search(query, selector, 40)


@pytest.mark.parametrize("query,literals", [
    ("设备AL-49-2的数量是多少？", ["AL-49-2"]),
    ("2024年6月7日的气温变化", ["2024年6月7日"]),
    ("2024-12-03 / SYS-4 / QA-238 / SYS-4", ["2024-12-03", "SYS-4", "QA-238"]),
    ("远航物流公司 2024年资产清单中设备AL-49-2的数量是多少？", ["AL-49-2"]),
    ('"geometry" 对应的 “精度” 是什么', ["geometry", "精度"]),
])
async def test_literal_hints_do_not_decide_applicability_or_rewrite_the_query(query, literals):
    client = Client([
        chunk("mention", "other", "v1", "For discussion only"),
        chunk("scope", "d", "v2", "| 远航物流公司2024年资产清单 |"),
        chunk("row", "d", "v2", "| AL-49-2 | 13 |"),
    ])
    hits = await search(client, query)
    assert [h.child_id for h in hits] == ["mention", "scope", "row"]
    assert [h.lane_rank for h in hits] == [1, 2, 3]
    assert len(client.calls) == 1 and client.calls[0]["size"] == 40
    clause = client.calls[0]["query"]["bool"]
    assert clause["must"]["multi_match"]["query"] == query
    assert clause["minimum_should_match"] == 0
    phrases = [c["match_phrase"]["contextualized_content"] for c in clause["should"] if "match_phrase" in c]
    assert sorted(phrases) == sorted(literals)
    assert {"terms": {"content_type": ["table"]}} in clause["filter"]


async def test_quoted_heading_can_match_in_any_document_without_a_company_or_period():
    client = Client([])
    await search(client, "“变更及备注”有什么要求？")
    assert {"term": {"heading_path": "变更及备注"}} in client.calls[0]["query"]["bool"]["should"]


@pytest.mark.parametrize("query", ["multi-agent", "12-34", "ABC-DEF", "2024年比较记录", "_AL-49-2_"])
async def test_literal_identifier_hints_do_not_split_partial_tokens_or_classify_topics(query):
    client = Client([])
    await search(client, query)
    assert "should" not in client.calls[0]["query"]["bool"]


async def test_large_literal_lists_are_bounded_without_dropping_the_core():
    client = Client([])
    query = " ".join(f"Z-{idx}" for idx in range(500))
    await search(client, query)
    clause = client.calls[0]["query"]["bool"]
    assert 0 < len(clause["should"]) <= 32
    assert clause["must"]["multi_match"]["query"] == query
