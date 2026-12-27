"""Ranking regression for scoped table identifiers and quoted headings."""

import pytest

from agentic_rag.retrieval.adapters.elasticsearch import ElasticsearchBm25Index
from agentic_rag.retrieval.filters import FilterBuilder
from agentic_rag.retrieval.fusion import rrf_fuse
from agentic_rag.retrieval.models import RetrievalRequest
from agentic_rag.retrieval.parents import aggregate_parents
from agentic_rag.retrieval.reranker import Reranker
from tests.unit.retrieval.test_company_scope import Client, Encoder, chunk
from tests.unit.retrieval.test_graph import SCOPE, SNAPSHOT

QUERY = "远航物流公司 2024年资产清单中设备AL-49-2的数量是多少？"
SCOPE_TABLE = "| 说明 |\n|---|\n| 远航物流公司2024年资产清单 |"
TABLE = "| 编号 | 资产数量 |\n|---|---|\n| AL-49-2 | 17 |"


async def search(client, query=QUERY):
    index = ElasticsearchBm25Index(client, lexical_analysis="ik", index_generation=SNAPSHOT.index_generation)
    selector = FilterBuilder().build(RetrievalRequest(query=query, content_types=("table",) if query == QUERY else ()), SCOPE, SNAPSHOT)
    return await index.search(query, selector, 40)


async def test_identifier_row_follows_its_scope_through_all_cutoffs():
    client = Client([chunk("policy", "other", "policy", "本办法适用于远航物流公司。")], [
        chunk("mention", "other", "policy", "无关资产清单见财务文件"),
        chunk("new", "d", "new", SCOPE_TABLE.replace("2024", "2025")),
        chunk("newrow", "d", "new", TABLE.replace("17", "98")),
        *[chunk(str(i), "other", "v", "无关数量") for i in range(28)],
        chunk("scope", "d", "v", SCOPE_TABLE),
        chunk("row", "d", "v", TABLE),
    ])
    hits = await search(client)
    fused = rrf_fuse([hits])
    assert [h.child_id for h in fused[:2]] == ["row", "scope"]
    reranker = Reranker(Encoder(), model_version="local")
    try:
        ranked = await reranker.rerank(QUERY, fused, limit=10)
    finally:
        await reranker.aclose()
    assert [p.parent_id for p in aggregate_parents(ranked.hits)[:2]] == ["parent-row", "parent-scope"]
    assert sum(call["size"] for call in client.calls) <= 40
    assert {"terms": {"content_type": ["table"]}} in client.calls[-1]["query"]["bool"]["filter"]
    assert "AL-49-2" in str(client.calls[-1]["query"]["bool"]["should"])


@pytest.mark.parametrize("other", [
    chunk("row", "d", "v", TABLE.replace("49-2", "49-20")),
    chunk("row", "d", "v", TABLE.replace("AL-", "XAL-")),
    chunk("row", "d", "different", TABLE),
    chunk("row", "other", "v", TABLE),
    chunk("row", "d", "v", "设备 AL-49-2 见其他表"),
])
async def test_partial_ids_other_sources_and_prose_are_not_promoted(other):
    hits = await search(Client([], [chunk("scope", "d", "v", SCOPE_TABLE), other]))
    assert not any(h.scope_priority for h in hits)


async def test_quoted_heading_outranks_incidental_body_terms_and_wrong_year():
    class WithHeadings(Client):
        async def search(self, **kw):
            r = await super().search(**kw)
            for raw in r.body["hits"]["hits"]:
                if raw["_source"]["id"].startswith("section"):
                    raw["_source"]["heading_path"] = ["变更 及 备 注"]
            return r

    client = WithHeadings([
        chunk("old", "d", "old", "本办法适用于远航物流公司，自2023年执行。"),
        chunk("new", "d", "new", "本办法适用于远航物流公司，自2024年执行。"),
    ], [
        chunk("link", "d", "new", "无关资产清单的变更及备注详见手册。"),
        chunk("section-old", "d", "old", "原记录保存五年。"),
        chunk("section-new", "d", "new", "纸质原件保留三年。"),
    ])
    hits = await search(client, "远航物流公司 2024年资产清单中，“变更及备注”有什么要求？")
    assert [h.child_id for h in rrf_fuse([hits])[:2]] == ["section-new", "new"]
    assert "heading_path" in client.calls[-1]["source_includes"]


async def test_exact_date_prefers_matching_incident_instead_of_policy_scope():
    client = Client([chunk("policy", "p", "v", "本制度适用于远航物流公司。")], [
        *[chunk(str(i), "other", "v", "无关公司 2024年6月7日 故障") for i in range(31)],
        chunk("report", "d", "r", "远航物流公司 2024年事故复盘。事件发生于2024年6月7日，故障发生。"),
    ])
    hits = await search(client, "远航物流公司2024年6月7日故障持续多久？")
    assert rrf_fuse([hits])[0].child_id == "report"
    assert "2024年6月7日" in str(client.calls[-1]["query"]["bool"]["should"])


def test_business_identifiers_are_literal_and_unambiguous():
    from agentic_rag.retrieval.query_compiler import single_identifier

    assert single_identifier(QUERY) == "AL-49-2"
    assert single_identifier("RF-575") == "RF-575"
    assert single_identifier("2024-12-03") is None
    assert single_identifier("RF-575 RF-576") is None
    assert single_identifier("multi-agent") is None
