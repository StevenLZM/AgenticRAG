"""Elasticsearch implementations of dense and BM25 Child recall.

The two retrieval lanes deliberately share filter serialization.  This keeps
tenant and publication scope outside agent control and prevents one lane from
observing records the other lane cannot observe.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from elasticsearch import AsyncElasticsearch

from agentic_rag.ingestion.indexer import EMBEDDING_DIMENSIONS
from agentic_rag.models.indexing import (
    ACTIVE_CHILD_INDEX_ALIAS,
    LexicalAnalysis,
    validate_index_generation,
)
from agentic_rag.retrieval.models import ChildHit, SearchFilter
from agentic_rag.retrieval.policy_scope import applicability_pattern, policy_text
from agentic_rag.retrieval.query_compiler import single_company, single_identifier


class QueryVectorDimensionError(ValueError):
    """Raised when a dense query cannot target the Child vector mapping."""


class IndexGenerationMismatchError(ValueError):
    """Raised before ES I/O when a request targets another index generation."""


class UnsupportedDateRangeError(ValueError):
    """Raised until Child index mappings store a queryable document date."""


_LEGACY_HIT_SOURCE_FIELDS = (
    "id",
    "parent_id",
    "user_id",
    "document_id",
    "document_version_id",
    "content",
    "ast_locator",
)

_REPRESENTATION_FIELDS = (
    "contextualized_content",
    "representation_version",
    "content_hash",
    "source_child_id",
    "source_content_hash",
    "context_ref",
    "context_claim_ids",
    "build_fingerprint",
    "context_prefix",
    "enrichment_status",
)

_HIT_SOURCE_FIELDS = _LEGACY_HIT_SOURCE_FIELDS + _REPRESENTATION_FIELDS


def serialize_filter(filter: SearchFilter) -> list[dict[str, Any]]:
    """Serialize all supported server-owned and agent-safe selectors for ES."""
    clauses: list[dict[str, Any]] = [
        {"term": {"user_id": filter.user_id}},
        {"term": {"is_active": True}},
        {"term": {"index_generation": filter.index_generation}},
    ]
    if filter.match_none:
        clauses.append({"match_none": {}})
    if filter.search_type is not None:
        clauses.append({"term": {"search_type": filter.search_type}})
    if filter.document_ids:
        clauses.append({"terms": {"document_id": list(filter.document_ids)}})
    if filter.content_types:
        clauses.append({"terms": {"content_type": list(filter.content_types)}})
    return clauses


class _ElasticsearchChildSearch:
    """Shared ES index boundary and hit decoding for the two recall lanes."""

    def __init__(
        self,
        client: AsyncElasticsearch,
        *,
        index_generation: str,
        index: str | None = None,
        expected_representation_version: Literal["context-v1"] | None = None,
    ) -> None:
        self._client = client
        self._index_generation = validate_index_generation(index_generation)
        self._index = index or ACTIVE_CHILD_INDEX_ALIAS
        if expected_representation_version not in {None, "context-v1"}:
            raise ValueError("unsupported expected representation version")
        self._expected_representation_version = expected_representation_version
        self._hit_source_fields = (
            _HIT_SOURCE_FIELDS
            if expected_representation_version
            else _LEGACY_HIT_SOURCE_FIELDS
        )

    def _validate_filter(self, filter: SearchFilter) -> list[dict[str, Any]]:
        if filter.index_generation != self._index_generation:
            raise IndexGenerationMismatchError(
                "SearchFilter index generation "
                f"{filter.index_generation!r} does not match adapter generation "
                f"{self._index_generation!r}"
            )
        if filter.date_range is not None:
            raise UnsupportedDateRangeError(
                "date_range is unsupported until Child index mappings include "
                "a populated document-date field"
            )
        return serialize_filter(filter)

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive")

    def _hits(
        self,
        response: Any,
        *,
        lane: Literal["dense", "bm25"],
    ) -> list[ChildHit]:
        body = cast(Mapping[str, Any], response.body)
        hits_section = cast(Mapping[str, Any], body.get("hits", {}))
        raw_hits = cast(Sequence[Mapping[str, Any]], hits_section.get("hits", ()))
        hits: list[ChildHit] = []
        for rank, raw_hit in enumerate(raw_hits, start=1):
            source = cast(Mapping[str, Any], raw_hit.get("_source", {}))
            if (
                self._expected_representation_version is not None
                and source.get("representation_version")
                != self._expected_representation_version
            ):
                raise ValueError(
                    "hit representation version differs from generation policy"
                )
            locator = source.get("ast_locator", "")
            hits.append(
                ChildHit(
                    child_id=str(source.get("id", raw_hit.get("_id", ""))),
                    parent_id=str(source["parent_id"]),
                    user_id=str(source["user_id"]),
                    document_id=str(source["document_id"]),
                    document_version_id=str(source["document_version_id"]),
                    content=str(source["content"]),
                    ast_locator=(
                        locator
                        if isinstance(locator, str)
                        else json.dumps(locator, separators=(",", ":"), sort_keys=True)
                    ),
                    lane=lane,
                    lane_rank=rank,
                    retrieval_score=float(raw_hit.get("_score") or 0.0),
                    **{
                        name: source[name]
                        for name in _REPRESENTATION_FIELDS
                        if name in source
                    },
                )
            )
        return hits


class ElasticsearchVectorIndex(_ElasticsearchChildSearch):
    """KNN Child retrieval over the active Elasticsearch Child alias."""

    async def search(
        self,
        query_vector: Sequence[float],
        filter: SearchFilter,
        top_k: int,
    ) -> list[ChildHit]:
        if len(query_vector) != EMBEDDING_DIMENSIONS:
            raise QueryVectorDimensionError(
                f"dense query vectors must have exactly {EMBEDDING_DIMENSIONS} dimensions"
            )
        self._validate_top_k(top_k)
        clauses = self._validate_filter(filter)
        response = await self._client.search(
            index=self._index,
            knn={
                "field": "embedding",
                "query_vector": list(query_vector),
                "k": top_k,
                "num_candidates": max(top_k, min(top_k * 4, 10_000)),
                "filter": clauses,
            },
            size=top_k,
            source_includes=list(self._hit_source_fields),
        )
        return self._hits(response, lane="dense")


def _topic_terms(query: str, company: str) -> set[str]:
    """A year or the company name alone must not promote an unrelated policy."""
    text = re.sub(r"\d+年|去年|今年|明年|两年|年度|公司|多少|分别|查询|检索|请问", " ", query.replace(company, " "))
    chinese = re.findall(r"(?=([\u4e00-\u9fff]{2}))", text)
    return set(chinese).union(re.findall(r"[a-zA-Z]{3,}", text))


def _table_pairs(hits: list[ChildHit], company: str, year: str, key: str) -> list[ChildHit]:
    """Pair exact source cells with a table declaring the same company and period."""
    scopes: dict[tuple[str, str, str], ChildHit] = {}
    rows: set[str] = set()
    for hit in hits:
        cells = [cell.strip() for line in hit.content.splitlines() if line.startswith("|")
                 for cell in line.strip("|").split("|")]
        if key in cells:
            rows.add(hit.child_id)
        elif any("".join(c.split()).startswith(company + year) for c in cells):
            version = hit.user_id, hit.document_id, hit.document_version_id
            # Prefer the detailed scope/units block over a bare title.
            if version not in scopes or len(hit.content) > len(scopes[version].content):
                scopes[version] = hit
    promoted = {}
    for hit in hits:
        scope = scopes.get((hit.user_id, hit.document_id, hit.document_version_id))
        if scope and hit.child_id in rows:
            promoted[hit.child_id] = 1
            promoted[scope.child_id] = 2
    return [h.model_copy(update={"scope_priority": promoted[h.child_id]})
            if h.child_id in promoted else h for h in hits]


class ElasticsearchBm25Index(_ElasticsearchChildSearch):
    """BM25 Child retrieval over contextualized Child content."""

    def __init__(
        self,
        client: AsyncElasticsearch,
        *,
        index_generation: str,
        index: str | None = None,
        lexical_analysis: LexicalAnalysis = "standard",
        expected_representation_version: Literal["context-v1"] | None = None,
    ) -> None:
        super().__init__(
            client,
            index_generation=index_generation,
            index=index,
            expected_representation_version=expected_representation_version,
        )
        if lexical_analysis not in {"standard", "ik"}:
            raise ValueError("unsupported lexical analysis profile")
        self._lexical_analysis = lexical_analysis

    async def _applicability(
        self, company: str, clauses: list[dict[str, Any]], size: int
    ) -> tuple[list[ChildHit], int]:
        """Find affirmative source clauses and account for the lexical budget used."""
        response = await self._client.search(
            index=self._index, size=size, source_includes=list(self._hit_source_fields),
            query={"bool": {"filter": clauses, "must": {
                "match_phrase": {"contextualized_content": f"适用于{company}"}
            }}},
        )
        # Matching an example, exception or generated context is not evidence of applicability.
        pattern = applicability_pattern(company)
        anchors = {}
        candidates = self._hits(response, lane="bm25")
        for hit in candidates:
            if pattern.search(policy_text(hit.content)):
                anchors.setdefault((hit.user_id, hit.document_id, hit.document_version_id), hit)
        # Only a completely empty lookup can return its reservation to topic recall.
        return list(anchors.values()), size if candidates else 0

    async def search(
        self,
        query_text: str,
        filter: SearchFilter,
        top_k: int,
        *, scope_terms: tuple[str, ...] = (),
    ) -> list[ChildHit]:
        self._validate_top_k(top_k)
        clauses = self._validate_filter(filter)
        # Legacy chunks often separate the applicability clause from the topic.
        # Split one lexical budget, retaining one vote per child in RRF. Never
        # narrow the authorization filter on the strength of partial coverage.
        company = single_company(query_text) if not self._expected_representation_version and not scope_terms else None
        terms = _topic_terms(query_text, company) if company else set()
        years = set(re.findall(r"(?<!\d)\d{4}年", query_text))
        year = next(iter(years)) if len(years) == 1 and company else None
        identifier = single_identifier(query_text) if year else None
        dates = re.findall(r"\d{4}年\d{1,2}月\d{1,2}日", query_text)
        date = dates[0] if year and len(dates) == 1 else None
        quotes = re.findall(r'[“"]([^”"\n]{2,64})[”"]', query_text) if company else []
        reserved = min(6, top_k // 4) if terms and not (filter.match_none or identifier or date) else 0
        anchors, spent = await self._applicability(company, clauses, reserved) if company and reserved else ([], 0)
        if year:
            anchors = [h for h in anchors if not re.search(r"\d{4}年", h.content) or year in h.content]
        versions = {(h.user_id, h.document_id, h.document_version_id) for h in anchors}
        boosts: list[dict[str, Any]] = [{"match": {"contextualized_content": term}} for term in scope_terms]
        if identifier or date:
            # Spend one lexical vote. Phrase matches aid recall; only original
            # source text, never an analyzer's token match, confers priority.
            for literal in (identifier or date, f"{company}{year}"):
                boosts.append({"constant_score": {"filter": {
                    "match_phrase": {"contextualized_content": literal}
                }, "boost": 100.0}})
        if versions:
            boosts.append({"constant_score": {"filter": {
                "terms": {"document_version_id": sorted({key[2] for key in versions})}
            }, "boost": 100.0}})
        text_query: dict[str, Any] = {"match": {"contextualized_content": query_text}}
        if self._lexical_analysis == "ik":
            # A single BM25 ranking retains one vote in the downstream RRF.
            # The standard field remains an unknown-word/identifier fallback.
            text_query = {"multi_match": {
                "query": query_text,
                "fields": ["contextualized_content.zh^2", "contextualized_content"],
                "type": "best_fields", "tie_breaker": 0.0,
            }}
        response = await self._client.search(
            index=self._index,
            query={
                "bool": {
                    "filter": clauses,
                    "must": text_query,
                    **({"should": boosts, "minimum_should_match": 0} if boosts else {}),
                }
            },
            size=top_k - spent,
            source_includes=[*self._hit_source_fields, *(["heading_path"] if quotes else [])],
        )
        topics = self._hits(response, lane="bm25")
        if identifier and company and year:
            return _table_pairs(topics, company, year, identifier)
        if date and company:
            return [h.model_copy(update={"scope_priority": 3})
                    if company in h.content and date in h.content else h for h in topics]
        if not anchors:
            return topics
        # Link the scope and topic using both document identifiers, never a
        # shared city, year, or an unverified company mention in another file.
        anchor_ids = {h.child_id for h in anchors}
        related = {
            h.child_id for h in topics
            if h.child_id not in anchor_ids and any(t in h.content for t in terms)
        }
        if quotes:
            quoted = {"".join(q.split()) for q in quotes}
            named = {
                h.child_id for h, raw in zip(topics, response.body["hits"]["hits"])
                if (h.user_id, h.document_id, h.document_version_id) in versions
                and h.child_id not in anchor_ids
                and any("".join(title.split()) in quoted for title in raw["_source"].get("heading_path", ()))
            }
            if named:
                related = named
        versions.intersection_update(
            (h.user_id, h.document_id, h.document_version_id) for h in topics if h.child_id in related
        )
        if not versions:
            return topics
        ranked: dict[str, ChildHit] = {}
        anchors = [h for h in anchors if (h.user_id, h.document_id, h.document_version_id) in versions]
        for hit in [*anchors, *topics]:
            if hit.child_id in ranked:
                if hit.search_identity != ranked[hit.child_id].search_identity:
                    raise ValueError("conflicting source across lexical searches")
                continue
            same_version = (hit.user_id, hit.document_id, hit.document_version_id) in versions
            priority = 2 if hit.child_id in anchor_ids else int(hit.child_id in related)
            ranked[hit.child_id] = hit.model_copy(update={
                "lane_rank": len(ranked) + 1,
                "scope_priority": priority if same_version else 0,
            })
        return list(ranked.values())
