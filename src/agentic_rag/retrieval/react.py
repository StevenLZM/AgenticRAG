"""Parent diversity at the end of one ReAct lookup, before evidence hydration."""

from collections.abc import Sequence
from typing import Protocol

from agentic_rag.domain.models import UserScope
from agentic_rag.retrieval.graph import RetrievalService
from agentic_rag.retrieval.models import ChildHit, RankedCandidates, RetrievalRequest, SearchFilter
from agentic_rag.retrieval.query_context import QueryBusinessContext, business_kwargs
from agentic_rag.runtime.models import RetrievalBudget, RuntimeConfigSnapshot


class CandidateRetriever(Protocol):
    async def retrieve_candidates(
        self, request: RetrievalRequest, scope: UserScope, snapshot: RuntimeConfigSnapshot,
        *, business_context: QueryBusinessContext | None = None,
    ) -> RankedCandidates: ...


def _retain_complements(
    ranked: Sequence[ChildHit],
    fused: Sequence[ChildHit],
    budget: RetrievalBudget,
    scope: SearchFilter,
) -> list[ChildHit]:
    """Keep the rerank head and use the last parent slot for fusion diversity.

    A concentrated rerank can also leave several unused parent slots. Only
    candidates from this query's authorized RRF pool may fill them. Use ranks,
    not arithmetic on incomparable cross-encoder and fusion scores.
    """
    origins: dict[str, tuple[str, str]] = {}
    for h in (*fused, *ranked):
        if (scope.match_none or h.user_id != scope.user_id
                or (scope.document_ids and h.document_id not in scope.document_ids)):
            raise ValueError("candidate outside effective retrieval scope")
        source = (h.document_id, h.document_version_id)
        if origins.setdefault(h.parent_id, source) != source:
            raise ValueError("conflicting parent provenance in retrieval pool")

    depth = budget.parent_k
    if not ranked or depth == 1:
        return list(ranked)
    # Preserve the first occurrence of each parent in the model's ranking.
    leaders = list(dict.fromkeys(h.parent_id for h in ranked))
    selected = set(leaders[:depth - 1])
    for h in fused:
        selected.add(h.parent_id)
        if len(selected) == depth:
            break
    if selected == set(leaders[:depth]):
        return list(ranked)

    # Reserve one child per selected parent before allowing a second child
    # to occupy space. Prefer the actual scored hit whenever one exists.
    seen: set[str] = set()
    spare = budget.rerank_k - len(selected)
    result = []
    for h in (*ranked, *fused):
        if h.parent_id not in selected:
            continue
        if h.parent_id in seen:
            if not spare or h.rerank_score is None:
                continue
            spare -= 1
        seen.add(h.parent_id)
        result.append(h)
    return result


async def retrieve_candidates(
    service: CandidateRetriever, request: RetrievalRequest, scope: UserScope,
    snapshot: RuntimeConfigSnapshot, *, business_context: QueryBusinessContext | None = None,
) -> RankedCandidates:
    """Use the native pool when available. Alternate ports own their ranking."""
    options = business_kwargs(business_context)
    if type(service) is RetrievalService:
        return await service.retrieve_candidates(
            request, scope, snapshot, rerank_tail=_retain_complements, **options
        )
    return await service.retrieve_candidates(request, scope, snapshot, **options)
