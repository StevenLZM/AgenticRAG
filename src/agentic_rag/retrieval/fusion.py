"""Deterministic reciprocal-rank fusion for retrieval lanes."""

from __future__ import annotations

from collections.abc import Sequence

from agentic_rag.retrieval.models import ChildHit


def pair_scope_hits(ranked: list[ChildHit]) -> list[ChildHit]:
    """Keep the strongest topical hit and its original scope together before truncation."""
    anchors = {
        (h.user_id, h.document_id, h.document_version_id): h
        for h in ranked if h.scope_priority == 2
    }
    paired = [h for h in ranked if h.scope_priority == 3]
    if not anchors and not paired:
        return ranked
    for hit in ranked:
        if hit.scope_priority == 1:
            anchor = anchors.pop((hit.user_id, hit.document_id, hit.document_version_id), None)
            if anchor:
                paired.extend((hit, anchor))
    used = {h.child_id for h in paired}
    return [*paired, *(h for h in ranked if h.child_id not in used)]


def reciprocal_rank_score(rank: int, k: int = 60) -> float:
    """Return the reciprocal-rank contribution for a one-based lane rank."""
    if rank <= 0:
        raise ValueError("rank must be positive")
    if k < 0:
        raise ValueError("k must be non-negative")
    return 1.0 / (k + rank)


def rrf_fuse(
    lanes: Sequence[Sequence[ChildHit]], *, k: int = 60, limit: int = 30
) -> list[ChildHit]:
    """Fuse retrieval lanes, retaining one deterministic hit per Child ID.

    Each lane contributes a reciprocal-rank score.  When the same Child is
    returned by multiple lanes, its contributions are summed and the first hit
    instance is retained only after verifying that both records carry the same
    source identity, validated search text, hashes and context references.
    """
    if limit < 0:
        raise ValueError("limit must be non-negative")
    if k < 0:
        raise ValueError("k must be non-negative")

    scores: dict[str, float] = {}
    best_ranks: dict[str, int] = {}
    hits: dict[str, ChildHit] = {}
    for lane in lanes:
        for hit in lane:
            # Validate even model_copy/checkpoint inputs before merging identities.
            hit = ChildHit.model_validate(hit.model_dump())
            previous = hits.get(hit.child_id)
            if previous is not None and previous.search_identity != hit.search_identity:
                raise ValueError(
                    f"conflicting search identity for Child {hit.child_id!r}"
                )
            rank = hit.lane_rank
            if rank <= 0:
                raise ValueError("ChildHit lane_rank must be positive")
            scores[hit.child_id] = scores.get(
                hit.child_id, 0.0
            ) + reciprocal_rank_score(rank, k)
            best_ranks[hit.child_id] = min(best_ranks.get(hit.child_id, rank), rank)
            if previous is None:
                hits[hit.child_id] = hit
            elif hit.scope_priority > previous.scope_priority:
                hits[hit.child_id] = previous.model_copy(update={"scope_priority": hit.scope_priority})

    child_ids = sorted(
        hits,
        key=lambda child_id: (-scores[child_id], best_ranks[child_id], child_id),
    )
    ordered = pair_scope_hits([hits[key] for key in child_ids])
    return [
        hit.model_copy(update={"rrf_score": scores[hit.child_id], "rerank_score": None})
        for hit in ordered[:limit]
    ]
