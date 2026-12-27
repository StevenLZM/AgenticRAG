"""External fan-in preparation: authorize, hydrate, deduplicate and pack."""

import re
from collections.abc import Sequence

from agentic_rag.domain.models import UserScope
from agentic_rag.orchestration.contracts import (
    CandidateResult,
    Criterion,
    ParentObservation,
    PreparedBundle,
    content_hash,
)
from agentic_rag.query.evidence_builder import EvidenceBuilder, EvidenceCoverageTarget, packed_child_ids
from agentic_rag.retrieval.graph import ParentHydrator
from agentic_rag.retrieval.models import EvidenceBatch, ParentEvidence
from agentic_rag.retrieval.parents import aggregate_parents
from agentic_rag.retrieval.policy_scope import applicability_pattern, policy_text
from agentic_rag.retrieval.query_compiler import single_company
from agentic_rag.runtime.models import RuntimeConfigSnapshot


def _policy_scopes(question: str, batch: EvidenceBatch) -> dict[tuple[str, str], str]:
    """Locate the applicability parent for each matching legacy policy version."""
    if (batch.query_plan or batch.document_ids or batch.supporting_context.requirements
            or batch.supporting_context.sources or any(h.context_ref for p in batch.parents for h in p.child_hits)):
        return {}
    if (not re.search(r"报销|补贴|差旅|制度|政策|办法|津贴", question)
            or re.search(r"比较|对比|相较|分别|同比|上年|去年|历年", question)):
        return {}
    company = single_company(question)
    years = set(re.findall(r"(?<!\d)((?:19|20)\d{2})\s*年", question))
    if not company or len(years) != 1:
        return {}
    year = years.pop()
    pattern = applicability_pattern(company)
    versions: dict[tuple[str, str], list[ParentEvidence]] = {}
    for parent in batch.parents:
        versions.setdefault((parent.document_id, parent.document_version_id), []).append(parent)
    scopes = {}
    for version, parents in versions.items():
        texts = {p.parent_id: policy_text(p.content) for p in parents}
        clauses = [(key, m.end()) for key, text in texts.items() for m in pattern.finditer(text)]
        if len(clauses) > 1:
            # A single document can have different sites or populations.
            return {}
        if not clauses:
            continue
        key, start = clauses[0]
        # Effective dates do not imply expiration. An earlier policy may also
        # explicitly state the requested year's standard in its body.
        dated = re.match(r"[^。；\n]{0,80}?自(\d{4})年(?:\d{1,2}月(?:\d{1,2}日)?)?起(?:执行|施行|实施|生效)",
                         texts[key][start:])
        if (dated and dated[1] == year) or any(f"{year}年" in text for k, text in texts.items() if k != key):
            scopes[version] = key
    return scopes


class EvidencePreparer:
    """Consumes a frozen candidate set; it does not decide factual sufficiency."""

    def __init__(self, hydrator: ParentHydrator, builder: EvidenceBuilder | None = None, *, context_sources=None) -> None:
        self.hydrator = hydrator
        self.builder = builder or EvidenceBuilder()
        self.context_sources = context_sources

    async def prepare(
        self, candidates: Sequence[CandidateResult], criteria: Sequence[Criterion],
        scope: UserScope, snapshot: RuntimeConfigSnapshot, *, question: str = "",
        coverage_aliases: dict[str, tuple[str, ...]] | None = None,
    ) -> PreparedBundle:
        parents: dict[tuple[str, str], ParentEvidence] = {}
        selections: list[tuple[int, int, list[ParentEvidence]]] = []
        children: dict[str, tuple] = {}
        for result_index, result in enumerate(candidates):
            for batch_index, batch in enumerate(result.candidates):
                if batch.user_id != scope.user_id:
                    raise ValueError("candidate tenant scope mismatch")
                if batch.index_generation != snapshot.index_generation or batch.snapshot_id != snapshot.snapshot_id:
                    raise ValueError("candidate snapshot or index generation mismatch")
                for hit in batch.hits:
                    if hit.user_id != scope.user_id or (batch.document_ids and hit.document_id not in batch.document_ids):
                        raise ValueError("candidate source is outside scope")
                    identity = hit.search_identity
                    if hit.child_id in children and children[hit.child_id] != identity:
                        raise ValueError("conflicting candidate identity")
                    children[hit.child_id] = identity
                budget = snapshot.evaluation.retrieval_budget if snapshot.evaluation else None
                selected = aggregate_parents(batch.hits, limit=budget.parent_k if budget else 6, max_children_per_parent=2)
                selections.append((result_index, batch_index, selected))
                for parent in selected:
                    key = (parent.parent_id, parent.document_version_id)
                    if key in parents and parents[key].document_id != parent.document_id:
                        raise ValueError("parent provenance conflict")
                    if key not in parents:
                        parents[key] = parent
                    else:
                        old = parents[key]
                        hits = {h.child_id: h for h in (*old.child_hits, *parent.child_hits)}
                        parents[key] = old.model_copy(update={"child_hits": tuple(hits.values())})
        hydrated = await self.hydrator.hydrate(list(parents.values()), scope)
        by_key = {(p.parent_id, p.document_version_id): p for p in hydrated}
        if set(by_key) != set(parents) or any(p.document_id != parents[k].document_id for k, p in by_key.items()):
            raise ValueError("hydration did not preserve the authorized parent set")
        inputs = [result.model_dump(mode="json") for result in candidates]
        hashes = [content_hash(row) for row in inputs] if snapshot.evaluation else []
        observations: list[ParentObservation] = []
        batches = []
        from agentic_rag.models.contextual import SupportingContext
        for result_index, batch_index, selected in selections:
            result = candidates[result_index]
            batch = result.candidates[batch_index]
            supporting = SupportingContext()
            # Resolve each frozen plan separately, even for repeated child IDs.
            selected_hits = [h for p in selected for h in p.child_hits]
            if self.context_sources is not None:
                supporting = await self.context_sources.hydrate(selected_hits, scope, snapshot, batch.query_plan)
            elif any(h.context_ref for h in selected_hits):
                raise ValueError("context source hydration required")
            evidence = EvidenceBatch(query=batch.query, query_plan=batch.query_plan,
                query_plan_ref=batch.query_plan_ref, query_plan_hash=batch.query_plan_hash,
                parents=tuple(by_key[(p.parent_id, p.document_version_id)].model_copy(update={"child_hits": p.child_hits}) for p in selected),
                document_ids=batch.document_ids, target_ids=(coverage_aliases or {}).get(result.origin_key, result.criterion_ids),
                degraded_components=batch.degraded_components, supporting_context=supporting)
            batches.append(evidence)
            if snapshot.evaluation:
                observations.append(ParentObservation(
                    candidate_hash=hashes[result_index], batch_index=batch_index,
                    target_ids=evidence.target_ids,
                    selected_parent_ids=tuple(p.parent_id for p in selected),
                    hydrated_parent_ids=tuple(p.parent_id for p in evidence.parents),
                ))
        targets = [EvidenceCoverageTarget(target_id=c.id, description=c.description) for c in criteria]
        # Preserve the full selected/hydrated observation for retrieval metrics.
        # Never take the company or year from a generated search rewrite.
        scopes = _policy_scopes(question, batches[0]) if len(criteria) == len(batches) == 1 else {}
        if scopes:
            retained = tuple(p for p in batches[0].parents if (p.document_id, p.document_version_id) in scopes)
            batches = [batches[0].model_copy(update={"parents": retained})]
        packed = self.builder.build(
            batches, targets, scope, snapshot, rank_across_batches=False, balance_targets=True,
        )
        policy_support: dict[str, tuple[str, ...]] = {}
        if scopes:
            # Fail closed if packing loses a premise or a competing version.
            # Never let the surviving amount become an uncontested fact.
            complete = {i.parent_id: i.evidence_id for i in packed.items
                        if i.content == by_key[(i.parent_id, i.document_version_id)].content}
            if any(p.parent_id not in complete for p in batches[0].parents):
                packed = self.builder.build([], targets, scope, snapshot)
            else:
                for item in packed.items:
                    scope_id = scopes[(item.document_id, item.document_version_id)]
                    if item.parent_id != scope_id:
                        policy_support[item.evidence_id] = (complete[scope_id],)
        source_map: dict[str, tuple[str, ...]] = {}
        candidate_map: dict[str, tuple[str, ...]] = {}
        for item in packed.items:
            child_ids = item.source_child_ids
            if item.source_kind == "parent_chunk":
                assert item.parent_id is not None
                child_ids = packed_child_ids(item, by_key[(item.parent_id, item.document_version_id)])
            origins = tuple(dict.fromkeys(candidates[i].origin_key for i, _, selected in selections
                if any(h.child_id in child_ids for p in selected for h in p.child_hits)))
            source_map[item.evidence_id] = origins
            for child_id in child_ids:
                candidate_map[child_id] = (*candidate_map.get(child_id, ()), item.evidence_id)
        covered = {target for item in packed.items for target in item.covered_target_ids}
        return PreparedBundle(
            packed=packed,
            input_hash=content_hash(inputs), parent_observations=tuple(observations),
            criteria=tuple(criteria), source_map=source_map, candidate_map=candidate_map, policy_support=policy_support,
            uncovered_criteria=tuple(c.id for c in criteria if c.id not in covered),
        )
