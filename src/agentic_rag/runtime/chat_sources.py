"""Re-authorize immutable answer excerpts each time a user opens sources."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agentic_rag.domain.chat_sessions import SessionNotFound
from agentic_rag.domain.models import RunStatus, UserScope
from agentic_rag.persistence.chat_sessions import SqlAlchemyChatSessionRepository
from agentic_rag.persistence.repositories import SqlAlchemyRunRepository, SqlAlchemyParentRepository
from agentic_rag.query.answer_sources import AnswerSources, cited_ids, within_budget, source_snapshot_matches_verified
from agentic_rag.query.public_answer import project_public_answer


class SourceItemView(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    evidence_id: str
    source_kind: Literal["parent_chunk", "canonical_excerpt"] = "parent_chunk"
    filename: str
    heading_path: tuple[str, ...]
    heading_truncated: bool
    page_from: int | None
    page_to: int | None
    excerpt: str
    truncated: bool
    excerpt_omitted: bool
    version_status: Literal["current", "historical"]


class SourceView(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    status: Literal["available", "partial", "unavailable", "none"]
    items: tuple[SourceItemView, ...] = ()
    omitted_source_count: int = 0


class ChatSourceService:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession], *, context_sources=None, parent_repository_factory=SqlAlchemyParentRepository, expected_snapshot=None):
        self.expected_snapshot = expected_snapshot
        self.session_factory = session_factory
        self.context_sources = context_sources
        self.parent_repository_factory = parent_repository_factory

    async def get(self, scope: UserScope, session_id: str, run_id: str) -> SourceView:
        from agentic_rag.orchestration.streaming import SUPERVISOR_ANSWER_PROTOCOLS, PublicSupervisorAnswer
        async with self.session_factory() as db:
            from agentic_rag.persistence.context_release import check_context_admission
            await check_context_admission(db, lock=False)
            repo = SqlAlchemyChatSessionRepository(db)
            if await repo.get_owned(scope, session_id) is None:
                raise SessionNotFound(session_id)
            run = await SqlAlchemyRunRepository(db).get(run_id, scope)
            if run is None or run.thread_id != session_id:
                raise SessionNotFound(run_id)
            if self.expected_snapshot is not None:
                frozen = run.runtime_config_snapshot
                if (frozen.get("index_generation"), frozen.get("expected_representation_version")) != (self.expected_snapshot.index_generation, self.expected_snapshot.expected_representation_version):
                    return SourceView(status="unavailable")
            if run.runtime_config_snapshot.get("answer_protocol_version") in SUPERVISOR_ANSWER_PROTOCOLS and run.answer:
                ids = cited_ids(PublicSupervisorAnswer.model_validate(run.answer))
            else:
                ids = cited_ids(project_public_answer(run.answer))
            if not ids or run.status != RunStatus.COMPLETED:
                return SourceView(status="none")
            raw = run.answer_sources
            try:
                if not isinstance(raw, dict) or not within_budget(raw):
                    return SourceView(status="unavailable")
                snapshot = AnswerSources.model_validate(raw)
            except (ValidationError, TypeError, ValueError):
                return SourceView(status="unavailable")
            if (
                snapshot.run_id != run.id
                or snapshot.runtime_config_snapshot_id != run.runtime_config_snapshot_id
                or tuple(item.evidence_id for item in snapshot.items) != ids[:64]
                or snapshot.omitted_source_count != max(0, len(ids) - 64)
            ):
                return SourceView(status="unavailable")
            if run.runtime_config_snapshot.get("expected_representation_version") == "context-v1" and (snapshot.schema_version != 2 or any(item.source_provenance is None or not item.source_provenance.context_refs for item in snapshot.items)):
                return SourceView(status="unavailable")
            access = await repo.source_documents(
                scope,
                [
                    (item.document_id, item.document_version_id)
                    for item in snapshot.items
                ],
            )
            items = []
            for source in snapshot.items:
                document = access.get((source.document_id, source.document_version_id))
                if document is None:
                    continue
                entry = source.source_provenance
                if snapshot.schema_version == 2 or entry is not None or source.source_kind == "canonical_excerpt":
                    if entry is None or ((source.source_kind == "canonical_excerpt" or entry.context_refs) and self.context_sources is None):
                        continue
                    from agentic_rag.runtime.models import RuntimeConfigSnapshot
                    try:
                        runtime_snapshot = RuntimeConfigSnapshot.model_validate(run.runtime_config_snapshot)
                        if source.source_kind == "canonical_excerpt":
                            authorization = await self.context_sources.authorize(entry, scope, runtime_snapshot)
                        elif entry.context_refs:
                            authorization = await self.context_sources.authorize_parent(entry, scope, runtime_snapshot)
                        else:
                            from agentic_rag.query.audit import authorize_repository_parent_excerpt
                            rows = await self.parent_repository_factory(db).get_many([entry.parent_id], scope)
                            parent = next((row for row in rows if row.id == entry.parent_id), None)
                            authorization = authorize_repository_parent_excerpt(entry, parent, scope, runtime_snapshot)
                        if not source_snapshot_matches_verified(source, authorization):
                            continue
                    except (ValueError, OSError, KeyError):
                        continue
                items.append(
                    SourceItemView(
                        **source.model_dump(
                            exclude={"document_id", "document_version_id", "parent_id", "source_provenance", "evidence_schema_version"}
                        ),
                        filename=document.filename,
                        version_status="current"
                        if document.active_version_id == source.document_version_id
                        else "historical",
                    )
                )
            omitted = snapshot.omitted_source_count + len(snapshot.items) - len(items)
            return SourceView(
                status=("partial" if omitted else "available")
                if items
                else "unavailable",
                items=tuple(items),
                omitted_source_count=omitted,
            )
