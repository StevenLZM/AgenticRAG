"""Read immutable completed public exchanges, without relying on tool messages."""

from datetime import timezone
import json
import re
from zoneinfo import ZoneInfo

from pydantic import ValidationError
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agentic_rag.domain.models import UserScope
from agentic_rag.persistence.chat_sessions import SqlAlchemyChatSessionRepository
from agentic_rag.persistence.repositories import agent_runs
from agentic_rag.query.answer_sources import AnswerSources, cited_ids
from agentic_rag.query.public_answer import project_public_answer
from agentic_rag.query.routing_context import (
    RoutingContext, RoutingContextUnavailable, RoutingTurn, bound_history,
)


async def _readable_replies(db: AsyncSession, scope: UserScope, thread_id: str,
                            cited: dict[str, tuple[str, ...]]) -> set[str]:
    """Recheck every cited document version in bulk. Missing proofs hide only the assistant turn."""
    rows = (await db.execute(select(
        agent_runs.c.id, agent_runs.c.runtime_config_snapshot_id, agent_runs.c.answer_sources, agent_runs.c.runtime_config_snapshot,
    ).where(
        agent_runs.c.user_id == scope.user_id, agent_runs.c.thread_id == thread_id,
        agent_runs.c.id.in_(cited), agent_runs.c.status == "completed",
    ))).mappings()
    required: dict[str, set[tuple[str, str]]] = {}
    for row in rows:
        try:
            sources = AnswerSources.model_validate(row["answer_sources"])
        except ValidationError:
            continue
        if (sources.run_id != row["id"] or sources.runtime_config_snapshot_id != row["runtime_config_snapshot_id"]
                or sources.omitted_source_count or tuple(s.evidence_id for s in sources.items) != cited[row["id"]]):
            continue
        required[row["id"]] = {(s.document_id, s.document_version_id) for s in sources.items}
        if row["runtime_config_snapshot"].get("orchestration_version") == "supervisor-v3":
            # An unreviewed assistant reply may draw on uncited passages too.
            # Recheck all documents supplied to the model, even on a partial reply.
            from agentic_rag.orchestration import schema
            from agentic_rag.orchestration.contracts import content_hash
            from agentic_rag.runtime.models import RuntimeConfigSnapshot
            stored = await db.scalar(select(schema.runs.c.data).where(
                schema.runs.c.id == row["id"], schema.runs.c.user_id == scope.user_id,
                schema.runs.c.status == "completed"))
            answer = (stored or {}).get("answer") or {}
            if (not stored or RuntimeConfigSnapshot.model_validate(stored["snapshot"]).snapshot_id != sources.runtime_config_snapshot_id
                    or not answer.get("input") or content_hash(answer["input"]) != answer.get("input_hash")):
                required.pop(row["id"])
                continue
            required[row["id"]].update((e["document_id"], e["document_version_id"])
                                       for e in answer["input"]["evidence"])
    pairs = set().union(*required.values())
    readable = await SqlAlchemyChatSessionRepository(db).source_documents(scope, sorted(pairs))
    return {key for key, refs in required.items() if refs <= readable.keys()}


class SqlAlchemyConversationReader:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._factory = session_factory

    async def load(self, scope: UserScope, *, run_id: str, thread_id: str) -> RoutingContext:
        from agentic_rag.orchestration.streaming import SUPERVISOR_ANSWER_PROTOCOLS, PublicSupervisorAnswer, citation_ids

        try:
            async with self._factory() as session:
                anchor = (await session.execute(select(agent_runs.c.created_at).where(
                    agent_runs.c.id == run_id, agent_runs.c.user_id == scope.user_id,
                    agent_runs.c.thread_id == thread_id,
                ))).scalar_one_or_none()
                if anchor is None:
                    raise RoutingContextUnavailable("routing run not found in scope")
                rows = (await session.execute(select(
                    agent_runs.c.id, agent_runs.c.question, agent_runs.c.answer, agent_runs.c.runtime_config_snapshot,
                ).where(
                    agent_runs.c.user_id == scope.user_id, agent_runs.c.thread_id == thread_id,
                    agent_runs.c.status == "completed", agent_runs.c.finished_at <= anchor,
                    # MySQL DATETIME is second precision. IDs are server UUIDv7:
                    # break creation-time ties without including a later Run on replay.
                    or_(agent_runs.c.created_at < anchor, and_(
                        agent_runs.c.created_at == anchor, agent_runs.c.id < run_id)),
                ).order_by(agent_runs.c.created_at.desc(), agent_runs.c.id.desc()).limit(6))).mappings().all()
            turns = []
            map_references = []
            cited: dict[str, tuple[str, ...]] = {}
            for row in reversed(rows):
                turns.append(RoutingTurn(id=f"query:{row['id']}:user", role="user", content=row["question"]))
                protocol = (row["runtime_config_snapshot"] or {}).get("answer_protocol_version")
                if protocol in SUPERVISOR_ANSWER_PROTOCOLS:
                    try:
                        previous = PublicSupervisorAnswer.model_validate(row["answer"])
                    except ValidationError:
                        continue
                    if (previous.protocol_version != protocol or previous.stream_status != "completed"
                            or (previous.faithfulness not in ("passed", "not_applicable")
                                and not (previous.faithfulness == "unreviewed" and previous.evidence_ids
                                         and row["runtime_config_snapshot"].get("orchestration_version") == "supervisor-v3"))
                            or citation_ids(previous.text) != previous.evidence_ids):
                        continue
                    # Prior public text informs intent only. Source IDs belong to their original run.
                    content = re.sub(r"\[cite:[^\]]*\]", "", previous.text).strip()
                    refs = previous.evidence_ids
                else:
                    answer = project_public_answer(row["answer"])
                    if not answer or not answer.segments:
                        continue
                    if answer.tool_audited:
                        for index, card in enumerate(answer.cards or (), start=1):
                            reference = card.model_dump(mode="json", exclude_none=True, include={
                                "id", "kind", "title", "poi_id", "address", "location", "coordinate_system", "origin", "destination", "mode"})
                            map_references.append({"run_id": row["id"], "index": index, **reference})
                    content = "\n".join(s.text for s in answer.segments if s.kind != "references")
                    refs = cited_ids(answer)
                if content:
                    turns.append(RoutingTurn(id=f"query:{row['id']}:assistant", role="assistant", content=content))
                    if refs:
                        cited[row["id"]] = refs
            if cited:
                async with self._factory() as session:
                    visible = await _readable_replies(session, scope, thread_id, cited)
                blocked = cited.keys() - visible
                blocked_turns = {f"query:{key}:assistant" for key in blocked}
                turns = [turn for turn in turns if turn.id not in blocked_turns]
                map_references = [ref for ref in map_references if ref["run_id"] not in blocked]
            utc = anchor.replace(tzinfo=timezone.utc) if anchor.tzinfo is None else anchor
            # Keep complete references and their original visible ordinal; never
            # mix in a raw tool response or a foreign session's coordinates.
            map_references = map_references[-24:]
            while map_references and len(json.dumps(map_references, ensure_ascii=False)) > 6000:
                map_references.pop(0)
            return RoutingContext(run_id=run_id, user_id=scope.user_id, thread_id=thread_id,
                                  requested_at=utc.astimezone(ZoneInfo("Asia/Shanghai")).isoformat(),
                                  history=bound_history(turns), map_references=tuple(map_references))
        except RoutingContextUnavailable:
            raise
        except Exception as error:
            raise RoutingContextUnavailable("routing context unavailable") from error
