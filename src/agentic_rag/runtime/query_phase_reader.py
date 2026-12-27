"""Batch-read the last safe phase without reading event artifacts."""

from collections.abc import Sequence
from typing import cast

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from agentic_rag.domain.models import UserScope
from agentic_rag.orchestration.schema import runs, work_items
from agentic_rag.persistence.repositories import agent_events
from agentic_rag.query.phases import PHASES, QueryPhase

_STAGE_PHASES: dict[str, QueryPhase] = {
    "fast_retrieval": "retrieving",
    "retrieval": "retrieving",
    "analysis": "researching",
    "prepare": "auditing",
    "grade": "auditing",
    "analysis_grade": "auditing",
    "quality": "auditing",
}


class QueryPhaseReader:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession], *, supervisor_enabled: bool = False):
        self.session_factory = session_factory
        self.supervisor_enabled = supervisor_enabled

    async def latest(
        self, scope: UserScope, run_ids: Sequence[str]
    ) -> dict[str, QueryPhase]:
        if not run_ids:
            return {}
        latest = (
            select(func.max(agent_events.c.id))
            .where(
                agent_events.c.user_id == scope.user_id,
                agent_events.c.run_id.in_(run_ids),
                agent_events.c.event_type == "QUERY_PHASE_CHANGED",
                agent_events.c.summary.in_(PHASES),
            )
            .group_by(agent_events.c.run_id)
        )
        phases: dict[str, QueryPhase] = {}
        async with self.session_factory() as db:
            if self.supervisor_enabled:
                # Prioritize running work over queued siblings, without loading
                # questions, model outputs, tool arguments or evidence.
                work = await db.execute(
                    select(work_items.c.run_id, work_items.c.stage)
                    .join(runs, runs.c.id == work_items.c.run_id)
                    .where(
                        runs.c.user_id == scope.user_id, runs.c.id.in_(run_ids),
                        runs.c.status.in_(("active", "finalizing")),
                        work_items.c.status.in_(("running", "queued", "retry_wait")),
                    )
                    .order_by((work_items.c.status == "running").desc(), work_items.c.id.desc())
                )
                for run_id, stage in work:
                    phases.setdefault(run_id, _STAGE_PHASES.get(stage, "processing"))
                if phases.keys() >= set(run_ids):
                    return phases
            rows = (
                await db.execute(
                    select(agent_events.c.run_id, agent_events.c.summary).where(
                        agent_events.c.user_id == scope.user_id,
                        agent_events.c.id.in_(latest),
                    )
                )
            ).all()
        for row in rows:
            phases.setdefault(row.run_id, cast(QueryPhase, row.summary))
        return phases
