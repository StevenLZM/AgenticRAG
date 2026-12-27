"""Run the independent synthetic holdout in isolated SQL with live providers.

No network or credentials are needed without --live. The runner pins its test
set and uses a fresh output directory per arm. The source collection is shared
by every question. Neither gold answers nor expected source lists enter the
runtime. This is separate from the formal benchmark and its scoring policy.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from openai import AsyncOpenAI
from sqlalchemy import event, insert, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from agentic_rag.config import Settings
from agentic_rag.observability.logging import event_emission_scope
from agentic_rag.observability.provider_usage import install_provider_meter
from agentic_rag.orchestration import schema
from agentic_rag.orchestration.coordinator import Coordinator
from agentic_rag.orchestration.evidence import EvidencePreparer
from agentic_rag.orchestration.execution import StageExecutor
from agentic_rag.orchestration.store import CoordinationStore
from agentic_rag.orchestration.streaming import citation_ids
from agentic_rag.orchestration.worker import AgentWorker
from agentic_rag.persistence.repositories import (
    documents,
    document_versions,
    parent_chunks,
)
from agentic_rag.retrieval.graph import RetrievalDependencies, RetrievalService
from agentic_rag.retrieval.models import ChildHit
from agentic_rag.retrieval.parents import ParentFetcher
from agentic_rag.retrieval.reranker import Reranker
from agentic_rag.runtime.context_composition import pair_adapter
from agentic_rag.runtime.ids import new_id
from agentic_rag.runtime.model_gateway import ModelCall, ModelGateway
from agentic_rag.runtime.shared_composition import (
    _OpenAIEmbedding,
    _SessionParentRepository,
    build_query_snapshot,
)
from evals.answer_judge import AnswerVerdict, VERDICT_RUBRIC
from evals.costs_v2 import Pricing, price_requests, provider_requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evals/datasets/supervisor_holdout.json"
SHA256 = "1f51e0f338a83157324207700c8af9262ddb4fbb0c5eecaa5cb812577d8dcffe"
TARIFF = Pricing.model_validate_json(
    (ROOT / "evals/pricing/2026-10-01-peak-cny.json").read_bytes()
)
USER = "isolated-evaluation"


def load_data(path: Path = DATA, expected_digest: str = SHA256):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError("holdout fingerprint mismatch")
    data = json.loads(raw)
    cases, docs = data["cases"], data["documents"]
    if len(cases) != len({c["id"] for c in cases}) or any(
        not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", c["id"])
        or c["id"] in {"summary", "manifest"}
        or set(c["sources"]) - docs.keys()
        or not c["question"]
        or not c["reference"]
        for c in cases
    ):
        raise ValueError("invalid holdout identities")
    return cases, docs


def tokens(text):
    words = re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text.lower())
    return Counter(
        fragment
        for w in words
        for fragment in (
            [w]
            if w.isascii() or len(w) < 2
            else [w[i : i + 2] for i in range(len(w) - 1)]
        )
    )


class LocalIndex:
    """Exact cosine scan and BM25 over a tiny independent document collection."""

    def __init__(self, docs, vectors, generation):
        self.generation = generation
        self.docs = docs
        self.vectors = vectors
        self.terms = {k: tokens(t) for k, t in docs.items()}
        self.df = Counter(t for bag in self.terms.values() for t in bag)
        self.avg = mean(bag.total() for bag in self.terms.values())

    async def search(self, query, filter, top_k, *, scope_terms=()):
        if (
            filter.user_id != USER
            or filter.index_generation != self.generation
            or filter.match_none
            or filter.date_range
            or filter.content_types
            or filter.search_type
        ):
            return []
        lexical = isinstance(query, str)
        terms = tokens(query) if lexical else ()
        scored = []
        for doc, bag in self.terms.items():
            if filter.document_ids and doc not in filter.document_ids:
                continue
            if lexical:
                norm = 1.2 * (0.25 + 0.75 * bag.total() / self.avg)
                score = sum(
                    math.log((len(self.docs) + 1) / (self.df[t] + 0.5))
                    * bag[t]
                    * 2.2
                    / (bag[t] + norm)
                    for t in terms
                    if bag[t]
                )
                if not score:
                    continue
            else:
                vector = self.vectors[doc]
                score = sum(a * b for a, b in zip(query, vector, strict=True)) / (
                    math.hypot(*query) * math.hypot(*vector)
                )
            scored.append((score, doc))
        return [
            ChildHit(
                child_id=f"c-{key}",
                parent_id=f"p-{key}",
                user_id=USER,
                document_id=key,
                document_version_id=f"v-{key}",
                content=self.docs[key],
                ast_locator="body",
                lane="bm25" if lexical else "dense",
                lane_rank=i,
                score=score,
            )
            for i, (score, key) in enumerate(sorted(scored, reverse=True)[:top_k], 1)
        ]


async def seed(engine, docs, snapshot):
    now = datetime.now(UTC)
    async with engine.begin() as db:
        await db.run_sync(schema.metadata.create_all)
        await db.run_sync(
            documents.metadata.create_all,
            tables=[documents, document_versions, parent_chunks],
        )
        for key, content in docs.items():
            version = f"v-{key}"
            digest = hashlib.sha256(content.encode()).hexdigest()
            await db.execute(
                insert(documents).values(
                    id=key,
                    user_id=USER,
                    filename=f"{key}.txt",
                    source_type="upload",
                    mime_type="text/plain",
                    content_hash=digest,
                    active_version_id=version,
                    status="active",
                    created_at=now,
                    updated_at=now,
                )
            )
            await db.execute(
                insert(document_versions).values(
                    id=version,
                    document_id=key,
                    version_no=1,
                    parser_version="fixture",
                    pipeline_version="fixture",
                    embedding_version=snapshot.embedding_model,
                    index_generation=snapshot.index_generation,
                    status="active",
                    created_at=now,
                )
            )
            await db.execute(
                insert(parent_chunks).values(
                    id=f"p-{key}",
                    document_id=key,
                    document_version_id=version,
                    user_id=USER,
                    ordinal=0,
                    heading_path=[],
                    content_type="paragraph",
                    content=content,
                    content_hash=digest,
                    status="active",
                    ast_locator="body",
                )
            )


class Meter:
    def __init__(self, snapshot):
        self.runtime_config_snapshot_id = snapshot.snapshot_id
        self.events = []

    async def emit(self, **event):
        self.events.append(event)

    def summary(self):
        usage = provider_requests(self.events)
        requests = usage["requests"]
        return dict(
            usage,
            cost=price_requests(requests, TARIFF),
            llm=sum(r["kind"] == "llm" for r in requests),
        )


async def execute(question, history, engine, run_id, snapshot, gateway, dependencies):
    """Only the user input, documents and history cross this boundary."""
    factory = async_sessionmaker(engine, expire_on_commit=False)
    store = CoordinationStore(factory)
    parents = ParentFetcher(_SessionParentRepository(factory))
    service = RetrievalService(
        RetrievalDependencies(**dependencies, parent_fetcher=parents)
    )
    executor = StageExecutor(
        store, gateway, retrieval=service, preparer=EvidencePreparer(parents)
    )
    stages, timeline = [], Meter(snapshot)

    async def measured(claim):
        stages.append(claim.stage)
        async with event_emission_scope(timeline, run_id, claim.stage, user_id=USER):
            return await executor(claim)

    worker = AgentWorker(store, measured, worker_id="local", role="all")
    coordinator = Coordinator(store)
    first = None

    @event.listens_for(engine.sync_engine, "after_execute")
    def record_delta(conn, statement, multiparams, params, options, result):
        if (
            first is None
            and getattr(statement, "table", None) is schema.chunks
            and statement.is_insert
        ):
            row = result.context.compiled_parameters[0]
            if row["event_type"] == "answer.delta" and row["data"]["text"].strip():
                conn.info["observed_delta"] = True

    @event.listens_for(engine.sync_engine, "commit")
    def record_commit(conn):
        nonlocal first
        if conn.info.pop("observed_delta", False) and first is None:
            first = time.perf_counter() - start

    @event.listens_for(engine.sync_engine, "rollback")
    def discard_delta(conn):
        conn.info.pop("observed_delta", None)

    start = time.perf_counter()
    await store.initialize(
        run_id=run_id,
        user_id=USER,
        question=question,
        snapshot=snapshot,
        history=tuple(history),
    )
    for _ in range(400):
        if not await worker.run_one():
            await asyncio.sleep(0.05)
            await store.recover()
        async with factory() as db:
            pending = (
                await db.scalars(
                    select(schema.results.c.id).where(
                        ~schema.results.c.id.in_(select(schema.inbox.c.result_id))
                    )
                )
            ).all()
        for key in pending:
            await store.receive_result(key)
        await coordinator.advance(run_id)
        run = await store.read_run(run_id)
        if run["status"] not in ("active", "finalizing"):
            break
    return run, dict(
        stages=stages,
        ttft=first,
        elapsed=time.perf_counter() - start,
        usage=timeline.summary(),
    )


async def score(case, run, gateway, snapshot):
    answer = run["data"].get("answer") or {}
    frozen = answer.get("input") or {}
    evidence = {e["evidence_id"]: e["document_id"] for e in frozen.get("evidence", [])}
    required = set(case["sources"])
    text = answer.get("text", "")
    refs = citation_ids(text)
    calculations = [
        c for a in frozen.get("analyses", []) for c in a["result"]["calculations"]
    ]
    valid = [evidence.get(r) for r in refs if evidence.get(r) in required]
    verdict = None
    judge = Meter(snapshot)
    if run["status"] == "completed" and text.strip():
        payload = {
            "question": case["question"],
            "history": case.get("history", []),
            "reference": case["reference"],
            "response": re.sub(r"\[cite:[A-Za-z0-9_.:-]+\]", "", text),
            "answerable": not case.get("limitation", False),
        }
        async with event_emission_scope(judge, run["id"], "judge", user_id=USER):
            try:
                response = await gateway.complete_structured(
                    ModelCall(
                        model_role="light",
                        snapshot=snapshot,
                        thinking="disabled",
                        temperature=0,
                        timeout_seconds=30,
                        max_output_tokens=1800,
                        max_provider_attempts=2,
                        messages=(
                            {"role": "system", "content": VERDICT_RUBRIC},
                            {
                                "role": "user",
                                "content": json.dumps(payload, ensure_ascii=False),
                            },
                        ),
                    ),
                    AnswerVerdict,
                )
                verdict = response.value.model_dump(mode="json")
            except Exception as error:
                verdict = {"error": type(error).__name__}
    covered = required <= set(evidence.values())
    traceable = required <= set(valid) and len(refs) == len(valid)
    verified = (
        any(Decimal(str(c["value"])) == Decimal(case["value"]) for c in calculations)
        if "value" in case
        else None
    )
    return dict(
        answer=text,
        status=run["status"],
        quality=answer.get("faithfulness"),
        mode=frozen.get("mode"),
        verdict=verdict,
        judge=judge.summary(),
        calculations=calculations,
        numeric_match=verified,
        sources_covered=covered,
        citation_matches=len(valid),
        citation_count=len(refs),
        citations_complete=traceable,
        plan_complete=bool(
            run["status"] == "completed"
            and covered
            and verified is not False
            and answer.get("faithfulness") == "passed"
            and traceable
        ),
    )


def summarize(cases, rows):
    """Report all assigned cases, and keep incomplete usage distinct from zero."""
    counts = Counter()
    times = [r["ttft"] for r in rows if r.get("ttft") is not None]
    elapsed = [r["elapsed"] for r in rows if "elapsed" in r]
    for case, row in zip(cases, rows, strict=True):
        if case["id"] != row["case_id"]:
            raise ValueError("case mismatch")
        correct = (row.get("verdict") or {}).get("fully_correct")
        counts["correct"] += correct is True
        counts["unjudged"] += correct is None
        counts["tools"] += bool(row.get("tools_match"))
        counts["plan"] += bool(row.get("plan_complete"))
        counts["source_cases"] += bool(case["sources"])
        counts["sufficient"] += bool(case["sources"] and row.get("sources_covered"))
        counts["citations"] += row.get("citation_count", 0)
        counts["citation_matches"] += row.get("citation_matches", 0)
        counts["calculation_cases"] += "value" in case
        counts["calculation_correct"] += bool(
            row.get("numeric_match") and correct is True and row["quality"] == "passed"
        )
    summary = dict(
        cases=len(cases),
        counts=dict(counts),
        ttft_n=len(times),
        elapsed_n=len(elapsed),
        ttft=mean(times) if times else None,
        elapsed=mean(elapsed) if elapsed else None,
    )
    for key in ("usage", "judge"):
        requests = [req for row in rows for req in row.get(key, {}).get("requests", [])]
        complete = all(row.get(key, {}).get("status") == "available" for row in rows)
        summary[key] = dict(
            complete=complete,
            llm=sum(r["kind"] == "llm" for r in requests),
            input=sum(r["input_tokens"] for r in requests) if complete else None,
            output=sum(r["output_tokens"] for r in requests) if complete else None,
            cny=price_requests(requests, TARIFF)["value"] if complete else None,
        )
    return summary


async def main(args):
    cases, docs = load_data(args.dataset, args.sha256)
    print(
        f"{len(cases)} cases, {len(docs)} documents, sha256={args.sha256}", flush=True
    )
    if not args.live:
        return
    if not args.output:
        raise ValueError("--output is required in live mode")
    os.umask(0o077)
    args.output.mkdir(parents=True)
    load_dotenv(args.env_file)
    settings = Settings(
        _env_file=None,
        embedding_model="text-embedding-v3",
        mem0_enabled=False,
        supervisor_enabled=True,
        supervisor_version=args.supervisor_version,
    )
    snapshot = build_query_snapshot(settings)
    from sentence_transformers import CrossEncoder

    encoder = CrossEncoder(settings.reranker_model, local_files_only=True)
    reranker = Reranker(
        encoder,
        pair_tokenizer=pair_adapter(encoder, settings),
        model_version=settings.reranker_model,
    )
    async with (
        AsyncOpenAI(
            api_key=settings.qwen_api_key.get_secret_value(),
            base_url=settings.qwen_embedding_base_url,
            timeout=30,
            max_retries=0,
        ) as vectors,
    ):
        install_provider_meter(vectors)
        embed = _OpenAIEmbedding(vectors, settings.embedding_model, 1024)
        matrix, meter = [], Meter(snapshot)
        async with event_emission_scope(meter, "build", "embedding", user_id=USER):
            for i in range(0, len(docs), 8):
                matrix.extend(
                    await embed.embed_documents(list(docs.values())[i : i + 8])
                )
        index = LocalIndex(
            docs, dict(zip(docs, matrix, strict=True)), snapshot.index_generation
        )
        manifest = {
            "dataset": args.sha256,
            "tariff": TARIFF.fingerprint,
            "jobs": args.jobs,
            "index_usage": meter.summary(),
            "snapshot": snapshot.model_dump(mode="json"),
        }
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        gate = asyncio.Semaphore(args.jobs)

        async def run_one(case):
            # A worker in production owns its model client and circuit breaker.
            # Keep failures in one synthetic Run from opening another Run's circuit.
            async with (
                gate,
                AsyncOpenAI(
                    api_key=settings.deepseek_api_key.get_secret_value(),
                    base_url=settings.deepseek_base_url,
                    timeout=305,
                    max_retries=0,
                    default_headers={"Accept-Encoding": "identity"},
                ) as chat,
            ):
                install_provider_meter(chat)
                gateway = ModelGateway(chat, max_retries=0)
                key, run_id = case["id"], new_id()
                engine = create_async_engine(
                    f"sqlite+aiosqlite:///{args.output / (key + '.db')}"
                )
                row = {"case_id": key, "run_id": run_id}
                try:
                    await seed(engine, docs, snapshot)
                    run, telemetry = await execute(
                        case["question"],
                        case.get("history", []),
                        engine,
                        run_id,
                        snapshot,
                        gateway,
                        dict(
                            embedding=embed,
                            lexical=index,
                            vector=index,
                            reranker=reranker,
                        ),
                    )
                    row.update(telemetry)
                    row.update(await score(case, run, gateway, snapshot))
                    stages = set(telemetry["stages"])
                    row["tools_match"] = bool(
                        stages & {"retrieval", "fast_retrieval"}
                    ) == bool(case["sources"]) and (
                        "analysis" in stages
                        if "value" in case
                        else not row["calculations"]
                    )
                except Exception as error:
                    row["error"] = type(error).__name__
                finally:
                    await engine.dispose()
                    (args.output / f"{key}.json").write_text(
                        json.dumps(row, ensure_ascii=False, indent=2)
                    )
                    print(key, row.get("error", row.get("status")), flush=True)
                return row

        rows = await asyncio.gather(*(run_one(case) for case in cases))
        summary = summarize(cases, rows)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary))
        if any("error" in row for row in rows):
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervisor-version", choices=("supervisor-v2", "supervisor-v3"), default="supervisor-v3")
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--sha256", default=SHA256)
    parser.add_argument("--env-file", type=Path, default=Path(".env.local"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--live", action="store_true")
    asyncio.run(main(parser.parse_args()))
