"""Exercise actual Docling rendering through context build and manifest readback."""

import pytest

from agentic_rag.ingestion.chunker import (
    ChunkingPipeline,
    resolve_ast_locator,
    resolve_child_source,
)
from agentic_rag.ingestion.contextualization.service import ContextualizationService
from agentic_rag.ingestion.contextualization.sources import SourceIntegrityError
from agentic_rag.ingestion.contextualization.store import MemoryContextBuildStore
from agentic_rag.ingestion.indexer import IndexWriter
from agentic_rag.ingestion.manifest import validate_context_artifacts
from agentic_rag.ingestion.state import IngestionJobClaim
from agentic_rag.models.contextual import ContextArtifactRef, text_sha256
from agentic_rag.persistence.artifacts import LocalArtifactStore
from agentic_rag.runtime.models import ContextBuildConfig
from tests.unit.ingestion.test_chunker import _block, _canonical, _tokenizer, _words
from tests.unit.ingestion.test_context_service import fence
from tests.unit.ingestion.test_manifest import (
    FakeEmbedding,
    RecordingChildStore,
    RecordingParentStore,
    _context,
)


def _chunks(kind, values):
    ast = _canonical(tuple(_block(i, kind=kind, text=t) for i, t in enumerate(values)))
    tokenizer = _tokenizer(max_tokens=40)
    (parent,) = ChunkingPipeline(tokenizer).build(ast)
    return ast, parent, tokenizer


async def _build(artifacts, ast, parent, tokenizer):
    ref = artifacts.put_json("canonical.json", ast.model_dump(mode="json"))
    claim = IngestionJobClaim(
        job_id="job",
        user_id=parent.user_id,
        document_id=parent.document_id,
        document_version_id=parent.document_version_id,
        owner="worker",
        claim_generation=1,
    )
    result = await ContextualizationService(
        artifacts=artifacts,
        store=MemoryContextBuildStore(),
        model=None,
        count_tokens=tokenizer.count_tokens,
    ).enrich(
        ast,
        [parent],
        canonical_ref=ContextArtifactRef(**ref.__dict__),
        build=ContextBuildConfig(),
        claim=claim,
        before_side_effect=fence,
    )
    count = len(parent.children)
    writer = IndexWriter(
        embedding=FakeEmbedding([[[0.0] * 1024] * count]),
        parent_store=RecordingParentStore([]),
        child_store=RecordingChildStore([], count=count),
        artifacts=artifacts,
    )
    manifest = await writer.stage(
        result.parents,
        context=_context().model_copy(update={"index_generation": "context-test-v1"}),
        canonical_ast=ref,
        context_artifact_ref=result.context_artifact_ref,
        enriched_chunks_ref=result.enriched_chunks_ref,
    )
    return manifest


@pytest.mark.parametrize(
    "kind,values",
    [
        ("table", ("|城市|金额|\n|---|---|\n|上海|500|\n|北京|750|",)),
        ("table", ("城市\t金额",)),
        ("table", ("城市\t金额\t税额\n\t500\t100",)),
        ("table", ("|城市|金额|税额|\n|---|---|---|\n||500|100|",)),
        ("table", ("城市 | 金额 | 税额\n北京 | 500 | ",)),
        (
            "table",
            ("城市\t金额\n" + "\n".join(f"地区{i}\t{i * 10}" for i in range(26)),),
        ),
        ("list_item", ("上海 500", "北京 750")),
        ("code", ("if paid:\n    print(500)",)),
        ("code", ("if paid:\n    print(500)\n",)),
        ("code", ("w0\n" + _words(1, 90),)),
        ("formula", ("x = 500",)),
        ("formula", (_words(0, 90),)),
        ("paragraph", ("上海 500", "北京 750")),
    ],
)
async def test_structured_sources_round_trip(tmp_path, kind, values):
    ast, parent, tokenizer = _chunks(kind, values)
    if kind != "paragraph":
        assert any(
            resolve_ast_locator(ast, c.ast_locator) != c.content
            for c in parent.children
        )
    if kind == "table" and "税额" in parent.content:
        row = parent.children[0].content.splitlines()[-1]
        cells = [cell.strip() for cell in row.split("|")[1:-1]]
        assert cells == (
            ["北京", "500", ""] if "北京" in parent.content else ["", "500", "100"]
        )
    artifacts = LocalArtifactStore(tmp_path)
    manifest = await _build(artifacts, ast, parent, tokenizer)
    (loaded,) = validate_context_artifacts(
        manifest,
        artifacts,
        (parent.user_id, parent.document_id, parent.document_version_id),
    )
    assert (
        loaded.content == parent.content == resolve_ast_locator(ast, parent.ast_locator)
    )
    for raw, indexed in zip(parent.children, loaded.children, strict=True):
        assert indexed.ast_locator == raw.ast_locator
        assert indexed.content == raw.content
        assert indexed.search_representation.source_content_hash == text_sha256(
            raw.content
        )
        assert indexed.content_hash == text_sha256(indexed.contextualized_content)
        assert resolve_child_source(
            loaded.content, loaded.ast_locator, indexed.ast_locator, indexed.content
        ) == resolve_ast_locator(ast, raw.ast_locator)


@pytest.mark.parametrize(
    "kind,text,old,new",
    [
        ("table", "城市\t金额\t税额\n上海\t500\t100", "500", "600"),
        ("table", "城市\t金额\t税额\n上海\t500\t100", "金额", "税额"),
        ("list_item", "-500", "-500", "500"),
        ("code", "if paid:\n    print(500)", "    print", "print"),
        ("paragraph", "上海 500", "上海", "- 上海"),
        ("paragraph", "上海 500", "上海 500", "$$上海 500$$"),
    ],
)
async def test_rehashed_child_cannot_change_source_data(tmp_path, kind, text, old, new):
    ast, parent, tokenizer = _chunks(kind, (text,))
    (child,) = parent.children
    forged = child.content.replace(old, new)
    assert forged != child.content
    child = child.model_copy(
        update={
            "content": forged,
            "contextualized_content": forged,
            "content_hash": text_sha256(forged),
        }
    )
    with pytest.raises(SourceIntegrityError, match="rendering"):
        await _build(
            LocalArtifactStore(tmp_path),
            ast,
            parent.model_copy(update={"children": (child,)}),
            tokenizer,
        )


@pytest.mark.parametrize(
    "tamper", ["parent_hash", "child_offset", "row_number", "page"]
)
async def test_manifest_rechecks_original_and_child_coordinates(tmp_path, tamper):
    ast, parent, tokenizer = _chunks("table", ("城市\t金额\n上海\t500\n北京\t750",))
    artifacts = LocalArtifactStore(tmp_path)
    manifest = await _build(artifacts, ast, parent, tokenizer)
    payload = artifacts.read_json(manifest.enriched_chunks_ref)
    stored = payload["parents"][0]
    span = stored["children"][0]["ast_locator"]["spans"][0]
    if tamper == "parent_hash":
        stored["content_hash"] = "f" * 64
    elif tamper == "child_offset":
        # Table text is resolved by row, so a character-only forgery leaves
        # both the visible quote and the search content hash unchanged.
        span["char_from"] += 1
    elif tamper == "row_number":
        span["row_to"] -= 1
    else:
        span["page_from"] = span["page_to"] = 2
    ref = artifacts.put_json("modified-chunks.json", payload)
    changed = manifest.model_copy(
        update={"enriched_chunks_ref": ContextArtifactRef(**ref.__dict__)}
    )
    with pytest.raises(ValueError, match="Parent|Child"):
        validate_context_artifacts(
            changed,
            artifacts,
            (parent.user_id, parent.document_id, parent.document_version_id),
        )
