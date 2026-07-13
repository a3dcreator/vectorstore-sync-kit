"""
Dry-run preview helpers for manifest sync and runtime upserts.

These functions never call OpenAI or Pinecone. They inspect local inputs and
return a plan an operator (or MCP client) can review before a write path exists.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .manifest import Manifest
from .markdown_chunk import load_markdown_chunk


_WHITESPACE_RE = re.compile(r"[ \t]+\n")


@dataclass(frozen=True)
class PreviewChunk:
    """One chunk that would be embedded/upserted."""

    chunk_id: str
    namespace: str
    path: str | None
    char_count: int
    approx_tokens: int
    content_preview: str
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PreviewPlan:
    """Dry-run summary for a proposed sync or runtime upsert."""

    plan_type: str
    document_or_kb: str
    namespace: str | None
    embedding_model: str
    chunk_count: int
    skipped_empty: int
    estimated_embed_tokens: int
    payload_hash: str
    chunks: list[PreviewChunk]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation."""
        return {
            "plan_type": self.plan_type,
            "document_or_kb": self.document_or_kb,
            "namespace": self.namespace,
            "embedding_model": self.embedding_model,
            "chunk_count": self.chunk_count,
            "skipped_empty": self.skipped_empty,
            "estimated_embed_tokens": self.estimated_embed_tokens,
            "payload_hash": self.payload_hash,
            "warnings": list(self.warnings),
            "chunks": [asdict(c) for c in self.chunks],
        }


def approx_token_count(text: str) -> int:
    """
    Rough token estimate (~4 chars/token). Good enough for previews, not billing.

    Example:
        >>> approx_token_count("abcd" * 100)
        100
    """
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def content_sha256(text: str) -> str:
    """Return ``sha256:<hex>`` for stable content identity."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def normalize_markdown_text(content: str) -> str:
    """
    Light normalization for in-memory markdown (no disk I/O).

    - Normalize newlines to ``\\n``
    - Strip trailing spaces on lines
    - Ensure a single trailing newline
    """
    text = (content or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE_RE.sub("\n", text)
    text = text.strip() + "\n"
    return text


def preview_manifest_sync(
    *,
    manifest_path: str | Path,
    namespace: str | None = None,
    embedding_model: str | None = None,
    root_dir: str | Path | None = None,
    preview_chars: int = 240,
) -> PreviewPlan:
    """
    Build a dry-run plan for :func:`vectorstore_sync_kit.sync.sync_manifest`.

    Does not embed or upsert. Skips empty bodies the same way sync does.
    """
    manifest_path = Path(manifest_path)
    manifest = Manifest.load(manifest_path)
    base_dir = Path(root_dir) if root_dir is not None else manifest_path.parent

    default_namespace = str(manifest.vector_store.get("default_namespace") or "")
    model = (
        embedding_model
        or str(manifest.vector_store.get("recommended_embedding_model") or "text-embedding-3-small")
    )
    ns = namespace or default_namespace
    if not ns and manifest.chunks and manifest.chunks[0].namespace:
        ns = manifest.chunks[0].namespace

    warnings: list[str] = []
    if not ns:
        warnings.append("No namespace resolved; sync_manifest would raise ValueError.")

    chunks_out: list[PreviewChunk] = []
    skipped_empty = 0
    hash_parts: list[str] = []

    for chunk in manifest.chunks:
        chunk_ns = chunk.namespace or ns or ""
        if ns and chunk_ns and chunk_ns != ns:
            continue

        chunk_path = base_dir / chunk.path
        chunk_warnings: list[str] = []
        if not chunk_path.is_file():
            chunk_warnings.append(f"Missing file: {chunk_path}")
            warnings.append(f"Chunk {chunk.id}: missing file {chunk.path}")
            text = ""
        else:
            md = load_markdown_chunk(chunk_path)
            text = md.body.strip()

        if not text:
            skipped_empty += 1
            if not chunk_warnings:
                chunk_warnings.append("Empty body; would be skipped on sync")
            continue

        meta: dict[str, Any] = {}
        if chunk.pinecone_metadata:
            meta.update(chunk.pinecone_metadata)
        if chunk.tags:
            meta["tags"] = list(chunk.tags)
        if chunk.content_type:
            meta["content_type"] = chunk.content_type
        if chunk.source:
            meta["source"] = dict(chunk.source)
        meta["chunk_id"] = chunk.id
        meta["kb_name"] = meta.get("kb_name") or manifest.kb_name

        chash = content_sha256(text)
        hash_parts.append(f"{chunk.id}:{chash}")
        chunks_out.append(
            PreviewChunk(
                chunk_id=chunk.id,
                namespace=chunk_ns or ns or "",
                path=str(chunk.path),
                char_count=len(text),
                approx_tokens=approx_token_count(text),
                content_preview=_preview(text, preview_chars),
                content_hash=chash,
                metadata=meta,
                warnings=chunk_warnings,
            )
        )

    payload_hash = content_sha256("\n".join(hash_parts))
    return PreviewPlan(
        plan_type="manifest_sync",
        document_or_kb=manifest.kb_name or manifest_path.name,
        namespace=ns or None,
        embedding_model=model,
        chunk_count=len(chunks_out),
        skipped_empty=skipped_empty,
        estimated_embed_tokens=sum(c.approx_tokens for c in chunks_out),
        payload_hash=payload_hash,
        chunks=chunks_out,
        warnings=warnings,
    )


def preview_runtime_chunks(
    *,
    chunks: list[dict[str, Any]],
    namespace: str,
    embedding_model: str = "text-embedding-3-small",
    document_label: str = "runtime",
    preview_chars: int = 240,
) -> PreviewPlan:
    """
    Build a dry-run plan for :func:`~vectorstore_sync_kit.runtime_upsert.upsert_runtime_chunks`.

    Each item in ``chunks`` should include ``vector_id`` and ``text``, plus optional
    ``metadata`` dict.
    """
    ns = (namespace or "").strip()
    warnings: list[str] = []
    if not ns:
        warnings.append("namespace is empty; upsert_runtime_chunks would raise ValueError.")

    chunks_out: list[PreviewChunk] = []
    skipped_empty = 0
    hash_parts: list[str] = []
    seen_ids: set[str] = set()

    for i, raw in enumerate(chunks):
        if not isinstance(raw, dict):
            warnings.append(f"Chunk[{i}] is not an object; skipped")
            continue
        vid = str(raw.get("vector_id") or "").strip()
        text = str(raw.get("text") or "").strip()
        meta = dict(raw.get("metadata") or {})
        chunk_warnings: list[str] = []

        if not vid:
            chunk_warnings.append("Missing vector_id")
            warnings.append(f"Chunk[{i}]: missing vector_id")
            continue
        if vid in seen_ids:
            chunk_warnings.append("Duplicate vector_id in this plan")
            warnings.append(f"Duplicate vector_id: {vid}")
        seen_ids.add(vid)

        if not text:
            skipped_empty += 1
            chunk_warnings.append("Empty text; would be skipped")
            continue

        chash = content_sha256(text)
        hash_parts.append(f"{vid}:{chash}")
        chunks_out.append(
            PreviewChunk(
                chunk_id=vid,
                namespace=ns,
                path=None,
                char_count=len(text),
                approx_tokens=approx_token_count(text),
                content_preview=_preview(text, preview_chars),
                content_hash=chash,
                metadata={**meta, "chunk_id": vid},
                warnings=chunk_warnings,
            )
        )

    return PreviewPlan(
        plan_type="runtime_upsert",
        document_or_kb=document_label,
        namespace=ns or None,
        embedding_model=embedding_model,
        chunk_count=len(chunks_out),
        skipped_empty=skipped_empty,
        estimated_embed_tokens=sum(c.approx_tokens for c in chunks_out),
        payload_hash=content_sha256("\n".join(hash_parts)),
        chunks=chunks_out,
        warnings=warnings,
    )


def _preview(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"
