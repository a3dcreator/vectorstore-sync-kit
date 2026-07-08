"""
Manifest-driven syncing (indexing) into Pinecone.

Typical flow:
1) Read a manifest JSON
2) For each chunk file, load markdown body (and optionally frontmatter)
3) Generate embeddings using OpenAI
4) Upsert vectors into Pinecone with stable IDs

The library keeps the "what becomes an embedding" rule simple:
- **The embedding input is the chunk's `body` text**
- Metadata is attached separately (including `text` and `page_content` keys to mirror
  patterns in `wildwud-backend`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .clients import make_openai_client, make_pinecone_index
from .embeddings import embed_texts
from .manifest import Manifest
from .markdown_chunk import load_markdown_chunk
from .metadata_limits import fit_metadata_within_limit


@dataclass(frozen=True)
class SyncStats:
    """Statistics about a sync run."""

    chunks_total: int
    vectors_upserted: int
    namespace: str
    index_name: str
    embedding_model: str
    embedding_dimensions: int | None


def sync_manifest(
    *,
    manifest_path: str | Path,
    openai_api_key: str,
    pinecone_api_key: str,
    pinecone_index: str,
    namespace: str | None = None,
    embedding_model: str | None = None,
    embedding_dimensions: int | None = None,
    batch_size: int = 100,
    delete_all_first: bool = False,
    root_dir: str | Path | None = None,
) -> SyncStats:
    """
    Sync all chunks from a manifest into Pinecone.

    Parameters
    ----------
    manifest_path:
        Path to `KB/manifest.json`.
    openai_api_key:
        OpenAI API key used to generate embeddings.
    pinecone_api_key:
        Pinecone API key used to upsert vectors.
    pinecone_index:
        Pinecone index name.
    namespace:
        Namespace override. If None, uses manifest vector_store default_namespace, falling back to
        each chunk's `namespace`.
    embedding_model:
        Embedding model override. If None, uses manifest vector_store recommended_embedding_model
        (default: "text-embedding-3-small").
    embedding_dimensions:
        Optional Matryoshka embedding dimension override. If None, uses manifest
        ``vector_store.recommended_embedding_dimensions`` when present.
    batch_size:
        Upsert batch size.
    delete_all_first:
        If True, clears the target namespace before syncing.
    root_dir:
        Base directory for relative chunk paths. Defaults to directory containing manifest.

    Returns
    -------
    SyncStats
        Summary of what was synced.
    """
    manifest_path = Path(manifest_path)
    manifest = Manifest.load(manifest_path)

    base_dir = Path(root_dir) if root_dir is not None else manifest_path.parent
    default_namespace = str(manifest.vector_store.get("default_namespace") or "")
    embedding_model = (
        embedding_model
        or str(manifest.vector_store.get("recommended_embedding_model") or "text-embedding-3-small")
    )
    dim_raw = manifest.vector_store.get("recommended_embedding_dimensions")
    embedding_dimensions_resolved: int | None = embedding_dimensions
    if embedding_dimensions_resolved is None and dim_raw is not None and str(dim_raw).strip() != "":
        embedding_dimensions_resolved = int(dim_raw)

    openai_client = make_openai_client(openai_api_key)
    index = make_pinecone_index(api_key=pinecone_api_key, index_name=pinecone_index)

    # Determine one namespace for the run unless per-chunk namespaces are required.
    # For reuse across projects, we keep one namespace per run. If chunk namespaces differ,
    # call this function multiple times with filtering at a higher level.
    ns = namespace or default_namespace
    if not ns:
        # fall back to the first chunk's namespace if set
        if manifest.chunks and manifest.chunks[0].namespace:
            ns = manifest.chunks[0].namespace
        else:
            raise ValueError("No namespace provided and manifest has no default_namespace/chunk namespace.")

    if delete_all_first:
        index.delete(delete_all=True, namespace=ns)

    # Build vectors in batches.
    vectors_upserted = 0
    pending_ids: list[str] = []
    pending_texts: list[str] = []
    pending_meta: list[dict[str, Any]] = []

    def flush():
        nonlocal vectors_upserted, pending_ids, pending_texts, pending_meta
        if not pending_ids:
            return
        vectors = embed_texts(
            client=openai_client,
            model=embedding_model,
            texts=pending_texts,
            dimensions=embedding_dimensions_resolved,
        )
        upsert_payload = []
        for vid, vec, meta in zip(pending_ids, vectors, pending_meta, strict=True):
            upsert_payload.append({"id": vid, "values": vec, "metadata": meta})
        index.upsert(vectors=upsert_payload, namespace=ns)
        vectors_upserted += len(upsert_payload)
        pending_ids = []
        pending_texts = []
        pending_meta = []

    for chunk in manifest.chunks:
        # Allow manifest to contain chunks for multiple namespaces; we only sync the selected one.
        chunk_ns = chunk.namespace or ns
        if chunk_ns != ns:
            continue

        chunk_path = base_dir / chunk.path
        md = load_markdown_chunk(chunk_path)
        text = md.body.strip()
        if not text:
            continue

        # Metadata: keep compatible keys with the pattern used in wildwud-backend.
        meta: dict[str, Any] = {}
        if chunk.pinecone_metadata:
            meta.update(chunk.pinecone_metadata)
        if chunk.tags:
            meta["tags"] = list(chunk.tags)
        if chunk.content_type:
            meta["content_type"] = chunk.content_type
        if chunk.source:
            meta["source"] = dict(chunk.source)

        meta["text"] = text
        meta["page_content"] = text
        meta["chunk_id"] = chunk.id
        meta["kb_name"] = meta.get("kb_name") or manifest.kb_name
        meta = fit_metadata_within_limit(meta)

        pending_ids.append(chunk.id)
        pending_texts.append(text)
        pending_meta.append(meta)

        if len(pending_ids) >= batch_size:
            flush()

    flush()

    return SyncStats(
        chunks_total=len(manifest.chunks),
        vectors_upserted=vectors_upserted,
        namespace=ns,
        index_name=pinecone_index,
        embedding_model=embedding_model,
        embedding_dimensions=embedding_dimensions_resolved,
    )

