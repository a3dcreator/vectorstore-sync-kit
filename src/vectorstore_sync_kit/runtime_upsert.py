"""
Incremental upsert of runtime chunks into Pinecone (no manifest file).

Use this for event-driven indexing (e.g. generation telemetry). Manifest-driven sync
(:func:`vectorstore_sync_kit.sync.sync_manifest`) remains the bulk KB path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .clients import make_openai_client, make_pinecone_index
from .embeddings import embed_texts
from .metadata_limits import fit_metadata_within_limit


@dataclass(frozen=True)
class RuntimeUpsertChunk:
    """
    One vector to upsert.

    Attributes:
        vector_id: Stable Pinecone vector id (ASCII, unique per chunk).
        text: Text embedded and stored in metadata ``text`` / ``page_content``.
        metadata: Extra Pinecone metadata (filterable). Scalar types per Pinecone rules.
    """

    vector_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def upsert_runtime_chunks(
    *,
    chunks: list[RuntimeUpsertChunk],
    openai_api_key: str,
    pinecone_api_key: str,
    pinecone_index: str,
    namespace: str,
    embedding_model: str = "text-embedding-3-small",
    dimensions: int | None = None,
    batch_size: int = 100,
) -> int:
    """
    Embed texts and upsert vectors into one Pinecone namespace.

    Each chunk's metadata is merged with ``text``, ``page_content``, and ``chunk_id``
    (same conventions as :func:`vectorstore_sync_kit.sync.sync_manifest`).

    Args:
        chunks: Non-empty list of chunks (caller skips no-op).
        openai_api_key: OpenAI API key.
        pinecone_api_key: Pinecone API key.
        pinecone_index: Index name.
        namespace: Target namespace.
        embedding_model: Embedding model id.
        dimensions: Optional Matryoshka embedding dimension (same value used at query time).
        batch_size: Embedding / upsert batch size.

    Returns:
        Number of vectors upserted.

    Example:
        >>> upsert_runtime_chunks(
        ...     chunks=[
        ...         RuntimeUpsertChunk(
        ...             vector_id="dp-1-character_image-abc",
        ...             text="generation_kind: character_image ...",
        ...             metadata={"story_id": 1, "user_id": 2, "generation_kind": "character_image"},
        ...         )
        ...     ],
        ...     openai_api_key="...",
        ...     pinecone_api_key="...",
        ...     pinecone_index="my-index",
        ...     namespace="directorpro",
        ... )
        1
    """
    if not chunks:
        return 0
    ns = (namespace or "").strip()
    if not ns:
        raise ValueError("namespace must be non-empty")

    openai_client = make_openai_client(openai_api_key)
    index = make_pinecone_index(api_key=pinecone_api_key, index_name=pinecone_index)

    vectors_upserted = 0
    pending_ids: list[str] = []
    pending_texts: list[str] = []
    pending_meta: list[dict[str, Any]] = []

    def flush() -> None:
        nonlocal vectors_upserted, pending_ids, pending_texts, pending_meta
        if not pending_ids:
            return
        vectors = embed_texts(
            client=openai_client,
            model=embedding_model,
            texts=pending_texts,
            dimensions=dimensions,
        )
        upsert_payload = []
        for vid, vec, meta in zip(pending_ids, vectors, pending_meta, strict=True):
            upsert_payload.append({"id": vid, "values": vec, "metadata": meta})
        index.upsert(vectors=upsert_payload, namespace=ns)
        vectors_upserted += len(upsert_payload)
        pending_ids = []
        pending_texts = []
        pending_meta = []

    for ch in chunks:
        text = (ch.text or "").strip()
        if not text:
            continue
        vid = (ch.vector_id or "").strip()
        if not vid:
            raise ValueError("RuntimeUpsertChunk.vector_id must be non-empty")

        meta: dict[str, Any] = dict(ch.metadata or {})
        meta["text"] = text
        meta["page_content"] = text
        meta["chunk_id"] = vid
        meta = fit_metadata_within_limit(meta)

        pending_ids.append(vid)
        pending_texts.append(text)
        pending_meta.append(meta)

        if len(pending_ids) >= batch_size:
            flush()

    flush()
    return vectors_upserted
