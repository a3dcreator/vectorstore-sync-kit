"""
Query utilities for Pinecone namespaces.

This module provides a small, reusable `query_namespace` function:
- Embed the query string using OpenAI
- Query Pinecone for top-k matches
- Normalize results into a consistent shape
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .clients import make_openai_client, make_pinecone_index
from .embeddings import embed_text


@dataclass(frozen=True)
class QueryMatch:
    """A normalized Pinecone match."""

    id: str
    score: float
    metadata: dict[str, Any]


@dataclass(frozen=True)
class QueryResult:
    """Query results for a single question."""

    namespace: str
    index_name: str
    embedding_model: str
    embedding_dimensions: int | None
    matches: list[QueryMatch]


def query_namespace(
    *,
    question: str,
    openai_api_key: str,
    pinecone_api_key: str,
    pinecone_index: str,
    namespace: str,
    embedding_model: str = "text-embedding-3-small",
    dimensions: int | None = None,
    top_k: int = 8,
    include_metadata: bool = True,
    metadata_filter: Mapping[str, Any] | dict[str, Any] | None = None,
) -> QueryResult:
    """
    Query a Pinecone namespace using an embedded natural-language question.

    Parameters
    ----------
    question:
        The user query.
    openai_api_key:
        OpenAI API key.
    pinecone_api_key:
        Pinecone API key.
    pinecone_index:
        Pinecone index name.
    namespace:
        Pinecone namespace.
    embedding_model:
        Embedding model to use.
    dimensions:
        Optional Matryoshka embedding dimension (must match vectors stored in the namespace).
    top_k:
        Number of matches to return.
    include_metadata:
        Whether to include vector metadata.
    metadata_filter:
        Optional Pinecone metadata filter dict (e.g. ``{"story_id": {"$eq": 5}}``).
        Omit to search the whole namespace.
    """
    openai_client = make_openai_client(openai_api_key)
    index = make_pinecone_index(api_key=pinecone_api_key, index_name=pinecone_index)

    q = embed_text(client=openai_client, model=embedding_model, text=question, dimensions=dimensions)
    query_kwargs: dict[str, Any] = {
        "namespace": namespace,
        "vector": q.vector,
        "top_k": top_k,
        "include_metadata": include_metadata,
    }
    if metadata_filter:
        query_kwargs["filter"] = dict(metadata_filter)
    resp = index.query(**query_kwargs)

    matches_raw = getattr(resp, "matches", None)
    if matches_raw is None and isinstance(resp, dict):
        matches_raw = resp.get("matches", [])

    matches: list[QueryMatch] = []
    for m in (matches_raw or []):
        if isinstance(m, dict):
            mid = str(m.get("id") or "")
            score = float(m.get("score") or 0.0)
            meta = dict(m.get("metadata") or {})
        else:
            mid = str(getattr(m, "id", "") or "")
            score = float(getattr(m, "score", 0.0) or 0.0)
            meta_obj = getattr(m, "metadata", None) or {}
            meta = dict(meta_obj) if isinstance(meta_obj, dict) else {"metadata": meta_obj}
        matches.append(QueryMatch(id=mid, score=score, metadata=meta))

    return QueryResult(
        namespace=namespace,
        index_name=pinecone_index,
        embedding_model=embedding_model,
        embedding_dimensions=dimensions,
        matches=matches,
    )

