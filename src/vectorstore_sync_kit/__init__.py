"""
vectorstore-sync-kit
====================

A small, reusable library for:

- Turning *documents/chunks* (usually Markdown KB files) into embeddings using OpenAI.
- Upserting those vectors into Pinecone with consistent IDs, namespaces, and metadata.
- Querying Pinecone and returning normalized results.

This repo is intentionally framework-agnostic (no Django/LangChain required).
"""

from .manifest import Manifest, ManifestChunk
from .sync import sync_manifest
from .query import query_namespace

__all__ = [
    "Manifest",
    "ManifestChunk",
    "sync_manifest",
    "query_namespace",
]

