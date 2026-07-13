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
from .metadata_limits import PINECONE_METADATA_LIMIT_BYTES, fit_metadata_within_limit
from .preview import preview_manifest_sync, preview_runtime_chunks
from .query import query_namespace
from .runtime_upsert import RuntimeUpsertChunk, upsert_runtime_chunks
from .sync import sync_manifest
from .targets import TargetsConfig, VectorTarget, load_targets_config

__all__ = [
    "Manifest",
    "ManifestChunk",
    "RuntimeUpsertChunk",
    "TargetsConfig",
    "VectorTarget",
    "load_targets_config",
    "preview_manifest_sync",
    "preview_runtime_chunks",
    "sync_manifest",
    "upsert_runtime_chunks",
    "query_namespace",
    "fit_metadata_within_limit",
    "PINECONE_METADATA_LIMIT_BYTES",
]
