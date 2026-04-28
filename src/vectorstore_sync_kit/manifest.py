"""
Manifest loading for vectorstore-sync-kit.

The manifest is a small JSON file that declares:

- Which chunk files exist in a knowledgebase
- Their stable IDs and target namespaces
- Any metadata you want stored alongside vectors

Why a manifest matters:
- Enables stable overwrites (same vector ID) instead of duplicate vectors
- Centralizes metadata conventions (text/page_content keys, tags, product/variant, etc.)
- Lets you do incremental indexing by computing content hashes (optional)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json


@dataclass(frozen=True)
class ManifestChunk:
    """A single chunk entry from `KB/manifest.json`."""

    id: str
    namespace: str
    path: str
    content_type: str | None = None
    tags: list[str] | None = None
    source: dict[str, Any] | None = None
    pinecone_metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class Manifest:
    """A parsed manifest with vector-store defaults plus chunk entries."""

    kb_name: str
    kb_version: int
    vector_store: dict[str, Any]
    chunks: list[ManifestChunk]

    @staticmethod
    def load(path: str | Path) -> "Manifest":
        """
        Load a manifest JSON file from disk.

        Parameters
        ----------
        path:
            Path to a JSON manifest (e.g. `KB/manifest.json`).
        """
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        chunks: list[ManifestChunk] = []
        for c in data.get("chunks", []):
            chunks.append(
                ManifestChunk(
                    id=str(c["id"]),
                    namespace=str(c.get("namespace") or ""),
                    path=str(c.get("path") or ""),
                    content_type=c.get("content_type"),
                    tags=c.get("tags"),
                    source=c.get("source"),
                    pinecone_metadata=c.get("pinecone_metadata"),
                )
            )

        return Manifest(
            kb_name=str(data.get("kb_name") or ""),
            kb_version=int(data.get("kb_version") or 1),
            vector_store=dict(data.get("vector_store") or {}),
            chunks=chunks,
        )

