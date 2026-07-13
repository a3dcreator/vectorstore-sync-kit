"""
Read-only MCP tool implementations for vectorstore-sync-kit.

Write tools (upsert/delete) are intentionally omitted until an approval-token
layer exists. This module stays free of MCP transport details so it is easy to
unit-test.
"""

from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
from typing import Any

from vectorstore_sync_kit.preview import (
    normalize_markdown_text,
    preview_manifest_sync,
    preview_runtime_chunks,
)
from vectorstore_sync_kit.query import query_namespace
from vectorstore_sync_kit.targets import (
    TargetsConfig,
    load_targets_config,
    target_to_public_dict,
)

from .errors import mcp_error, mcp_ok


def _kit_version() -> str:
    try:
        return importlib.metadata.version("vectorstore-sync-kit")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0-dev"


def _env_configured(name: str) -> bool:
    return bool((os.environ.get(name) or "").strip())


def tool_vector_sync_status(config: TargetsConfig | None = None) -> dict[str, Any]:
    """
    Return configuration/health without exposing secrets.

    Does not perform live network probes by default (keeps status cheap and safe).
    """
    cfg = config if config is not None else load_targets_config()
    return mcp_ok(
        {
            "server": "vectorstore-sync-mcp",
            "server_version": _kit_version(),
            "kit_version": _kit_version(),
            "environment": cfg.environment,
            "read_only": cfg.read_only,
            "mode": "read_only" if cfg.read_only else "read_write",
            "targets_config_path": cfg.source_path,
            "target_count": len(cfg.targets),
            "available_aliases": sorted(cfg.targets),
            "embedding_provider_configured": _env_configured("OPENAI_API_KEY"),
            "pinecone_configured": _env_configured("PINECONE_API_KEY"),
            "default_index_env_set": _env_configured("PINECONE_INDEX"),
            "supported_plan_types": ["manifest_sync", "runtime_upsert"],
            "write_tools_enabled": False,
            "notes": [
                "Phase 1 is read-only: status, targets, preview, and query only.",
                "Upsert/delete require a future approval-token phase.",
            ],
        }
    )


def tool_list_vector_targets(
    *,
    project: str | None = None,
    config: TargetsConfig | None = None,
) -> dict[str, Any]:
    """
    List allowlisted Pinecone destinations.

    ``project`` optionally filters aliases that contain the substring (case-insensitive).
    """
    cfg = config if config is not None else load_targets_config()
    targets = cfg.list_targets()
    if project:
        needle = project.strip().lower()
        targets = [
            t
            for t in targets
            if needle in t.alias.lower()
            or needle in t.description.lower()
            or needle in t.index_name.lower()
        ]
    return mcp_ok(
        {
            "environment": cfg.environment,
            "read_only": cfg.read_only,
            "targets": [target_to_public_dict(t) for t in targets],
        }
    )


def tool_prepare_markdown_document(
    *,
    title: str,
    content: str,
    source: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Normalize in-memory markdown for later preview/runtime upsert.

    Does not chunk, embed, or write. Returns a deterministic document id from
    title + content hash.
    """
    title_clean = (title or "").strip()
    if not title_clean:
        return mcp_error("INVALID_MARKDOWN", "title is required")
    if not (content or "").strip():
        return mcp_error("INVALID_MARKDOWN", "content is empty")

    normalized = normalize_markdown_text(content)
    from vectorstore_sync_kit.preview import content_sha256

    body_hash = content_sha256(normalized)
    doc_id = content_sha256(f"{title_clean}\n{body_hash}").removeprefix("sha256:")[:24]
    return mcp_ok(
        {
            "document_id": f"doc_{doc_id}",
            "title": title_clean,
            "content": normalized,
            "char_count": len(normalized),
            "approx_tokens": max(1, (len(normalized) + 3) // 4),
            "source": source or {},
            "metadata": metadata or {},
            "content_hash": body_hash,
        }
    )


def tool_preview_manifest_sync(
    *,
    manifest_path: str,
    namespace: str | None = None,
    root_dir: str | None = None,
    target_alias: str | None = None,
    config: TargetsConfig | None = None,
) -> dict[str, Any]:
    """
    Dry-run a ``KB/manifest.json`` sync plan (no embed/upsert).

    If ``target_alias`` is set, embedding model and namespace must match the allowlist.
    """
    cfg = config if config is not None else load_targets_config()
    path = Path(manifest_path)
    if not path.is_file():
        return mcp_error(
            "DOCUMENT_NOT_FOUND",
            f"Manifest not found: {manifest_path}",
            details={"manifest_path": manifest_path},
        )

    model_override: str | None = None
    if target_alias:
        try:
            target = cfg.get(target_alias)
        except KeyError as exc:
            return mcp_error("TARGET_NOT_ALLOWED", str(exc), details={"alias": target_alias})
        model_override = target.embedding_model
        if namespace:
            try:
                cfg.require_namespace(target_alias, namespace)
            except ValueError as exc:
                return mcp_error(
                    "NAMESPACE_NOT_ALLOWED",
                    str(exc),
                    details={"alias": target_alias, "namespace": namespace},
                )

    plan = preview_manifest_sync(
        manifest_path=path,
        namespace=namespace,
        embedding_model=model_override,
        root_dir=root_dir,
    )
    payload = plan.to_dict()
    payload["target_alias"] = target_alias
    return mcp_ok({"plan": payload})


def tool_preview_runtime_chunks(
    *,
    chunks: list[dict[str, Any]],
    namespace: str,
    target_alias: str | None = None,
    document_label: str = "runtime",
    embedding_model: str | None = None,
    config: TargetsConfig | None = None,
) -> dict[str, Any]:
    """Dry-run a runtime upsert plan (no embed/upsert)."""
    cfg = config if config is not None else load_targets_config()
    model = embedding_model or "text-embedding-3-small"

    if target_alias:
        try:
            target = cfg.require_namespace(target_alias, namespace)
        except KeyError as exc:
            return mcp_error("TARGET_NOT_ALLOWED", str(exc), details={"alias": target_alias})
        except ValueError as exc:
            return mcp_error(
                "NAMESPACE_NOT_ALLOWED",
                str(exc),
                details={"alias": target_alias, "namespace": namespace},
            )
        model = target.embedding_model

    plan = preview_runtime_chunks(
        chunks=chunks,
        namespace=namespace,
        embedding_model=model,
        document_label=document_label,
    )
    payload = plan.to_dict()
    payload["target_alias"] = target_alias
    return mcp_ok({"plan": payload})


def tool_query_vectors(
    *,
    query: str,
    namespace: str,
    target_alias: str | None = None,
    index_name: str | None = None,
    embedding_model: str | None = None,
    top_k: int = 8,
    filters: dict[str, Any] | None = None,
    include_content: bool = True,
    config: TargetsConfig | None = None,
) -> dict[str, Any]:
    """
    Query an allowlisted (or env-default) Pinecone namespace.

    Prefer ``target_alias`` so index/model/namespace come from the allowlist.
    """
    cfg = config if config is not None else load_targets_config()
    q = (query or "").strip()
    if not q:
        return mcp_error("INVALID_MARKDOWN", "query is empty")

    resolved_index = (index_name or "").strip()
    resolved_model = (embedding_model or "text-embedding-3-small").strip()
    alias = (target_alias or "").strip() or None

    if alias:
        try:
            target = cfg.require_namespace(alias, namespace)
        except KeyError as exc:
            return mcp_error("TARGET_NOT_ALLOWED", str(exc), details={"alias": alias})
        except ValueError as exc:
            return mcp_error(
                "NAMESPACE_NOT_ALLOWED",
                str(exc),
                details={"alias": alias, "namespace": namespace},
            )
        if not target.permissions.read:
            return mcp_error(
                "TARGET_NOT_ALLOWED",
                f"Target {alias!r} does not permit read",
                details={"alias": alias},
            )
        resolved_index = target.index_name
        resolved_model = target.embedding_model
    else:
        if not resolved_index:
            resolved_index = (os.environ.get("PINECONE_INDEX") or "").strip()
        if not resolved_index:
            return mcp_error(
                "CONFIGURATION_ERROR",
                "Provide target_alias or index_name / PINECONE_INDEX",
            )

    openai_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    pinecone_key = (os.environ.get("PINECONE_API_KEY") or "").strip()
    if not openai_key or not pinecone_key:
        return mcp_error(
            "CONFIGURATION_ERROR",
            "OPENAI_API_KEY and PINECONE_API_KEY must be set to query",
            retryable=False,
        )

    result = query_namespace(
        question=q,
        openai_api_key=openai_key,
        pinecone_api_key=pinecone_key,
        pinecone_index=resolved_index,
        namespace=namespace,
        embedding_model=resolved_model,
        top_k=top_k,
        metadata_filter=filters,
    )

    matches: list[dict[str, Any]] = []
    for m in result.matches:
        meta = dict(m.metadata)
        content = None
        if include_content:
            content = meta.get("content_text") or meta.get("text") or meta.get("page_content")
        matches.append(
            {
                "id": m.id,
                "score": m.score,
                "chunk_id": meta.get("chunk_id") or m.id,
                "content": content if include_content else None,
                "metadata": {
                    k: v
                    for k, v in meta.items()
                    if k not in ("text", "page_content", "content_text")
                },
            }
        )

    return mcp_ok(
        {
            "target_alias": alias,
            "index_name": result.index_name,
            "namespace": result.namespace,
            "embedding_model": result.embedding_model,
            "top_k": top_k,
            "match_count": len(matches),
            "matches": matches,
        }
    )
