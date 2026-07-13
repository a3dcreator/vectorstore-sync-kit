"""
MCP server entrypoint for vectorstore-sync-kit.

Transports:
- ``stdio`` — Cursor / Claude Desktop (default)
- ``streamable-http`` — ChatGPT connectors / ngrok (remote)

Install::

    pip install -e ".[mcp]"

Local (Cursor)::

    vectorstore-sync-mcp
    python -m vectorstore_sync_kit.mcp

HTTP for ChatGPT (then expose with ngrok)::

    python -m vectorstore_sync_kit.mcp --transport streamable-http --port 8765

Environment:
    OPENAI_API_KEY, PINECONE_API_KEY — required for ``query_vectors``
    VECTOR_SYNC_TARGETS_PATH — path to targets.yaml allowlist
    VECTOR_SYNC_READ_ONLY — defaults true; write tools are not registered yet
    VECTOR_SYNC_ENV — environment label in status
    VECTOR_SYNC_MCP_HOST / VECTOR_SYNC_MCP_PORT — HTTP bind defaults
    VECTOR_SYNC_MCP_TOKEN — bearer token required for HTTP unless insecure override
    VECTOR_SYNC_MCP_PUBLIC_URL — public base URL (ngrok) used in auth metadata
    VECTOR_SYNC_MCP_ALLOW_INSECURE — ``true`` to allow HTTP without a bearer token
"""

from __future__ import annotations

import argparse
import os
import secrets
from typing import Any, Literal

from .tools import (
    tool_list_vector_targets,
    tool_prepare_markdown_document,
    tool_preview_manifest_sync,
    tool_preview_runtime_chunks,
    tool_query_vectors,
    tool_vector_sync_status,
)

TransportName = Literal["stdio", "sse", "streamable-http"]


class StaticBearerTokenVerifier:
    """
    Verify a single shared bearer token (ChatGPT connector / ngrok).

    Example:
        >>> v = StaticBearerTokenVerifier("secret")
        >>> import asyncio
        >>> asyncio.run(v.verify_token("secret")) is not None
        True
    """

    def __init__(self, expected_token: str) -> None:
        self._expected = expected_token

    async def verify_token(self, token: str):
        """Return an AccessToken when ``token`` matches the configured secret."""
        from mcp.server.auth.provider import AccessToken

        provided = (token or "").strip()
        if not provided or not secrets.compare_digest(provided, self._expected):
            return None
        return AccessToken(
            token=provided,
            client_id="vectorstore-sync-client",
            scopes=["mcp"],
        )


def build_mcp(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    auth_token: str | None = None,
    public_url: str | None = None,
):
    """
    Construct a FastMCP server with Phase 1 read-only tools.

    Args:
        host: Bind host for HTTP transports.
        port: Bind port for HTTP transports.
        auth_token: Optional shared bearer token (recommended for remote HTTP).
        public_url: Public base URL (e.g. ngrok ``https://….ngrok.app``) for auth metadata.

    Raises:
        ImportError: If the ``mcp`` package is not installed (``pip install -e ".[mcp]"``).
        ValueError: If ``auth_token`` is set without a usable public/base URL for AuthSettings.
    """
    try:
        from mcp.server.fastmcp import FastMCP
        from mcp.types import ToolAnnotations
    except ImportError as exc:
        raise ImportError(
            'MCP extra required: pip install -e ".[mcp]" '
            "(needs the official `mcp` Python package)."
        ) from exc

    auth = None
    token_verifier = None
    if auth_token:
        from mcp.server.auth.settings import AuthSettings

        base = (public_url or f"http://{host}:{port}").rstrip("/")
        auth = AuthSettings(
            issuer_url=base,
            resource_server_url=f"{base}/mcp",
            required_scopes=["mcp"],
        )
        token_verifier = StaticBearerTokenVerifier(auth_token)

    read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)

    mcp = FastMCP(
        "vectorstore-sync",
        instructions=(
            "Read-only Vector Sync MCP for vectorstore-sync-kit. "
            "Use list_vector_targets and preview_* before any future write tools. "
            "Pinecone destinations must use allowlisted aliases from targets.yaml. "
            "Never pass API keys as tool arguments. "
            "Prefer target_alias=flexai (or configured aliases) with an explicit namespace."
        ),
        host=host,
        port=port,
        streamable_http_path="/mcp",
        auth=auth,
        token_verifier=token_verifier,
    )

    @mcp.tool(annotations=read_only)
    def vector_sync_status() -> dict[str, Any]:
        """Return kit/MCP status without secrets (keys present yes/no, aliases, read-only)."""
        return tool_vector_sync_status()

    @mcp.tool(annotations=read_only)
    def list_vector_targets(project: str | None = None) -> dict[str, Any]:
        """List allowlisted Pinecone index aliases and permitted namespaces."""
        return tool_list_vector_targets(project=project)

    @mcp.tool(annotations=read_only)
    def prepare_markdown_document(
        title: str,
        content: str,
        source: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Normalize markdown in memory. Does not chunk, embed, or upsert."""
        return tool_prepare_markdown_document(
            title=title,
            content=content,
            source=source,
            metadata=metadata,
        )

    @mcp.tool(annotations=read_only)
    def preview_manifest_sync(
        manifest_path: str,
        namespace: str | None = None,
        root_dir: str | None = None,
        target_alias: str | None = None,
    ) -> dict[str, Any]:
        """Dry-run a KB manifest.json sync plan (no embed/upsert)."""
        return tool_preview_manifest_sync(
            manifest_path=manifest_path,
            namespace=namespace,
            root_dir=root_dir,
            target_alias=target_alias,
        )

    @mcp.tool(annotations=read_only)
    def preview_runtime_chunks(
        chunks: list[dict[str, Any]],
        namespace: str,
        target_alias: str | None = None,
        document_label: str = "runtime",
        embedding_model: str | None = None,
    ) -> dict[str, Any]:
        """
        Dry-run a runtime upsert plan.

        Each chunk needs vector_id and text; optional metadata dict.
        """
        return tool_preview_runtime_chunks(
            chunks=chunks,
            namespace=namespace,
            target_alias=target_alias,
            document_label=document_label,
            embedding_model=embedding_model,
        )

    @mcp.tool(annotations=read_only)
    def query_vectors(
        query: str,
        namespace: str,
        target_alias: str | None = None,
        index_name: str | None = None,
        embedding_model: str | None = None,
        top_k: int = 8,
        filters: dict[str, Any] | None = None,
        include_content: bool = True,
    ) -> dict[str, Any]:
        """Query Pinecone via an allowlisted target alias (preferred) or index_name."""
        return tool_query_vectors(
            query=query,
            namespace=namespace,
            target_alias=target_alias,
            index_name=index_name,
            embedding_model=embedding_model,
            top_k=top_k,
            filters=filters,
            include_content=include_content,
        )

    return mcp


def _env_bool(name: str, default: bool = False) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for transport selection."""
    p = argparse.ArgumentParser(prog="vectorstore-sync-mcp")
    p.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default=(os.environ.get("VECTOR_SYNC_MCP_TRANSPORT") or "stdio").strip(),
        help="MCP transport (default: stdio; use streamable-http for ChatGPT)",
    )
    p.add_argument(
        "--host",
        default=(os.environ.get("VECTOR_SYNC_MCP_HOST") or "127.0.0.1").strip(),
        help="HTTP bind host (default 127.0.0.1; use 0.0.0.0 behind ngrok if needed)",
    )
    p.add_argument(
        "--port",
        type=int,
        default=int((os.environ.get("VECTOR_SYNC_MCP_PORT") or "8765").strip()),
        help="HTTP bind port (default 8765)",
    )
    p.add_argument(
        "--public-url",
        default=(os.environ.get("VECTOR_SYNC_MCP_PUBLIC_URL") or "").strip() or None,
        help="Public HTTPS base URL (ngrok) for auth metadata",
    )
    p.add_argument(
        "--token",
        default=(os.environ.get("VECTOR_SYNC_MCP_TOKEN") or "").strip() or None,
        help="Shared bearer token (or set VECTOR_SYNC_MCP_TOKEN)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Run the MCP server.

    Defaults to stdio. For ChatGPT, use ``--transport streamable-http`` and tunnel
    with ngrok; set ``VECTOR_SYNC_MCP_TOKEN`` and pass it as the connector bearer token.
    """
    args = parse_args(argv)
    transport: TransportName = args.transport  # type: ignore[assignment]

    auth_token = args.token
    if transport != "stdio":
        allow_insecure = _env_bool("VECTOR_SYNC_MCP_ALLOW_INSECURE", False)
        if not auth_token and not allow_insecure:
            raise SystemExit(
                "HTTP/SSE transport requires VECTOR_SYNC_MCP_TOKEN (or --token). "
                "Set VECTOR_SYNC_MCP_ALLOW_INSECURE=true only for local experiments."
            )
        if not auth_token and allow_insecure:
            print(
                "WARNING: starting remote MCP without bearer auth "
                "(VECTOR_SYNC_MCP_ALLOW_INSECURE=true)",
                flush=True,
            )

    # For tunnels, bind all interfaces when host left at default localhost is awkward;
    # keep explicit host from CLI/env. Recommend 127.0.0.1 + ngrok http 8765.
    server = build_mcp(
        host=args.host,
        port=args.port,
        auth_token=auth_token,
        public_url=args.public_url,
    )

    if transport == "stdio":
        server.run(transport="stdio")
        return

    print(
        f"Starting vectorstore-sync MCP on http://{args.host}:{args.port}/mcp "
        f"(transport={transport}, auth={'on' if auth_token else 'off'})",
        flush=True,
    )
    server.run(transport=transport)


if __name__ == "__main__":
    main()
