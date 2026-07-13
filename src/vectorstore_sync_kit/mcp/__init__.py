"""
MCP package for vectorstore-sync-kit (Phase 1: read-only tools).
"""

from __future__ import annotations

__all__ = ["main"]


def main() -> None:
    """CLI entry: ``vectorstore-sync-mcp`` / ``python -m vectorstore_sync_kit.mcp``."""
    from .server import main as server_main

    server_main()
