"""Smoke-test Phase 1 MCP tools with local .env (no Cursor transport)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Load .env like the launcher
for raw in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if not line or line.startswith("#") or "=" not in line:
        continue
    k, v = line.split("=", 1)
    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

os.environ["VECTOR_SYNC_TARGETS_PATH"] = str(ROOT / "config" / "targets.yaml")

from vectorstore_sync_kit.mcp.tools import (
    tool_list_vector_targets,
    tool_prepare_markdown_document,
    tool_preview_manifest_sync,
    tool_query_vectors,
    tool_vector_sync_status,
)


def show(label: str, payload: dict) -> None:
    print(f"\n=== {label} ===")
    print(json.dumps(payload, indent=2)[:2000])


def main() -> int:
    show("status", tool_vector_sync_status())
    show("targets", tool_list_vector_targets())
    show(
        "prepare",
        tool_prepare_markdown_document(
            title="Smoke test",
            content="# Hello\n\nThis is a smoke test.\n",
        ),
    )
    show(
        "preview_manifest",
        tool_preview_manifest_sync(
            manifest_path=str(ROOT / "examples/example_kb/KB/manifest.json"),
            root_dir=str(ROOT / "examples/example_kb"),
            target_alias="example_kb",
            namespace="products",
        ),
    )
    show(
        "query_products",
        tool_query_vectors(
            query="candle holder hole spacing",
            namespace="products",
            target_alias="flexai",
            top_k=3,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
