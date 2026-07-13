"""
Launch the MCP server with local ``.env`` loaded.

Keeps secrets out of ``mcp.json``.

Cursor / Claude Desktop (stdio)::

    python scripts/run_mcp.py

ChatGPT (HTTP, then ngrok)::

    python scripts/run_mcp.py --transport streamable-http --port 8765
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines into os.environ without overriding existing values."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def main(argv: list[str] | None = None) -> None:
    """Load repo ``.env`` / targets path, then run the MCP server."""
    root = Path(__file__).resolve().parents[1]
    _load_dotenv(root / ".env")

    targets = root / "config" / "targets.yaml"
    if not targets.is_file():
        targets = root / "config" / "targets.example.yaml"
    os.environ.setdefault("VECTOR_SYNC_TARGETS_PATH", str(targets))
    os.environ.setdefault("VECTOR_SYNC_ENV", "development")

    src = root / "src"
    if src.is_dir() and str(src) not in sys.path:
        sys.path.insert(0, str(src))

    from vectorstore_sync_kit.mcp.server import main as mcp_main

    mcp_main(argv if argv is not None else sys.argv[1:])


if __name__ == "__main__":
    main()
