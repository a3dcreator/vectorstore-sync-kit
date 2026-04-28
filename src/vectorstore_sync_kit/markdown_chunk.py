"""
Markdown chunk loading and frontmatter handling.

The CNC repo stores chunks as Markdown files with optional YAML frontmatter:

---
key: value
tags:
  - foo
---
<markdown body>

This module provides a tiny loader that:
- Splits YAML frontmatter (if present)
- Returns frontmatter dict + markdown body
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class MarkdownChunk:
    """A Markdown document with optional YAML frontmatter."""

    path: Path
    frontmatter: dict[str, Any]
    body: str


def load_markdown_chunk(path: str | Path) -> MarkdownChunk:
    """
    Load a Markdown chunk file from disk.

    Parameters
    ----------
    path:
        Path to a `.md` file that may contain YAML frontmatter.

    Returns
    -------
    MarkdownChunk:
        Includes `frontmatter` (dict, possibly empty) and `body` (markdown without frontmatter).
    """
    p = Path(path)
    raw = p.read_text(encoding="utf-8")

    # Frontmatter is optional; we only parse if the file begins with '---'.
    if not raw.startswith("---"):
        return MarkdownChunk(path=p, frontmatter={}, body=raw.strip() + "\n")

    lines = raw.splitlines()
    if len(lines) < 3:
        return MarkdownChunk(path=p, frontmatter={}, body=raw.strip() + "\n")

    # Find second '---' line.
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break

    if end_idx is None:
        return MarkdownChunk(path=p, frontmatter={}, body=raw.strip() + "\n")

    fm_text = "\n".join(lines[1:end_idx]).strip()
    body_text = "\n".join(lines[end_idx + 1 :]).strip() + "\n"
    frontmatter = yaml.safe_load(fm_text) if fm_text else {}
    if frontmatter is None:
        frontmatter = {}

    if not isinstance(frontmatter, dict):
        # Keep it predictable for callers.
        frontmatter = {"_frontmatter": frontmatter}

    return MarkdownChunk(path=p, frontmatter=frontmatter, body=body_text)

