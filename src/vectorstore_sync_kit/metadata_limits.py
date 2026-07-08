"""
Keep Pinecone vector metadata within the per-vector byte limit.

Pinecone rejects any upsert whose metadata exceeds 40,960 bytes per vector with a
``[400] Metadata size ... exceeds the limit`` :class:`ApiError`. Because this kit mirrors
large chunk bodies into the ``text`` and ``page_content`` metadata keys, a single big chunk
(e.g. a generation-telemetry snapshot embedding a JSON payload) can blow past that limit and
fail the whole upsert.

This module truncates the large text-bearing keys just enough to fit under the limit while
leaving all scalar/filter metadata untouched, so filtering and semantic search keep working.
"""

from __future__ import annotations

import json
from typing import Any

PINECONE_METADATA_LIMIT_BYTES = 40_960
"""Pinecone's documented hard limit on metadata size per vector (bytes)."""

_DEFAULT_TEXT_KEYS = ("text", "page_content")
_DEFAULT_SAFETY_BYTES = 512


def _utf8_len(value: str) -> int:
    """Return the UTF-8 byte length of ``value``."""
    return len(value.encode("utf-8"))


def _json_utf8_len(obj: Any) -> int:
    """Return the UTF-8 byte length of ``obj`` serialized as compact JSON."""
    return _utf8_len(json.dumps(obj, ensure_ascii=False, default=str))


def _truncate_utf8(value: str, max_bytes: int) -> str:
    """
    Truncate ``value`` so its UTF-8 encoding is at most ``max_bytes`` bytes.

    Truncation happens on a valid UTF-8 boundary (partial multi-byte characters at the cut
    point are dropped), so the result is always valid text.
    """
    if max_bytes <= 0:
        return ""
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def fit_metadata_within_limit(
    metadata: dict[str, Any],
    *,
    text_keys: tuple[str, ...] = _DEFAULT_TEXT_KEYS,
    limit_bytes: int = PINECONE_METADATA_LIMIT_BYTES,
    safety_bytes: int = _DEFAULT_SAFETY_BYTES,
) -> dict[str, Any]:
    """
    Return a copy of ``metadata`` whose serialized size fits under Pinecone's metadata limit.

    Only the large, text-bearing keys in ``text_keys`` are shrunk; every other key (numeric ids,
    filter fields, tags, ...) is preserved verbatim so metadata filtering keeps working. When the
    text keys share the same value (the common ``text`` / ``page_content`` mirror), the available
    byte budget is split evenly between them.

    Args:
        metadata: The metadata dict destined for a single Pinecone vector.
        text_keys: Keys holding large free text that may be truncated to fit.
        limit_bytes: Pinecone's per-vector metadata limit in bytes.
        safety_bytes: Headroom subtracted from ``limit_bytes`` to absorb estimation error between
            this JSON size proxy and Pinecone's own accounting.

    Returns:
        A new dict, unchanged when already within budget, otherwise with the ``text_keys`` values
        truncated (UTF-8 safe). As a last resort the text keys are emptied.

    Example:
        >>> meta = {"story_id": 5, "text": "x" * 100_000, "page_content": "x" * 100_000}
        >>> fitted = fit_metadata_within_limit(meta)
        >>> fitted["story_id"]
        5
        >>> len(json.dumps(fitted).encode("utf-8")) <= PINECONE_METADATA_LIMIT_BYTES
        True
    """
    target = limit_bytes - safety_bytes
    if _json_utf8_len(metadata) <= target:
        return dict(metadata)

    present_text_keys = [k for k in text_keys if k in metadata]
    if not present_text_keys:
        # Nothing we are allowed to shrink; hand it back and let Pinecone report the error.
        return dict(metadata)

    base = {k: v for k, v in metadata.items() if k not in present_text_keys}
    base_bytes = _json_utf8_len(base)

    # Approximate the JSON overhead each text key adds beyond its value (quotes, colon, comma).
    key_overhead = sum(_utf8_len(k) + 6 for k in present_text_keys)
    available = target - base_bytes - key_overhead

    result = dict(metadata)
    if available <= 0:
        for k in present_text_keys:
            result[k] = ""
        return result

    per_key = available // len(present_text_keys)
    for k in present_text_keys:
        result[k] = _truncate_utf8(str(metadata[k]), per_key)
    return result
