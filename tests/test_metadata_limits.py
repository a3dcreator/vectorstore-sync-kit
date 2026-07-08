"""Tests for Pinecone metadata size fitting."""

import json

from vectorstore_sync_kit.metadata_limits import (
    PINECONE_METADATA_LIMIT_BYTES,
    fit_metadata_within_limit,
)


def _json_bytes(obj) -> int:
    return len(json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"))


def test_small_metadata_is_returned_unchanged():
    meta = {"story_id": 1, "user_id": 2, "text": "hello", "page_content": "hello"}
    out = fit_metadata_within_limit(meta)
    assert out == meta


def test_oversized_text_is_truncated_under_limit():
    big = "x" * 100_000
    meta = {
        "story_id": 5,
        "user_id": 9,
        "generation_kind": "clip",
        "text": big,
        "page_content": big,
        "chunk_id": "dp-1",
    }
    out = fit_metadata_within_limit(meta)

    assert _json_bytes(out) <= PINECONE_METADATA_LIMIT_BYTES
    # Scalar / filter fields are preserved verbatim.
    assert out["story_id"] == 5
    assert out["user_id"] == 9
    assert out["generation_kind"] == "clip"
    assert out["chunk_id"] == "dp-1"
    # Text was shrunk but not emptied.
    assert 0 < len(out["text"]) < len(big)
    assert 0 < len(out["page_content"]) < len(big)


def test_multibyte_truncation_stays_valid_utf8():
    big = "\u00e9" * 50_000  # 2 bytes each in UTF-8
    meta = {"story_id": 1, "text": big, "page_content": big}
    out = fit_metadata_within_limit(meta)

    # Must be decodable (no partial multi-byte char) and within the limit.
    assert out["text"] == out["text"].encode("utf-8").decode("utf-8")
    assert _json_bytes(out) <= PINECONE_METADATA_LIMIT_BYTES


def test_no_text_keys_returns_copy_untouched():
    meta = {"story_id": 1, "user_id": 2}
    out = fit_metadata_within_limit(meta)
    assert out == meta
    assert out is not meta
