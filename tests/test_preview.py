"""Tests for dry-run preview helpers."""

import json

from vectorstore_sync_kit.preview import preview_manifest_sync, preview_runtime_chunks


def test_preview_manifest_sync_example_kb():
    plan = preview_manifest_sync(
        manifest_path="examples/example_kb/KB/manifest.json",
        root_dir="examples/example_kb",
    )
    assert plan.plan_type == "manifest_sync"
    assert plan.chunk_count == 2
    assert plan.namespace == "products"
    assert plan.payload_hash.startswith("sha256:")
    ids = {c.chunk_id for c in plan.chunks}
    assert "product_candleHolder_long_parametric_odd" in ids


def test_preview_runtime_chunks_hashes_and_skips_empty():
    plan = preview_runtime_chunks(
        chunks=[
            {"vector_id": "a", "text": "hello world", "metadata": {"k": 1}},
            {"vector_id": "b", "text": "   "},
            {"vector_id": "a", "text": "duplicate id body"},
        ],
        namespace="directorpro",
    )
    assert plan.chunk_count == 2
    assert plan.skipped_empty == 1
    assert any("Duplicate" in w for w in plan.warnings)
    assert plan.to_dict()["chunks"][0]["metadata"]["chunk_id"] == "a"


def test_preview_manifest_missing_file_warns(tmp_path):
    manifest = {
        "kb_name": "tmp",
        "kb_version": 1,
        "vector_store": {"default_namespace": "ns", "recommended_embedding_model": "text-embedding-3-small"},
        "chunks": [
            {"id": "missing", "namespace": "ns", "path": "nope.md"},
        ],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    plan = preview_manifest_sync(manifest_path=path, root_dir=tmp_path)
    assert plan.chunk_count == 0
    assert any("missing" in w.lower() for w in plan.warnings)
