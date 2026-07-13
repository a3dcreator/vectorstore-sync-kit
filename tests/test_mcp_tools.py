"""Tests for read-only MCP tool functions (no MCP transport required)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml

from vectorstore_sync_kit.mcp.tools import (
    tool_list_vector_targets,
    tool_prepare_markdown_document,
    tool_preview_manifest_sync,
    tool_preview_runtime_chunks,
    tool_query_vectors,
    tool_vector_sync_status,
)
from vectorstore_sync_kit.query import QueryMatch, QueryResult
from vectorstore_sync_kit.targets import load_targets_config


def _cfg(tmp_path: Path):
    path = tmp_path / "targets.yaml"
    path.write_text(
        yaml.dump(
            {
                "environment": "test",
                "read_only": True,
                "targets": {
                    "example_kb": {
                        "index_name": "idx-1",
                        "allowed_namespaces": ["products"],
                        "embedding_model": "text-embedding-3-small",
                        "permissions": {"read": True, "write": False},
                        "description": "demo",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return load_targets_config(path)


def test_status_and_list_targets(tmp_path):
    cfg = _cfg(tmp_path)
    status = tool_vector_sync_status(config=cfg)
    assert status["success"] is True
    assert status["read_only"] is True
    assert status["write_tools_enabled"] is False
    assert "OPENAI_API_KEY" not in str(status)

    listed = tool_list_vector_targets(config=cfg)
    assert listed["success"] is True
    assert listed["targets"][0]["alias"] == "example_kb"


def test_prepare_markdown_document():
    out = tool_prepare_markdown_document(
        title="Tool Change",
        content="# Hello\r\n\r\nBody  \n",
        metadata={"machine": "CM-1"},
    )
    assert out["success"] is True
    assert out["document_id"].startswith("doc_")
    assert out["content"].endswith("\n")
    assert "\r" not in out["content"]


def test_preview_manifest_via_tool(tmp_path):
    cfg = _cfg(tmp_path)
    out = tool_preview_manifest_sync(
        manifest_path="examples/example_kb/KB/manifest.json",
        root_dir="examples/example_kb",
        target_alias="example_kb",
        namespace="products",
        config=cfg,
    )
    assert out["success"] is True
    assert out["plan"]["chunk_count"] == 2


def test_preview_runtime_rejects_bad_namespace(tmp_path):
    cfg = _cfg(tmp_path)
    out = tool_preview_runtime_chunks(
        chunks=[{"vector_id": "x", "text": "hi"}],
        namespace="nope",
        target_alias="example_kb",
        config=cfg,
    )
    assert out["success"] is False
    assert out["error"]["code"] == "NAMESPACE_NOT_ALLOWED"


def test_query_vectors_uses_allowlist(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "oa")
    monkeypatch.setenv("PINECONE_API_KEY", "pc")

    fake = QueryResult(
        namespace="products",
        index_name="idx-1",
        embedding_model="text-embedding-3-small",
        matches=[
            QueryMatch(
                id="c1",
                score=0.9,
                metadata={"chunk_id": "c1", "text": "hello", "product": "x"},
            )
        ],
    )
    with patch("vectorstore_sync_kit.mcp.tools.query_namespace", return_value=fake) as qn:
        out = tool_query_vectors(
            query="candle holes",
            namespace="products",
            target_alias="example_kb",
            config=cfg,
        )

    assert out["success"] is True
    assert out["matches"][0]["content"] == "hello"
    assert "text" not in out["matches"][0]["metadata"]
    qn.assert_called_once()
    assert qn.call_args.kwargs["pinecone_index"] == "idx-1"
