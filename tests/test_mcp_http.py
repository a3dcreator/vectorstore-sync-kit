"""Tests for MCP CLI / bearer verifier helpers."""

import asyncio

import pytest

from vectorstore_sync_kit.mcp.server import StaticBearerTokenVerifier, parse_args


def test_parse_args_http_defaults():
    args = parse_args(["--transport", "streamable-http", "--port", "9001"])
    assert args.transport == "streamable-http"
    assert args.port == 9001


def test_static_bearer_accepts_matching_token():
    v = StaticBearerTokenVerifier("s3cret")
    ok = asyncio.run(v.verify_token("s3cret"))
    bad = asyncio.run(v.verify_token("nope"))
    assert ok is not None
    assert ok.client_id == "vectorstore-sync-client"
    assert bad is None


def test_main_http_requires_token(monkeypatch):
    from vectorstore_sync_kit.mcp import server as server_mod

    monkeypatch.delenv("VECTOR_SYNC_MCP_TOKEN", raising=False)
    monkeypatch.delenv("VECTOR_SYNC_MCP_ALLOW_INSECURE", raising=False)
    with pytest.raises(SystemExit, match="VECTOR_SYNC_MCP_TOKEN"):
        server_mod.main(["--transport", "streamable-http", "--port", "8765"])
