# vectorstore-sync-kit

Reusable, project-agnostic tools for **indexing** and **querying** knowledge chunks in Pinecone using OpenAI embeddings.

This repo is meant to be the **central shared implementation** so you can reuse the same vector DB conventions across:
- CNC knowledgebases (like `KB/manifest.json` + Markdown chunks)
- Web stores (products, FAQs)
- Any agent project that needs vector search

## Install (editable)

```bash
cd C:\dev\vectorstore-sync-kit
pip install -e .
```

## CLI

Environment variables (same pattern used by other projects):
- `OPENAI_API_KEY`
- `PINECONE_API_KEY`
- `PINECONE_INDEX`

Sync a manifest into Pinecone:

```bash
vssync sync --manifest KB/manifest.json --delete-all
```

Query:

```bash
vssync query --namespace products --question "even number of candle holes spacing"
```

## Runtime upsert (no manifest)

For event-driven indexing (e.g. app telemetry), use incremental upsert:

```python
from vectorstore_sync_kit import RuntimeUpsertChunk, upsert_runtime_chunks

upsert_runtime_chunks(
    chunks=[
        RuntimeUpsertChunk(
            vector_id="stable-id-1",
            text="… body to embed …",
            metadata={"story_id": 1, "user_id": 2, "product": "directorpro"},
        )
    ],
    openai_api_key="…",
    pinecone_api_key="…",
    pinecone_index="…",
    namespace="directorpro",
)
```

`query_namespace` supports optional `metadata_filter` (Pinecone filter dict) for scoped search.

## MCP server (Phase 1 — read-only)

Expose status, target allowlist, dry-run previews, and query over MCP:

```powershell
pip install -e ".[mcp]"
Copy-Item config\targets.example.yaml config\targets.yaml

# Cursor / local (stdio)
vectorstore-sync-mcp

# ChatGPT (HTTP) — then: ngrok http 8765
# Requires VECTOR_SYNC_MCP_TOKEN in .env
python scripts\run_mcp.py --transport streamable-http --port 8765
```

See [docs/MCP_SETUP.md](docs/MCP_SETUP.md) for Cursor and ChatGPT connector steps. Write tools (upsert/delete) are not registered yet.

## Manifest conventions

The embedding input is the **chunk Markdown body** (frontmatter is metadata).

The upserted metadata always includes:
- `text` and `page_content` (so downstream agents can display context easily)
- `chunk_id` (stable ID from manifest)

