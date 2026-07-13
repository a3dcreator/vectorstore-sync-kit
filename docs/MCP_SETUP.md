# MCP setup

Expose vectorstore-sync-kit over MCP:

- **stdio** — Cursor / Claude Desktop (local)
- **streamable-http** — ChatGPT connectors (remote, via ngrok or a host)

## Install

```powershell
cd C:\dev\vectorstore-sync-kit
pip install -e ".[mcp,dev]"
```

Local secrets (gitignored):

```powershell
# .env should include:
# OPENAI_API_KEY, PINECONE_API_KEY, PINECONE_INDEX
# VECTOR_SYNC_MCP_TOKEN=<long random secret>   # required for HTTP
Copy-Item config\targets.example.yaml config\targets.yaml
```

Generate a token if needed:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
# paste into .env as VECTOR_SYNC_MCP_TOKEN=...
```

## Cursor (stdio)

Project: `.cursor/mcp.json` · User: `%USERPROFILE%\.cursor\mcp.json`

```json
{
  "mcpServers": {
    "vectorstore-sync": {
      "command": "C:\\Python314\\python.exe",
      "args": ["C:\\dev\\vectorstore-sync-kit\\scripts\\run_mcp.py"]
    }
  }
}
```

Smoke test:

```powershell
python scripts\smoke_mcp_tools.py
```

## ChatGPT (streamable HTTP + ngrok)

ChatGPT **cannot** launch local stdio processes. It needs a public HTTPS MCP URL.

### 1) Start the HTTP server

```powershell
cd C:\dev\vectorstore-sync-kit
python scripts\run_mcp.py --transport streamable-http --host 127.0.0.1 --port 8765
```

Requires `VECTOR_SYNC_MCP_TOKEN` in `.env` (or `--token ...`).  
To skip auth for a local experiment only: `$env:VECTOR_SYNC_MCP_ALLOW_INSECURE="true"` (not for ChatGPT).

### 2) Tunnel with ngrok

Install [ngrok](https://ngrok.com/), then:

```powershell
ngrok http 8765
```

Copy the HTTPS URL, e.g. `https://abc123.ngrok-free.app`.

Optional: put it in `.env` so auth metadata matches:

```text
VECTOR_SYNC_MCP_PUBLIC_URL=https://abc123.ngrok-free.app
```

Restart the Python server after setting that.

MCP endpoint ChatGPT should use:

```text
https://abc123.ngrok-free.app/mcp/
```

(Trailing slash is fine; path is `/mcp`.)

### 3) Add connector in ChatGPT

1. ChatGPT → **Settings → Connectors → Advanced → Developer Mode** (on)
2. **Create** connector:
   - **Name:** `vectorstore-sync`
   - **Server URL:** `https://YOUR-NGROK-HOST/mcp/`
   - **Auth:** bearer / API key — paste the same value as `VECTOR_SYNC_MCP_TOKEN`
   - Check that you trust the provider
3. **Create**

Plans: Developer Mode is typically Plus/Pro/Team/Enterprise/Edu (availability varies).

### 4) Use it in a chat

1. New chat
2. **+ → More → Developer Mode**
3. Enable the `vectorstore-sync` connector for that chat
4. Try: “Call vector_sync_status” or “Query products for candle holders using query_vectors with target_alias flexai”

### Deep Research note

Without Developer Mode, ChatGPT expects `search` + `fetch` tools. This Phase 1 server is aimed at **Chat + Developer Mode** (full tool list). Dedicated Deep Research `search`/`fetch` wrappers can be added later.

## Environment

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Embeddings (`query_vectors`) |
| `PINECONE_API_KEY` | Pinecone |
| `PINECONE_INDEX` | Fallback index if no `target_alias` |
| `VECTOR_SYNC_TARGETS_PATH` | Allowlist YAML (launcher sets this) |
| `VECTOR_SYNC_MCP_TOKEN` | Bearer token for HTTP (required) |
| `VECTOR_SYNC_MCP_PUBLIC_URL` | Public HTTPS base (ngrok) for auth metadata |
| `VECTOR_SYNC_MCP_HOST` / `PORT` | HTTP bind defaults |
| `VECTOR_SYNC_MCP_TRANSPORT` | Default transport if no CLI flag |
| `VECTOR_SYNC_MCP_ALLOW_INSECURE` | Allow HTTP without token (local only) |
| `VECTOR_SYNC_READ_ONLY` | Label / future write gate |
| `VECTOR_SYNC_ENV` | Status environment label |

## Tools (Phase 1)

| Tool | Writes? | Notes |
|------|---------|--------|
| `vector_sync_status` | No | Config / health, no secrets |
| `list_vector_targets` | No | Allowlisted aliases |
| `prepare_markdown_document` | No | Normalize markdown in memory |
| `preview_manifest_sync` | No | Dry-run manifest plan |
| `preview_runtime_chunks` | No | Dry-run runtime upsert plan |
| `query_vectors` | No | Query via allowlisted alias |

Upsert / delete come later with approval tokens.
