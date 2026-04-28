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

## Manifest conventions

The embedding input is the **chunk Markdown body** (frontmatter is metadata).

The upserted metadata always includes:
- `text` and `page_content` (so downstream agents can display context easily)
- `chunk_id` (stable ID from manifest)

