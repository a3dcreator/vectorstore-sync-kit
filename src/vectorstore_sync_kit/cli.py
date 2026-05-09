"""
CLI for vectorstore-sync-kit.

This is intentionally minimal so it can be used in any project without Django.

Examples
--------
Sync a manifest into Pinecone (delete existing first):

  vssync sync --manifest KB/manifest.json --delete-all

Query a namespace:

  vssync query --namespace products --question "even number of candle holes spacing"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .sync import sync_manifest
from .query import query_namespace


def _env(name: str, default: str | None = None) -> str:
    v = os.getenv(name)
    if v is None or v == "":
        if default is None:
            raise ValueError(f"Missing required environment variable: {name}")
        return default
    return v


def main(argv: list[str] | None = None) -> int:
    """Entry point for the `vssync` command."""
    p = argparse.ArgumentParser(prog="vssync")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_sync = sub.add_parser("sync", help="Sync a manifest into Pinecone")
    sp_sync.add_argument("--manifest", required=True, help="Path to manifest JSON (e.g. KB/manifest.json)")
    sp_sync.add_argument("--namespace", default=None, help="Namespace override (default: manifest)")
    sp_sync.add_argument("--index", default=None, help="Pinecone index name (default: env PINECONE_INDEX)")
    sp_sync.add_argument("--model", default=None, help="Embedding model override")
    sp_sync.add_argument("--batch-size", type=int, default=100, help="Upsert batch size")
    sp_sync.add_argument("--delete-all", action="store_true", help="Delete all vectors in namespace before syncing")
    sp_sync.add_argument("--root-dir", default=None, help="Base dir for relative chunk paths")

    sp_query = sub.add_parser("query", help="Query a Pinecone namespace")
    sp_query.add_argument("--namespace", required=True, help="Namespace to query")
    sp_query.add_argument("--index", default=None, help="Pinecone index name (default: env PINECONE_INDEX)")
    sp_query.add_argument("--model", default="text-embedding-3-small", help="Embedding model")
    sp_query.add_argument("--top-k", type=int, default=8, help="Number of matches")
    sp_query.add_argument("--question", required=True, help="Natural-language query")

    args = p.parse_args(argv)

    openai_key = _env("OPENAI_API_KEY")
    pinecone_key = _env("PINECONE_API_KEY")
    index_name = args.index or _env("PINECONE_INDEX")

    if args.cmd == "sync":
        stats = sync_manifest(
            manifest_path=Path(args.manifest),
            openai_api_key=openai_key,
            pinecone_api_key=pinecone_key,
            pinecone_index=index_name,
            namespace=args.namespace,
            embedding_model=args.model,
            batch_size=args.batch_size,
            delete_all_first=bool(args.delete_all),
            root_dir=args.root_dir,
        )
        print(
            f"Synced {stats.vectors_upserted} vectors "
            f"to index='{stats.index_name}' namespace='{stats.namespace}' "
            f"model='{stats.embedding_model}'"
            + (
                f" dimensions={stats.embedding_dimensions}"
                if getattr(stats, "embedding_dimensions", None) is not None
                else ""
            )
        )
        return 0

    if args.cmd == "query":
        res = query_namespace(
            question=args.question,
            openai_api_key=openai_key,
            pinecone_api_key=pinecone_key,
            pinecone_index=index_name,
            namespace=args.namespace,
            embedding_model=args.model,
            top_k=args.top_k,
        )
        for m in res.matches:
            title = (m.metadata.get("product_title") or m.metadata.get("chunk_id") or m.id) if m.metadata else m.id
            print(f"{m.score:.4f}\t{m.id}\t{title}")
        return 0

    raise AssertionError("unreachable")

