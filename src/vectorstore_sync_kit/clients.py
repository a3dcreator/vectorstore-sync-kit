"""
Client helpers for OpenAI and Pinecone.

These helpers keep initialization consistent across projects. They do not catch
errors by default; call-sites can decide how to handle failures.
"""

from __future__ import annotations

from dataclasses import dataclass

from openai import OpenAI
from pinecone import Pinecone


@dataclass(frozen=True)
class OpenAIClients:
    """Holds an OpenAI client configured for embeddings."""

    embeddings: OpenAI


def make_openai_client(api_key: str) -> OpenAI:
    """Create an OpenAI client."""
    return OpenAI(api_key=api_key)


def make_pinecone_index(*, api_key: str, index_name: str):
    """
    Create a Pinecone Index handle.

    Parameters
    ----------
    api_key:
        Pinecone API key.
    index_name:
        Index name.
    """
    pc = Pinecone(api_key=api_key)
    return pc.Index(index_name)

