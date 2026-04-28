"""
Embedding utilities.

This module mirrors the approach used in `wildwud-backend`:
- Use OpenAI embeddings (default: text-embedding-3-small)
- Pass a single string as input for each chunk
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from openai import OpenAI


@dataclass(frozen=True)
class EmbeddingResult:
    """Embedding output for a single input string."""

    vector: list[float]
    model: str


def embed_text(*, client: OpenAI, model: str, text: str) -> EmbeddingResult:
    """
    Embed a single string into a vector.

    Parameters
    ----------
    client:
        OpenAI client.
    model:
        Embedding model name.
    text:
        Input text. Keep this to the chunk body + any crucial context you want searchable.
    """
    resp = client.embeddings.create(model=model, input=text)
    return EmbeddingResult(vector=list(resp.data[0].embedding), model=model)


def embed_texts(*, client: OpenAI, model: str, texts: Sequence[str]) -> list[list[float]]:
    """
    Embed multiple strings in one request.

    Returns vectors in the same order as inputs.
    """
    if not texts:
        return []
    resp = client.embeddings.create(model=model, input=list(texts))
    return [list(d.embedding) for d in resp.data]

