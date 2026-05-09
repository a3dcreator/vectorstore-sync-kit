"""
Embedding utilities.

This module mirrors the approach used in `wildwud-backend`:
- Use OpenAI embeddings (default: text-embedding-3-small)
- Pass a single string as input for each chunk
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from openai import OpenAI


@dataclass(frozen=True)
class EmbeddingResult:
    """Embedding output for a single input string."""

    vector: list[float]
    model: str


def _embed_create_kwargs(
    *, model: str, input_data: str | list[str], dimensions: int | None
) -> dict:
    """
    Build kwargs for ``OpenAI.embeddings.create`` without passing ``dimensions=None``.

    When ``dimensions`` is set (e.g. Matryoshka truncation for ``text-embedding-3-large``),
    OpenAI returns vectors of that length; omitting it preserves native vector sizes for
    backward compatibility with existing callers.
    """
    kwargs: dict[str, Any] = {"model": model, "input": input_data}
    if dimensions is not None:
        kwargs["dimensions"] = dimensions
    return kwargs


def embed_text(
    *,
    client: OpenAI,
    model: str,
    text: str,
    dimensions: int | None = None,
) -> EmbeddingResult:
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
    dimensions:
        Optional embedding dimension (Matryoshka). When ``None``, native length for ``model``.
    """
    resp = client.embeddings.create(**_embed_create_kwargs(model=model, input_data=text, dimensions=dimensions))
    return EmbeddingResult(vector=list(resp.data[0].embedding), model=model)


def embed_texts(
    *,
    client: OpenAI,
    model: str,
    texts: Sequence[str],
    dimensions: int | None = None,
) -> list[list[float]]:
    """
    Embed multiple strings in one request.

    Returns vectors in the same order as inputs.

    Parameters
    ----------
    dimensions:
        Optional embedding dimension (Matryoshka). When ``None``, native length for ``model``.
    """
    if not texts:
        return []
    resp = client.embeddings.create(**_embed_create_kwargs(model=model, input_data=list(texts), dimensions=dimensions))
    return [list(d.embedding) for d in resp.data]

