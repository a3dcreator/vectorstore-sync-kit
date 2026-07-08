"""Tests for runtime Pinecone upsert."""

from unittest.mock import MagicMock, patch

import pytest

from vectorstore_sync_kit.runtime_upsert import RuntimeUpsertChunk, upsert_runtime_chunks


def test_upsert_runtime_chunks_batches_and_sets_metadata():
    openai = MagicMock()
    index = MagicMock()

    with (
        patch("vectorstore_sync_kit.runtime_upsert.make_openai_client", return_value=openai),
        patch("vectorstore_sync_kit.runtime_upsert.make_pinecone_index", return_value=index),
        patch("vectorstore_sync_kit.runtime_upsert.embed_texts") as et,
    ):
        et.return_value = [[0.1, 0.2], [0.3, 0.4]]
        n = upsert_runtime_chunks(
            chunks=[
                RuntimeUpsertChunk(
                    vector_id="a",
                    text="hello",
                    metadata={"story_id": 1, "user_id": 2, "generation_kind": "x"},
                ),
                RuntimeUpsertChunk(
                    vector_id="b",
                    text="world",
                    metadata={"story_id": 1, "user_id": 2, "generation_kind": "y"},
                ),
            ],
            openai_api_key="k",
            pinecone_api_key="p",
            pinecone_index="idx",
            namespace="directorpro",
            batch_size=10,
        )

    assert n == 2
    et.assert_called_once()
    call_kw = et.call_args.kwargs
    assert call_kw["texts"] == ["hello", "world"]
    index.upsert.assert_called_once()
    up_kw = index.upsert.call_args
    assert up_kw.kwargs["namespace"] == "directorpro"
    vecs = up_kw.kwargs["vectors"]
    assert len(vecs) == 2
    assert vecs[0]["id"] == "a"
    assert vecs[0]["metadata"]["text"] == "hello"
    assert vecs[0]["metadata"]["page_content"] == "hello"
    assert vecs[0]["metadata"]["chunk_id"] == "a"
    assert vecs[0]["metadata"]["story_id"] == 1


def test_upsert_runtime_chunks_truncates_oversized_metadata():
    """A chunk whose text would blow past Pinecone's 40,960-byte metadata limit is truncated."""
    import json

    from vectorstore_sync_kit.metadata_limits import PINECONE_METADATA_LIMIT_BYTES

    openai = MagicMock()
    index = MagicMock()

    big_text = "y" * 100_000
    with (
        patch("vectorstore_sync_kit.runtime_upsert.make_openai_client", return_value=openai),
        patch("vectorstore_sync_kit.runtime_upsert.make_pinecone_index", return_value=index),
        patch("vectorstore_sync_kit.runtime_upsert.embed_texts") as et,
    ):
        et.return_value = [[0.1, 0.2]]
        upsert_runtime_chunks(
            chunks=[
                RuntimeUpsertChunk(
                    vector_id="big",
                    text=big_text,
                    metadata={"story_id": 7, "user_id": 3, "generation_kind": "clip"},
                ),
            ],
            openai_api_key="k",
            pinecone_api_key="p",
            pinecone_index="idx",
            namespace="directorpro",
        )

    # The full text is still embedded (search quality preserved)...
    assert et.call_args.kwargs["texts"] == [big_text]
    # ...but the stored metadata is trimmed under the Pinecone limit.
    vec_meta = index.upsert.call_args.kwargs["vectors"][0]["metadata"]
    assert vec_meta["story_id"] == 7
    assert len(vec_meta["text"]) < len(big_text)
    meta_bytes = len(json.dumps(vec_meta, ensure_ascii=False, default=str).encode("utf-8"))
    assert meta_bytes <= PINECONE_METADATA_LIMIT_BYTES


def test_upsert_empty_returns_zero():
    n = upsert_runtime_chunks(
        chunks=[],
        openai_api_key="k",
        pinecone_api_key="p",
        pinecone_index="idx",
        namespace="directorpro",
    )
    assert n == 0


def test_embed_create_kwargs_omits_none_dimensions():
    """Backward compat: native embedding lengths when dimensions is unset."""
    from vectorstore_sync_kit.embeddings import _embed_create_kwargs

    k = _embed_create_kwargs(model="text-embedding-3-small", input_data="hi", dimensions=None)
    assert "dimensions" not in k


def test_embed_create_kwargs_includes_dimensions_when_set():
    from vectorstore_sync_kit.embeddings import _embed_create_kwargs

    k = _embed_create_kwargs(model="text-embedding-3-large", input_data="hi", dimensions=1024)
    assert k["dimensions"] == 1024


def test_upsert_runtime_chunks_forwards_dimensions_to_embed_texts():
    openai = MagicMock()
    index = MagicMock()

    with (
        patch("vectorstore_sync_kit.runtime_upsert.make_openai_client", return_value=openai),
        patch("vectorstore_sync_kit.runtime_upsert.make_pinecone_index", return_value=index),
        patch("vectorstore_sync_kit.runtime_upsert.embed_texts") as et,
    ):
        et.return_value = [[0.1] * 1024]
        upsert_runtime_chunks(
            chunks=[
                RuntimeUpsertChunk(vector_id="a", text="hello", metadata={}),
            ],
            openai_api_key="k",
            pinecone_api_key="p",
            pinecone_index="idx",
            namespace="directorpro",
            embedding_model="text-embedding-3-large",
            dimensions=1024,
        )

    et.assert_called_once()
    assert et.call_args.kwargs["dimensions"] == 1024
    assert et.call_args.kwargs["model"] == "text-embedding-3-large"
