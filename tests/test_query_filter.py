"""Tests for query_namespace metadata filter."""

from unittest.mock import MagicMock, patch

from vectorstore_sync_kit.embeddings import EmbeddingResult
from vectorstore_sync_kit.query import query_namespace


def test_query_namespace_passes_metadata_filter_to_index():
    mock_index = MagicMock()
    mock_index.query.return_value = MagicMock(matches=[])

    mock_emb = EmbeddingResult(vector=[0.1, 0.2], model="text-embedding-3-small")

    with (
        patch("vectorstore_sync_kit.query.make_openai_client", return_value=MagicMock()),
        patch("vectorstore_sync_kit.query.make_pinecone_index", return_value=mock_index),
        patch("vectorstore_sync_kit.query.embed_text", return_value=mock_emb),
    ):
        query_namespace(
            question="how many frames",
            openai_api_key="k",
            pinecone_api_key="p",
            pinecone_index="idx",
            namespace="directorpro",
            metadata_filter={"user_id": {"$eq": 42}},
            top_k=5,
        )

    mock_index.query.assert_called_once()
    call_kw = mock_index.query.call_args.kwargs
    assert call_kw["namespace"] == "directorpro"
    assert call_kw["filter"] == {"user_id": {"$eq": 42}}
    assert call_kw["top_k"] == 5
