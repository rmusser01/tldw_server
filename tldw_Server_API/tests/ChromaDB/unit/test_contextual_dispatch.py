"""Check Chroma contextualization through the real summarization wrapper."""

from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as chroma
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summaries

pytestmark = pytest.mark.unit


@pytest.fixture
def contextualize(chromadb_manager, mock_chroma_client, monkeypatch):
    """Run one real manager pipeline, recording provider requests and indexed data."""
    chromadb_manager.embedding_config.update(
        contextual_llm_provider="anthropic",
        contextual_llm_model="outline-model",
        contextual_llm_temperature=0.0,
    )
    collection = mock_chroma_client.get_or_create_collection.return_value
    collection.name = "context-test"
    collection.metadata = {}

    def run(source, chunk, metadata, replies, **options):
        dispatch = Mock(side_effect=replies)
        embed = Mock(return_value=[[0.1, 0.2]])
        monkeypatch.setattr(summaries, "_dispatch_to_api", dispatch)
        monkeypatch.setattr(chroma, "create_embeddings_batch", embed)
        monkeypatch.setattr(chroma, "chunk_for_embedding", lambda *_a, **_kw: [{"text": chunk, "metadata": metadata}])
        chromadb_manager.process_and_store_content(
            content=source,
            media_id=7,
            collection_name=collection.name,
            file_name="example.txt",
            create_contextualized=True,
            chunk_options={"store_contextual_header_in_docs": True, **options},
        )
        stored = collection.upsert.call_args.kwargs
        return (
            dispatch.call_args_list,
            embed.call_args.kwargs["texts"][0],
            stored["documents"][0],
            stored["metadatas"][0],
        )

    return run


def test_outline_and_chunk_reach_dispatch_with_distinct_data_and_instructions(contextualize):
    """The outline sees the source once. The header sees its outline and selected window."""
    document = '{"text":"head abTARGETcd tail"}'
    start = document.index("TARGET")
    calls, embedded, stored, meta = contextualize(
        document,
        "TARGET",
        {"start_char": start, "end_char": start + 6},
        ["topic list", "context here"],
        context_strategy="outline_window",
        context_window_size=2,
    )
    assert len(calls) == 2
    for call in calls:
        assert call.args[2] == "anthropic"
        assert call.args[4] == 0.0
        assert call.kwargs["model_override"] == "outline-model"
        assert call.kwargs["raise_on_error"] is True
        assert call.args[1] and "TARGET" not in call.args[1]
    outline, header = (c.args[0] for c in calls)
    assert document in outline
    assert "topic list" in header and "abTARGETcd" in header
    assert "<chunk>\nTARGET\n</chunk>" in header
    assert "head" not in header and "tail" not in header
    assert meta["contextualized"] is True
    assert meta["contextual_summary_ref"] == "context here"
    assert meta["context_header"] in embedded and meta["context_header"] in stored


@pytest.mark.parametrize(
    "reply", ["  Error: bad request", "", summaries.SummaryProviderError(code="timeout", provider="anthropic")]
)
def test_failed_context_preserves_original_and_clears_stale_metadata(contextualize, reply):
    """A failure never decorates a document, even when the source contains the old marker."""
    source = "actual source\n\nContextual Summary: literal prose"
    stale = {"contextualized": True, "context_header": "old", "contextual_summary_ref": "old"}
    calls, embedded, stored, meta = contextualize(source, source, stale, [reply])
    assert len(calls) == 1
    assert embedded == stored == source
    assert meta["contextualized"] is False
    assert "context_header" not in meta and "contextual_summary_ref" not in meta


@pytest.mark.parametrize(
    "failure", ["Error: outline failed", summaries.SummaryProviderError(code="timeout", provider="anthropic")]
)
def test_failed_outline_still_allows_window_summary(contextualize, failure):
    """Without positions the fallback uses just the chunk and avoids the whole document."""
    calls, embedded, stored, meta = contextualize(
        "outside text sample outside",
        "sample",
        {},
        [failure, "result"],
        context_strategy="outline_window",
    )
    assert len(calls) == 2
    assert "outside" not in calls[1].args[0] and "Error:" not in calls[1].args[0]
    assert "result" in embedded and "result" in stored
    assert meta["contextual_summary_ref"] == "result"
    assert meta["contextualized"] is True


def test_auto_outlines_are_bounded_on_long_documents(contextualize):
    """Automatic window selection also limits the source submitted for the outline."""
    calls, *_ = contextualize(
        "a" * 5000 + "out of budget",
        "aaa",
        {},
        ["outline", "summary"],
        context_token_budget=1000,
    )
    assert len(calls) == 2
    assert "a" * 4000 in calls[0].args[0] and "out of budget" not in calls[0].args[0]


def test_disabled_embeddings_do_not_dispatch_an_unused_outline(chromadb_manager, monkeypatch):
    """Disabling embeddings also suppresses the optional outline provider call."""
    dispatch = Mock(return_value="unused")
    monkeypatch.setattr(summaries, "_dispatch_to_api", dispatch)
    monkeypatch.setattr(chroma, "chunk_for_embedding", lambda *_a, **_kw: [{"text": "example", "metadata": {}}])
    chromadb_manager.process_and_store_content(
        content="example",
        media_id=7,
        file_name="example.txt",
        create_contextualized=True,
        create_embeddings=False,
        chunk_options={"context_strategy": "outline_window"},
    )
    dispatch.assert_not_called()
