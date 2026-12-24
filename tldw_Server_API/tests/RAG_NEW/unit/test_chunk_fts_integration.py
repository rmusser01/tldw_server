import pytest

from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import MediaDBRetriever, RetrievalConfig


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chunk_fts_integration_retrieves_matches():
    db = MediaDatabase(db_path=":memory:", client_id="test")

    content = "Alpha beta.\n\nGamma delta."
    s1 = content.index("Alpha")
    e1 = s1 + len("Alpha beta.")
    s2 = content.index("Gamma")
    e2 = s2 + len("Gamma delta.")

    chunks = [
        {
            "text": content[s1:e1],
            "start_char": s1,
            "end_char": e1,
            "chunk_type": "text",
            "metadata": {"section_path": "Intro"},
        },
        {
            "text": content[s2:e2],
            "start_char": s2,
            "end_char": e2,
            "chunk_type": "text",
            "metadata": {"section_path": "Methods"},
        },
    ]

    media_id, _, _ = db.add_media_with_keywords(
        url="local://chunk-fts",
        title="Chunk FTS Doc",
        media_type="web_document",
        content=content,
        keywords=["test"],
        prompt=None,
        analysis_content=None,
        safe_metadata=None,
        transcription_model=None,
        author="unit",
        ingestion_date=None,
        overwrite=False,
        chunk_options=None,
        chunks=chunks,
    )
    assert media_id is not None

    db.ensure_chunk_fts()
    db.maybe_rebuild_chunk_fts_if_empty()

    retriever = MediaDBRetriever(
        db_path=None,
        config=RetrievalConfig(max_results=5, use_fts=True, fts_level="chunk"),
        media_db=db,
        user_id="unit",
    )

    docs = await retriever.retrieve(query="Gamma", media_type="web_document")
    assert docs
    assert "Gamma" in docs[0].content
    assert docs[0].metadata.get("chunk_type") == "text"
    assert docs[0].start_char == s2

def _add_chunked_item(db: MediaDatabase, word: str) -> int:
    """Store one item in the same library as an earlier search."""
    key, _, _ = db.add_media_with_keywords(
        url=f"local://{word}", owner_user_id=1, title="Orchard", media_type="web_document", content=word,
        keywords=[], chunks=[{"text": word, "start_char": 0, "end_char": len(word), "chunk_type": "text"}],
    )
    return key


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chunk_search_survives_later_ingestion_and_replacement(tmp_path):
    """A vector hit must never hide an empty lexical lane for a later source."""
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    db = MediaDatabase(db_path=str(tmp_path / "orchard.db"), client_id="orchard")
    with scoped_context(user_id=1):
        first = _add_chunked_item(db, "pears")
        db.ensure_chunk_fts()
        second = _add_chunked_item(db, "quince")
        retriever = MediaDBRetriever(None, RetrievalConfig(use_vector=False, use_fts=True, fts_level="chunk"), media_db=db)

        async def hits(term: str, source: int) -> list[str]:
            docs = await retriever.retrieve(term, allowed_media_ids=[source], enable_text_late_chunking=False)
            return [d.content for d in docs if d.metadata.get("chunk_type") == "text"]

        assert await hits("quince", second) == ["quince"]
        assert not await hits("quince", first)
        db.replace_unvectorized_chunk_snapshot(
            second, [{"chunk_text": "lemons", "chunk_index": 0, "start_char": 0, "end_char": 6, "chunk_type": "text"}],
        )
        assert not await hits("quince", second)
        assert await hits("lemons", second) == ["lemons"]
        assert await hits("pears", first) == ["pears"]
