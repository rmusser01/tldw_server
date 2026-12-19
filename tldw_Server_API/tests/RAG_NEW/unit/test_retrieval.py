"""Tests for the database-backed retrieval helpers in the RAG service."""

from datetime import datetime
import asyncio
import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import pytest

import tldw_Server_API.app.core.RAG.rag_service.database_retrievers as retr_mod
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.media_db.media_database import (
    MediaDatabase,
)
from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import (
    MediaDatabaseError,
    MediaDBRetriever,
    MultiDatabaseRetriever,
    RetrievalConfig,
    _derive_bounded_media_term_query,
)
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document


@pytest.mark.unit
def test_media_chunk_scoring_is_case_insensitive() -> None:
    """Mixed-case content must score identically to its lowercase equivalent."""
    query_terms = ["knowledge", "graph"]

    lowercase_score = retr_mod._score_media_chunk_text(
        "a knowledge graph connects evidence",
        query_terms,
    )
    mixed_case_score = retr_mod._score_media_chunk_text(
        "a KnOwLeDgE GrApH connects evidence",
        query_terms,
    )

    assert mixed_case_score == pytest.approx(lowercase_score)
    assert mixed_case_score > 0.0


@pytest.mark.unit
class TestRetrievalConfig:
    def test_defaults_match_expected_contract(self):
        cfg = RetrievalConfig()
        assert cfg.max_results == 20
        assert cfg.min_score == 0.0
        assert cfg.use_fts is True
        assert cfg.use_vector is True
        assert cfg.include_metadata is True

    def test_custom_configuration_preserves_values(self):

        start = datetime(2024, 1, 1)
        end = datetime(2024, 12, 31)
        cfg = RetrievalConfig(
            max_results=5,
            min_score=0.25,
            use_fts=False,
            use_vector=True,
            date_filter=(start, end),
            tags_filter=["tag-a"],
        )
        assert cfg.max_results == 5
        assert cfg.min_score == 0.25
        assert cfg.use_fts is False
        assert cfg.use_vector is True
        assert cfg.date_filter == (start, end)
        assert cfg.tags_filter == ["tag-a"]


_SCOPED_MODEL_CONFIG = {
    "huggingface:sentence-transformers/all-MiniLM-L6-v2": {
        "provider": "huggingface",
        "model_name_or_path": "sentence-transformers/all-MiniLM-L6-v2",
    }
}


@pytest.mark.unit
class TestMediaDBRetriever:
    @pytest.mark.parametrize("query", [
        "title:missing", "TITLE : missing", "content: missing", "content :missing",
        "chunk_text:missing", "chunk_text : missing", "unknownfield:missing",
        '"exact phrase"', "Rowan AND missing", "Rowan OR missing", "Rowan NOT missing",
        "NEAR(Rowan missing)", "Rowan*", "^Rowan", "(Rowan missing)",
    ])
    def test_explicit_fts_intent_preserves_scopes_and_operators(self, query):
        assert retr_mod._has_explicit_fts_syntax(query)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fts_level", ["media", "chunk"])
    async def test_natural_question_colon_reaches_bounded_fallback(self, tmp_path, fts_level):
        db = _create_media_db(tmp_path)
        content = "Rowan Observatory telescope Selene, Friday tours at18:00, dome17:30 and east gate."
        try:
            media_id, _, _ = db.add_media_with_keywords(
                title="Rowan source", media_type="document", content=content, keywords=[],
                chunks=[{"text": content, "start_char": 0, "end_char": len(content), "chunk_type": "text"}],
            )
            retriever = MediaDBRetriever(str(db.db_path), config=RetrievalConfig(
                use_fts=True, use_vector=False, fts_level=fts_level), media_db=db)
            documents = await retriever.retrieve(
                "Rowan Observatory: identify the telescope, Friday tour time, dome opening time and visitor entrance.",
                allowed_media_ids=[media_id],
            )
            expected = f"Rowan source\n{content}" if fts_level == "media" else content
            assert [document.content for document in documents] == [expected]
        finally:
            db.close_connection()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fts_level", ["media", "chunk"])
    @pytest.mark.parametrize("query", ["scoped", '"Missing Rowan"', "Rowan AND missing", "Rowan NOT Rowan"])
    async def test_explicit_fts_miss_does_not_become_natural_term_search(self, tmp_path, fts_level, query):
        db = _create_media_db(tmp_path)
        content = "Rowan Observatory telescope Selene."
        try:
            media_id, _, _ = db.add_media_with_keywords(
                title="Rowan source", media_type="document", content=content, keywords=[],
                chunks=[{"text": content, "start_char": 0, "end_char": len(content), "chunk_type": "text"}],
            )
            retriever = MediaDBRetriever(str(db.db_path), config=RetrievalConfig(
                use_fts=True, use_vector=False, fts_level=fts_level), media_db=db)
            if query == "scoped":
                column = "content" if fts_level == "media" else "chunk_text"
                query = f"{column}:missing Rowan"
            assert await retriever.retrieve(query, allowed_media_ids=[media_id]) == []
            control = await retriever.retrieve("Rowan", allowed_media_ids=[media_id])
            expected = f"Rowan source\n{content}" if fts_level == "media" else content
            assert [document.content for document in control] == [expected]
        finally:
            db.close_connection()

    def test_postgres_natural_fallback_uses_original_terms_for_english_stemming(self, monkeypatch):
        retriever = MediaDBRetriever.__new__(MediaDBRetriever)
        retriever.media_db = SimpleNamespace(backend_type=BackendType.POSTGRESQL)
        retriever.config = RetrievalConfig(use_fts=True, use_vector=False, fts_level="chunk")
        queries = []
        evidence = Document(id="source", content="The office was eliminated.", metadata={})

        def retrieve(query, *args, **kwargs):
            queries.append(query)
            return ([], 0) if len(queries) == 1 else ([evidence], 1)

        monkeypatch.setattr(retriever, "_retrieve_chunk_fts_with_stats", retrieve)
        assert retriever._retrieve_sync("Does this document propose eliminating?") == [evidence]
        assert queries[-1] == "eliminating"

    def test_same_length_edited_media_does_not_reuse_old_page_map(self, tmp_path):
        retriever = MediaDBRetriever(str(tmp_path / "unused.db"), config=RetrievalConfig(use_vector=False))
        original = "Alpha\n\nBravo"
        edited = "Bravo\n\nAlpha"
        docs = retriever._build_media_documents([{
            "id": 1, "title": "Book", "content": edited,
            "safe_metadata": {
                "page_map": [{"page_number": 1, "start_char": 0, "end_char": len(original)}],
                "page_map_content_hash": hashlib.sha256(original.encode()).hexdigest(),
            },
        }], backend_type=BackendType.SQLITE)
        assert "page_map" not in docs[0].metadata

    def test_mapped_media_loads_canonical_document_version_metadata(self, tmp_path):
        db = _create_media_db(tmp_path)
        content = "  Education evidence.\n"
        page_map = [{"page_number": 1, "start_char": 0, "end_char": len(content)}]
        media_id, _, _ = db.add_media_with_keywords(
            title="Book title", media_type="document", content=content, keywords=[],
            safe_metadata=json.dumps({
                "page_map": page_map, "page_count": 1,
                "page_map_content_hash": hashlib.sha256(content.encode()).hexdigest(),
            }),
        )
        retriever = MediaDBRetriever(str(db.db_path), media_db=db)
        docs = retriever._build_media_documents(
            [db.get_media_by_id(media_id)], backend_type=BackendType.SQLITE,
        )
        assert (docs[0].content, docs[0].metadata["page_map"]) == (content, page_map)

    def test_latest_document_edit_rejects_map_inherited_from_original_media(self, tmp_path):
        db = _create_media_db(tmp_path)
        original, edited = "Alpha\n\nBravo", "Bravo\n\nAlpha"
        metadata = json.dumps({
            "page_map": [{"page_number": 1, "start_char": 0, "end_char": len(original)}],
            "page_map_content_hash": hashlib.sha256(original.encode()).hexdigest(),
        })
        media_id, _, _ = db.add_media_with_keywords(
            title="Book", media_type="document", content=original, keywords=[], safe_metadata=metadata,
        )
        db.create_document_version(media_id=media_id, content=edited, safe_metadata=metadata)
        retriever = MediaDBRetriever(str(db.db_path), media_db=db)
        docs = retriever._build_media_documents([db.get_media_by_id(media_id)], backend_type=BackendType.SQLITE)
        assert edited in docs[0].content
        assert "page_map" not in docs[0].metadata

    def test_cancelled_chunk_search_stops_before_fallback_work(self, tmp_path, monkeypatch):
        db = _create_media_db(tmp_path)
        retriever = MediaDBRetriever(str(db.db_path), config=RetrievalConfig(
            use_fts=True, use_vector=False, fts_level="chunk"), media_db=db)
        cancelled = threading.Event()
        calls = []
        def search(*args, **kwargs):
            calls.append("search")
            cancelled.set()
            return [], 0
        monkeypatch.setattr(retriever, "_retrieve_chunk_fts_with_stats", search)
        monkeypatch.setattr(retriever, "_retrieve_via_backend", lambda *args, **kwargs: calls.append("fallback") or [])
        assert retriever._retrieve_sync("education policy", _cancelled=cancelled) == []
        assert calls == ["search"]

    def test_mapped_media_preserves_exact_text_and_page_metadata(self, tmp_path):
        retriever = MediaDBRetriever(str(tmp_path / "unused.db"))
        content = "  Education evidence.\n"
        page_map = [{"page_number": 1, "start_char": 0, "end_char": len(content), "printed_page_label": "i"}]
        docs = retriever._build_media_documents([{
            "id": 1, "title": "Book title", "content": content,
            "safe_metadata": {
                "page_map": page_map, "page_count": 1,
                "page_map_content_hash": hashlib.sha256(content.encode()).hexdigest(),
            },
        }], backend_type=BackendType.SQLITE)
        assert docs[0].content == content
        assert docs[0].metadata["page_map"] == page_map

    @pytest.mark.asyncio
    async def test_blocking_media_search_does_not_delay_request_cancellation(self, tmp_path, monkeypatch):
        db = _create_media_db(tmp_path)
        retriever = MediaDBRetriever(str(db.db_path), media_db=db)
        entered, release = threading.Event(), threading.Event()
        def blocked(*args, **kwargs):
            entered.set()
            release.wait(0.5)
            return []
        monkeypatch.setattr(retriever, "_retrieve_via_backend", blocked)
        task = asyncio.create_task(retriever.retrieve("education"))
        try:
            await asyncio.to_thread(entered.wait, 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()

    def test_unprepared_large_source_requires_preparation_instead_of_unbounded_rechunk(self, tmp_path):
        retriever = MediaDBRetriever(str(tmp_path / "unused.db"))
        with pytest.raises(retr_mod.RAGDatabaseError, match="stored chunks"):
            retriever._late_chunk_media_documents("education", [Document(
                id="1", content="education " * 30000, source=DataSource.MEDIA_DB, metadata={},
            )])

    @pytest.mark.asyncio
    async def test_question_retrieves_persisted_chunks_without_rechunking(self, tmp_path, monkeypatch):
        db = _create_media_db(tmp_path)
        content = "The Department of Education should return funding control to states."
        media_id, _, _ = db.add_media_with_keywords(
            title="Mandate", media_type="document", content=content, keywords=[],
            chunks=[{"text": content, "start_char": 0, "end_char": len(content), "chunk_type": "text"}],
        )
        retriever = MediaDBRetriever(str(db.db_path), config=RetrievalConfig(
            use_fts=True, use_vector=False, fts_level="chunk"), media_db=db)
        def no_rechunk(*args, **kwargs):
            raise AssertionError("Prepared media must use persisted chunks")
        monkeypatch.setattr(retriever, "_late_chunk_media_documents", no_rechunk)
        docs = await retriever.retrieve(
            "What does this document propose for the Department of Education? Cite the relevant pages and distinguish proposals from enacted policy.",
            allowed_media_ids=[media_id],
        )
        control = await retriever.retrieve("Education", allowed_media_ids=[media_id])
        assert docs and docs[0].id == control[0].id
        assert docs[0].content == content

    @pytest.mark.asyncio
    @pytest.mark.parametrize("topic", ["Department of Education", "Financial Regulatory Agencies"])
    @pytest.mark.parametrize("question_mark", ["?", ""])
    async def test_natural_question_prefers_substantive_late_topic_passages_over_instructions_and_headers(
        self, tmp_path, topic, question_mark,
    ):
        db = _create_media_db(tmp_path)
        passages = [
            "incorporated into the defense strategy instead of being relegated to a supporting document.",
            "Give a concise neutral answer and cite the supporting passages with page numbers.",
            "This chapter includes proposals to change programs enacted into law.",
        ] + ["Unrelated introductory material." for _ in range(160)]
        passages += [topic] * 12
        evidence = (
            f"The {topic} chapter recommends transferring the department's major programs to state administration. "
            "Existing grants would be consolidated, with a transition period for current recipients. "
            "The proposed budget changes would require legislative approval and would not immediately change enacted law."
        )
        passages += [evidence]
        chunks = []
        offset = 0
        for index, text in enumerate(passages):
            chunks.append({
                "text": text, "start_char": offset, "end_char": offset + len(text), "chunk_type": "text",
                "metadata": {"ancestry_titles": [topic if index >= 163 else "Defense"], "page_number": index + 1},
            })
            offset += len(text) + 2
        media_id, _, _ = db.add_media_with_keywords(
            title="Collected policy proposals", media_type="document", content="\n\n".join(passages),
            keywords=[], chunks=chunks,
        )
        retriever = MediaDBRetriever(str(db.db_path), config=RetrievalConfig(
            use_fts=True, use_vector=False, fts_level="chunk", max_results=3, min_score=0.2), media_db=db)
        docs = await retriever.retrieve(
            f"According to the {topic} chapter, what does this document propose doing with the department and its major programs{question_mark} "
            "Give a concise neutral answer, distinguish proposals from enacted law, and cite the supporting passages with page numbers.",
            allowed_media_ids=[media_id],
        )
        assert docs and docs[0].content == evidence
        assert docs[0].metadata["page_number"] == len(passages)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("question_word,source_word", [
        ("eliminating", "eliminated"), ("consolidating", "consolidated"),
        ("transferring", "transferred"), ("expanding", "expanded"),
        ("eliminate", "eliminating"),
    ])
    async def test_natural_chunk_search_matches_common_inflections(self, tmp_path, question_word, source_word):
        db = _create_media_db(tmp_path)
        evidence = f"The regional offices should be {source_word}."
        media_id, _, _ = db.add_media_with_keywords(
            title="Regional policy", media_type="document", content=evidence, keywords=[],
            chunks=[{"text": evidence, "start_char": 0, "end_char": len(evidence), "chunk_type": "text"}],
        )
        retriever = MediaDBRetriever(str(db.db_path), config=RetrievalConfig(
            use_fts=True, use_vector=False, fts_level="chunk", max_results=3, min_score=0.2), media_db=db)
        docs = await retriever.retrieve(f"Does this document propose {question_word}?", allowed_media_ids=[media_id])
        assert docs and docs[0].content == evidence
        assert await retriever.retrieve(f'"{question_word}"', allowed_media_ids=[media_id]) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("question", [
        "Does chapter 11 propose eliminating the federal Department of Labor? "
        "Quote the opening proposal exactly and cite its printed page and physical PDF page. "
        "This is a question about what the document proposes, not whether the proposal became law.",
        "Does chapter 11 propose eliminating the federal Department of Labor? "
        "Cite its printed page and physical PDF page. Include the original wording.",
        "Quote the opening proposal about eliminating the Department of Labor in chapter 11, "
        "citing its printed page and physical PDF page. Use only the selected PDF and distinguish the proposal from enacted law.",
        "Please quote the original statement regarding eliminating the Department of Labor, citing the physical PDF page.",
        "Quote the relevant passage on eliminating the Department of Labor. "
        "Use only the selected document and distinguish the proposal from enacted law.",
    ])
    async def test_quote_and_citation_directives_do_not_hide_short_opening_proposal(self, tmp_path, question):
        db = _create_media_db(tmp_path)
        evidence = "The federal Department of Labor should be eliminated."
        passages = ["Department of Labor"] * 12 + [
            "The opening question is whether a proposal became law. Quote exactly the printed page and physical page.",
            evidence,
        ]
        chunks, offset = [], 0
        for index, text in enumerate(passages):
            chunks.append({"text": text, "start_char": offset, "end_char": offset + len(text), "chunk_type": "text",
                           "metadata": {"ancestry_titles": ["Department of Labor"], "page_number": index + 1}})
            offset += len(text) + 2
        media_id, _, _ = db.add_media_with_keywords(
            title="Collected proposals", media_type="document", content="\n\n".join(passages), keywords=[], chunks=chunks,
        )
        retriever = MediaDBRetriever(str(db.db_path), config=RetrievalConfig(
            use_fts=True, use_vector=False, fts_level="chunk", max_results=3, min_score=0.2), media_db=db)
        docs = await retriever.retrieve(
            question,
            allowed_media_ids=[media_id],
        )
        assert docs and docs[0].content == evidence
        assert docs[0].metadata["page_number"] == len(passages)

    def test_quotation_topic_words_are_preserved_outside_an_answer_instruction(self):
        terms = retr_mod._derive_bounded_media_term_query(
            "What does the proposal say about quote attribution and printed page numbering?", max_terms=32,
        )
        assert all(term in terms.split(" OR ") for term in ("proposal", "quote", "attribution", "printed", "page"))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("max_results", [1, 8])
    async def test_small_answer_count_keeps_substantive_passage_in_bounded_candidate_pool(self, tmp_path, max_results):
        db = _create_media_db(tmp_path)
        evidence = (
            "The Department of Labor should be eliminated. "
            "This proposal would transfer responsibilities to regional offices, with local review of services. "
            "It describes the proposed transition and explains how remaining duties would be reassigned. "
            "The discussion distinguishes future recommendations from existing rules and sets out the reasoning "
            "for the suggested changes, including oversight and a review of implementation."
        )
        passages = ["Department of Labor eliminated."] * 90 + [evidence]
        chunks, offset = [], 0
        for text in passages:
            chunks.append({
                "text": text, "start_char": offset, "end_char": offset + len(text), "chunk_type": "text",
                "metadata": {"ancestry_titles": ["Department of Labor"]},
            })
            offset += len(text) + 2
        media_id, _, _ = db.add_media_with_keywords(
            title="Policy collection", media_type="document", content="\n\n".join(passages), keywords=[], chunks=chunks,
        )
        retriever = MediaDBRetriever(str(db.db_path), config=RetrievalConfig(
            use_fts=True, use_vector=False, fts_level="chunk", max_results=max_results, min_score=0.2,
        ), media_db=db)
        question = "Quote the opening proposal about eliminating the Department of Labor, citing its printed page."
        docs = await retriever.retrieve(question, allowed_media_ids=[media_id])
        assert docs[0].content == evidence
        assert len(docs) <= max_results
        # Apply the one-result limit after ranking the 90 repeated headings and the substantive passage.
        limited = await retriever.retrieve(question, allowed_media_ids=[media_id], query_max_results=1)
        assert [doc.content for doc in limited] == [evidence]
        assert retriever.config.max_results == max_results

    @pytest.mark.asyncio
    async def test_named_chapter_finds_abbreviated_body_after_repeated_page_headers(self, tmp_path):
        db = _create_media_db(tmp_path)
        title = "National Science Board"
        evidence = (
            "The NSB should publish independent research assessments and disclose conflicts of interest. "
            "Its review process should allow public comment before adopting research priorities. "
            "Annual reports should explain the evidence supporting each recommendation and identify uncertainty."
        )
        passages = [title] * 24 + [evidence]
        offset, chunks = 0, []
        for index, text in enumerate(passages):
            chunks.append({"text": text, "start_char": offset, "end_char": offset + len(text), "chunk_type": "text",
                "metadata": {"ancestry_titles": [title], "page_number": index + 1}})
            offset += len(text) + 2
        media_id, _, _ = db.add_media_with_keywords(
            title="Collected proposals", media_type="document", content="\n\n".join(passages), keywords=[], chunks=chunks,
        )
        outside_id, _, _ = db.add_media_with_keywords(
            title="Outside selected source", media_type="document", content=evidence, keywords=[],
            chunks=[{"text": evidence, "start_char": 0, "end_char": len(evidence), "chunk_type": "text"}],
        )
        retriever = MediaDBRetriever(str(db.db_path), config=RetrievalConfig(
            use_fts=True, use_vector=False, fts_level="chunk", max_results=3, min_score=0.2), media_db=db)
        docs = await retriever.retrieve(
            f"According to the {title} chapter, what changes does this document propose? Give a concise answer and cite supporting passages.",
            allowed_media_ids=[media_id],
        )
        assert docs[0].content == evidence
        assert all(doc.metadata["media_id"] != str(outside_id) for doc in docs)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("query", ['"Department of Education"', 'Education AND funding', 'Educat*'])
    async def test_explicit_chunk_search_syntax_matches(self, tmp_path, query):
        db = _create_media_db(tmp_path)
        content = "Department of Education funding"
        media_id, _, _ = db.add_media_with_keywords(
            title="Mandate", media_type="document", content=content, keywords=[],
            chunks=[{"text": content, "start_char": 0, "end_char": len(content), "chunk_type": "text"}],
        )
        retriever = MediaDBRetriever(str(db.db_path), config=RetrievalConfig(
            use_fts=True, use_vector=False, fts_level="chunk"), media_db=db)
        docs = await retriever.retrieve(query, allowed_media_ids=[media_id])
        control = await retriever.retrieve("Education", allowed_media_ids=[media_id])
        assert docs and docs[0].id == control[0].id

    @pytest.mark.asyncio
    async def test_explicit_phrase_miss_does_not_broaden_or_rechunk(self, tmp_path):
        db = _create_media_db(tmp_path)
        content = "Education funding is managed by the department."
        media_id, _, _ = db.add_media_with_keywords(
            title="Mandate", media_type="document", content=content, keywords=[],
            chunks=[{"text": content, "start_char": 0, "end_char": len(content), "chunk_type": "text"}],
        )
        retriever = MediaDBRetriever(str(db.db_path), config=RetrievalConfig(
            use_fts=True, use_vector=False, fts_level="chunk"), media_db=db)
        assert await retriever.retrieve('"Department of Education"', allowed_media_ids=[media_id]) == []

    def test_initializes_vector_store_from_default_factory_when_type_is_unset(self, monkeypatch):
        sentinel_store = object()
        factory_calls: list[tuple[dict, str]] = []

        def fake_factory(settings_dict: dict, user_id: str):
            factory_calls.append((settings_dict, user_id))
            return sentinel_store

        monkeypatch.setattr(
            "tldw_Server_API.app.core.config.settings",
            {"RAG": {}, "USER_DB_BASE_DIR": "/tmp"},
            raising=False,
        )
        monkeypatch.setattr(
            "tldw_Server_API.app.core.RAG.rag_service.database_retrievers.create_from_settings_for_user",
            fake_factory,
        )

        retriever = MediaDBRetriever(":memory:", user_id="user-7")

        assert retriever.vector_store is sentinel_store
        assert len(factory_calls) == 1
        assert factory_calls[0][1] == "user-7"

    @pytest.mark.asyncio
    async def test_vector_retrieval_uses_scoped_embedding_model_and_filter(self, monkeypatch):
        create_calls: list[dict[str, Any]] = []

        class FakeCollection:
            def __init__(self) -> None:
                self.last_get_kwargs: dict[str, Any] | None = None

            def get(self, **kwargs):
                self.last_get_kwargs = kwargs
                return {
                    "metadatas": [
                        {
                            "media_id": "10",
                            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                            "embedding_provider": "huggingface",
                        }
                    ]
                }

        class FakeManager:
            def __init__(self) -> None:
                self.collection = FakeCollection()

            def get_collection(self, _collection_name: str):
                return self.collection

        class FakeVectorStore:
            def __init__(self) -> None:
                self._initialized = True
                self.manager = FakeManager()
                self.search_calls: list[dict[str, Any]] = []

            async def initialize(self) -> None:
                self._initialized = True

            async def search(self, *, collection_name, query_vector, k, filter, include_metadata):
                self.search_calls.append(
                    {
                        "collection_name": collection_name,
                        "query_vector": query_vector,
                        "k": k,
                        "filter": filter,
                        "include_metadata": include_metadata,
                    }
                )
                return [
                    SimpleNamespace(
                        id="media_10_chunk_0",
                        content="Scoped vector match for media 10.",
                        metadata={"media_id": "10", "title": "Scoped Source"},
                        score=0.91,
                    )
                ]

        fake_vector_store = FakeVectorStore()

        def fake_factory(_settings_dict: dict, _user_id: str):
            return fake_vector_store

        async def fake_create_embeddings_batch(texts, provider, model_id=None, *args, **kwargs):
            # The embeddings runtime, which the Media DB vector search calls with the scoped model.
            create_calls.append(
                {
                    "texts": list(texts),
                    "provider": provider,
                    "model_id_override": model_id,
                }
            )
            return [[0.12, 0.34, 0.56]]

        monkeypatch.setattr(
            "tldw_Server_API.app.core.config.settings",
            {"RAG": {}, "USER_DB_BASE_DIR": "/tmp"},
            raising=False,
        )
        monkeypatch.setattr(
            "tldw_Server_API.app.core.RAG.rag_service.database_retrievers.create_from_settings_for_user",
            fake_factory,
        )
        monkeypatch.setattr(
            "tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create.get_embedding_config",
            # The scoped model must be a configured one, or the search embeds nothing.
            lambda: {"embedding_config": {"default_model_id": None, "models": _SCOPED_MODEL_CONFIG}},
            raising=True,
        )
        monkeypatch.setattr(
            "tldw_Server_API.app.core.Embeddings.provider_runtime.create_embeddings_batch_async",
            fake_create_embeddings_batch,
            raising=True,
        )

        retriever = MediaDBRetriever(":memory:", user_id="user-42")

        docs = await retriever._retrieve_vector(
            "what does the selected source say about evidence handling",
            allowed_media_ids=[10],
        )

        assert [doc.id for doc in docs] == ["media_10_chunk_0"]
        assert create_calls[0]["model_id_override"] == "huggingface:sentence-transformers/all-MiniLM-L6-v2"
        assert fake_vector_store.manager.collection.last_get_kwargs == {
            "where": {"media_id": "10"},
            "include": ["metadatas"],
            "limit": 5,
        }
        assert fake_vector_store.search_calls[0]["filter"] == {
            "$and": [{"media_id": "10"}, {"kind": "chunk"}]
        }

    @pytest.mark.asyncio
    async def test_vector_retrieval_falls_back_when_strict_collection_lookup_misses_scope(
        self,
        monkeypatch,
    ):
        create_calls: list[dict[str, Any]] = []

        class FakeCollection:
            def __init__(self) -> None:
                self.last_get_kwargs: dict[str, Any] | None = None

            def get(self, **kwargs):
                self.last_get_kwargs = kwargs
                return {
                    "metadatas": [
                        {
                            "media_id": "12",
                            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                            "embedding_provider": "huggingface",
                        }
                    ]
                }

        class FakeManager:
            def __init__(self) -> None:
                self.collection = FakeCollection()
                self.get_collection_calls = 0
                self.get_or_create_collection_calls = 0

            def get_collection(self, _collection_name: str):
                self.get_collection_calls += 1
                raise KeyError("Collection 'user_user-12_media_embeddings' does not exist")

            def get_or_create_collection(self, _collection_name: str):
                self.get_or_create_collection_calls += 1
                return self.collection

        class FakeVectorStore:
            def __init__(self) -> None:
                self._initialized = True
                self.manager = FakeManager()
                self.search_calls: list[dict[str, Any]] = []

            async def initialize(self) -> None:
                self._initialized = True

            async def search(self, *, collection_name, query_vector, k, filter, include_metadata):
                self.search_calls.append(
                    {
                        "collection_name": collection_name,
                        "query_vector": query_vector,
                        "k": k,
                        "filter": filter,
                        "include_metadata": include_metadata,
                    }
                )
                return [
                    SimpleNamespace(
                        id="media_12_chunk_0",
                        content="Scoped vector match for media 12.",
                        metadata={"media_id": "12", "title": "Scoped Source"},
                        score=0.88,
                    )
                ]

        fake_vector_store = FakeVectorStore()

        def fake_factory(_settings_dict: dict, _user_id: str):
            return fake_vector_store

        async def fake_create_embeddings_batch(texts, provider, model_id=None, *args, **kwargs):
            # The embeddings runtime, which the Media DB vector search calls with the scoped model.
            create_calls.append(
                {
                    "texts": list(texts),
                    "provider": provider,
                    "model_id_override": model_id,
                }
            )
            return [[0.45, 0.67, 0.89]]

        monkeypatch.setattr(
            "tldw_Server_API.app.core.config.settings",
            {"RAG": {}, "USER_DB_BASE_DIR": "/tmp"},
            raising=False,
        )
        monkeypatch.setattr(
            "tldw_Server_API.app.core.RAG.rag_service.database_retrievers.create_from_settings_for_user",
            fake_factory,
        )
        monkeypatch.setattr(
            "tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create.get_embedding_config",
            # The scoped model must be a configured one, or the search embeds nothing.
            lambda: {"embedding_config": {"default_model_id": None, "models": _SCOPED_MODEL_CONFIG}},
            raising=True,
        )
        monkeypatch.setattr(
            "tldw_Server_API.app.core.Embeddings.provider_runtime.create_embeddings_batch_async",
            fake_create_embeddings_batch,
            raising=True,
        )

        retriever = MediaDBRetriever(":memory:", user_id="user-12")

        docs = await retriever._retrieve_vector(
            "what does the selected source say about beta readiness",
            allowed_media_ids=[12],
        )

        assert [doc.id for doc in docs] == ["media_12_chunk_0"]
        assert create_calls[0]["model_id_override"] == "huggingface:sentence-transformers/all-MiniLM-L6-v2"
        assert fake_vector_store.manager.get_collection_calls == 1
        assert fake_vector_store.manager.get_or_create_collection_calls == 1
        assert fake_vector_store.manager.collection.last_get_kwargs == {
            "where": {"media_id": "12"},
            "include": ["metadatas"],
            "limit": 5,
        }

    @pytest.mark.asyncio
    async def test_retrieve_returns_documents_from_media_db(self, populated_media_db):
        retriever = MediaDBRetriever(str(populated_media_db.db_path))
        docs = await retriever.retrieve("retrieval")
        assert docs, "Expected at least one document for the seeded media database"
        _assert_documents(docs, expected_source=DataSource.MEDIA_DB)

    @pytest.mark.asyncio
    async def test_respects_max_results(self, populated_media_db):
        config = RetrievalConfig(max_results=1)
        retriever = MediaDBRetriever(str(populated_media_db.db_path), config=config)
        docs = await retriever.retrieve("retrieval")
        assert len(docs) == 1

    @pytest.mark.asyncio
    async def test_media_type_filter_applies(self, populated_media_db):
        retriever = MediaDBRetriever(str(populated_media_db.db_path))
        docs = await retriever.retrieve("vector", media_type="video")
        assert docs, "Fixture seeds a video entry containing the word 'vector'"
        assert all(doc.metadata.get("media_type") == "video" for doc in docs)

    @pytest.mark.asyncio
    async def test_chunk_level_retrieval_late_chunks_media_when_media_has_no_stored_chunks(
        self,
        tmp_path: Path,
    ):
        db = _create_media_db(tmp_path)
        media_id, _, _ = db.add_media_with_keywords(
            title="weakness frieza saiyans chunk doc",
            media_type="transcript",
            content=(
                "This document includes the exact fallback phrase weakness frieza saiyans."
            ),
            keywords=["frieza", "weakness", "saiyans"],
        )

        retriever = MediaDBRetriever(
            db_path=str(db.db_path),
            config=RetrievalConfig(max_results=5, use_fts=True, use_vector=False, fts_level="chunk"),
            media_db=db,
            user_id="0",
        )

        docs = await retriever.retrieve("What weakness does Frieza reveal about the Saiyans?")

        assert docs
        assert docs[0].id != str(media_id)
        assert docs[0].metadata.get("media_id") == str(media_id)
        assert docs[0].metadata.get("media_type") == "transcript"
        assert docs[0].metadata.get("chunk_index") == 0
        assert docs[0].metadata.get("retrieval_mode") == "late_chunk"

    @pytest.mark.asyncio
    async def test_media_retrieval_retries_with_bounded_terms_after_strict_query_miss(self, tmp_path: Path, monkeypatch):
        db = _create_media_db(tmp_path)
        media_id, _, _ = db.add_media_with_keywords(
            title="weakness frieza saiyans doc",
            media_type="transcript",
            content=(
                "This document includes the exact fallback phrase weakness frieza saiyans."
            ),
            keywords=["frieza", "weakness", "saiyans"],
        )
        query = "what weakness does Frieza mention about the Saiyans during the fight"
        expected_fallback_query = _derive_bounded_media_term_query(query)
        assert expected_fallback_query == "weakness OR frieza OR saiyans"

        retriever = MediaDBRetriever(
            db_path=str(db.db_path),
            config=RetrievalConfig(max_results=5, use_fts=True, use_vector=False),
            media_db=db,
            user_id="0",
        )

        calls: list[dict[str, object]] = []

        def _spy_search_media(*args, **kwargs):
            calls.append({"args": args, "kwargs": kwargs})
            if len(calls) == 1:
                return [], 0
            return ([{
                "id": media_id,
                "title": "Goku Lands A Devastating One Inch Punch On Frieza",
                "content": (
                    "This document includes the exact fallback phrase weakness "
                    "frieza saiyans."
                ),
                "type": "video",
                "url": None,
                "ingestion_date": None,
                "transcription_model": None,
                "last_modified": None,
                "relevance_score": 0.0,
            }], 1)

        monkeypatch.setattr(retr_mod, "search_media", _spy_search_media)

        docs = await retriever.retrieve(query)

        assert docs
        assert str(media_id) in {doc.id for doc in docs}
        assert any("weakness frieza saiyans" in doc.content.lower() for doc in docs)
        assert len(calls) == 2
        assert calls[0]["kwargs"]["search_query"] == query
        assert calls[1]["kwargs"]["search_query"] == expected_fallback_query

    @pytest.mark.asyncio
    async def test_media_retrieval_fallback_handles_question_shaped_query_against_title_terms(
        self,
        tmp_path: Path,
        monkeypatch,
    ):
        db = _create_media_db(tmp_path)
        media_id, _, _ = db.add_media_with_keywords(
            title="Goku Lands A Devastating One-Inch Punch On Frieza",
            media_type="video",
            content=(
                "Kakarot spots Frieza's weakness and lands a devastating one-inch punch."
            ),
            keywords=["goku", "frieza", "punch"],
        )
        query = "Why was goku able to land a one inch punch on frieza?"
        expected_strict_query = retr_mod._sanitize_media_fts_query(query)
        expected_fallback_query = _derive_bounded_media_term_query(query)

        retriever = MediaDBRetriever(
            db_path=str(db.db_path),
            config=RetrievalConfig(max_results=5, use_fts=True, use_vector=False),
            media_db=db,
            user_id="0",
        )

        calls: list[dict[str, object]] = []
        real_search_media = retr_mod.search_media

        def _spy_search_media(*args, **kwargs):
            calls.append({"args": args, "kwargs": kwargs})
            if len(calls) == 1 and kwargs.get("search_query") == expected_strict_query:
                return [], 0
            return real_search_media(*args, **kwargs)

        monkeypatch.setattr(retr_mod, "search_media", _spy_search_media)

        docs = await retriever.retrieve(query)

        assert docs
        assert {doc.id for doc in docs} == {str(media_id)}
        assert len(calls) == 2
        assert calls[0]["kwargs"]["search_query"] == expected_strict_query
        assert calls[1]["kwargs"]["search_query"] == expected_fallback_query
        search_query = calls[1]["kwargs"]["search_query"]
        assert isinstance(search_query, str)
        assert "goku" in search_query.lower()
        assert "frieza" in search_query.lower()

    @pytest.mark.asyncio
    async def test_media_retrieval_does_not_fallback_when_rows_exist_but_docs_are_filtered_out(
        self,
        tmp_path: Path,
        monkeypatch,
    ):
        db = _create_media_db(tmp_path)
        db.add_media_with_keywords(
            title="row-presence doc",
            media_type="transcript",
            content="This row exists but will be filtered out after retrieval.",
            keywords=["row", "presence"],
        )

        retriever = MediaDBRetriever(
            db_path=str(db.db_path),
            config=RetrievalConfig(max_results=5, use_fts=True, use_vector=False),
            media_db=db,
            user_id="0",
        )

        calls: list[dict[str, object]] = []

        def _spy_search_media(*args, **kwargs):
            calls.append({"args": args, "kwargs": kwargs})
            return ([{
                "id": 1,
                "title": "row-presence doc",
                "content": "This row exists but will be filtered out after retrieval.",
                "type": "transcript",
                "url": None,
                "ingestion_date": None,
                "transcription_model": None,
                "last_modified": None,
                "relevance_score": 0.0,
            }], 1)

        monkeypatch.setattr(retr_mod, "search_media", _spy_search_media)
        monkeypatch.setattr(
            MediaDBRetriever,
            "_build_media_documents",
            lambda self, results, *, backend_type: [],
        )

        query = "What weakness does Frieza mention about the Saiyans during the fight?"
        expected_strict_query = retr_mod._sanitize_media_fts_query(query)

        docs = await retriever.retrieve(query)

        assert docs == []
        assert len(calls) == 1
        assert calls[0]["kwargs"]["search_query"] == expected_strict_query

    @pytest.mark.asyncio
    async def test_media_fallback_respects_allowed_media_ids(self, tmp_path: Path, monkeypatch):
        db = _create_media_db(tmp_path)
        allowed_media_id, allowed_uuid, _ = db.add_media_with_keywords(
            title="weakness frieza saiyans allowed doc",
            media_type="transcript",
            content=(
                "This document includes the exact fallback phrase weakness frieza saiyans."
            ),
            keywords=["frieza", "weakness", "saiyans"],
        )
        blocked_media_id, _, _ = db.add_media_with_keywords(
            title="weakness frieza saiyans blocked doc",
            media_type="transcript",
            content=(
                "This document includes the exact fallback phrase weakness frieza saiyans "
                "with blocked-only extra details."
            ),
            keywords=["frieza", "weakness", "saiyans"],
        )
        query = "What weakness does Frieza mention about the Saiyans during the fight?"
        expected_strict_query = retr_mod._sanitize_media_fts_query(query)
        expected_fallback_query = _derive_bounded_media_term_query(query)
        assert expected_fallback_query == "weakness OR frieza OR saiyans"

        retriever = MediaDBRetriever(
            db_path=str(db.db_path),
            config=RetrievalConfig(max_results=10, use_fts=True, use_vector=False),
            media_db=db,
            user_id="0",
        )

        calls: list[dict[str, object]] = []
        real_search_media = retr_mod.search_media

        def _spy_search_media(*args, **kwargs):
            calls.append({"args": args, "kwargs": kwargs})
            if len(calls) == 1:
                return [], 0
            return real_search_media(*args, **kwargs)

        monkeypatch.setattr(retr_mod, "search_media", _spy_search_media)

        docs = await retriever.retrieve(
            query,
            allowed_media_ids=[allowed_uuid],
        )

        assert {doc.id for doc in docs} == {str(allowed_media_id)}
        assert str(blocked_media_id) not in {doc.id for doc in docs}
        assert len(calls) == 2
        assert calls[0]["kwargs"]["search_query"] == expected_strict_query
        assert calls[1]["kwargs"]["search_query"] == expected_fallback_query
        assert calls[0]["kwargs"]["media_ids_filter"] == [allowed_uuid]
        assert calls[1]["kwargs"]["media_ids_filter"] == [allowed_uuid]

    @pytest.mark.asyncio
    async def test_chunk_level_retrieval_does_not_fall_back_when_chunk_rows_exist_but_docs_are_filtered_out(
        self,
        tmp_path: Path,
        monkeypatch,
    ):
        db = _create_media_db(tmp_path)
        db.add_media_with_keywords(
            title="Chunk row presence doc",
            media_type="transcript",
            content="Chunk row exists but will be filtered out after retrieval.",
            keywords=["chunk", "presence"],
            chunks=[
                {
                    "text": "Chunk row exists but will be filtered out after retrieval.",
                    "start_char": 0,
                    "end_char": 59,
                    "chunk_type": "text",
                    "metadata": {"speaker": "Narrator"},
                }
            ],
        )

        retriever = MediaDBRetriever(
            db_path=str(db.db_path),
            config=RetrievalConfig(max_results=5, use_fts=True, use_vector=False, fts_level="chunk"),
            media_db=db,
            user_id="0",
        )

        monkeypatch.setattr(
            MediaDBRetriever,
            "_retrieve_chunk_fts_with_stats",
            lambda self, query, media_type, **kwargs: ([], 1),
        )
        monkeypatch.setattr(
            MediaDBRetriever,
            "_retrieve_via_backend",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Media fallback should not run")),
        )

        docs = await retriever.retrieve("Chunk row exists but will be filtered out after retrieval.")

        assert docs == []

    @pytest.mark.asyncio
    async def test_chunk_level_retrieval_still_returns_chunk_documents_when_chunks_exist(self, tmp_path: Path):
        db = _create_media_db(tmp_path)
        content = "Alpha scouting report.\n\nVegeta calls out Frieza's weakness."
        start = content.index("Vegeta")
        end = start + len("Vegeta calls out Frieza's weakness.")
        media_id, _, _ = db.add_media_with_keywords(
            title="Chunked Frieza Doc",
            media_type="transcript",
            content=content,
            keywords=["frieza"],
            chunks=[
                {
                    "text": "Alpha scouting report.",
                    "start_char": 0,
                    "end_char": len("Alpha scouting report."),
                    "chunk_type": "text",
                    "metadata": {"speaker": "Narrator"},
                },
                {
                    "text": content[start:end],
                    "start_char": start,
                    "end_char": end,
                    "chunk_type": "text",
                    "metadata": {"speaker": "Vegeta"},
                }
            ],
        )
        db.ensure_chunk_fts()
        db.maybe_rebuild_chunk_fts_if_empty()

        retriever = MediaDBRetriever(
            db_path=str(db.db_path),
            config=RetrievalConfig(max_results=5, use_fts=True, use_vector=False, fts_level="chunk"),
            media_db=db,
            user_id="0",
        )

        docs = await retriever.retrieve("Vegeta", media_type="transcript")

        assert docs
        assert docs[0].metadata.get("media_id") == str(media_id)
        assert docs[0].metadata.get("chunk_index") == 1

    @pytest.mark.asyncio
    async def test_chunk_level_retrieval_prefers_transient_late_chunks_when_text_late_chunking_enabled(
        self,
        tmp_path: Path,
    ):
        db = _create_media_db(tmp_path)
        content = (
            "Goku closes the distance.\n\n"
            "Frieza drops his guard and Goku lands a one inch punch to the chest."
        )
        media_id, _, _ = db.add_media_with_keywords(
            title="Chunked Goku Frieza Doc",
            media_type="transcript",
            content=content,
            keywords=["goku", "frieza", "punch"],
            chunks=[
                {
                    "text": "Stored alpha chunk.",
                    "start_char": 0,
                    "end_char": len("Stored alpha chunk."),
                    "chunk_type": "text",
                    "metadata": {"speaker": "Narrator"},
                },
                {
                    "text": "Stored Frieza chunk that should be bypassed.",
                    "start_char": 20,
                    "end_char": 64,
                    "chunk_type": "text",
                    "metadata": {"speaker": "Narrator"},
                },
            ],
        )
        db.ensure_chunk_fts()
        db.maybe_rebuild_chunk_fts_if_empty()

        before_chunk_count = db.execute_query(
            "SELECT COUNT(*) FROM UnvectorizedMediaChunks WHERE media_id = ?",
            (media_id,),
        ).fetchone()[0]

        retriever = MediaDBRetriever(
            db_path=str(db.db_path),
            config=RetrievalConfig(
                max_results=5,
                use_fts=True,
                use_vector=False,
                fts_level="chunk",
                enable_text_late_chunking=True,
            ),
            media_db=db,
            user_id="0",
        )

        docs = await retriever.retrieve(
            "Why was goku able to land a one inch punch on frieza?",
            media_type="transcript",
        )

        after_chunk_count = db.execute_query(
            "SELECT COUNT(*) FROM UnvectorizedMediaChunks WHERE media_id = ?",
            (media_id,),
        ).fetchone()[0]

        assert docs
        assert docs[0].id.startswith(f"late_chunk:{media_id}:")
        assert docs[0].metadata.get("retrieval_mode") == "late_chunk"
        assert docs[0].metadata.get("media_id") == str(media_id)
        assert before_chunk_count == 2
        assert after_chunk_count == before_chunk_count

    @pytest.mark.asyncio
    async def test_chunk_level_retrieval_uses_custom_text_late_chunking_knobs(
        self,
        tmp_path: Path,
        monkeypatch,
    ):
        db = _create_media_db(tmp_path)
        content = (
            "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu. "
            "Nu xi omicron pi rho sigma tau upsilon phi chi psi omega."
        )
        media_id, _, _ = db.add_media_with_keywords(
            title="Chunked Knob Control Doc",
            media_type="transcript",
            content=content,
            keywords=["alpha", "omega"],
            chunks=[
                {
                    "text": "Persisted chunk that should be bypassed.",
                    "start_char": 0,
                    "end_char": 39,
                    "chunk_type": "text",
                    "metadata": {"speaker": "Narrator"},
                },
            ],
        )
        db.ensure_chunk_fts()
        db.maybe_rebuild_chunk_fts_if_empty()

        captured: dict[str, object] = {}

        from tldw_Server_API.app.core.Chunking import chunker as chunker_mod

        real_chunk_text_hierarchical_flat = chunker_mod.Chunker.chunk_text_hierarchical_flat

        def _spy_chunk_text_hierarchical_flat(self, text, *, method, max_size, overlap, language=None, template=None):
            captured.update(
                {
                    "method": method,
                    "max_size": max_size,
                    "overlap": overlap,
                    "language": language,
                }
            )
            return real_chunk_text_hierarchical_flat(
                self,
                text,
                method=method,
                max_size=max_size,
                overlap=overlap,
                language=language,
                template=template,
            )

        monkeypatch.setattr(chunker_mod.Chunker, "chunk_text_hierarchical_flat", _spy_chunk_text_hierarchical_flat)

        retriever = MediaDBRetriever(
            db_path=str(db.db_path),
            config=RetrievalConfig(
                max_results=5,
                use_fts=True,
                use_vector=False,
                fts_level="chunk",
                enable_text_late_chunking=True,
                chunk_method="words",
                chunk_size=6,
                chunk_overlap=2,
                chunk_language="en",
            ),
            media_db=db,
            user_id="0",
        )

        docs = await retriever.retrieve("alpha omega", media_type="transcript")

        assert docs
        assert docs[0].id.startswith(f"late_chunk:{media_id}:")
        assert captured == {
            "method": "words",
            "max_size": 6,
            "overlap": 2,
            "language": "en",
        }

    @pytest.mark.asyncio
    async def test_chunk_level_late_chunking_ranks_typo_query_to_matching_media_entity(
        self,
        tmp_path: Path,
    ):
        db = _create_media_db(tmp_path)
        target_media_id, _, _ = db.add_media_with_keywords(
            title="Goku Lands A Devastating One-Inch Punch On Frieza",
            media_type="video",
            content=(
                "Frieza boasts about his new golden form. "
                "Goku explains that the new form is burning through more power than "
                "Frieza can supply because he rushed into the fight before he was "
                "used to regulating it."
            ),
            keywords=["goku", "frieza", "golden", "form", "power"],
        )
        db.add_media_with_keywords(
            title="Generic issue review",
            media_type="video",
            content=(
                "This review discusses an issue with a new form and generic product feedback."
            ),
            keywords=["issue", "new", "form"],
        )
        db.add_media_with_keywords(
            title="Another form explainer",
            media_type="video",
            content=(
                "A broad explainer covering issue triage and alternate form handling."
            ),
            keywords=["issue", "form", "handling"],
        )

        retriever = MediaDBRetriever(
            db_path=str(db.db_path),
            config=RetrievalConfig(
                max_results=5,
                min_score=0.2,
                use_fts=True,
                use_vector=False,
                fts_level="chunk",
                enable_text_late_chunking=True,
            ),
            media_db=db,
            user_id="0",
        )

        docs = await retriever.retrieve("what was the issue with friezes new form")

        assert docs
        assert docs[0].metadata.get("media_id") == str(target_media_id)
        assert docs[0].metadata.get("retrieval_mode") == "late_chunk"
        assert "burning through more power" in docs[0].content.lower()

    @pytest.mark.asyncio
    async def test_chunk_level_retrieval_respects_uuid_allowed_media_ids_without_falling_back(
        self,
        tmp_path: Path,
        monkeypatch,
    ):
        db = _create_media_db(tmp_path)
        content = "Alpha scouting report.\n\nVegeta calls out Frieza's weakness."
        start = content.index("Vegeta")
        end = start + len("Vegeta calls out Frieza's weakness.")
        media_id, media_uuid, _ = db.add_media_with_keywords(
            title="Chunked Frieza UUID Doc",
            media_type="transcript",
            content=content,
            keywords=["frieza"],
            chunks=[
                {
                    "text": "Alpha scouting report.",
                    "start_char": 0,
                    "end_char": len("Alpha scouting report."),
                    "chunk_type": "text",
                    "metadata": {"speaker": "Narrator"},
                },
                {
                    "text": content[start:end],
                    "start_char": start,
                    "end_char": end,
                    "chunk_type": "text",
                    "metadata": {"speaker": "Vegeta"},
                },
            ],
        )
        db.ensure_chunk_fts()
        db.maybe_rebuild_chunk_fts_if_empty()

        retriever = MediaDBRetriever(
            db_path=str(db.db_path),
            config=RetrievalConfig(max_results=5, use_fts=True, use_vector=False, fts_level="chunk"),
            media_db=db,
            user_id="0",
        )

        monkeypatch.setattr(
            MediaDBRetriever,
            "_retrieve_via_backend",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Media fallback should not run")),
        )

        docs = await retriever.retrieve("Vegeta", allowed_media_ids=[media_uuid])

        assert docs
        assert all(doc.metadata.get("media_id") == str(media_id) for doc in docs)
        assert all(doc.metadata.get("chunk_index") == 1 for doc in docs)
        assert all(doc.id != str(media_id) for doc in docs)

    def test_attach_media_db_uses_shared_factory(self, monkeypatch, tmp_path):
        import tldw_Server_API.app.core.RAG.rag_service.database_retrievers as retr_mod

        events: list[tuple[str, object]] = []

        class _FakeDb:
            def close_connection(self):
                events.append(("close", None))

        def _fake_create_media_database(client_id, **kwargs):
            events.append(("create", client_id))
            events.append(("kwargs", kwargs))
            return _FakeDb()

        monkeypatch.setattr(retr_mod, "create_media_database", _fake_create_media_database)
        monkeypatch.setattr(retr_mod.MediaDBRetriever, "_initialize_vector_store", lambda self: None)

        retriever = retr_mod.MediaDBRetriever(str(tmp_path / "media.db"))

        try:
            assert retriever._own_media_db is True
            assert isinstance(retriever.media_db, _FakeDb)
            assert retriever._db_adapter is retriever.media_db
            assert events[:2] == [
                ("create", "rag_service"),
                ("kwargs", {"db_path": str((tmp_path / "media.db").resolve())}),
            ]
        finally:
            retriever.close()

        assert ("close", None) in events

    def test_attach_media_db_propagates_factory_configuration_errors(self, monkeypatch, tmp_path):
        import tldw_Server_API.app.core.RAG.rag_service.database_retrievers as retr_mod

        monkeypatch.setattr(
            retr_mod,
            "create_media_database",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(MediaDatabaseError("bad config")),
        )
        monkeypatch.setattr(retr_mod.MediaDBRetriever, "_initialize_vector_store", lambda self: None)

        with pytest.raises(MediaDatabaseError):
            retr_mod.MediaDBRetriever(str(tmp_path / "media.db"))


@pytest.mark.unit
class TestMultiDatabaseRetriever:
    @pytest.mark.asyncio
    async def test_retrieve_uses_media_db_when_present(self, populated_media_db):
        db_paths = {"media_db": str(populated_media_db.db_path)}
        retriever = MultiDatabaseRetriever(db_paths, user_id="test-user")
        config = RetrievalConfig(max_results=3, use_fts=True, use_vector=False, include_metadata=True)
        docs = await retriever.retrieve("retrieval", sources=[DataSource.MEDIA_DB], config=config)
        assert docs
        _assert_documents(docs, expected_source=DataSource.MEDIA_DB)
        scores = [doc.score for doc in docs]
        assert scores == sorted(scores, reverse=True)
        assert len(docs) <= 3

    @pytest.mark.asyncio
    async def test_retrieve_ignores_unknown_sources(self, populated_media_db):
        db_paths = {"media_db": str(populated_media_db.db_path)}
        retriever = MultiDatabaseRetriever(db_paths, user_id="test-user")
        docs = await retriever.retrieve("retrieval", sources=["nonexistent_source"])  # type: ignore[arg-type]
        assert docs == []

    @pytest.mark.asyncio
    async def test_retrieve_uses_media_adapter_without_sqlite_path(self, monkeypatch):
        fake_media_db = SimpleNamespace(
            backend_type=BackendType.POSTGRESQL,
            get_document_version=lambda **kwargs: None,
        )
        search_calls: list[tuple[object, dict[str, object]]] = []

        monkeypatch.setattr(retr_mod.MediaDBRetriever, "_initialize_vector_store", lambda self: None)

        def _fake_search_media(media_db, **kwargs):
            search_calls.append((media_db, kwargs))
            return (
                [
                    {
                        "id": 101,
                        "title": "Adapter-backed media",
                        "content": "retrieval through adapter only",
                        "type": "article",
                        "url": "https://example.com/item",
                        "ingestion_date": "2025-01-01T00:00:00",
                        "transcription_model": None,
                        "last_modified": "2025-01-02T00:00:00",
                        "rank": 0.9,
                    }
                ],
                1,
            )

        monkeypatch.setattr(retr_mod, "search_media", _fake_search_media)

        retriever = retr_mod.MultiDatabaseRetriever({}, user_id="test-user", media_db=fake_media_db)
        config = retr_mod.RetrievalConfig(
            max_results=3,
            use_fts=True,
            use_vector=False,
            include_metadata=True,
        )

        docs = await retriever.retrieve("adapter", sources=[DataSource.MEDIA_DB], config=config)

        assert docs
        assert docs[0].id == "101"
        assert docs[0].source == DataSource.MEDIA_DB
        assert docs[0].metadata["source"] == "media_db"
        assert search_calls and search_calls[0][0] is fake_media_db


@pytest.mark.unit
def test_claims_retriever_attach_uses_shared_factory(monkeypatch, tmp_path):
    import tldw_Server_API.app.core.RAG.rag_service.database_retrievers as retr_mod

    events: list[tuple[str, object]] = []

    class _FakeDb:
        def close_connection(self):
            events.append(("close", None))

    def _fake_create_media_database(client_id, **kwargs):
        events.append(("create", client_id))
        events.append(("kwargs", kwargs))
        return _FakeDb()

    monkeypatch.setattr(retr_mod, "create_media_database", _fake_create_media_database)

    retriever = retr_mod.ClaimsRetriever(str(tmp_path / "claims.db"))

    try:
        assert retriever._own_media_db is True
        assert isinstance(retriever.media_db, _FakeDb)
        assert retriever._db_adapter is retriever.media_db
        assert events[:2] == [
            ("create", "rag_service"),
            ("kwargs", {"db_path": str((tmp_path / "claims.db").resolve())}),
        ]
    finally:
        retriever.close()

    assert ("close", None) in events


@pytest.mark.unit
def test_claims_retriever_attach_propagates_factory_configuration_errors(monkeypatch, tmp_path):
    import tldw_Server_API.app.core.RAG.rag_service.database_retrievers as retr_mod

    monkeypatch.setattr(
        retr_mod,
        "create_media_database",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("bad path")),
    )

    with pytest.raises(ValueError):
        retr_mod.ClaimsRetriever(str(tmp_path / "claims.db"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_documents(docs: Iterable[Document], *, expected_source: DataSource) -> None:
    for doc in docs:
        assert isinstance(doc, Document)
        assert doc.source == expected_source
        assert isinstance(doc.content, str) and doc.content
        assert isinstance(doc.metadata, dict)
        assert isinstance(doc.score, float)


def _create_media_db(tmp_path: Path) -> MediaDatabase:
    db_path = tmp_path / "media.db"
    db = MediaDatabase(db_path=str(db_path), client_id="pytest")
    db.initialize_db()
    return db


class TestCrossSourceFusion:
    """Sources do not share a score scale, so they may not be sorted together.

    Across the retrievers in this module `score` is min-max normalised (media, chunk
    FTS, vector), a constant 1.0 (both notes paths), a constant 0.5 (chat history,
    character cards, SQL) or a constant 0.6/0.4 (claims). The old global sort compared
    those numbers directly and the constants won. See ADR-053.
    """

    @staticmethod
    def _mdr() -> MultiDatabaseRetriever:
        return MultiDatabaseRetriever({}, user_id="test-user")

    @pytest.mark.unit
    def test_constant_scored_notes_no_longer_crowd_out_media(self) -> None:
        """The review's scenario, which returned zero media documents.

        sources=["media_db","notes"], top_k=10, an include list of 20 note ids.
        _retrieve_allowed_notes_via_sql returns notes ordered by last_modified with no
        text match required at all and stamps every one score=1.0, while media is
        min-max normalised so exactly one media document reaches 1.0. The global sort
        put all 20 notes at or above every media document and the top-10 cut returned
        notes only -- including over the best BM25 matches -- after which generation
        answered from documents never scored for relevance.
        """
        notes = [
            Document(id=f"note{i}", content="c", source=DataSource.NOTES, metadata={}, score=1.0)
            for i in range(20)
        ]
        media = [
            Document(
                id=f"media{i}",
                content="c",
                source=DataSource.MEDIA_DB,
                metadata={},
                score=1.0 - i * 0.1,
            )
            for i in range(10)
        ]

        # What the old global sort produced.
        old_top10 = sorted(notes + media, key=lambda d: d.score, reverse=True)[:10]
        assert all(d.id.startswith("note") for d in old_top10)

        fused = self._mdr()._order_across_sources([notes, media], notes + media)[:10]

        assert any(d.id.startswith("media") for d in fused), "media was shut out again"
        # Rank-based fusion interleaves the two sources rather than picking a winner.
        assert sum(1 for d in fused if d.id.startswith("media")) >= 4
        assert sum(1 for d in fused if d.id.startswith("note")) >= 4
        # Each source keeps its own internal order.
        assert [d.id for d in fused if d.id.startswith("media")] == sorted(
            [d.id for d in fused if d.id.startswith("media")],
            key=lambda i: int(i.removeprefix("media")),
        )

    @pytest.mark.unit
    def test_best_hit_of_each_source_is_not_decided_by_insertion_order(self) -> None:
        """min-max maps every source's best hit to exactly 1.0, and list.sort is stable.

        The top slot therefore used to go to whichever source happened to be inserted
        into the dict first, not to the better match.
        """
        a = [Document(id="a1", content="c", source=DataSource.MEDIA_DB, metadata={}, score=1.0)]
        b = [Document(id="b1", content="c", source=DataSource.NOTES, metadata={}, score=1.0)]

        forward = self._mdr()._order_across_sources([a, b], a + b)
        backward = self._mdr()._order_across_sources([b, a], b + a)

        # Genuinely tied at rank 1 in both orderings, so both carry the same score
        # rather than one being arbitrarily promoted above the other.
        assert forward[0].score == forward[1].score
        assert backward[0].score == backward[1].score

    @pytest.mark.unit
    def test_scores_stay_in_zero_to_one(self) -> None:
        """Callers depend on the range.

        unified_pipeline re-sorts by score and caps to top_k in three places and
        applies min(1.0, score * 1.1 + 0.02); Research/providers/local.py returns the
        value in an API response. Raw RRF scores (~0.016 at rank 1) would survive the
        re-sorts but break both of those.
        """
        a = [
            Document(id=f"a{i}", content="c", source=DataSource.MEDIA_DB, metadata={}, score=0.5)
            for i in range(5)
        ]
        b = [
            Document(id=f"b{i}", content="c", source=DataSource.NOTES, metadata={}, score=0.5)
            for i in range(5)
        ]

        fused = self._mdr()._order_across_sources([a, b], a + b)

        assert fused[0].score == pytest.approx(1.0)
        assert all(0.0 < d.score <= 1.0 for d in fused)
        scores = [d.score for d in fused]
        assert scores == sorted(scores, reverse=True), "re-sorting by score must preserve fusion"

    @pytest.mark.unit
    def test_single_source_scores_are_left_alone(self) -> None:
        """There is nothing to fuse, and rank-based scores would lose fidelity."""
        docs = [
            Document(id="a", content="c", source=DataSource.MEDIA_DB, metadata={}, score=0.9),
            Document(id="b", content="c", source=DataSource.MEDIA_DB, metadata={}, score=0.3),
        ]

        out = self._mdr()._order_across_sources([docs], list(docs))

        assert [(d.id, d.score) for d in out] == [("a", 0.9), ("b", 0.3)]

    @pytest.mark.unit
    def test_no_sources_is_empty(self) -> None:
        assert self._mdr()._order_across_sources([], []) == []

    @pytest.mark.unit
    def test_document_in_two_sources_is_returned_once_and_ranked_up(self) -> None:
        """Standard RRF: agreement between sources is evidence, not duplication."""
        shared = Document(id="dup", content="c", source=DataSource.MEDIA_DB, metadata={}, score=0.4)
        a = [
            Document(id="a1", content="c", source=DataSource.MEDIA_DB, metadata={}, score=0.9),
            shared,
        ]
        b = [
            Document(id="b1", content="c", source=DataSource.NOTES, metadata={}, score=0.9),
            Document(id="dup", content="c", source=DataSource.NOTES, metadata={}, score=0.4),
        ]

        fused = self._mdr()._order_across_sources([a, b], a + b)

        assert [d.id for d in fused].count("dup") == 1
        # Rank 2 in both beats rank 1 in only one: 2/62 > 1/61.
        assert fused[0].id == "dup"

    @pytest.mark.asyncio
    async def test_retrieve_fuses_across_two_stubbed_sources(self) -> None:
        """End to end through retrieve(), including the max_results cap."""

        class _Stub:
            def __init__(self, docs: list[Document]) -> None:
                self._docs = docs
                self.config = None

            async def retrieve(self, query: str, **kwargs: object) -> list[Document]:
                return list(self._docs)

        notes = [
            Document(id=f"n{i}", content="c", source=DataSource.NOTES, metadata={}, score=1.0)
            for i in range(20)
        ]
        media = [
            Document(
                id=f"m{i}",
                content="c",
                source=DataSource.MEDIA_DB,
                metadata={},
                score=1.0 - i * 0.1,
            )
            for i in range(10)
        ]

        retriever = self._mdr()
        retriever.retrievers = {
            DataSource.MEDIA_DB: _Stub(media),
            DataSource.NOTES: _Stub(notes),
        }

        docs = await retriever.retrieve(
            "q",
            sources=[DataSource.MEDIA_DB, DataSource.NOTES],
            config=RetrievalConfig(max_results=10),
        )

        assert len(docs) == 10
        # `any media at all` is too weak to guard this: the old stable global sort left
        # exactly one media document (the single one min-max mapped to 1.0) above the
        # twenty constant-1.0 notes, so it satisfied `any` while still shutting media
        # out of the other nine slots. Fusion must interleave.
        assert sum(1 for d in docs if d.id.startswith("m")) >= 4
        assert sum(1 for d in docs if d.id.startswith("n")) >= 4
        scores = [d.score for d in docs]
        assert scores == sorted(scores, reverse=True)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_evaluation_corpus_retrieval_uses_the_effective_top_k_and_alpha() -> None:
    """The corpus index gets the run's mutated knobs (state), not the request's (rcfg)."""
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.retrieval import run_retrieval
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.run_config import RagRunConfig
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.run_state import PipelineState

    class Recorder:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        async def aretrieve(self, **kwargs):
            self.calls.append(kwargs)
            return []

    recorder = Recorder()
    rcfg = RagRunConfig.from_kwargs(query="q", top_k=10, hybrid_alpha=0.7, evaluation_corpus_index=recorder)
    state = PipelineState(rcfg)
    state.top_k = 3
    state.hybrid_alpha = 0.2
    state.retrieval_query = "q"
    state.result = SimpleNamespace(documents=None)

    await run_retrieval(rcfg, state)

    assert recorder.calls == [{"owner": None, "query": "q", "mode": "hybrid", "limit": 3, "alpha": 0.2}]
    assert state.base_retrieval_executed is True
