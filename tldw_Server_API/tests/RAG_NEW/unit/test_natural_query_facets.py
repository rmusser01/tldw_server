"""Natural questions retain distinct evidence facets through the public pipeline."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import (
    MediaDBRetriever,
    RetrievalConfig,
    _derive_bounded_media_term_query,
    _natural_media_chunk_query,
    _score_natural_media_chunk,
)

QUESTION = (
    "What changes does the Department of Transport chapter propose to BXA supervision "
    "and the review of active investigations? Cite the relevant printed and PDF pages, "
    "and attribute these recommendations to the document rather than presenting them as enacted law."
)


@pytest.mark.parametrize("punctuation", ["?", ""])
def test_citation_formatting_does_not_replace_explicit_acronym_facets(punctuation):
    terms = _derive_bounded_media_term_query(QUESTION.replace("?", punctuation), max_terms=32)
    assert "bxa" in terms.split(" OR ")
    assert set(terms.split(" OR ")).isdisjoint({"cite", "relevant", "printed", "pdf", "pages", "attribute", "enacted"})


@pytest.mark.parametrize("acronym", ["UN", "EPA", "NHS"])
def test_explicit_short_organization_acronyms_are_retained(acronym):
    terms = _derive_bounded_media_term_query(f"What oversight changes does {acronym} propose?", max_terms=8)
    assert acronym.lower() in terms.split(" OR ")


def test_fiscal_years_match_source_spacing_without_losing_digits():
    terms = _derive_bounded_media_term_query("Trace authorizations from FY2007 to FY2014 and FY2022", max_terms=12)
    assert {"2007", "2014", "2022"} <= set(terms.split(" OR "))
    assert {"fy2007", "2007"} <= set(_natural_media_chunk_query(terms.split(" OR ")).split(" OR "))
    assert _score_natural_media_chunk("Fiscal year (FY) 2007 to FY 2014", {}, ["2007", "2014"], .5) > (
        _score_natural_media_chunk("Fiscal year (FY) 2008 to FY 2015", {}, ["2007", "2014"], .5)
    )


def test_compound_topic_in_plural_outranks_disconnected_singular_mentions():
    terms = ["regional", "office", "authority", "conservative"]
    direct = "Restore authority to the regional offices. Some conservatives disagree."
    noise = "Regional counsel works with the office of conservative legal authority."
    assert _score_natural_media_chunk(direct, {}, terms, .5) > _score_natural_media_chunk(noise, {}, terms, .5)


def test_comparison_prefers_topical_counterpoint_over_incidental_reference():
    terms = ["agree", "public", "financing", "libraries"]
    direct = "However, libraries can obtain financing privately."
    neutral = "Generally, libraries can obtain financing privately."
    assert _score_natural_media_chunk(direct, {}, terms, .5) > _score_natural_media_chunk(neutral, {}, terms, .5)
    assert _score_natural_media_chunk(direct, {}, terms[1:], .5) == _score_natural_media_chunk(neutral, {}, terms[1:], .5)


@pytest.mark.parametrize("same_source,gap,opening,expected", [
    (True, 54, "and publishing survey data.", True),
    (False, 54, "and publishing survey data.", False),
    (True, 900, "and publishing survey data.", False),
    (True, 54, "The agency publishes survey data.", False),
    (True, 2, "Some workers, however, oppose survey data collection.", True),
])
def test_fragment_ranking_keeps_real_evidence_ranges(same_source, gap, opening, expected):
    from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import _rank_media_fragments
    from tldw_Server_API.app.core.RAG.rag_service.types import Document

    lead = Document(id="lead", content="The agency should be collecting,", score=.3,
                    metadata={"media_id": 1}, start_char=0, end_char=32)
    next_doc = Document(id="next", content=opening, score=.8, metadata={"media_id": 1 if same_source else 2},
                        start_char=32 + gap, end_char=32 + gap + len(opening))
    noise = Document(id="other", content="Unrelated topic.", metadata={}, score=.6)
    ranked = _rank_media_fragments([noise, next_doc, lead], ["alternative", "agency", "survey", "data"])
    assert (lead in ranked[:2]) is expected
    assert [(d.id, d.start_char, d.end_char) for d in ranked if d.id == "lead"] == [("lead", 0, 32)]


def test_page_header_does_not_hide_the_start_of_a_continued_sentence():
    from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import _rank_media_fragments
    from tldw_Server_API.app.core.RAG.rag_service.types import Document

    def fragment(text, start, page, score):
        return Document(id=str(start), content=text, score=score, start_char=start, end_char=start + len(text),
                        metadata={"media_id": 1, "page_number": page})

    lead = fragment("The agency collects,", 0, 12, .25)
    header = fragment("Department of Transport", 31, 13, .3)
    tail = fragment("and publishes survey data.", 56, 13, .8)
    noise = fragment("Publication statistics.", 160, 14, .5)
    ranking = _rank_media_fragments([header, noise, tail, lead], ["survey", "data"])
    assert ranking[:2] == [tail, lead]


def test_ordinary_short_words_and_standalone_formatting_are_not_promoted():
    terms = _derive_bounded_media_term_query("What transport changes does the lab propose for the new bus? Cite the relevant PDF pages.", max_terms=32)
    assert set(terms.split(" OR ")).isdisjoint({"lab", "new", "bus", "pdf"})


@given(st.lists(st.sampled_from(["UN", "EPA", "NHS", "IRS", "BXA"]), min_size=1, max_size=40),
       st.integers(min_value=2, max_value=32))
def test_acronym_terms_remain_unique_and_bounded(acronyms, limit):
    query = f"What oversight changes do {' '.join(acronyms)} propose? Cite the relevant printed and PDF pages."
    terms = _derive_bounded_media_term_query(query, max_terms=limit).split(" OR ")
    assert len(terms) == len(set(terms)) <= limit
    assert set(terms) <= {"oversight", "changes", *(word.lower() for word in acronyms)}


@pytest.fixture
def multifacet_source(media_database):
    review = (
        "Conduct a comprehensive review of all major active BXA investigations and activities. "
        "End activities outside its mandate and publish the findings after independent review. "
        "Qualified appointees should catalogue concerns and report to the department leadership. "
        "This proposal describes future administrative responsibilities and leaves existing safeguards in place."
    )
    offices = (
        "Place BXA under the general supervision of the Northern Directorate and the Southern Directorate. "
        "The two receiving offices should coordinate operational decisions, maintain independent records, "
        "and publish regular findings about their responsibilities. "
        "This proposed structure preserves institutional expertise while ensuring clear lines of responsibility "
        "and consistent communication between each receiving office and senior leadership."
    )
    formatting = [
        f"Appendix {index}: Relevant printed pages attribute recommendations to the document rather than "
        "presenting them as enacted law. Cite the relevant pages and provide careful attribution. "
        "The supporting material explains how contributors should format citations, footnotes, and source references."
        for index in range(9)
    ]
    passages = [*formatting, review, "Unrelated background material. " * 70, offices]
    content = "\n\n".join(passages)
    chunks = []
    offset = 0
    for text in passages:
        chunks.append({"text": text, "start_char": offset, "end_char": offset + len(text), "chunk_type": "text"})
        offset += len(text) + 2
    media_id, _, _ = media_database.add_media_with_keywords(
        title="Transport policy proposals", media_type="document", content=content, keywords=[],
        chunks=chunks, owner_user_id=1,
        safe_metadata=json.dumps({
            "page_map": [{"page_number": 1, "start_char": 0, "end_char": len(content), "printed_page_label": "21"}],
            "page_map_content_hash": hashlib.sha256(content.encode()).hexdigest(),
        }),
    )
    return media_id, content, review, offices


@pytest.mark.asyncio
async def test_persisted_search_keeps_both_facets_beyond_parent_context_budget(media_database, multifacet_source):
    media_id, _, review, offices = multifacet_source
    retriever = MediaDBRetriever(str(media_database.db_path), media_db=media_database, config=RetrievalConfig(
        max_results=8, min_score=.2, use_vector=False, fts_level="chunk",
    ))
    docs = await retriever.retrieve(QUESTION.replace("?", ""), allowed_media_ids=[media_id])
    assert {review, offices}.issubset({doc.content for doc in docs})


@pytest.mark.asyncio
async def test_public_pipeline_retains_both_facets_and_exact_scoped_pages(media_database, multifacet_source, monkeypatch):
    from fastapi import BackgroundTasks
    from starlette.requests import Request

    from tldw_Server_API.app.api.v1.endpoints import rag_unified as endpoint
    from tldw_Server_API.app.api.v1.schemas.rag_schemas_unified import UnifiedRAGRequest
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.core.Monitoring import topic_monitoring_service
    from tldw_Server_API.app.core.RAG.rag_service import transport
    from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as pipeline
    from tldw_Server_API.app.core.RAG.rag_service.security_filters import SecurityFilters

    media_id, content, review, offices = multifacet_source
    monkeypatch.setattr(DatabasePaths, "get_kanban_db_path", Mock(side_effect=FileNotFoundError("No Kanban fixture")))
    monkeypatch.setattr(transport, "log_rag_queries_for_org_context", AsyncMock())
    monkeypatch.setattr(topic_monitoring_service, "get_topic_monitoring_service",
                        lambda: SimpleNamespace(schedule_evaluate_and_alert=lambda **kwargs: None))
    monkeypatch.setattr(pipeline, "SecurityFilter", lambda: SecurityFilters(enable_audit_logging=False))
    monkeypatch.setattr(pipeline, "create_reranker", lambda *args, **kwargs: SimpleNamespace(
        rerank=AsyncMock(side_effect=lambda query, docs: docs)))
    monkeypatch.setattr(pipeline, "spell_check_query", AsyncMock(side_effect=lambda query: query.replace("?", "")))
    # Model/index availability is the controlled environmental failure. The
    # public dispatcher, persisted FTS retrieval and all downstream filters run.
    monkeypatch.setattr(MediaDBRetriever, "_initialize_vector_store", lambda self: None)
    request = UnifiedRAGRequest(
        query=QUESTION, sources=["media_db"], include_media_ids=[media_id], search_mode="hybrid",
        fts_level="chunk", top_k=8, min_score=.2, enable_generation=False, enable_cache=True,
        expand_query=False, enable_query_decomposition=False, enable_document_grading=False,
        enable_query_rewriting_loop=False,
        spell_check=True, enable_parent_expansion=True, parent_context_size=500,
        include_sibling_chunks=True, sibling_window=1, enable_security_filter=True,
        sensitivity_level="internal", enable_content_policy_filter=True, enable_injection_filter=True,
        enable_reranking=True, reranking_strategy="flashrank", enable_pre_retrieval_clarification=False,
    )
    with scoped_context(user_id=1, is_admin=True):
        response = await endpoint.unified_search_endpoint(
            request_raw=Request({"type": "http", "method": "POST", "path": "/api/v1/rag/search", "headers": []}),
            request=request, background_tasks=BackgroundTasks(),
            current_user=User(id=1, username="test-admin", is_admin=True), media_db=media_database,
            chacha_db=None, prompts_db=None, collections_db=None,
        )
    docs = response.model_dump()["documents"]
    assert all(any(facet in doc["content"] for doc in docs) for facet in (review, offices))
    assert all(doc["content"] == content[doc["metadata"]["start_char"]:doc["metadata"]["end_char"]] for doc in docs)
    assert all(doc["metadata"]["page_spans"][0]["printed_page_label"] == "21" for doc in docs)
    # This fixture deliberately makes vector retrieval unavailable. The caller
    # must see the degraded-search warning even when both lexical facets match.
    assert response.errors == [
        "Vector search unavailable. Use text search while you check the embedding model and rebuild the source index."
    ]


@pytest.mark.asyncio
async def test_comparison_keeps_role_and_direct_agency_statement(media_database):
    """A crowded first facet must not crowd the second out of hybrid search."""
    role = "The service coordinator has a dual role managing both regional and local teams."
    policy = "The steering group reviews operations. ACB should present one position for the Governor."
    noise = [
        f"Regional service coordinator staff briefing {index} concerns the Governor and departments. " * 3
        for index in range(135)
    ]
    chunks = []
    content = ""
    for text in [*noise, role, policy]:
        chunks.append({"text": text, "start_char": len(content), "end_char": len(content) + len(text),
                       "chunk_type": "text", "metadata": {"section_title": "Service Coordinator" if text == role else ""}})
        content += text + "\n\n"
    media_id, _, _ = media_database.add_media_with_keywords(
        title="Operations", media_type="document", content=content, keywords=[], chunks=chunks, owner_user_id=1,
    )
    retriever = MediaDBRetriever(str(media_database.db_path), media_db=media_database, config=RetrievalConfig(
        max_results=8, min_score=.2, use_vector=False, fts_level="chunk",
    ))
    query = "Compare how the regional service coordinator and ACB align departments with the Governor."
    docs = await retriever.retrieve(query, allowed_media_ids=[media_id])
    assert {role, policy} <= {doc.content for doc in docs[:4]}
    assert len({doc.id for doc in docs}) == len(docs) <= 8
    assert all(content[doc.start_char:doc.end_char] == doc.content for doc in docs)


@pytest.mark.parametrize("locator", ["section 45(c)(2)", "§ 311(b)(ii)", "Section 12.3(A)"])
def test_statutory_locators_are_not_boolean_expressions(locator):
    from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import _has_explicit_fts_syntax

    assert not _has_explicit_fts_syntax(f"What are the exceptions under {locator}?")
    for expr in ('"permit"', 'fee OR tax', '(permit)', 'title:water', 'fee*', 'NEAR(permit tax)', '(a OR b)'):
        assert _has_explicit_fts_syntax(f"{locator} {expr}")


POLICY = "The Northern Directorate keeps supervision of the bureau and sets the carbon tax rate."


def add_policy(database, *, title="Transport policy proposals", content=POLICY, stored_chunks=True):
    chunks = [{"text": content, "start_char": 0, "end_char": len(content), "chunk_type": "text"}] if stored_chunks else None
    media_id, _, _ = database.add_media_with_keywords(
        title=title, media_type="document", content=content, keywords=[], chunks=chunks, owner_user_id=1,
    )
    return media_id


def media_retriever(database, fts_level="chunk", **config):
    return MediaDBRetriever(str(database.db_path), media_db=database, config=RetrievalConfig(
        max_results=5, use_vector=False, fts_level=fts_level, **config,
    ))


@pytest.mark.asyncio
@pytest.mark.parametrize("question", [
    "How will supervision of the bureau change? See https://example.org/x",
    "How does std::vector relate to supervision of the bureau?",
    "Re:supervision of the bureau",
    "supervision?",
    "unknownfield:supervision",
    "NOT sure what supervision means",
    'What does the " mean for supervision?',
    "* What is supervision?",
])
@pytest.mark.parametrize("level", ["chunk", "media"])
async def test_text_that_resembles_search_syntax_does_not_fail_the_search(media_database, question, level):
    add_policy(media_database)
    docs = await media_retriever(media_database, level).retrieve(question)
    assert len(docs) == 1 and POLICY in docs[0].content


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["???", '"', '""', "()", "* ^", "* penguins", "foo.bar", "https://example.org/x"])
async def test_text_without_a_match_finds_nothing_instead_of_failing(media_database, text):
    add_policy(media_database)
    assert await media_retriever(media_database).retrieve(text) == []
    result = await chunk_search(media_database, text)
    assert (result.documents, result.errors) == ([], [])


@pytest.mark.asyncio
@pytest.mark.parametrize("source,found", [("user", False), ("auto", True)])
async def test_only_a_date_range_the_user_set_limits_the_text_fallback(media_database, source, found):
    add_policy(media_database)
    options = {"enable_date_filter": True, "date_range": {"start": "2001-01-01", "end": "2001-12-31"}}
    question = "supervision"
    if source == "auto":
        options, question = {"auto_temporal_filters": True}, "supervision in 2001"
    result = await chunk_search(media_database, question, **options)
    assert bool(result.documents) is found


@pytest.mark.asyncio
@pytest.mark.parametrize("fts_level", ["media", "chunk"])
@pytest.mark.parametrize("question", [
    "How will supervision (of the bureau) change?",
    'How will "supervision" of the bureau change?',
    'What does "supervision mean here',
    "How will supervision AND oversight of the bureau change?",
])
async def test_a_question_with_quotes_brackets_or_capitals_keeps_the_word_fallback(media_database, fts_level, question):
    add_policy(media_database)
    docs = await media_retriever(media_database, fts_level).retrieve(question)
    assert len(docs) == 1 and POLICY in docs[0].content


@pytest.mark.asyncio
async def test_title_and_content_scopes_search_their_own_column(media_database):
    media_id = add_policy(media_database, title="Quarterly memorandum")
    retriever = media_retriever(media_database, "media")
    for query, expected in (
        ("title:memorandum", [str(media_id)]), ("title:supervision", []),
        ("content:supervision", [str(media_id)]), ("content:memorandum", []),
    ):
        assert [doc.id for doc in await retriever.retrieve(query)] == expected, query
    # A source that only contains the word "title" is no title match.
    add_policy(media_database, title="Style guide", content="Every title page needs a memorandum number.")
    assert [doc.id for doc in await retriever.retrieve("title:memorandum")] == [str(media_id)]
    assert str(media_id) in [doc.id for doc in await retriever.retrieve("What is the job title: head of supervision?")]
    chunk_search = media_retriever(media_database)
    assert [doc.content for doc in await chunk_search.retrieve("content:supervision")] == [POLICY]
    assert await chunk_search.retrieve("title:supervision") == []


STATUTE = (
    "Penalties under the Clean Air Act (1990) cover emissions. AT&T signed a consent decree. "
    "The R&D policy (1984) stands. Section 309(a) asks for good cause. Storage of solar power."
)


@pytest.mark.asyncio
@pytest.mark.parametrize("query", [
    "Clean Air Act (1990) penalties", "(1990) penalties", "Act (1990) (emissions) penalties", "emissions (penalties",
    "Section 309(a) AND penalties", 'Section 309(a) "good cause"', "emissions (%) AND penalties", '"good cause (penalties',
    'AT&T "consent decree"', '"AT&T" AND decree', "R&D policy (1984)", "R&D AND policy", "policy & (roses | 1984)",
    "penalties (emissions OR roses)", "(emissions OR roses) penalties", "(emissions OR roses) Penalties:",
    "Question: (emissions OR roses)", "penalties (emissions OR roses", "penalties (cover) decree",
    "solar + storage (1990)", 'solar + storage "consent decree"', 'solar <-> storage "consent decree"',
    "penalties NOT (roses OR tulips)", "penalties -(roses emissions)", "(emissions | roses) & !tulips",
    "emissions & penalt:*", "(penalt*", "!penalties (1990)", "penalties !roses (1990)",
    "content:penalties (1990)", "content:(penalties emissions) (1990)", "emissions content:(penalties decree)",
    "(penalties -roses (%) decree", "(penalties -roses + decree", "(penalties -roses Note: decree", "(penalties&!roses",
    "Note: (%) OR penalties", "penalties NOT -(roses tulips)",
    "penalties -( roses )", "penalties -(% roses)", "penalties -content:( roses )",
    "emissions -content:(roses tulips)", "penalties !title:(statute thing)", "emissions&penalt:*",
])
async def test_brackets_and_ampersands_stay_text_in_a_deliberate_search(media_database, query):
    add_policy(media_database, title="Statute", content=STATUTE)
    docs = await media_retriever(media_database).retrieve(query)
    assert [doc.content for doc in docs] == [STATUTE]


@pytest.mark.asyncio
@pytest.mark.parametrize("query", [
    "Clean Air Act (1991) penalties", "penalties (roses OR tulips)", "Section 309(cause) AND penalties",
    "penalties NOT (emissions OR roses)", "penalties -(emissions decree)", "penalties -emissions (1990)",
    "penalties & !emissions (1990)", 'AT&T "consent order"', "R&D AND roses", "consent&cause AND penalties",
    "penalties -( decree )", "penalties -content:( decree )", "emissions -content:(penalties decree)",
    "penalties -content:(emissions) roses", "penalties -(emissions) roses",
])
async def test_brackets_and_ampersands_do_not_widen_a_deliberate_search(media_database, query):
    add_policy(media_database, title="Statute", content=STATUTE)
    assert await media_retriever(media_database).retrieve(query) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("query", "found"), [
    ("content:penalties (1990)", True), ("title:(clean statute)", True), ("title:statute content:(penalties emissions)", True),
    ("content:solar + storage", True), ("title:(emissions statute)", False), ("content:penalties (1991)", False),
])
async def test_brackets_stay_text_in_a_scoped_source_search(media_database, query, found):
    media_id = add_policy(media_database, title="Clean statute", content=STATUTE)
    docs = await media_retriever(media_database, "media").retrieve(query)
    assert [doc.id for doc in docs] == ([str(media_id)] if found else [])


@pytest.mark.parametrize("question", [
    "Can you provide a detailed explanation of the carbon tax rate?",
    "Please give a short answer about the carbon tax rate",
    "Could you write a brief summary of the carbon tax rate? Cite the pages and give a neutral answer.",
    "I need you to cite the pages on the carbon tax rate",
])
@pytest.mark.parametrize("level", ["chunk", "media"])
@pytest.mark.asyncio
async def test_an_answer_instruction_before_the_topic_does_not_replace_it(media_database, question, level):
    text = "A carbon levy sets the rate that each importer pays."
    media_id = add_policy(media_database, content=text)
    docs = await media_retriever(media_database, fts_level=level).retrieve(question)
    assert [doc.metadata["source_id"] for doc in docs] == [str(media_id)]


@pytest.mark.asyncio
@pytest.mark.parametrize("level", ["chunk", "media"])
@pytest.mark.parametrize("question", [
    "Could you write a brief summary of the carbon levy?", "Please give a short answer about the carbon levy",
    "I need you to cite the pages on the carbon levy", "I would like you to provide a detailed explanation of the carbon levy",
])
async def test_the_words_of_a_request_never_replace_its_topic(media_database, question, level):
    add_policy(media_database, title="Style guide", content="Importers could write if they need help. Please say what you would like.")
    media_id = add_policy(media_database, title="Tax", content="A carbon levy sets the rate that each importer pays.")
    docs = await media_retriever(media_database, level).retrieve(question)
    assert [doc.metadata["source_id"] for doc in docs] == [str(media_id)]


@pytest.mark.asyncio
async def test_a_request_without_a_match_for_its_topic_still_searches_all_its_words(media_database):
    add_policy(media_database, content="Importers could write to the bureau.")
    docs = await media_retriever(media_database).retrieve("Could you write a brief summary of penguins?")
    assert [doc.content for doc in docs] == ["Importers could write to the bureau."]


@pytest.mark.asyncio
async def test_unprepared_sources_are_limited_one_by_one(media_database):
    for index in range(3):
        add_policy(media_database, title=f"Report {index}", stored_chunks=False,
                   content=f"Report {index}. {POLICY} " + "Background material follows. " * 2_800)
    docs = await media_retriever(media_database).retrieve("supervision")
    assert docs and {doc.metadata["retrieval_mode"] for doc in docs} == {"late_chunk"}


@pytest.mark.asyncio
@pytest.mark.parametrize(("question", "found"), [("supervision'", True), ("'", False)])
async def test_a_rejected_search_uses_its_words_and_one_without_words_finds_nothing(
    media_database, monkeypatch, question, found,
):
    """PostgreSQL refuses some punctuation as a syntax error."""
    from tldw_Server_API.app.core.RAG.rag_service import database_retrievers

    media_id, search = add_policy(media_database), database_retrievers.search_media

    def strict(*args, search_query, **kwargs):
        if not search_query.replace(" ", "").isalnum():
            raise database_retrievers.MediaDatabaseError("syntax error in tsquery")
        return search(*args, search_query=search_query, **kwargs)

    monkeypatch.setattr(database_retrievers, "search_media", strict)
    monkeypatch.setattr(database_retrievers, "_sanitize_media_fts_query", lambda query: query)
    documents = await media_retriever(media_database, "media").retrieve(question)
    assert [doc.id for doc in documents] == ([str(media_id)] if found else [])


async def chunk_search(database, query, **options):
    from tldw_Server_API.app.core.RAG.rag_service.unified_pipeline import RagRunConfig, run_rag_pipeline

    options = {"sources": ["media_db"], "search_mode": "fts", "top_k": 5, "user_id": "1", **options}
    return await run_rag_pipeline(RagRunConfig.from_kwargs(
        query=query, fts_level="chunk", media_db_path=str(database.db_path), media_db=database,
        enable_reranking=False, enable_cache=False, enable_generation=False, enable_citations=False, **options,
    ))


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["memorandum", "title:memorandum", "What is the memorandum?"])
async def test_chunk_search_finds_a_prepared_source_by_its_title(media_database, query):
    media_id = add_policy(media_database, title="Quarterly memorandum")
    add_policy(media_database, title="Style guide", content="Every title page needs a number.")
    result = await chunk_search(media_database, query)
    assert [(doc["metadata"]["source_id"], doc["content"]) for doc in result.documents] == [(str(media_id), POLICY)]


@pytest.mark.asyncio
async def test_a_title_match_gives_opening_passages_instead_of_the_whole_source(media_database):
    text = "Water flows downhill. " * 50
    for year in range(2015, 2019):
        media_database.add_media_with_keywords(
            title=f"Annual report {year}", media_type="document", content=f"{year}. {text * 40}", keywords=[], owner_user_id=1,
            chunks=[{"text": f"{year} part {index}. {text}", "start_char": index * len(text), "end_char": (index + 1) * len(text),
                     "chunk_type": "text"} for index in range(40)],
        )
    result = await chunk_search(media_database, "What does the annual report say about penguins?")
    assert sorted(doc["content"][:12] for doc in result.documents) == [f"{year} part 0." for year in range(2015, 2019)]
    result = await chunk_search(media_database, "title:2017")
    assert [doc["content"][:12] for doc in result.documents] == [f"2017 part {index}." for index in range(5)]
    assert all(doc["metadata"]["start_char"] == index * len(text) for index, doc in enumerate(result.documents))


@pytest.mark.asyncio
async def test_a_title_match_never_displaces_a_passage(media_database):
    add_policy(media_database, title="Quarterly memorandum")
    passage = "The memorandum was signed in spring."
    add_policy(media_database, title="Archive", content=passage)
    result = await chunk_search(media_database, "memorandum")
    assert [doc["content"] for doc in result.documents] == [passage]


@pytest.mark.asyncio
async def test_a_title_match_follows_vector_passages(media_database, monkeypatch):
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    add_policy(media_database, title="Quarterly memorandum")
    vector = Document(id="vector", content="Nearest passage.", metadata={}, score=.8, source=DataSource.MEDIA_DB)
    monkeypatch.setattr(MediaDBRetriever, "_retrieve_vector", AsyncMock(return_value=[vector]))
    result = await chunk_search(media_database, "memorandum", search_mode="hybrid")
    assert [doc["content"] for doc in result.documents] == ["Nearest passage.", POLICY]


@pytest.mark.asyncio
async def test_a_query_too_long_for_the_embedding_model_keeps_text_results(media_database, monkeypatch):
    from tldw_Server_API.app.core.exceptions import EmbeddingInputError
    from tldw_Server_API.app.core.RAG.rag_service import database_retrievers

    add_policy(media_database)
    monkeypatch.setattr(database_retrievers, "_embed_texts_via_runtime", AsyncMock(
        side_effect=EmbeddingInputError("input_too_long", "Embedding inputs exceed the model token budget (512)")))
    monkeypatch.setattr(MediaDBRetriever, "_initialize_vector_store", lambda self: setattr(
        self, "vector_store", SimpleNamespace(_initialized=True, manager=None)))
    result = await chunk_search(media_database, "How will supervision of the bureau change?", search_mode="hybrid")
    assert [doc["content"] for doc in result.documents] == [POLICY]
    assert result.errors == [
        "The question is too long for the embedding model, so vector search was skipped. "
        "Shorten the question, or use text search."
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id,found", [("1", 1), (None, 0)])
async def test_a_search_without_an_account_says_why_sources_are_missing(media_database, user_id, found):
    add_policy(media_database)
    result = await chunk_search(
        media_database, "supervision bureau", user_id=user_id, include_sibling_chunks=True, sibling_window=1,
    )
    assert len(result.documents) == found
    assert result.errors == ([] if found else [
        "Some sources were left out because this search could not confirm that you may read them. "
        "Check which account runs it."
    ])


@pytest.mark.asyncio
@pytest.mark.parametrize("question", [
    "How will supervision of the bureau change?", "How will supervision (of the bureau) change?",
    'How will "supervision" of the bureau change?', "Can you provide a detailed explanation of supervision?",
])
async def test_hybrid_search_adds_text_matches_whatever_the_punctuation(media_database, monkeypatch, question):
    from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

    add_policy(media_database)
    passages = [Document(id="v1", content="A vector passage.", metadata={}, score=0.9, source=DataSource.MEDIA_DB)]

    async def vector(self, *_args, **_kwargs):
        return list(passages)

    monkeypatch.setattr(MediaDBRetriever, "_retrieve_vector", vector)
    result = await chunk_search(media_database, question, search_mode="hybrid")
    assert [doc["content"] for doc in result.documents] == ["A vector passage.", POLICY]
    passages.clear()
    result = await chunk_search(media_database, question, search_mode="hybrid")
    assert [doc["content"] for doc in result.documents] == [POLICY]


@pytest.mark.asyncio
async def test_agentic_search_finds_a_prepared_source_by_its_title(media_database):
    from tldw_Server_API.app.core.RAG.rag_service.agentic_chunker import agentic_rag_pipeline

    add_policy(media_database, title="Quarterly memorandum")
    result = await agentic_rag_pipeline(
        query="memorandum", sources=["media_db"], media_db=media_database, media_db_path=str(media_database.db_path),
        search_mode="fts", fts_level="chunk", enable_generation=False,
    )
    assert any(POLICY[:30] in str(doc.get("content") if isinstance(doc, dict) else doc.content)
               for doc in result.documents)
