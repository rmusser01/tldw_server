"""Every retrieval pass after the main search stays inside the sources a request names.

The databases and retrievers are real; only the model calls are stubbed. The library always holds
an unselected Media item and an unselected note that match the query as well as the selected ones.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.RAG.rag_service import agentic_chunker, database_retrievers, generation, guardrails
from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up
from tldw_Server_API.app.core.RAG.rag_service.guardrails import NumericFidelityResult
from tldw_Server_API.app.core.RAG.rag_service.request_resolution import resolve_rag_request

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

QUERY = "observatory"
KEPT_MEDIA, OTHER_MEDIA = "KEPT-MEDIA", "OTHER-MEDIA"
KEPT_NOTE, OTHER_NOTE = "KEPT-NOTE", "OTHER-NOTE"
MARKERS = (KEPT_MEDIA, OTHER_MEDIA, KEPT_NOTE, OTHER_NOTE)

# (selection, the documents it allows). An empty list beside a named one adds nothing to the search.
NAMED_SELECTIONS = [
    pytest.param({"media": True}, {KEPT_MEDIA}, id="media"),
    pytest.param({"media": True, "empty": "include_note_ids"}, {KEPT_MEDIA}, id="media-with-empty-notes"),
    pytest.param({"notes": True}, {KEPT_NOTE}, id="notes"),
    pytest.param({"notes": True, "empty": "include_media_ids"}, {KEPT_NOTE}, id="notes-with-empty-media"),
    pytest.param({"media": True, "notes": True}, {KEPT_MEDIA, KEPT_NOTE}, id="both"),
]
UNNAMED_SELECTIONS = [
    pytest.param({}, id="omitted"),
    pytest.param({"include_media_ids": [], "include_note_ids": []}, id="both-empty"),
]


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A library with one selected and one unselected match of each kind, searched by full text."""
    monkeypatch.setattr(database_retrievers, "create_from_settings_for_user", lambda *a, **k: None)
    media_path, notes_path = tmp_path / "Media_DB_v2.db", tmp_path / "ChaChaNotes.db"
    media_db = MediaDatabase(db_path=str(media_path), client_id="pytest")
    chacha_db = CharactersRAGDB(db_path=str(notes_path), client_id="pytest")
    media_ids = [
        media_db.add_media_with_keywords(
            title=marker, media_type="document", content=f"{marker}: the observatory opened in {year}.", keywords=["k"]
        )[0]
        for marker, year in ((KEPT_MEDIA, 1932), (OTHER_MEDIA, 1999))
    ]
    note_ids = [
        chacha_db.add_note(title=marker, content=f"{marker}: the observatory opened in {year}.")
        for marker, year in ((KEPT_NOTE, 1932), (OTHER_NOTE, 1999))
    ]

    def include(selection: dict[str, Any]) -> dict[str, Any]:
        named: dict[str, Any] = {}
        if selection.get("media"):
            named["include_media_ids"] = [media_ids[0]]
        if selection.get("notes"):
            named["include_note_ids"] = [note_ids[0]]
        if selection.get("empty"):
            named[selection["empty"]] = []
        return named

    databases = {
        "media_db_path": str(media_path),
        "notes_db_path": str(notes_path),
        "media_db": media_db,
        "chacha_db": chacha_db,
    }
    yield SimpleNamespace(databases=databases, include=include)
    media_db.close_connection()
    chacha_db.close_connection()


def _markers(documents: list[Any]) -> set[str]:
    contents = [d["content"] if isinstance(d, dict) else d.content for d in documents]
    return {marker for marker in MARKERS if any(marker in content for content in contents)}


def _media_in_scope(include: dict[str, Any]) -> bool:
    """HyDE and the numeric retries search Media only: they must run exactly when this is true."""
    if include.get("include_media_ids"):
        return True
    return not include.get("include_note_ids") and "media_db" in include.get("sources", ["media_db"])


async def _run(library: SimpleNamespace, **kwargs: Any) -> Any:
    defaults: dict[str, Any] = {
        "query": QUERY,
        "sources": ["media_db", "notes"],
        "search_mode": "hybrid",
        "top_k": 10,
        "min_score": 0.0,
        "enable_generation": False,
        "enable_reranking": False,
        "enable_cache": False,
    }
    return await up.unified_rag_pipeline(**{**defaults, **library.databases, **kwargs})


def _stub_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Generator:
        def __init__(self, *args: Any, **kwargs: Any) -> None: ...

        async def generate(self, **kwargs: Any) -> dict[str, Any]:
            return {"answer": "The observatory opened in 1999."}

    def _missing(answer: str, documents: list[Any]) -> NumericFidelityResult:
        return NumericFidelityResult(present=set(), missing={"1999"}, union_source_numbers=set())

    monkeypatch.setattr(up, "AnswerGenerator", _Generator)
    monkeypatch.setattr(generation, "AnswerGenerator", _Generator)
    monkeypatch.setattr(up, "check_numeric_fidelity", _missing)
    monkeypatch.setattr(guardrails, "check_numeric_fidelity", _missing)


async def _hyde(library: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, include: dict[str, Any]) -> set[str]:
    async def _embed(*args: Any, **kwargs: Any) -> list[float]:
        return [0.1, 0.2]

    monkeypatch.setattr(up, "generate_hypothetical_answer", lambda *a, **k: "It opened long ago.")
    monkeypatch.setattr(up, "hyde_embed_text", _embed)
    result = await _run(library, enable_hyde=True, **include)
    assert ("hyde_merged_count" in result.metadata) is _media_in_scope(include)
    return _markers(result.documents)


async def _rewrite(library: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, include: dict[str, Any]) -> set[str]:
    class _Grader:
        relevance = iter([0.1, 0.9])

        def __init__(self, *args: Any, **kwargs: Any) -> None: ...

        async def filter_relevant(self, *, documents: list[Any], **kwargs: Any) -> tuple[list[Any], dict[str, Any]]:
            return documents, {"avg_relevance": next(self.relevance)}

    class _Rewriter:
        def rewrite_query(self, query: str, **kwargs: Any) -> list[Any]:
            return [
                SimpleNamespace(rewritten_query="observatory opened", rewrite_type="t", confidence=1.0, explanation="")
            ]

    monkeypatch.setattr(up, "DocumentGrader", _Grader)
    monkeypatch.setattr(up, "QueryRewriter", _Rewriter)
    result = await _run(library, enable_document_grading=True, enable_query_rewriting_loop=True, **include)
    assert result.metadata["query_rewrite_loop"]["rewrite_attempts"][0]["success"] is True
    return _markers(result.documents)


async def _numeric(library: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, include: dict[str, Any]) -> set[str]:
    _stub_generation(monkeypatch)
    result = await _run(
        library, enable_generation=True, enable_numeric_fidelity=True, numeric_fidelity_behavior="retry", **include
    )
    assert ("retry_docs_added" in result.metadata["numeric_fidelity"]) is _media_in_scope(include)
    return _markers(result.documents)


def _claims(search_mode: str) -> Callable[..., Any]:
    async def run(library: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, include: dict[str, Any]) -> set[str]:
        found: list[Any] = []

        class _Engine:
            def __init__(self, analyze: Any) -> None: ...

            async def run(self, *, retrieve_fn: Callable[..., Any], **kwargs: Any) -> dict[str, Any]:
                found.extend(await retrieve_fn(QUERY, top_k=10))
                return {"claims": [], "summary": {}}

        _stub_generation(monkeypatch)
        monkeypatch.setattr(up, "ClaimsEngine", _Engine)
        await _run(library, enable_generation=True, enable_claims=True, search_mode=search_mode, **include)
        return _markers(found)

    return run


async def _agentic(library: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, include: dict[str, Any]) -> set[str]:
    _stub_generation(monkeypatch)
    agentic_chunker.clear_agentic_caches()
    request = resolve_rag_request(
        {
            "query": QUERY,
            "strategy": "agentic",
            "sources": ["media_db", "notes"],
            "search_mode": "fts",
            "top_k": 10,
            **include,
        }
    )
    result = await agentic_chunker.agentic_rag_pipeline(
        query=QUERY,
        resolved_request=request,
        agentic=agentic_chunker.AgenticConfig(top_k_docs=10),
        enable_generation=True,
        enable_numeric_fidelity=True,
        numeric_fidelity_behavior="retry",
        **library.databases,
    )
    # The answer rests on one synthetic document; anything beside it came from the numeric retry.
    assert (len(result.documents) > 1) is _media_in_scope(include)
    return _markers(result.documents)


PASSES = [
    pytest.param(_hyde, id="hyde-merge"),
    pytest.param(_rewrite, id="query-rewrite"),
    pytest.param(_numeric, id="numeric-retry"),
    pytest.param(_claims("hybrid"), id="claims-hybrid"),
    pytest.param(_claims("fts"), id="claims-fts"),
    pytest.param(_agentic, id="agentic"),
]


@pytest.mark.parametrize(("selection", "allowed"), NAMED_SELECTIONS)
@pytest.mark.parametrize("run_pass", PASSES)
async def test_pass_returns_only_the_named_sources(
    run_pass: Callable[..., Any],
    selection: dict[str, Any],
    allowed: set[str],
    library: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert await run_pass(library, monkeypatch, library.include(selection)) == allowed


@pytest.mark.parametrize("include", UNNAMED_SELECTIONS)
@pytest.mark.parametrize("run_pass", PASSES)
async def test_pass_still_searches_everything_when_no_source_is_named(
    run_pass: Callable[..., Any],
    include: dict[str, Any],
    library: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert await run_pass(library, monkeypatch, include) == set(MARKERS)


async def test_agentic_retry_stays_out_of_media_when_only_notes_are_searched(
    library: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No item is named here, but the request still leaves Media out of its sources."""
    assert await _agentic(library, monkeypatch, {"sources": ["notes"]}) == {KEPT_NOTE, OTHER_NOTE}
