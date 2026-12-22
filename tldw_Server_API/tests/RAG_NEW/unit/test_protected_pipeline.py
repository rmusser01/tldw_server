"""Visibility, failure and attribution boundaries of protected standard RAG."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.RAG.rag_schemas_unified import UnifiedRAGRequest
from tldw_Server_API.app.core.RAG.rag_service import security_filters as sf
from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up
from tldw_Server_API.app.core.RAG.rag_service.pipeline import generation
from tldw_Server_API.app.core.RAG.rag_service.transport import build_standard_request_bundle
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document
from tldw_Server_API.tests.RAG_NEW.unit.test_unified_pipeline_focused import _memory_shared_cache_factory

pytestmark = pytest.mark.unit


def _doc(key, text, **meta):
    return Document(id=key, content=text, metadata=meta, source=DataSource.MEDIA_DB, score=0.95)


@pytest.fixture
def search(monkeypatch, tmp_path):
    """Run the actual pipeline over an isolated corpus and persistent audit store."""
    path = str(tmp_path / "views.db")

    def local_filter():
        return sf.SecurityFilters(audit_db_path=path)

    monkeypatch.setattr(up, "SecurityFilter", local_filter)

    async def run(docs, *, user=None, **options):
        async def retrieve(self, *args, **kwargs):
            return docs

        monkeypatch.setattr(up.MultiDatabaseRetriever, "retrieve", retrieve)
        payload = {
            "query": "look up the guide",
            "sources": ["media_db"],
            "search_mode": "fts",
            "expand_query": False,
            "enable_reranking": False,
            "enable_cache": False,
            "enable_security_filter": True,
            "enable_generation": False,
        }
        payload.update(options)
        bundle = build_standard_request_bundle(
            UnifiedRAGRequest(**payload),
            current_user=user,
            db_paths={},
            media_db=None,
            chacha_db=None,
        )
        return await up.run_rag_pipeline(up.RagRunConfig.from_kwargs(**bundle.pipeline_kwargs))

    return run, local_filter().auditor


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "records,expected",
    [
        ([], []),
        ([("only", "a plain guide")], [[]]),
        ([("secret", "restricted hidden@example.org")], []),
        ([("visible", "contact help@example.org"), ("secret", "restricted hidden@example.org")], [["email"]]),
    ],
)
async def test_only_visible_match_metadata_is_published(search, records, expected):
    run, auditor = search
    result = await run([_doc(*row) for row in records], detect_pii=True, redact_pii=True)
    report = result.security_report["pii_detected"]
    assert [[match["type"] for match in row] for row in report] == expected
    rendered = json.dumps([result.model_dump(mode="json"), auditor.get_audit_trail()])
    assert "help@example.org" not in rendered and "hidden@example.org" not in rendered


def test_persisted_query_audit_has_no_prose(tmp_path):
    policy = sf.SecurityFilters(audit_db_path=str(tmp_path / "queries.db"))
    policy.process_query("Unique narrative fragment staff@example.org", "123", mask_pii=False)
    metadata = json.loads(policy.auditor.get_audit_trail("123")[0]["metadata"])
    assert "Unique narrative fragment" not in str(metadata)
    assert metadata["pii_counts"] == {"email": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["missing", "no_adapter", "partial", "no_mask", "broken_payload"])
async def test_filter_failure_stops_publication_cache_and_generation(search, monkeypatch, fault):
    run, _ = search
    caches, factory = _memory_shared_cache_factory()
    monkeypatch.setattr(up, "get_shared_cache", factory)
    generated = []

    async def generate(rcfg, state):
        generated.extend(doc.content for doc in state.result.documents)

    async def redact(text):
        if text == "second":
            raise RuntimeError("private details")
        return "replaced"

    def adapter():
        if fault == "partial":
            return SimpleNamespace(filter_by_sensitivity=lambda docs, **kw: docs, redact_pii=redact)
        if fault == "no_mask":
            return SimpleNamespace(filter_by_sensitivity=lambda docs, **kw: docs)
        if fault == "broken_payload":
            return SimpleNamespace(filter_documents=lambda docs, **kw: [{"_document_ref": docs[0]["_document_ref"]}])
        return object()

    monkeypatch.setattr(generation, "run_generation", generate)
    monkeypatch.setattr(up, "SecurityFilter", None if fault == "missing" else adapter)
    result = await run(
        [_doc("one", "first"), _doc("two", "second")],
        enable_cache=True,
        enable_generation=True,
        redact_pii=True,
    )
    assert not generated
    assert not any(cache.values for cache in caches.values())
    assert not result.documents and not result.generated_answer
    assert result.errors == ["Security filter failed"]


@pytest.mark.asyncio
async def test_unprotected_request_does_not_require_filter(search, monkeypatch):
    run, _ = search
    monkeypatch.setattr(up, "SecurityFilter", None)
    result = await run([_doc("one", "first")], enable_security_filter=False)
    assert [doc["content"] for doc in result.documents] == ["first"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user,level,expected,actor",
    [
        (SimpleNamespace(id=2, roles=["employee"]), "restricted", ["public", "staff"], "2"),
        (SimpleNamespace(id=3, roles=["manager"]), "restricted", ["public", "staff", "policy"], "3"),
        (SimpleNamespace(id=4, roles=["unmapped"]), "restricted", ["public"], "4"),
        (SimpleNamespace(id=1, is_admin=True), "internal", ["public", "staff"], "1"),
        (SimpleNamespace(id=1, is_admin=True), "restricted", ["public", "staff", "policy", "memo"], "1"),
        (None, "restricted", ["public"], "anonymous"),
    ],
)
async def test_roles_are_trusted_request_local_and_capped(search, user, level, expected, actor):
    run, auditor = search
    for _ in range(2):
        result = await run(
            [
                _doc("public", "guide"),
                _doc("staff", "contract"),
                _doc("policy", "confidential"),
                _doc("memo", "restricted"),
                _doc("different", "guide", workspace_id="other"),
            ],
            user=user,
            user_id="777",
            feedback_user_id="777",
            workspace_id="current",
            sensitivity_level=level,
        )
        assert [doc["id"] for doc in result.documents] == expected
    rows = auditor.get_audit_trail()
    assert len(rows) == 2 * len(expected)
    assert {row["user_id"] for row in rows} == {actor}


@pytest.mark.asyncio
async def test_new_evidence_is_filtered_before_generation_and_report_follows_retained_order(search, monkeypatch):
    run, auditor = search
    from tldw_Server_API.app.core.RAG.rag_service.pipeline import post_retrieval

    async def add_web_docs(rcfg, state):
        state.result.documents[:0] = [
            _doc("web", "contact office@example.org"),
            _doc("denied", "restricted work@example.org"),
        ]

    generated = []

    async def generate(rcfg, state):
        generated.extend(doc.content for doc in state.result.documents)

    monkeypatch.setattr(post_retrieval, "run_web_fallback", add_web_docs)
    monkeypatch.setattr(generation, "run_generation", generate)
    result = await run(
        [_doc("guide", "guide")], detect_pii=True, redact_pii=True, enable_generation=True, enable_web_fallback=True
    )
    assert generated == ["contact o***@example.org", "guide"]
    assert [[m["type"] for m in row] for row in result.security_report["pii_detected"]] == [["email"], []]
    assert sorted(row["resource"] for row in auditor.get_audit_trail()) == ["guide", "web"]


@pytest.mark.asyncio
async def test_legacy_batch_detector_receives_visible_rows_only(search, monkeypatch):
    run, _ = search
    seen = []

    async def detect(texts):
        seen.extend(texts)
        return [[{"type": "email", "text": text, "label": text, "start": 0}] for text in texts]

    def legacy():
        return SimpleNamespace(
            filter_by_sensitivity=lambda docs, **kw: docs[1:],
            detect_pii_batch=detect,
            redact_pii=lambda text: "[masked]",
        )

    monkeypatch.setattr(up, "SecurityFilter", legacy)
    result = await run([_doc("one", "private"), _doc("two", "safe@example.org")], detect_pii=True, redact_pii=True)
    assert seen == ["safe@example.org"]
    assert result.security_report == {"pii_detected": [[{"type": "email", "start": 0}]]}
    assert result.documents[0]["content"] == "[masked]"


@pytest.mark.asyncio
async def test_claims_never_relax_configured_document_acl(search, monkeypatch, tmp_path):
    run, _ = search
    policy = sf.SecurityFilters(audit_db_path=str(tmp_path / "configured.db"))
    policy.access_controller.set_document_acl("workspace", allowed_users=["23"], allowed_roles=[])
    monkeypatch.setattr(sf, "_security_filters", policy)
    for uid in (24, 23, 24):
        result = await run([_doc("workspace", "public guide")], user=SimpleNamespace(id=uid, is_admin=True))
        assert bool(result.documents) == (uid == 23)


@pytest.mark.asyncio
async def test_single_user_id_uses_trusted_config_and_claims(search):
    run, auditor = search
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    owner = str(DatabasePaths.get_single_user_id())
    result = await run(
        [_doc("memo", "restricted")],
        user=SimpleNamespace(id="single_user", is_admin=True),
        user_id="777",
        sensitivity_level="restricted",
    )
    assert len(result.documents) == 1
    assert auditor.get_audit_trail()[0]["user_id"] == owner


@pytest.mark.asyncio
async def test_request_user_and_verified_content_owner_must_agree(search):
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    run, auditor = search
    with scoped_context(user_id=10):
        result = await run([_doc("guide", "guide")], user=SimpleNamespace(id=11, is_admin=True))
    assert result.errors == ["Security filter failed"]
    assert not result.documents and not auditor.get_audit_trail()


@pytest.mark.asyncio
async def test_trusted_scope_without_request_owner_ignores_identity_options(search):
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    run, auditor = search
    with scoped_context(user_id=25, is_admin=True):
        result = await run([_doc("policy", "confidential")], sensitivity_level="confidential", user_id="777")
    assert [d["id"] for d in result.documents] == ["policy"]
    assert auditor.get_audit_trail()[0]["user_id"] == "25"


@pytest.mark.asyncio
async def test_missing_native_masking_detector_cannot_publish_unmasked_documents(search, monkeypatch, tmp_path):
    run, _ = search

    def no_detector():
        return sf.SecurityFilters(enable_pii_detection=False, audit_db_path=str(tmp_path / "limited.db"))

    monkeypatch.setattr(up, "SecurityFilter", no_detector)
    result = await run([_doc("one", "user@example.org")], redact_pii=True)
    assert not result.documents and result.errors == ["Security filter failed"]


@pytest.mark.parametrize(
    "actor",
    [
        SimpleNamespace(is_admin=True),
        SimpleNamespace(id="", is_admin=True),
        SimpleNamespace(id="  ", is_admin=True),
        SimpleNamespace(id=False, is_admin=True),
        SimpleNamespace(id="4", is_active=False, roles=["admin"]),
    ],
)
def test_invalid_authenticated_actor_cannot_fall_back_to_request_identity(actor):
    from tldw_Server_API.app.core.RAG.rag_service.request_resolution import resolve_rag_request

    with pytest.raises(ValueError, match="authenticated user"):
        resolve_rag_request(
            {"query": "guide", "enable_security_filter": True, "user_id": "9", "feedback_user_id": "9"},
            current_user=actor,
        )


def test_raw_role_and_principal_options_cannot_grant_access():
    from tldw_Server_API.app.core.RAG.rag_service.request_resolution import resolve_rag_request

    resolved = resolve_rag_request(
        {
            "query": "guide",
            "enable_security_filter": True,
            "user_id": "9",
            "roles": ["admin"],
            "is_admin": True,
            "document_principal": {"user_id": "9", "role": "admin"},
        },
        current_user=SimpleNamespace(id=2, roles=["unknown"]),
    )
    assert resolved.document_principal.user_id == "2"
    assert resolved.document_principal.role == "guest"


@pytest.mark.asyncio
async def test_post_verification_disables_direct_db_reretrieval_under_security_filter(search, monkeypatch):
    run, _ = search
    seen_kwargs: list[dict] = []

    async def fake_generate(rcfg, state):
        state.result.generated_answer = "Draft answer."

    class _FakeVerifier:
        def __init__(self, *args, **kwargs):
            pass

        async def verify_and_maybe_fix(self, **kwargs):
            seen_kwargs.append(kwargs)
            return SimpleNamespace(
                unsupported_ratio=0.0,
                total_claims=1,
                unsupported_count=0,
                fixed=False,
                reason="ok",
                new_answer=None,
                verification_available=True,
                failure_code=None,
                embedding_coverage=None,
                embedding_failure_code=None,
            )

    monkeypatch.setattr(generation, "run_generation", fake_generate)
    monkeypatch.setattr(up, "PostGenerationVerifier", _FakeVerifier)
    result = await run(
        [_doc("visible", "contact help@example.org"), _doc("secret", "restricted hidden@example.org")],
        redact_pii=True,
        enable_generation=True,
        enable_post_verification=True,
        media_db_path="/tmp/fake-media.db",
        notes_db_path="/tmp/fake-notes.db",
        character_db_path="/tmp/fake-char.db",
    )
    assert len(seen_kwargs) == 1
    assert seen_kwargs[0]["media_db_path"] is None
    assert seen_kwargs[0]["notes_db_path"] is None
    assert seen_kwargs[0]["character_db_path"] is None
    assert [d.id for d in seen_kwargs[0]["base_documents"]] == ["visible"]
    assert "help@example.org" not in seen_kwargs[0]["base_documents"][0].content
    assert result.generated_answer == "Draft answer."


@pytest.mark.asyncio
async def test_claims_per_claim_retrieval_uses_only_filtered_documents_under_security_filter(search, monkeypatch):
    run, _ = search
    claim_docs_seen: list[list[str]] = []

    async def fake_generate(rcfg, state):
        state.result.generated_answer = "Claim answer."

    class _FakeClaimsEngine:
        def __init__(self, analyze_fn):
            self._analyze_fn = analyze_fn

        async def run(self, **kwargs):
            retrieved = await kwargs["retrieve_fn"]("claim text", top_k=5)
            claim_docs_seen.append([f"{d.id}:{d.content}" for d in retrieved])
            return {"claims": [], "summary": {"supported": 1, "refuted": 0, "nei": 0}}

    monkeypatch.setattr(generation, "run_generation", fake_generate)
    monkeypatch.setattr(up, "ClaimsEngine", _FakeClaimsEngine)

    result = await run(
        [_doc("visible", "contact help@example.org"), _doc("secret", "restricted hidden@example.org")],
        redact_pii=True,
        enable_generation=True,
        enable_claims=True,
        doc_only_verification=False,
    )
    assert claim_docs_seen == [["visible:contact h***@example.org"]]
    assert [d["id"] for d in result.documents] == ["visible"]


@pytest.mark.asyncio
async def test_evidence_accumulation_filters_secondary_docs_before_llm_and_fails_closed(search, monkeypatch):
    run, _ = search
    secondary_seen_by_accumulator: list[list[str]] = []
    retrieve_calls = 0

    class _FakeAccumulator:
        def __init__(self, *args, **kwargs):
            pass

        async def accumulate(self, *, query, initial_results, retrieval_fn, time_budget_sec=None):
            more = await retrieval_fn("follow up gap", {d.id for d in initial_results})
            secondary_seen_by_accumulator.append([f"{d.id}:{d.content}" for d in more])
            docs = list(initial_results) + list(more)
            return SimpleNamespace(
                documents=docs,
                total_rounds=1,
                is_sufficient=True,
                sufficiency_reason="ok",
                metadata={"initial_docs": len(initial_results), "docs_added": len(more)},
            )

    monkeypatch.setattr(up, "EvidenceAccumulator", _FakeAccumulator)

    async def two_phase_retrieve(self, *args, **kwargs):
        nonlocal retrieve_calls
        retrieve_calls += 1
        if retrieve_calls == 1:
            return [_doc("initial", "initial guide", workspace_id="ws-1")]
        return [
            _doc("extra-ok", "reach team@example.org", workspace_id="ws-1"),
            _doc("extra-denied", "restricted secret@example.org", workspace_id="ws-1"),
            _doc("extra-other-ws", "other ws guide", workspace_id="ws-2"),
        ]

    monkeypatch.setattr(up.MultiDatabaseRetriever, "retrieve", two_phase_retrieve)
    payload = {
        "query": "look up the guide",
        "sources": ["media_db"],
        "search_mode": "fts",
        "expand_query": False,
        "enable_reranking": False,
        "enable_cache": False,
        "enable_security_filter": True,
        "redact_pii": True,
        "enable_generation": False,
        "enable_evidence_accumulation": True,
        "workspace_id": "ws-1",
    }
    bundle = build_standard_request_bundle(
        UnifiedRAGRequest(**payload),
        current_user=None,
        db_paths={},
        media_db=None,
        chacha_db=None,
    )
    result = await up.run_rag_pipeline(up.RagRunConfig.from_kwargs(**bundle.pipeline_kwargs))
    assert secondary_seen_by_accumulator == [["extra-ok:reach t***@example.org"]]
    assert [d["id"] for d in result.documents] == ["initial", "extra-ok"]


@pytest.mark.asyncio
async def test_rewrite_loop_filters_secondary_docs_before_document_grader(search, monkeypatch):
    run, _ = search
    graded_batches: list[list[str]] = []
    retrieve_calls = 0

    class _FakeGrader:
        def __init__(self, *args, **kwargs):
            pass

        async def filter_relevant(self, *, query, documents, threshold=0.5, **kwargs):
            graded_batches.append([f"{d.id}:{d.content}" for d in documents])
            score = 0.2 if len(graded_batches) == 1 else 0.9
            return documents, {"avg_relevance": score}

    class _FakeRewriter:
        def __init__(self, *args, **kwargs):
            pass

        def rewrite_query(self, *args, **kwargs):
            return [
                SimpleNamespace(
                    rewritten_query="rewritten guide",
                    rewrite_type="expand",
                    confidence=0.9,
                    explanation="broader",
                )
            ]

    monkeypatch.setattr(up, "DocumentGrader", _FakeGrader)
    monkeypatch.setattr(up, "QueryRewriter", _FakeRewriter)

    async def two_phase_retrieve(self, *args, **kwargs):
        nonlocal retrieve_calls
        retrieve_calls += 1
        if retrieve_calls == 1:
            return [_doc("initial", "initial guide", workspace_id="ws-1")]
        return [
            _doc("rewrite-ok", "mail ops@example.org", workspace_id="ws-1"),
            _doc("rewrite-denied", "restricted private@example.org", workspace_id="ws-1"),
            _doc("rewrite-other-ws", "other workspace", workspace_id="ws-2"),
        ]

    monkeypatch.setattr(up.MultiDatabaseRetriever, "retrieve", two_phase_retrieve)
    payload = {
        "query": "look up the guide",
        "sources": ["media_db"],
        "search_mode": "fts",
        "expand_query": False,
        "enable_reranking": False,
        "enable_cache": False,
        "enable_security_filter": True,
        "redact_pii": True,
        "enable_generation": False,
        "enable_document_grading": True,
        "enable_query_rewriting_loop": True,
        "workspace_id": "ws-1",
    }
    bundle = build_standard_request_bundle(
        UnifiedRAGRequest(**payload),
        current_user=None,
        db_paths={},
        media_db=None,
        chacha_db=None,
    )
    result = await up.run_rag_pipeline(up.RagRunConfig.from_kwargs(**bundle.pipeline_kwargs))
    assert graded_batches == [
        ["initial:initial guide"],
        ["rewrite-ok:mail o***@example.org"],
    ]
    assert [d["id"] for d in result.documents] == ["rewrite-ok"]
