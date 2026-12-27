"""Integration contracts for scoped post-generation answer repair."""

import asyncio
import time
from typing import Any

import pytest

from tldw_Server_API.app.core.RAG.rag_service import post_generation_verifier as pv
from tldw_Server_API.app.core.RAG.rag_service import unified_pipeline as up
from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import (
    MultiDatabaseRetriever,
    RetrievalConfig,
)
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

BAD = {"supported": 0, "refuted": 1, "nei": 0}
GOOD = {"supported": 1, "refuted": 0, "nei": 0}
EMPTY = {"supported": 0, "refuted": 0, "nei": 0}


class Generator:
    def __init__(self, **kwargs: Any) -> None:
        pass

    async def generate(self, **kwargs: Any) -> dict[str, str]:
        return {"answer": "Corrected answer."}


@pytest.mark.parametrize(
    "summary",
    [None, {}, EMPTY, GOOD, {"supported": 1}, dict(GOOD, nei=-1), dict(GOOD, supported=True), dict(GOOD, refuted="x")],
)
async def test_no_positive_recheck_preserves_original(monkeypatch, summary) -> None:
    monkeypatch.setattr(pv, "AnswerGenerator", Generator)

    async def run(**kwargs: Any) -> dict:
        return {"claims": [], "summary": summary}

    result = await pv.PostGenerationVerifier(claims_runner=run).verify_and_maybe_fix(
        "question",
        "original",
        [],
        existing_claims=[{"id": "old"}],
        existing_summary=BAD,
    )
    assert not result.fixed
    assert result.new_answer is None
    assert result.claims == [{"id": "old"}]
    assert result.unsupported_ratio == 1
    assert not result.verification_available


@pytest.mark.parametrize(
    "judgments",
    [
        [{"id": "new"}],
        [{"label": "refuted"}],
        [{"label": "nei"}],
        [{"label": "unknown"}],
        [{"label": ["supported"]}],
        [{"label": "supported"}, {"label": "refuted"}],
    ],
)
async def test_repair_requires_verdicts_consistent_with_summary(monkeypatch, judgments) -> None:
    monkeypatch.setattr(pv, "AnswerGenerator", Generator)

    async def run(**kwargs: Any) -> dict:
        return {"claims": judgments, "summary": dict(GOOD, supported=len(judgments))}

    outcome = await pv.PostGenerationVerifier(claims_runner=run).verify_and_maybe_fix(
        "question", "original", [], existing_claims=[{"id": "old"}], existing_summary=BAD
    )
    assert not outcome.fixed and outcome.new_answer is None
    assert outcome.failure_code == "invalid_recheck"
    assert outcome.claims == [{"id": "old"}] and outcome.summary == BAD


@pytest.mark.parametrize("answer", [None, [], 7])
async def test_invalid_regeneration_skips_recheck(monkeypatch, answer) -> None:
    class InvalidGenerator(Generator):
        async def generate(self, **kwargs: Any) -> Any:
            return answer

    async def run(**kwargs: Any) -> dict:
        raise AssertionError("invalid generation must not reach the recheck")

    monkeypatch.setattr(pv, "AnswerGenerator", InvalidGenerator)
    outcome = await pv.PostGenerationVerifier(claims_runner=run).verify_and_maybe_fix(
        "question", "original", [], existing_claims=[{"id": "old"}], existing_summary=BAD
    )
    assert not outcome.fixed and outcome.new_answer is None
    assert outcome.reason == "regen_failed"


@pytest.mark.parametrize(
    "candidate,adopted",
    [
        (pv.VerificationOutcome(0, 0, 0, False, reason="no_claims"), False),
        (pv.VerificationOutcome(0, 1, 0, False, verification_available=False), False),
        (
            pv.VerificationOutcome(
                0.5,
                2,
                1,
                False,
                claims=[{"label": "supported"}, {"label": "nei"}],
                summary={"supported": 1, "refuted": 0, "nei": 1},
            ),
            False,
        ),
        (pv.VerificationOutcome(0, 1, 0, False, claims=[{"label": "refuted"}], summary=GOOD), False),
        (pv.VerificationOutcome(0, 1, 0, False, claims=[{"label": "supported"}], summary=GOOD), True),
    ],
)
async def test_adaptive_rerun_publishes_only_verified_replacements(
    monkeypatch: pytest.MonkeyPatch, candidate: pv.VerificationOutcome, adopted: bool
) -> None:
    doc = Document(id="1", content="source", metadata={})
    answers = iter(["Original.", "Replacement."])
    outcomes = iter([pv.VerificationOutcome(1, 1, 1, False), candidate])

    class Retriever:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def retrieve(self, *args: Any, **kwargs: Any) -> list:
            return [doc]

    class RerunGenerator(Generator):
        async def generate(self, **kwargs: Any) -> dict:
            return {"answer": next(answers)}

    class Verifier(Generator):
        async def verify_and_maybe_fix(self, **kwargs: Any) -> pv.VerificationOutcome:
            return next(outcomes)

    monkeypatch.setattr(up, "MultiDatabaseRetriever", Retriever)
    monkeypatch.setattr(up, "AnswerGenerator", RerunGenerator)
    monkeypatch.setattr(up, "PostGenerationVerifier", Verifier)
    result = await up.unified_rag_pipeline(
        query="question",
        sources=["media_db"],
        search_mode="fts",
        enable_cache=False,
        enable_reranking=False,
        enable_generation=True,
        enable_post_verification=True,
        adaptive_rerun_on_low_confidence=True,
        low_confidence_behavior="decline",
    )
    assert result.metadata["adaptive_rerun"]["adopted"] is adopted
    if not adopted:
        assert "Insufficient evidence" in result.generated_answer
        return
    assert result.generated_answer == "Replacement."
    info = result.metadata["post_verification"]
    assert info["fixed"] and info["unsupported_count"] == 0
    assert info["original"]["unsupported_count"] == 1
    assert result.metadata["claims"] == candidate.claims
    assert result.metadata["factuality"] == GOOD
    assert result.metadata.get("generation_gate", {}).get("reason") != "nli_low_confidence"


async def test_no_factual_claims_is_explicit() -> None:
    outcome = await pv.PostGenerationVerifier().verify_and_maybe_fix(
        "question",
        "Thanks!",
        [],
        existing_claims=[],
        existing_summary=EMPTY,
    )
    assert outcome.reason == "no_claims"
    assert not outcome.fixed


@pytest.mark.parametrize("stage", ["zero", "initial", "retrieve", "generate", "recheck"])
async def test_one_deadline_stops_provider_sequence(monkeypatch, stage: str) -> None:
    events = []

    async def step(name: str) -> None:
        events.append(name)
        if name == stage:
            await asyncio.sleep(1)

    async def run(*, answer: str, **kwargs: Any) -> dict:
        await step("initial" if answer == "original" else "recheck")
        return {"claims": [{"id": answer}], "summary": BAD}

    class Backend:
        async def retrieve(self, **kwargs: Any) -> list:
            await step("retrieve")
            return []

    class Registry:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.retrievers = {DataSource.MEDIA_DB: Backend()}

    class SlowGenerator(Generator):
        async def generate(self, **kwargs: Any) -> dict:
            await step("generate")
            return await super().generate(**kwargs)

    monkeypatch.setattr(pv, "AnswerGenerator", SlowGenerator)
    monkeypatch.setattr(pv, "MultiDatabaseRetriever", Registry)
    verifier = pv.PostGenerationVerifier(
        claims_runner=run,
        max_retries=3,
        time_budget_sec=0 if stage == "zero" else 0.08,
        use_advanced_rewrites=False,
    )
    start = time.monotonic()
    outcome = await verifier.verify_and_maybe_fix("q", "original", [], media_db_path="media.db")
    assert time.monotonic() - start < 0.7
    assert outcome.reason == "time_budget_exhausted"
    assert not outcome.verification_available
    assert outcome.new_answer is None
    sequence = ["zero", "initial", "retrieve", "generate", "recheck"]
    assert events == sequence[1 : sequence.index(stage) + 1]


@pytest.mark.parametrize("case", ["match", "empty", "missing", "notes", "ask", "decline", "prechecked", "expired"])
async def test_request_registry_scopes_claims_and_repair(monkeypatch, case: str) -> None:
    calls = []
    contexts = []
    evidence = []
    source = DataSource.NOTES if case == "notes" else DataSource.MEDIA_DB
    base = Document(id="1", content="original source", metadata={"source": source}, source=source)
    target = Document(id="2", content="targeted evidence", metadata={"source": source}, source=source)
    excluded = Document(id="3", content="outside selection", metadata={"source": source}, source=source)
    foreign = Document(id="1", content="other workspace", metadata={"workspace_id": "other"})
    registry = MultiDatabaseRetriever({})

    class Media:
        config = RetrievalConfig(max_results=90)

        async def retrieve_hybrid(self, **kwargs: Any) -> list:
            calls.append((self.config.max_results, kwargs.get("allowed_media_ids")))
            return [] if case == "empty" else [excluded, foreign, target]

    async def retrieve(*args: Any, **kwargs: Any) -> list:
        return [base]

    if case != "missing":
        registry.retrievers[DataSource.MEDIA_DB] = Media()
    monkeypatch.setattr(registry, "retrieve", retrieve)
    monkeypatch.setattr(up, "MultiDatabaseRetriever", lambda *a, **k: registry)
    monkeypatch.setattr(up, "AnswerGenerator", Generator)

    class Repair(Generator):
        async def generate(self, **kwargs: Any) -> dict:
            contexts.append(kwargs["context"])
            return {"answer": "Repaired."}

    class Claims:
        def __init__(self, *args: Any) -> None:
            pass

        async def run(self, **kwargs: Any) -> dict:
            if kwargs["retrieve_fn"]:
                docs = await kwargs["retrieve_fn"]("claim", top_k=2)
                evidence.extend(doc.id for doc in docs)
                return {"claims": [{"id": "old"}], "summary": BAD}
            if case in {"ask", "decline"}:
                raise RuntimeError("recheck unavailable")
            return {"claims": [{"id": "new", "label": "supported"}], "summary": GOOD}

    async def build(self: Any) -> tuple:
        return Claims(), None, {"used": False}

    monkeypatch.setattr(up, "_resolve_claims_engine", lambda: Claims)
    monkeypatch.setattr(pv, "ClaimsEngine", Claims)
    monkeypatch.setattr(pv.PostGenerationVerifier, "_build_claims_engine", build)
    monkeypatch.setattr(pv, "AnswerGenerator", Repair)
    result = await up.unified_rag_pipeline(
        query="question",
        sources=[source.value],
        enable_generation=True,
        enable_post_verification=True,
        enable_claims=case == "prechecked",
        enable_cache=False,
        adaptive_time_budget_sec=0 if case == "expired" else None,
        enable_citations=True,
        enable_chunk_citations=True,
        adaptive_advanced_rewrites=False,
        include_media_ids=None if case == "notes" else [1, 2],
        low_confidence_behavior=case if case in {"ask", "decline"} else "ask",
        top_k=1,
        search_mode="hybrid",
    )
    info = result.metadata["post_verification"]
    if case == "expired":
        assert result.generated_answer == "Corrected answer."
        assert not calls and not contexts
        assert info["failure_code"] == "verification_timeout"
        assert not info["verification_available"]
        return
    if case in {"ask", "decline"}:
        assert not info["fixed"]
        assert ("please clarify" if case == "ask" else "Insufficient evidence") in result.generated_answer
        return
    if case in {"match", "empty", "prechecked"}:
        assert calls == [(2, [1, 2]), (1, [1, 2])]
    else:
        assert not calls
    expected = target if case in {"match", "prechecked"} else base
    assert evidence == [expected.id]
    assert contexts == [expected.content]
    assert [doc["id"] for doc in result.documents] == [expected.id]
    assert [c["source_document_id"] for c in result.metadata["chunk_citations"]] == [expected.id]
    assert result.generated_answer == "Repaired."
    assert info["fixed"] and info["unsupported_count"] == 0
    assert info["original"]["unsupported_count"] == 1
    assert result.metadata["claims"] == [{"id": "new", "label": "supported"}]
    assert result.metadata["factuality"] == GOOD


async def test_direct_claim_lookup_stays_within_base_documents(monkeypatch):
    """Without an explicit registry scope, preserve the caller's document selection."""
    base = Document(id="1", content="selected", metadata={})
    outside = Document(id="2", content="outside", metadata={})
    seen = []

    class Media:
        async def retrieve_hybrid(self, **kwargs):
            return [outside, base]

    class Claims:
        async def run(self, **kwargs):
            seen.extend(await kwargs["retrieve_fn"]("claim", top=2))
            return {"claims": [{"id": "original"}], "summary": GOOD}

    async def build(self):
        return Claims(), None, {"used": False}

    registry = MultiDatabaseRetriever({})
    registry.retrievers[DataSource.MEDIA_DB] = Media()
    monkeypatch.setattr(pv, "MultiDatabaseRetriever", lambda *a, **k: registry)
    monkeypatch.setattr(pv, "ClaimsEngine", Claims)
    monkeypatch.setattr(pv.PostGenerationVerifier, "_build_claims_engine", build)
    await pv.PostGenerationVerifier().verify_and_maybe_fix(
        query="question", answer="answer", base_documents=[base], media_db_path="media.db"
    )
    assert seen == [base]


async def test_citation_refresh_does_not_repeat_filtering_or_chain_extraction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refreshing a repaired answer must retain its already verified documents."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from tldw_Server_API.app.core.RAG.rag_service.pipeline.post_retrieval import build_citations_and_chains
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.run_config import RagRunConfig

    config = RagRunConfig.from_kwargs(
        query="question", enable_citations=True, enable_evidence_chains=True, enable_knowledge_strips=True
    )
    document = Document(id="new", content="repaired", metadata={})
    result = SimpleNamespace(documents=[document], errors=[], metadata={}, timings={})
    state = SimpleNamespace(query="question", result=result, top_k=1)
    citations = SimpleNamespace(
        academic_citations=["refreshed"], chunk_citations=[], inline_markers={}, citation_map={}
    )
    generator = SimpleNamespace(
        generate_citations=AsyncMock(return_value=citations), generate_citations_with_chains=AsyncMock()
    )
    monkeypatch.setattr(up, "CitationGenerator", lambda: generator)
    monkeypatch.setattr(up, "process_knowledge_strips", AsyncMock())
    monkeypatch.setattr(up, "EvidenceChainBuilder", Mock())

    await build_citations_and_chains(config, state, citations_only=True)

    assert result.metadata["academic_citations"] == ["refreshed"]
    generator.generate_citations_with_chains.assert_not_awaited()
    up.process_knowledge_strips.assert_not_awaited()
    up.EvidenceChainBuilder.assert_not_called()


async def test_media_evidence_handles_unset_pipeline_state_slots_and_respects_safety_filters() -> None:
    """Cache-hit states with unset slots must not raise UnboundLocalError, and safety filters disable fresh DB reads."""
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.claims import _optional_state_attr, media_evidence
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.prepare import init_run, prepare_request
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.run_config import RagRunConfig
    from tldw_Server_API.app.core.RAG.rag_service.pipeline.run_state import PipelineState

    raw_state = PipelineState.__new__(PipelineState)
    raw_state.resolved_data_sources = [DataSource.MEDIA_DB]
    raw_state.enable_date_filter = False
    raw_state.retrieval_index_namespace = None
    raw_state.workspace_id = None
    assert _optional_state_attr(raw_state, "retriever") is None
    assert _optional_state_attr(raw_state, "config") is None

    base_cfg = RagRunConfig.from_kwargs(query="question")
    with MultiDatabaseRetriever({}) as registry:
        unfiltered = media_evidence(base_cfg, raw_state, registry)
        assert unfiltered.registry is registry
        assert unfiltered.config is None

        for safety_kwargs in (
            {"enable_security_filter": True},
            {"enable_content_policy_filter": True},
            {"enable_html_sanitizer": True},
            {"ocr_confidence_threshold": 0.75},
            {"chunk_type_filter": ["text"]},
        ):
            restricted_cfg = RagRunConfig.from_kwargs(query="question", **safety_kwargs)
            restricted = media_evidence(restricted_cfg, raw_state, registry)
            assert restricted.registry is None, f"Expected registry=None for {safety_kwargs}"

    initialized = PipelineState(base_cfg)
    initialized.enable_cache = False
    initialized.expand_query = False
    initialized.enable_hyde = False
    prepare_request(base_cfg, initialized)
    init_run(base_cfg, initialized)
    assert initialized.retriever is None
    assert initialized.config is None


async def test_media_evidence_search_resets_inherited_query_vector_and_forwards_vector_mode_hyde() -> None:
    """Vector mode forwards HyDE vectors while clearing stale inherited config.query_vector."""
    from types import SimpleNamespace

    seen: list[tuple[Any, Any]] = []

    class _MediaBackend:
        def __init__(self) -> None:
            self.config = SimpleNamespace(max_results=10, query_vector=[9.0, 9.0])

        async def _retrieve_vector(self, **kwargs: Any) -> list[Document]:
            seen.append((self.config.query_vector, kwargs.get("query_vector")))
            return [Document(id="1", content="match", metadata={"media_id": 1}, source=DataSource.MEDIA_DB, score=0.9)]

    registry = SimpleNamespace(retrievers={DataSource.MEDIA_DB: _MediaBackend()})
    inherited = SimpleNamespace(max_results=10, query_vector=[1.0, 2.0])
    evidence = pv.MediaEvidence(registry=registry, config=inherited)

    await evidence.search("claim lookup", limit=3, mode="vector", alpha=0.7)
    await evidence.search("hyde lookup", limit=3, mode="vector", alpha=0.7, vector=[0.5, 0.5])

    assert inherited.query_vector == [1.0, 2.0]
    assert seen == [(None, None), (None, [0.5, 0.5])]


async def test_scoped_media_accepts_serialized_dict_base_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serialized dict base_documents (from adaptive_rerun) match DataSource.MEDIA_DB Documents."""
    from types import SimpleNamespace

    kept = Document(id="1", content="kept", metadata={"media_id": 1}, source=DataSource.MEDIA_DB, score=0.8)
    other = Document(id="2", content="other", metadata={"media_id": 2}, source=DataSource.MEDIA_DB, score=0.9)
    seen: list[Document] = []

    class _Backend:
        async def retrieve_hybrid(self, **_kwargs: Any) -> list[Document]:
            return [other, kept]

    class _Claims:
        def __init__(self, _analyze: Any) -> None:
            pass

        async def run(self, **kwargs: Any) -> dict[str, Any]:
            seen.extend(await kwargs["retrieve_fn"]("claim", 5))
            return {"claims": [], "summary": {"total": 0, "supported": 0, "unsupported": 0, "refuted": 0}}

    async def _build(self: Any) -> tuple[Any, Any, dict[str, bool]]:
        return _Claims(None), None, {"used": False}

    monkeypatch.setattr(pv, "MultiDatabaseRetriever", lambda *a, **k: SimpleNamespace(retrievers={DataSource.MEDIA_DB: _Backend()}))
    monkeypatch.setattr(pv, "ClaimsEngine", _Claims)
    monkeypatch.setattr(pv.PostGenerationVerifier, "_build_claims_engine", _build)

    serialized_doc = {"id": "1", "content": "kept", "source": "media_db", "metadata": {"media_id": 1}}
    await pv.PostGenerationVerifier().verify_and_maybe_fix(
        query="question",
        answer="answer",
        base_documents=[serialized_doc],  # type: ignore[list-item]  # contract test passes serialized dict fixture
        media_db_path="media.db",
    )
    assert seen == [kept]


async def test_timeout_with_credential_runtime_drains_owned_worker_before_returning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Timeout with an active credential_runtime waits for owned mark_used before returning."""
    closed = False
    marked = False
    started = asyncio.Event()

    class _Runtime:
        async def mark_used(self, _handle: Any) -> None:
            nonlocal marked
            if closed:
                raise RuntimeError("Provider credential runtime is closed")
            marked = True

    class _Claims:
        def __init__(self, _analyze: Any) -> None:
            pass

        async def run(self, **_kwargs: Any) -> dict[str, Any]:
            started.set()
            await asyncio.sleep(0.05)
            return {"claims": [], "summary": {"total": 0, "supported": 0, "unsupported": 0, "refuted": 0}}

    async def _build(self: Any) -> tuple[Any, Any, dict[str, bool]]:
        return _Claims(None), object(), {"used": True}

    monkeypatch.setattr(pv, "ClaimsEngine", _Claims)
    monkeypatch.setattr(pv.PostGenerationVerifier, "_build_claims_engine", _build)

    verifier = pv.PostGenerationVerifier(time_budget_sec=0.01, credential_runtime=_Runtime())
    outcome = await verifier.verify_and_maybe_fix(query="question", answer="answer", base_documents=[])
    closed = True

    assert outcome.failure_code == "verification_timeout"
    assert started.is_set()
    assert marked is True
