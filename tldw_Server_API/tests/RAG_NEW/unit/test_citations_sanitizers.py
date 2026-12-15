from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.RAG.rag_service import citations, evidence_chains
from tldw_Server_API.app.core.RAG.rag_service.citations import (
    AcademicCitationFormatter,
    CitationGenerator,
    CitationStyle,
)
from tldw_Server_API.app.core.RAG.rag_service.types import DataSource, Document
from tldw_Server_API.tests.RAG_NEW.unit.test_generation_executor import (
    _RecordingCredentialRuntime,
)

pytestmark = pytest.mark.unit


class _LoggerStub:
    def __init__(self) -> None:
        self.debugs: list[str] = []
        self.warnings: list[str] = []

    def debug(self, message: str) -> None:
        self.debugs.append(str(message))

    def warning(self, message: str) -> None:
        self.warnings.append(str(message))


class _MetricsStub:
    def increment(self, *_args, **_kwargs) -> None:
        return None


def test_citation_date_parse_log_omits_raw_value_and_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    logger_stub = _LoggerStub()
    monkeypatch.setattr(citations, "logger", logger_stub)
    monkeypatch.setattr(citations, "get_metrics_registry", lambda: _MetricsStub())

    raw_date = "not-a-date /private/rag/citation-source.json?token=secret-token"
    formatter = AcademicCitationFormatter()

    formatted = formatter._format_date(raw_date, style="mla")

    assert formatted == raw_date
    assert logger_stub.debugs == ["Citation date parse failed; returning raw"]
    joined = "\n".join(logger_stub.debugs)
    assert "/private/" not in joined
    assert "secret-token" not in joined
    assert "Invalid isoformat" not in joined


@pytest.mark.asyncio
async def test_evidence_chain_building_fallback_log_omits_exception_details(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger_stub = _LoggerStub()
    monkeypatch.setattr(citations, "logger", logger_stub)

    async def fail_build_chains(self, *_args, **_kwargs):
        raise RuntimeError(
            "chain build failed for /private/rag/evidence.db?token=secret-token"
        )

    monkeypatch.setattr(
        evidence_chains.EvidenceChainBuilder,
        "build_chains",
        fail_build_chains,
    )

    document = Document(
        id="chunk-1",
        content="RAG systems use evidence chains to support answers.",
        source=DataSource.MEDIA_DB,
        score=0.9,
        metadata={"title": "Evidence Chains", "author": "Ada Lovelace"},
        source_document_id="doc-1",
    )
    generator = CitationGenerator()

    result, chain_result = await generator.generate_citations_with_chains(
        documents=[document],
        query="evidence chains",
        generated_answer="Evidence chains support RAG answers.",
    )

    assert chain_result is None
    assert result.chunk_citations
    assert result.chunk_citations[0].chunk_id == "chunk-1"
    assert logger_stub.warnings == ["Evidence chain building failed"]
    joined = "\n".join(logger_stub.warnings)
    assert "/private/" not in joined
    assert "secret-token" not in joined
    assert "evidence.db" not in joined


@pytest.mark.asyncio
async def test_citation_chain_builder_receives_credential_runtime(monkeypatch) -> None:
    runtime = _RecordingCredentialRuntime()
    captured: dict[str, object] = {}

    class FakeChainBuilder:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)

        async def build_chains(self, **_kwargs):
            return SimpleNamespace(chains=[])

    monkeypatch.setattr(evidence_chains, "EvidenceChainBuilder", FakeChainBuilder)
    document = Document(
        id="chunk-runtime",
        content="Credential runtime evidence.",
        source=DataSource.MEDIA_DB,
        metadata={"title": "Runtime Evidence"},
    )

    await CitationGenerator().generate_citations_with_chains(
        documents=[document],
        query="credential runtime",
        credential_runtime=runtime,
        llm_provider="anthropic",
        llm_model="claude-test",
    )

    assert captured["credential_runtime"] is runtime
    assert captured["llm_provider"] == "anthropic"
    assert captured["llm_model"] == "claude-test"


@pytest.mark.asyncio
@pytest.mark.parametrize("style", tuple(CitationStyle))
async def test_bibliography_keeps_standalone_styles_and_numbers_only_emitted_sources(style):
    documents = [
        Document(id="empty", content="", metadata={}),
        Document(id="b1", content="first", source_document_id="b", metadata={"title": "Beta"}),
        Document(id="a1", content="second", source_document_id="a", metadata={"title": "Alpha"}),
        Document(id="b2", content="last", source_document_id="b", metadata={"title": "Beta"}),
    ]
    generator = CitationGenerator()
    formatter = AcademicCitationFormatter()
    result = await generator.generate_citations(documents, style=style, include_chunks=False)
    if style == CitationStyle.IEEE:
        assert formatter.format_citation({"title": "Beta"}, style) == '[1] "Beta".'
        assert result.academic_citations == ['[1] "Beta".', '[2] "Alpha".']
    else:
        assert result.academic_citations == [
            formatter.format_citation({"title": title}, style) for title in ("Beta", "Alpha")
        ]
    assert result.citation_map == {"b": ["b1", "b2"], "a": ["a1"]}
    assert result.chunk_citations == []
