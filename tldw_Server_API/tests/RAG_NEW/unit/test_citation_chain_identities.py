"""Match evidence to retrieved chunks and whole documents while keeping bibliography grouping."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.RAG.rag_service.citations import CitationGenerator
from tldw_Server_API.app.core.RAG.rag_service.evidence_chains import EvidenceChainBuilder
from tldw_Server_API.app.core.RAG.rag_service.types import Document, EvidenceChain, EvidenceNode


@pytest.mark.asyncio
async def test_multiple_chains_enrich_only_the_matched_chunk_and_whole_document(monkeypatch):
    documents = [
        Document(id="page-1", content="sibling", source_document_id="book", metadata={"title": "Book"}),
        Document(id="page-2", content="excerpt", source_document_id="book", metadata={"title": "Book"}),
        Document(id="whole", content="complete", metadata={"title": "Article"}),
    ]
    nodes = [
        EvidenceNode("book", "page-2", "Exact evidence", 0.9, supports=["claim-A"]),
        EvidenceNode("whole", "whole", "Whole document fact", 0.8, supports=["claim-B"]),
        EvidenceNode("book", "absent-page", "Missing evidence", 0.7, supports=["claim-C"]),
    ]
    chains = [EvidenceChain("query", nodes), EvidenceChain("query", [nodes[0]])]
    monkeypatch.setattr(EvidenceChainBuilder, "build_chains", AsyncMock(return_value=SimpleNamespace(chains=chains)))
    generator = CitationGenerator()
    plain = await generator.generate_citations(documents)
    linked, _ = await generator.generate_citations_with_chains(documents, query="query")

    sibling, selected, whole = linked.chunk_citations
    assert "Key facts" not in sibling.usage_context
    assert selected.usage_context.count("Exact evidence") == selected.usage_context.count("Supports 1 claim") == 1
    assert "Whole document fact" in whole.usage_context
    assert all("Missing evidence" not in citation.usage_context for citation in linked.chunk_citations)
    assert linked.academic_citations == plain.academic_citations
    assert linked.citation_map == plain.citation_map == {"book": ["page-1", "page-2"], "whole": ["whole"]}
