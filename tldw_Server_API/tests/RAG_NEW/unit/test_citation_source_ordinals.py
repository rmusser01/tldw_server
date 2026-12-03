"""Bibliography ordinals are scoped to emitted sources in a single result."""

import pytest

from tldw_Server_API.app.core.RAG.rag_service.citations import (
    AcademicCitationFormatter,
    CitationGenerator,
    CitationStyle,
)
from tldw_Server_API.app.core.RAG.rag_service.types import Document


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
