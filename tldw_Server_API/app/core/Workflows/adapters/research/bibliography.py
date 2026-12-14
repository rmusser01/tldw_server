"""Research bibliography and citation adapters.

This module includes adapters for citation and bibliography operations:
- doi_resolve: Resolve DOI to metadata
- reference_parse: Parse citation strings
- bibtex_generate: Generate BibTeX entries
- literature_review: Generate literature review summaries
"""

from __future__ import annotations

import json
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal, LLMQuotaExceededError
from tldw_Server_API.app.core.http_client import afetch, create_async_client
from tldw_Server_API.app.core.testing import is_test_mode
from tldw_Server_API.app.core.Workflows.adapters._common import _extract_openai_content
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.research._config import (
    BibtexGenerateConfig,
    DOIResolveConfig,
    LiteratureReviewConfig,
    ReferenceParseConfig,
)

_REVIEW_PROMPT_MAX_CHARS = 16_000
_REVIEW_STYLES = {
    "narrative": "Write a narrative synthesis organized by recurring themes and disagreements.",
    "systematic": "Write a systematic review comparing methods, results and limitations. "
    "Identify any missing selection criteria explicitly.",
    "scoping": "Write a scoping review mapping the available evidence, topics and research gaps.",
    "brief": "Write a concise 2-3 paragraph overview.",
    "detailed": "Write a comprehensive review with sections for themes, gaps, and future directions.",
    "comparative": "Compare and contrast the different approaches and findings.",
}


def _author_names(authors: Any) -> list[str]:
    """Accept the workflow's text names and CSL personal or corporate authors."""
    names = []
    for author in authors if isinstance(authors, list) else [authors]:
        if isinstance(author, dict):
            author = author.get("literal") or " ".join(
                str(author[key]) for key in ("given", "family") if author.get(key)
            )
        if isinstance(author, str) and author.strip():
            names.append(author.strip())
    return names


def _citation_metadata(data: dict[str, Any]) -> dict[str, Any]:
    """Map CSL and previous DOI outputs to the same citation fields without mutating the source."""
    issued = data.get("issued") or []
    if isinstance(issued, dict):
        parts = issued.get("date-parts")
        issued = parts[0] if isinstance(parts, list) and parts else []
    if not isinstance(issued, list):
        issued = []
    container = data.get("container_title") or data.get("container-title") or ""
    if isinstance(container, list):
        container = container[0] if container else ""
    return {
        "title": data.get("title", ""),
        "authors": _author_names(data.get("authors") or data.get("author")),
        "container_title": container,
        "journal": data.get("journal") or container,
        "issued": issued,
        "year": data.get("year") or (issued[0] if issued else ""),
        "publisher": data.get("publisher", ""),
        "type": data.get("type", ""),
        "abstract": data.get("abstract", ""),
        "volume": data.get("volume", ""),
        "number": data.get("number") or data.get("issue", ""),
        "pages": data.get("pages") or data.get("page", ""),
        "booktitle": data.get("booktitle", ""),
        "url": data.get("url") or data.get("URL", ""),
        "doi": data.get("doi") or data.get("DOI", ""),
    }


async def _managed_afetch(**kwargs: Any) -> Any:
    timeout = kwargs.get("timeout")
    async with create_async_client(timeout=timeout) as client:
        return await afetch(client=client, **kwargs)


@registry.register(
    "doi_resolve",
    category="research",
    description="Resolve DOI",
    parallelizable=True,
    tags=["research", "citations"],
    config_model=DOIResolveConfig,
)
async def run_doi_resolve_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Resolve DOI to metadata.

    Config:
      - doi: str - DOI to resolve (e.g., "10.1000/xyz123")
    Output:
      - metadata: dict - Paper metadata
      - resolved: bool
    """
    from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string as _tmpl

    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    doi = config.get("doi") or ""
    if isinstance(doi, str):
        doi = _tmpl(doi, context) or doi

    if not doi:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            doi = prev.get("doi") or ""

    if not doi:
        return {"metadata": {}, "error": "missing_doi", "resolved": False}

    # Clean DOI
    doi = doi.strip()
    if doi.startswith("https://doi.org/"):
        doi = doi[16:]
    elif doi.startswith("http://doi.org/"):
        doi = doi[15:]
    elif doi.startswith("doi:"):
        doi = doi[4:]

    # TEST_MODE: return simulated result without network call
    if is_test_mode():
        return {
            "metadata": {
                "doi": doi,
                "title": f"Simulated Paper for DOI {doi}",
                "authors": ["Test Author", "Another Author"],
                "journal": "Simulated Journal",
                "year": 2023,
                "volume": "1",
                "issue": "1",
                "pages": "1-10",
                "publisher": "Simulated Publisher",
                "url": f"https://doi.org/{doi}",
            },
            "resolved": True,
            "simulated": True,
        }

    try:
        response = await _managed_afetch(
            method="GET",
            url=f"https://doi.org/{doi}",
            headers={"Accept": "application/vnd.citationstyles.csl+json"},
            allow_redirects=True,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()

        metadata = _citation_metadata(data)
        metadata["doi"] = doi
        return {"metadata": metadata, "resolved": True}

    except Exception:
        logger.error("DOI resolve error")
        return {"metadata": {}, "error": "DOI resolution failed", "resolved": False}


@registry.register(
    "reference_parse",
    category="research",
    description="Parse references",
    parallelizable=True,
    tags=["research", "citations"],
    config_model=ReferenceParseConfig,
)
async def run_reference_parse_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Parse citation string to structured data.

    Config:
      - reference: str - Citation string to parse (legacy alias citation)
      - provider: str - LLM provider (for parsing)
      - model: str - Model to use
    Output:
      - parsed: dict - Structured citation data
    """
    from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string as _tmpl

    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    citation = config.get("reference") or config.get("citation") or ""
    if isinstance(citation, str):
        citation = _tmpl(citation, context) or citation

    if not citation:
        return {"parsed": {}, "error": "missing_citation"}

    try:
        from tldw_Server_API.app.core.Chat.chat_service import perform_chat_api_call_async

        prompt = f"""Parse this citation into structured JSON with these fields:
- authors: list of author names
- title: paper/article title
- journal: journal or publication name
- year: publication year
- volume: volume number
- issue: issue number
- pages: page range
- doi: DOI if present
- url: URL if present

Expected format: {config.get("format") or "auto"}
Citation: {citation}

Return JSON only."""

        messages = [{"role": "user", "content": prompt}]
        response = await perform_chat_api_call_async(
            llm_surface="workflows.step",
            messages=messages,
            api_provider=config.get("provider"),
            model=config.get("model"),
            system_message="Parse citations into structured JSON.",
            max_tokens=500,
            temperature=0.1,
        )

        result_text = _extract_openai_content(response) or ""
        try:
            start = result_text.find("{")
            end = result_text.rfind("}") + 1
            if start >= 0 and end > start:
                parsed = json.loads(result_text[start:end])
                return {"parsed": parsed}
        except json.JSONDecodeError:
            pass

        return {"parsed": {}, "raw_text": result_text}

    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise
    except Exception:
        logger.error("Reference parse error")
        return {"parsed": {}, "error": "Reference parsing failed"}


@registry.register(
    "bibtex_generate",
    category="research",
    description="Generate BibTeX",
    parallelizable=True,
    tags=["research", "citations"],
    config_model=BibtexGenerateConfig,
)
async def run_bibtex_generate_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Generate BibTeX entry from metadata.

    Config:
      - source: dict - Paper metadata (legacy alias metadata)
      - entry_type: str - BibTeX entry type (article, book, inproceedings)
      - key: str - Citation key (legacy alias cite_key, auto-generated if missing)
    Output:
      - bibtex: str
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    metadata = config.get("source") or config.get("metadata") or {}

    if not metadata:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            metadata = prev.get("metadata") or prev.get("parsed") or {}

    if not metadata:
        return {"bibtex": "", "error": "missing_metadata"}

    if not isinstance(metadata, dict):
        return {"bibtex": "", "error": "invalid_metadata"}
    metadata = _citation_metadata(metadata)
    entry_type = config.get("entry_type") or {
        "book": "book",
        "paper-conference": "inproceedings",
        "thesis": "phdthesis",
    }.get(str(metadata["type"]), "article")
    cite_key = config.get("key") or config.get("cite_key")
    if entry_type == "inproceedings" and not metadata["booktitle"]:
        metadata["booktitle"] = metadata["journal"]
        metadata["journal"] = ""

    # Auto-generate cite key
    if not cite_key:
        authors = metadata.get("authors", [])
        first_author = authors[0].split()[-1] if authors else "unknown"
        year = metadata.get("year", "")
        cite_key = f"{first_author.lower()}{year}"

    # Build BibTeX
    lines = [f"@{entry_type}{{{cite_key},"]

    field_map = {
        "title": "title",
        "authors": "author",
        "journal": "journal",
        "year": "year",
        "volume": "volume",
        "number": "number",
        "pages": "pages",
        "doi": "doi",
        "url": "url",
        "publisher": "publisher",
        "booktitle": "booktitle",
        "abstract": "abstract",
    }

    for meta_key, bib_key in field_map.items():
        value = metadata.get(meta_key)
        if value:
            if isinstance(value, list):
                value = " and ".join(map(str, value))
            lines.append(f"  {bib_key} = {{{value}}},")

    lines.append("}")
    bibtex = "\n".join(lines)

    return {"bibtex": bibtex, "text": bibtex, "cite_key": cite_key}


def _review_prompt(
    papers: list[dict[str, Any]], topic: str, style: str, sections: list[str], limit: int
) -> tuple[str, dict[str, Any]]:
    """Pack complete paper excerpts after reserving room for the review instructions."""
    topic_hint = f' on the topic of "{topic}"' if topic else ""
    header = f"Generate a literature review{topic_hint} based on these papers:\n"
    instructions = "\n" + _REVIEW_STYLES.get(style, _REVIEW_STYLES["brief"])
    if sections:
        instructions += "\nUse these sections in order:\n" + "\n".join(f"- {name}" for name in sections)
    remaining = _REVIEW_PROMPT_MAX_CHARS - len(header) - len(instructions)
    excerpts = []
    clipped_abstracts = 0
    for index, paper in enumerate(papers[:limit], start=1):
        authors = ", ".join(_author_names(paper.get("authors") or paper.get("author"))[:3])
        abstract = paper.get("abstract") or paper.get("summary") or ""
        excerpt = (
            f"\n{index}. {paper.get('title') or ''} ({paper.get('year') or ''})\n"
            f"Authors: {authors}\nAbstract: {abstract[:500]}\n"
        )
        if len(excerpt) > remaining:
            break
        excerpts.append(excerpt)
        remaining -= len(excerpt)
        clipped_abstracts += int(len(abstract) > 500)
    coverage = {
        "paper_count": len(excerpts),
        "supplied_paper_count": len(papers),
        "omitted_paper_count": len(papers) - len(excerpts),
        "truncated": len(excerpts) < len(papers),
        "abstracts_truncated": clipped_abstracts,
    }
    return header + "".join(excerpts) + instructions, coverage


@registry.register(
    "literature_review",
    category="research",
    description="Generate literature review",
    parallelizable=True,
    tags=["research", "academic"],
    config_model=LiteratureReviewConfig,
)
async def run_literature_review_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Generate literature review summary from search results.

    Config:
      - papers: list[dict] - Papers to summarize
      - topic: str - Review topic
      - style: str - narrative (default), systematic, scoping or a legacy review style
      - sections: list[str] - Requested section headings, in order
      - max_papers: int - Upper bound before applying the prompt budget
      - provider: str - LLM provider
      - model: str - Model to use
    Output:
      - review: str
      - paper_count: int - Papers included, alongside supplied and omitted counts
    """
    from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string as _tmpl

    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    papers = config.get("papers") or []

    if not papers:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            papers = prev.get("papers") or []

    if not papers:
        return {"review": "", "error": "missing_papers"}

    topic = config.get("topic", "")
    if isinstance(topic, str):
        topic = _tmpl(topic, context) or topic

    style = config.get("style") or "narrative"
    sections = config.get("sections") or []
    try:
        limit = int(config.get("max_papers", 20))
    except (TypeError, ValueError, OverflowError):
        return {"review": "", "error": "invalid_max_papers"}
    if not 1 <= limit <= 100:
        return {"review": "", "error": "invalid_max_papers"}
    if not isinstance(papers, list) or not all(isinstance(p, dict) for p in papers[:limit]):
        return {"review": "", "error": "invalid_papers"}
    if not isinstance(sections, list) or not all(isinstance(section, str) for section in sections):
        return {"review": "", "error": "invalid_sections"}

    try:
        from tldw_Server_API.app.core.Chat.chat_service import perform_chat_api_call_async

        prompt, coverage = _review_prompt(papers, topic, style, sections, limit)
        if not coverage["paper_count"]:
            return {"review": "", "error": "review_prompt_too_large", **coverage}
        messages = [{"role": "user", "content": prompt}]
        response = await perform_chat_api_call_async(
            llm_surface="workflows.step",
            messages=messages,
            api_provider=config.get("provider"),
            model=config.get("model"),
            system_message="Write academic literature reviews.",
            max_tokens=2000,
            temperature=0.5,
        )

        review = _extract_openai_content(response) or ""
        return {"review": review, "text": review, "style": style, **coverage}

    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise
    except Exception:
        logger.error("Literature review error")
        return {"review": "", "error": "Literature review generation failed"}
