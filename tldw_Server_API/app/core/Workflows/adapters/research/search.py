"""Research search adapters.

This module includes adapters for academic search operations:
- arxiv_search: Search arXiv
- arxiv_download: Download from arXiv
- pubmed_search: Search PubMed
- semantic_scholar_search: Search Semantic Scholar
- google_scholar_search: Search Google Scholar
- patent_search: Search patents
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import tempfile
import threading
import time
from collections.abc import Callable, Coroutine, Mapping
from contextlib import aclosing
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.parse import urljoin
from uuid import uuid4

from loguru import logger

from tldw_Server_API.app.core.http_client import (
    DEFAULT_MAX_REDIRECTS,
    RetryPolicy,
    afetch,
    astream_bytes,
    create_async_client,
)
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import (
    BoundedDaemonPool,
    await_bounded_daemon_with_timeout,
)
from tldw_Server_API.app.core.testing import is_test_mode as _is_test_mode
from tldw_Server_API.app.core.Workflows.adapters._common import _resolve_artifacts_dir
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.research import _search_filters as filters
from tldw_Server_API.app.core.Workflows.adapters.research._config import (
    ArxivDownloadConfig,
    ArxivSearchConfig,
    GoogleScholarSearchConfig,
    PatentSearchConfig,
    PubmedSearchConfig,
    SemanticScholarSearchConfig,
)

_ACADEMIC_POOL = BoundedDaemonPool(4)
_PDF_LIMIT = 50 * 1024 * 1024


class _WorkflowCancelled(Exception):
    """The workflow requested cancellation while awaiting a paper operation."""


async def _wait_for_paper(operation: Coroutine[Any, Any, Any], context: dict[str, Any]) -> Any:
    """Observe workflow cancellation and drain async cleanup before returning."""
    cancelled = context.get("is_cancelled")
    if not callable(cancelled):
        return await operation
    task = asyncio.create_task(operation)
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.25)
            if cancelled():
                raise _WorkflowCancelled
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        elif not task.cancelled():
            task.exception()


def _paper_timeout(config: dict[str, Any], ceiling: float) -> float:
    """Honor a shorter workflow timeout, including the nullable catalog default."""
    configured = config.get("timeout_seconds")
    if configured is None:
        return ceiling
    timeout = float(configured)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Invalid paper operation timeout")
    return min(timeout, ceiling)


async def _academic_call(
    call: Callable[[threading.Event], Any], config: dict[str, Any], context: dict[str, Any]
) -> Any:
    """Bound SDK calls across workflows, including calls abandoned by their caller."""
    timeout = _paper_timeout(config, 300.0)
    stopped = threading.Event()
    try:
        return await _wait_for_paper(
            await_bounded_daemon_with_timeout(
                lambda: call(stopped),
                pool=_ACADEMIC_POOL,
                name="workflow-academic",
                timeout_seconds=timeout,
                timeout_message="Academic provider timed out",
            ),
            context,
        )
    finally:
        # A blocked SDK call keeps its slot until exit. Do not fetch further pages.
        stopped.set()


class _PaperRedirect(Exception):
    """Stop a redirect before reading its body."""


async def _stream_pdf(url: str, directory: Path) -> Path:
    """Stream an identity-encoded PDF to a private file with per-hop egress checks."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.download_utils import (
        _finish_file_io,
        _max_bytes_for_media_type,
        _open_download_destination,
    )

    limit = min(_PDF_LIMIT, _max_bytes_for_media_type("pdf") or _PDF_LIMIT)
    expected_size = None

    def check_headers(status: int, headers: Mapping[str, str]) -> None:
        nonlocal expected_size
        if status in {301, 302, 303, 307, 308} and headers.get("location"):
            raise _PaperRedirect(headers["location"])
        mime = headers.get("content-type", "").split(";", 1)[0].strip().lower()
        encoding = headers.get("content-encoding", "identity").strip().lower()
        if status != 200 or mime != "application/pdf" or encoding != "identity":
            raise ValueError("Unexpected PDF response")
        if "content-length" in headers:
            expected_size = int(headers["content-length"])
            if not 0 < expected_size <= limit:
                raise ValueError("Invalid PDF size")

    for _ in range(DEFAULT_MAX_REDIRECTS + 1):
        # A new client for each hop keeps cookies from crossing origins.
        async with create_async_client(timeout=60, trust_env=False) as client:
            stream = astream_bytes(
                client=client,
                method="GET",
                url=url,
                headers={"Accept-Encoding": "identity"},
                timeout=60,
                retry=RetryPolicy(attempts=1),
                chunk_size=65536,
                max_response_bytes=limit,
                on_response=check_headers,
                sensitive_observability=True,
            )
            try:
                async with aclosing(stream), _open_download_destination(directory, "paper.part") as (path, output):
                    size = 0
                    prefix = bytearray()
                    trailer = b""
                    async for chunk in stream:
                        size += len(chunk)
                        if size > limit:
                            raise ValueError("PDF exceeds size limit")
                        prefix.extend(chunk[: 8 - len(prefix)])
                        trailer = (trailer + chunk[-1024:])[-1024:]
                        await _finish_file_io(output.write, chunk)
                    if expected_size is not None and expected_size != size:
                        raise ValueError("PDF length mismatch")
                    if not re.fullmatch(rb"%PDF-[12]\.[0-9]", prefix) or not trailer.rstrip().endswith(b"%%EOF"):
                        raise ValueError("Invalid PDF content")
                return path
            except _PaperRedirect as redirect:
                url = urljoin(url, str(redirect))
    raise ValueError("Too many PDF redirects")


async def _managed_afetch(client: Any | None = None, **kwargs: Any) -> Any:
    if client is not None:
        return await afetch(client=client, **kwargs)
    timeout = kwargs.get("timeout")
    async with create_async_client(timeout=timeout) as client:
        return await afetch(client=client, **kwargs)


@registry.register(
    "arxiv_search",
    category="research",
    description="Search arXiv",
    parallelizable=True,
    tags=["research", "academic"],
    config_model=ArxivSearchConfig,
)
async def run_arxiv_search_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Search arXiv for papers.

    Config:
      - query: str - Search query
      - max_results: int - Maximum results (default: 10)
      - sort_by: str - "relevance", "lastUpdatedDate", "submittedDate"
      - sort_order: str - "ascending", "descending"
    Output:
      - papers: list[dict] - Paper metadata
      - total_results: int
    """
    from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string as _tmpl

    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    query = config.get("query") or ""
    if isinstance(query, str):
        query = _tmpl(query, context) or query

    if not query:
        return {"papers": [], "error": "missing_query"}

    try:
        options = filters.validate(ArxivSearchConfig, config)
        matches = filters.arxiv_predicate(options)
    except filters.UnsupportedFilter:
        return {"papers": [], "error": "unsupported_search_filter"}
    except ValueError:
        return {"papers": [], "error": "invalid_search_filter"}

    # TEST_MODE: return simulated results without network call
    if _is_test_mode():
        return {
            "papers": [
                {
                    "arxiv_id": "2301.00001",
                    "title": f"Simulated Paper on {query}",
                    "authors": ["Test Author", "Another Author"],
                    "summary": f"This is a simulated paper about {query}.",
                    "published": "2023-01-01T00:00:00",
                    "updated": "2023-01-02T00:00:00",
                    "pdf_url": "https://arxiv.org/pdf/2301.00001.pdf",
                    "categories": ["cs.AI", "cs.LG"],
                    "doi": None,
                }
            ],
            "total_results": 1,
            "query": query,
            "simulated": True,
        }

    max_results = options.max_results
    sort_by = options.sort_by
    sort_order = options.sort_order

    def search_papers(stopped: threading.Event) -> list[dict[str, Any]]:
        import arxiv

        sort_map = {
            "relevance": arxiv.SortCriterion.Relevance,
            "lastUpdatedDate": arxiv.SortCriterion.LastUpdatedDate,
            "submittedDate": arxiv.SortCriterion.SubmittedDate,
        }
        order_map = {
            "ascending": arxiv.SortOrder.Ascending,
            "descending": arxiv.SortOrder.Descending,
        }

        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=sort_map.get(sort_by, arxiv.SortCriterion.Relevance),
            sort_order=order_map.get(sort_order, arxiv.SortOrder.Descending),
        )

        papers = []
        for result in islice(search.results(), max_results):
            if stopped.is_set():
                break
            if not matches(result):
                continue
            papers.append({
                "arxiv_id": result.entry_id.split("/")[-1],
                "title": result.title,
                "authors": [a.name for a in result.authors],
                "summary": result.summary,
                "published": result.published.isoformat() if result.published else None,
                "updated": result.updated.isoformat() if result.updated else None,
                "pdf_url": result.pdf_url,
                "categories": result.categories,
                "doi": result.doi,
            })

        return papers

    try:
        papers = await _academic_call(search_papers, config, context)
        return {"papers": papers, "total_results": len(papers), "query": query}
    except _WorkflowCancelled:
        return {"__status__": "cancelled"}
    except ImportError:
        return {"papers": [], "error": "arxiv_library_not_installed"}
    except Exception:
        logger.error("arXiv search error")
        return {"papers": [], "error": "arXiv search failed"}


@registry.register(
    "arxiv_download",
    category="research",
    description="Download from arXiv",
    parallelizable=False,
    tags=["research", "academic"],
    config_model=ArxivDownloadConfig,
)
async def run_arxiv_download_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Download paper PDF from arXiv.

    Config:
      - arxiv_id: str - arXiv paper ID (e.g., "2301.00001")
      - pdf_url: str - Direct PDF URL (alternative)
    Output:
      - pdf_path: str
      - downloaded: bool
    """
    from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string as _tmpl

    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    arxiv_id = config.get("arxiv_id") or ""
    pdf_url = config.get("pdf_url") or ""

    if isinstance(arxiv_id, str):
        arxiv_id = _tmpl(arxiv_id, context) or arxiv_id

    if not arxiv_id and not pdf_url:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            arxiv_id = prev.get("arxiv_id") or ""
            pdf_url = prev.get("pdf_url") or ""

    if not arxiv_id and not pdf_url:
        return {"error": "missing_arxiv_id_or_pdf_url", "downloaded": False}

    # TEST_MODE: return simulated result without actual download
    if _is_test_mode():
        return {
            "pdf_path": str(Path(tempfile.gettempdir()) / f"simulated_{arxiv_id or 'paper'}.pdf"),
            "downloaded": True,
            "arxiv_id": arxiv_id,
            "simulated": True,
        }

    step_run_id = str(context.get("step_run_id") or f"arxiv_download_{int(time.time() * 1000)}")

    def lookup_pdf(_stopped: threading.Event) -> str:
        import arxiv

        location: str = next(arxiv.Search(id_list=[arxiv_id]).results()).pdf_url
        return location

    try:
        if arxiv_id:
            pdf_url = await _academic_call(lookup_pdf, config, context)

        art_dir = _resolve_artifacts_dir(step_run_id)
        art_dir.mkdir(parents=True, exist_ok=True)
        timeout = _paper_timeout(config, 60.0)
        with tempfile.TemporaryDirectory(dir=art_dir) as staging:
            async with asyncio.timeout(timeout):
                partial = await _wait_for_paper(_stream_pdf(pdf_url, Path(staging)), context)
            output_path = partial.replace(art_dir / f"paper-{uuid4().hex}.pdf")

        if callable(context.get("add_artifact")):
            try:
                context["add_artifact"](
                    type="pdf",
                    uri=f"file://{output_path}",
                    mime_type="application/pdf",
                )
            except BaseException:
                output_path.unlink(missing_ok=True)
                raise

        return {"pdf_path": str(output_path), "downloaded": True, "arxiv_id": arxiv_id}
    except _WorkflowCancelled:
        return {"__status__": "cancelled"}
    except ImportError:
        return {"error": "arxiv_library_not_installed", "downloaded": False}
    except Exception:
        logger.error("arXiv download error")
        return {"error": "arXiv download failed", "downloaded": False}


def _pubmed_object(value: Any) -> dict[str, Any]:
    """Reject absent records and NCBI errors at any envelope level."""
    if not isinstance(value, dict) or not value or "error" in value or "ERROR" in value:
        raise ValueError("Invalid PubMed response")
    errors = value.get("errorlist", {})
    if not isinstance(errors, dict):
        raise ValueError("PubMed reported search errors")
    phrases_not_found = errors.get("phrasesnotfound")
    if phrases_not_found is not None and (
        not isinstance(phrases_not_found, list) or any(not isinstance(item, str) for item in phrases_not_found)
    ):
        raise ValueError("PubMed reported search errors")
    # NCBI populates phrasesnotfound for ordinary zero-match and partial-match searches.
    if any(val for key, val in errors.items() if key != "phrasesnotfound"):
        raise ValueError("PubMed reported search errors")
    return value


def _pubmed_ids(response: Any) -> list[str]:
    """Keep only a valid, ordered page of PubMed identifiers."""
    response.raise_for_status()
    result = _pubmed_object(_pubmed_object(response.json()).get("esearchresult"))
    ids = result.get("idlist")
    if not isinstance(ids, list) or any(
        not isinstance(uid, str) or not uid.isascii() or not uid.isdecimal() for uid in ids
    ):
        raise ValueError("Invalid PubMed identifiers")
    count = str(result.get("count", len(ids)))
    if not count.isdecimal() or int(count) < len(ids) or (not ids and int(count)):
        raise ValueError("Inconsistent PubMed count")
    return ids


@registry.register(
    "pubmed_search",
    category="research",
    description="Search PubMed",
    parallelizable=True,
    tags=["research", "academic"],
    config_model=PubmedSearchConfig,
)
async def run_pubmed_search_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Search PubMed for biomedical papers.

    Config:
      - query: str - Search query
      - max_results: int - Maximum results (default: 10)
    Output:
      - papers: list[dict]
      - total_results: int
    """
    from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string as _tmpl

    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    query = config.get("query") or ""
    if isinstance(query, str):
        query = _tmpl(query, context) or query

    if not query:
        return {"papers": [], "error": "missing_query"}

    try:
        options = filters.validate(PubmedSearchConfig, config)
        restrictions = filters.pubmed_params(options, query)
    except filters.UnsupportedFilter:
        return {"papers": [], "error": "unsupported_search_filter"}
    except ValueError:
        return {"papers": [], "error": "invalid_search_filter"}

    # TEST_MODE: return simulated results without network call
    if _is_test_mode():
        return {
            "papers": [
                {
                    "pmid": "12345678",
                    "title": f"Simulated PubMed Paper on {query}",
                    "authors": ["Test Author", "Medical Researcher"],
                    "source": "Test Journal",
                    "pubdate": "2023 Jan",
                    "doi": "10.1000/simulated",
                }
            ],
            "total_results": 1,
            "query": query,
            "simulated": True,
        }

    max_results = options.max_results

    try:
        # Use NCBI E-utilities
        base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

        async with create_async_client(timeout=30) as client:
            # Search for IDs
            search_url = f"{base_url}/esearch.fcgi"
            search_params = {
                "db": "pubmed",
                **restrictions,
                "retmax": max_results,
                "retmode": "json",
            }
            search_response = await _managed_afetch(
                client=client,
                method="GET",
                url=search_url,
                params=search_params,
                timeout=30,
            )
            id_list = _pubmed_ids(search_response)
            if not id_list:
                return {"papers": [], "total_results": 0, "query": query}

            # Fetch details
            fetch_url = f"{base_url}/esummary.fcgi"
            fetch_params = {
                "db": "pubmed",
                "id": ",".join(id_list),
                "retmode": "json",
            }
            fetch_response = await _managed_afetch(
                client=client,
                method="GET",
                url=fetch_url,
                params=fetch_params,
                timeout=30,
            )
            fetch_response.raise_for_status()
            fetch_data = _pubmed_object(fetch_response.json())
            result_data = _pubmed_object(fetch_data.get("result"))

        papers = []
        for pmid in id_list:
            paper = _pubmed_object(result_data.get(pmid))
            papers.append({
                "pmid": pmid,
                "title": paper.get("title", ""),
                "authors": [a.get("name", "") for a in paper.get("authors", [])],
                "source": paper.get("source", ""),
                "pubdate": paper.get("pubdate", ""),
                "doi": paper.get("elocationid", ""),
            })

        return {"papers": papers, "total_results": len(papers), "query": query}

    except Exception:
        logger.error("PubMed search error")
        return {"papers": [], "error": "PubMed search failed"}


@registry.register(
    "semantic_scholar_search",
    category="research",
    description="Search Semantic Scholar",
    parallelizable=True,
    tags=["research", "academic"],
    config_model=SemanticScholarSearchConfig,
)
async def run_semantic_scholar_search_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Search Semantic Scholar for papers.

    Config:
      - query: str - Search query
      - max_results: int - Maximum results (default: 10)
      - fields: list[str] - Fields to return
    Output:
      - papers: list[dict]
      - total_results: int
    """
    from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string as _tmpl

    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    query = config.get("query") or ""
    if isinstance(query, str):
        query = _tmpl(query, context) or query

    if not query:
        return {"papers": [], "error": "missing_query"}

    try:
        options = filters.validate(SemanticScholarSearchConfig, config)
        required, matches = filters.semantic_predicate(options)
    except filters.UnsupportedFilter:
        return {"papers": [], "error": "unsupported_search_filter"}
    except ValueError:
        return {"papers": [], "error": "invalid_search_filter"}

    # TEST_MODE: return simulated results without network call
    if _is_test_mode():
        return {
            "papers": [
                {
                    "paper_id": "abc123",
                    "title": f"Simulated Semantic Scholar Paper on {query}",
                    "authors": ["Test Author", "AI Researcher"],
                    "abstract": f"This is a simulated abstract about {query}.",
                    "year": 2023,
                    "citation_count": 42,
                    "url": "https://www.semanticscholar.org/paper/abc123",
                }
            ],
            "total_results": 1,
            "query": query,
            "simulated": True,
        }

    max_results = options.max_results
    fields = options.fields or ["title", "authors", "abstract", "year", "citationCount", "url"]

    try:
        response = await _managed_afetch(
            method="GET",
            url="https://api.semanticscholar.org/graph/v1/paper/search",
            params={
                "query": query,
                "limit": max_results,
                "fields": ",".join(dict.fromkeys([*fields, *required])),
            },
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()

        papers = []
        for paper in data.get("data", [])[:max_results]:
            if not matches(paper):
                continue
            papers.append({
                "paper_id": paper.get("paperId"),
                "title": paper.get("title"),
                "authors": [a.get("name", "") for a in paper.get("authors", [])],
                "abstract": paper.get("abstract"),
                "year": paper.get("year"),
                "citation_count": paper.get("citationCount"),
                "url": paper.get("url"),
            })

        total = len(papers) if required else data.get("total", len(papers))
        return {"papers": papers, "total_results": total, "query": query}

    except Exception:
        logger.error("Semantic Scholar search error")
        return {"papers": [], "error": "Semantic Scholar search failed"}


@registry.register(
    "google_scholar_search",
    category="research",
    description="Search Google Scholar",
    parallelizable=True,
    tags=["research", "academic"],
    config_model=GoogleScholarSearchConfig,
)
async def run_google_scholar_search_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Search Google Scholar for papers.

    Config:
      - query: str - Search query
      - max_results: int - Maximum results (default: 10)
    Output:
      - papers: list[dict]
      - total_results: int
    """
    from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string as _tmpl

    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    query = config.get("query") or ""
    if isinstance(query, str):
        query = _tmpl(query, context) or query

    if not query:
        return {"papers": [], "error": "missing_query"}

    try:
        options = filters.validate(GoogleScholarSearchConfig, config)
        restrictions = filters.scholar_kwargs(options)
    except filters.UnsupportedFilter:
        return {"papers": [], "error": "unsupported_search_filter"}
    except ValueError:
        return {"papers": [], "error": "invalid_search_filter"}

    # TEST_MODE: return simulated results without network call (Google Scholar is rate-limited)
    if _is_test_mode():
        return {
            "papers": [
                {
                    "title": f"Simulated Google Scholar Paper on {query}",
                    "authors": ["Test Author", "Scholar Researcher"],
                    "abstract": f"This is a simulated abstract about {query}.",
                    "year": "2023",
                    "venue": "Simulated Conference",
                    "citation_count": 100,
                    "url": "https://scholar.google.com/simulated",
                }
            ],
            "total_results": 1,
            "query": query,
            "simulated": True,
        }

    max_results = options.max_results

    def search_papers(stopped: threading.Event) -> list[dict[str, Any]]:
        from scholarly import scholarly

        search_query = scholarly.search_pubs(query, **restrictions)
        papers = []

        for result in islice(search_query, max_results):
            if stopped.is_set():
                break
            papers.append({
                "title": result.get("bib", {}).get("title", ""),
                "authors": result.get("bib", {}).get("author", []),
                "abstract": result.get("bib", {}).get("abstract", ""),
                "year": result.get("bib", {}).get("pub_year", ""),
                "venue": result.get("bib", {}).get("venue", ""),
                "citation_count": result.get("num_citations", 0),
                "url": result.get("pub_url", ""),
            })

        return papers

    try:
        papers = await _academic_call(search_papers, config, context)
        return {"papers": papers, "total_results": len(papers), "query": query}
    except _WorkflowCancelled:
        return {"__status__": "cancelled"}
    except ImportError:
        return {"papers": [], "error": "scholarly_library_not_installed"}
    except Exception:
        logger.error("Google Scholar search error")
        return {"papers": [], "error": "Google Scholar search failed"}


@registry.register(
    "patent_search",
    category="research",
    description="Search patents",
    parallelizable=True,
    tags=["research", "patents"],
    config_model=PatentSearchConfig,
)
async def run_patent_search_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Search patent databases.

    Config:
      - query: str - Search query
      - max_results: int - Maximum results (default: 10)
      - database: str - "google_patents" (default)
    Output:
      - patents: list[dict]
      - total_results: int
    """
    from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string as _tmpl

    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    query = config.get("query") or ""
    if isinstance(query, str):
        query = _tmpl(query, context) or query

    if not query:
        return {"patents": [], "error": "missing_query"}

    try:
        options = filters.validate(PatentSearchConfig, config)
        matches = filters.patent_predicate(options)
    except filters.UnsupportedFilter:
        return {"patents": [], "error": "unsupported_search_filter"}
    except ValueError:
        return {"patents": [], "error": "invalid_search_filter"}

    # TEST_MODE: return simulated results without network call
    if _is_test_mode():
        return {
            "patents": [
                {
                    "patent_id": "US-12345678-A1",
                    "title": f"Simulated Patent on {query}",
                    "assignee": "Test Corporation",
                    "inventors": ["Test Inventor"],
                    "filing_date": "2023-01-15",
                    "publication_date": "2023-07-15",
                    "abstract": f"This is a simulated patent about {query}.",
                    "url": "https://patents.google.com/patent/US12345678A1",
                }
            ],
            "total_results": 1,
            "query": query,
            "simulated": True,
        }

    max_results = options.max_results

    # Use Google Patents search via web scraping or API
    try:
        import urllib.parse

        encoded_query = urllib.parse.quote(query)
        url = f"https://patents.google.com/xhr/query?url=q%3D{encoded_query}&num={max_results}"

        response = await _managed_afetch(method="GET", url=url, timeout=30, headers={"Accept": "application/json"})

        if response.status_code == 200:
            try:
                data = response.json()
                patents = []
                for result in data.get("results", {}).get("cluster", [])[:max_results]:
                    patent = result.get("result", {}).get("patent", {})
                    if not matches(patent):
                        continue
                    patents.append({
                        "patent_id": patent.get("publication_number", ""),
                        "title": patent.get("title", ""),
                        "abstract": patent.get("abstract", ""),
                        "assignee": patent.get("assignee", ""),
                        "filing_date": patent.get("filing_date", ""),
                        "publication_date": patent.get("publication_date", ""),
                    })
                return {"patents": patents, "total_results": len(patents), "query": query}
            except json.JSONDecodeError:
                pass

        return {"patents": [], "total_results": 0, "query": query, "note": "google_patents_api_unavailable"}

    except Exception:
        logger.error("Patent search error")
        return {"patents": [], "error": "Patent search failed"}
