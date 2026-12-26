"""First-slice provider adapters for research discovery."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .identity import provider_source_rank
from .models import ResearchSourceCatalogEntry
from .router import DiscoveryProviderAdapter, DiscoveryProviderError

if TYPE_CHECKING:
    from .monitoring import MonitoringQuery, ProviderPage

SearchFunction = Callable[..., object]
_ERROR_PAYLOAD_KEYS = frozenset({"detail", "error", "errors", "message"})
_RECORD_SHAPED_KEYS = frozenset(
    {
        "abstract",
        "arxiv",
        "arxiv_id",
        "authors",
        "description",
        "doi",
        "externalids",
        "id",
        "paperid",
        "pdf_url",
        "pmcid",
        "pmid",
        "snippet",
        "summary",
        "title",
        "uid",
        "url",
    }
)


def _matching_identities(work: dict[str, Any], query: MonitoringQuery) -> dict[str, str]:
    """Expose only matching, stable IDs and display labels for confirmation."""
    found: dict[str, str] = {}
    if query.orcid:
        for authorship in work.get("authorships") or []:
            author = authorship.get("author") or {}
            if author.get("orcid") in {query.orcid, f"https://orcid.org/{query.orcid}"}:
                key = str(author.get("id")).removeprefix("https://openalex.org/")
                if re.fullmatch(r"A[0-9]+", key) and author.get("display_name"):
                    found[key] = author["display_name"]
    if query.issn:
        source = (work.get("primary_location") or {}).get("source") or {}
        key = str(source.get("id")).removeprefix("https://openalex.org/")
        if query.issn in (source.get("issn") or []) and re.fullmatch(r"S[0-9]+", key) and source.get("display_name"):
            found[key] = source["display_name"]
    return found


class OpenAlexDiscoveryAdapter:
    """Discovery adapter for the existing OpenAlex helper."""

    def __init__(self, search_fn: SearchFunction | None = None) -> None:
        self._search_fn = search_fn or _default_openalex_search

    def refresh_paper(self, identifier: str) -> dict[str, Any] | None:
        """Use explicit current OA permission and PDF locations, never a landing page."""
        from urllib.parse import urlsplit

        from tldw_Server_API.app.core.Third_Party import OpenAlex

        work = OpenAlex.fetch_radar_work(identifier)
        if work is None:
            return None
        if work.get("id") not in {identifier, f"https://openalex.org/{identifier}"}:
            raise DiscoveryProviderError()
        access = work.get("open_access") or {}
        location = work.get("best_oa_location") or {}
        pdf = location.get("pdf_url") or location.get("url_for_pdf")
        fallback = access.get("oa_url")
        if not pdf and fallback and urlsplit(fallback).path.lower().endswith(".pdf"):
            pdf = fallback
        if (
            access.get("is_oa") is False
            or access.get("oa_status") == "closed"
            or location.get("is_oa") is False
            or (pdf and access.get("is_oa") is not True)
        ):
            raise PermissionError("access_restricted")
        row = OpenAlex._normalize_openalex_work(work)
        row["pdf_url"] = pdf
        return _normalize_record(row, provider="openalex")

    def monitor_page(self, query: MonitoringQuery, offset: int) -> ProviderPage:
        """Use exact work filters and publication ordering for this slice."""
        from tldw_Server_API.app.core.Third_Party import OpenAlex

        from .monitoring import ProviderPage

        filters = [f"from_publication_date:{query.start}", f"to_publication_date:{query.end}"]
        if query.orcid:
            filters.append(f"authorships.author.orcid:{query.orcid}")
        if query.issn:
            filters.append(f"primary_location.source.issn:{query.issn}")
        if query.cites:
            filters.append(f"referenced_works:{query.cites}")
        works, total = OpenAlex.fetch_monitoring_works(
            "" if query.cites else query.text, filters, offset // query.page_size + 1, query.page_size
        )
        identities: dict[str, str] = {}
        records = []
        for work in works:
            if not re.fullmatch(r"(?:https://openalex\.org/)?W[0-9]+", work.get("id") or ""):
                raise ValueError("invalid_openalex_id")
            if query.cites:
                references = work.get("referenced_works")
                if not isinstance(references, list) or not (
                    query.cites in references or f"https://openalex.org/{query.cites}" in references
                ):
                    raise ValueError("unverified_citation")
            matched = _matching_identities(work, query)
            if query.orcid and not any(key.startswith("A") for key in matched):
                raise DiscoveryProviderError(safe_message="unresolved_identity")
            if query.issn and not any(key.startswith("S") for key in matched):
                raise DiscoveryProviderError(safe_message="unresolved_identity")
            identities.update(matched)
            records.append(OpenAlex._normalize_openalex_work(work))
        return ProviderPage(_normalize_records(records, provider="openalex"), total, identities)

    async def search(
        self,
        *,
        query: str,
        source: ResearchSourceCatalogEntry,
        limit: int,
        filters: dict[str, Any],
    ) -> list[dict[str, Any]]:
        result = await _call_provider_function(
            self._search_fn,
            query,
            0,
            limit,
            filter_venue=None,
            from_year=filters.get("from_year"),
            to_year=filters.get("to_year"),
        )
        return _normalize_records(_items_from_tuple_result(result), provider="openalex")


class SemanticScholarDiscoveryAdapter:
    """Discovery adapter for the existing Semantic Scholar helper."""

    def __init__(self, search_fn: SearchFunction | None = None) -> None:
        self._search_fn = search_fn or _default_semantic_scholar_search

    async def search(
        self,
        *,
        query: str,
        source: ResearchSourceCatalogEntry,
        limit: int,
        filters: dict[str, Any],
    ) -> list[dict[str, Any]]:
        result = await _call_provider_function(
            self._search_fn,
            query,
            offset=0,
            limit=limit,
            fields_of_study=None,
            publication_types=None,
            year_range=filters.get("year_range"),
            venue=None,
            min_citations=None,
            open_access_only=False,
        )
        return _normalize_records(
            _items_from_semantic_scholar_result(result),
            provider="semantic_scholar",
        )


class CrossrefDiscoveryAdapter:
    """Discovery adapter for the existing Crossref helper."""

    def __init__(self, search_fn: SearchFunction | None = None) -> None:
        self._search_fn = search_fn or _default_crossref_search

    async def search(
        self,
        *,
        query: str,
        source: ResearchSourceCatalogEntry,
        limit: int,
        filters: dict[str, Any],
    ) -> list[dict[str, Any]]:
        result = await _call_provider_function(
            self._search_fn,
            query,
            0,
            limit,
            filter_venue=None,
            from_year=filters.get("from_year"),
            to_year=filters.get("to_year"),
        )
        return _normalize_records(_items_from_tuple_result(result), provider="crossref")


# Words a full-text index usually leaves out. Requiring one could match nothing.
_ARXIV_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it", "no", "not",
    "of", "on", "or", "such", "that", "the", "their", "then", "there", "these", "they", "this", "to", "was",
    "will", "with",
}


class ArxivDiscoveryAdapter:
    """Discovery adapter for the existing arXiv helper."""

    def __init__(self, search_fn: SearchFunction | None = None) -> None:
        self._search_fn = search_fn or _default_arxiv_search

    def refresh_paper(self, revision: str) -> dict[str, Any] | None:
        """Keep the selected preprint revision pinned through retrieval."""
        from tldw_Server_API.app.core.http_client import RetryPolicy
        from tldw_Server_API.app.core.Third_Party import Arxiv

        if not re.fullmatch(r"(?:[a-zA-Z.-]+/[0-9]{7}|[0-9]{4}\.[0-9]{4,5})v[1-9][0-9]*", revision):
            raise ValueError("invalid_arxiv_revision")
        row, error = Arxiv.get_arxiv_by_id(revision, retry=RetryPolicy(attempts=1))
        if error or (row is not None and row.get("id") != revision):
            raise DiscoveryProviderError()
        return _normalize_record(row, provider="arxiv") if row else None

    def monitor_page(self, query: MonitoringQuery, offset: int) -> ProviderPage:
        """Use arXiv submission minutes in UTC and retain article revisions."""
        from tldw_Server_API.app.core.Third_Party import Arxiv

        from .monitoring import ProviderPage

        # Ask for every word in any order, as OpenAlex does. Quotes keep operators literal.
        words = [w for w in query.text.split() if re.search(r"\w", w) and w.lower() not in _ARXIV_STOP_WORDS]
        terms = [f'all:"{word}"' for word in words or [query.text]]
        if query.category:
            terms.append(f"cat:{query.category}")
        terms.append(f"submittedDate:[{query.start:%Y%m%d}0000 TO {query.end:%Y%m%d}2359]")
        rows, total = Arxiv.fetch_monitoring_entries(" AND ".join(terms), offset, query.page_size)
        records = _normalize_records(rows, provider="arxiv")
        for row, record in zip(rows, records, strict=True):
            if not re.fullmatch(r"(?:[a-zA-Z.-]+/[0-9]{7}|[0-9]{4}\.[0-9]{4,5})(?:v[0-9]+)?", record["arxiv_id"] or ""):
                raise ValueError("invalid_arxiv_id")
            record["updated_at"] = row.get("updated_at")
            record["abstract_status"] = "available" if record.get("abstract") else "missing"
            if record.get("abstract"):
                record["abstract_locator"] = "entry/summary"
        return ProviderPage(records, total)

    async def search(
        self,
        *,
        query: str,
        source: ResearchSourceCatalogEntry,
        limit: int,
        filters: dict[str, Any],
    ) -> list[dict[str, Any]]:
        result = await _call_provider_function(
            self._search_fn,
            query,
            author=None,
            year=filters.get("year"),
            start_index=0,
            page_size=limit,
        )
        return _normalize_records(_items_from_tuple_result(result), provider="arxiv")


class PubMedDiscoveryAdapter:
    """Discovery adapter for the existing PubMed helper."""

    def __init__(self, search_fn: SearchFunction | None = None) -> None:
        self._search_fn = search_fn or _default_pubmed_search

    async def search(
        self,
        *,
        query: str,
        source: ResearchSourceCatalogEntry,
        limit: int,
        filters: dict[str, Any],
    ) -> list[dict[str, Any]]:
        result = await _call_provider_function(
            self._search_fn,
            query,
            offset=0,
            limit=limit,
            from_year=filters.get("from_year"),
            to_year=filters.get("to_year"),
            free_full_text=False,
        )
        return _normalize_records(_items_from_tuple_result(result), provider="pubmed")


class ZenodoDiscoveryAdapter:
    """Discovery adapter for the existing Zenodo helper."""

    def __init__(self, search_fn: SearchFunction | None = None) -> None:
        self._search_fn = search_fn or _default_zenodo_search

    async def search(
        self,
        *,
        query: str,
        source: ResearchSourceCatalogEntry,
        limit: int,
        filters: dict[str, Any],
    ) -> list[dict[str, Any]]:
        result = await _call_provider_function(
            self._search_fn,
            query,
            page=1,
            size=limit,
            type_=None,
            subtype=None,
            communities=None,
        )
        return _normalize_records(_items_from_tuple_result(result), provider="zenodo")


class FigshareDiscoveryAdapter:
    """Discovery adapter for the existing Figshare helper."""

    def __init__(self, search_fn: SearchFunction | None = None) -> None:
        self._search_fn = search_fn or _default_figshare_search

    async def search(
        self,
        *,
        query: str,
        source: ResearchSourceCatalogEntry,
        limit: int,
        filters: dict[str, Any],
    ) -> list[dict[str, Any]]:
        result = await _call_provider_function(
            self._search_fn,
            query,
            page=1,
            page_size=limit,
            order=None,
            order_direction=None,
            search_for=None,
        )
        return _normalize_records(_items_from_tuple_result(result), provider="figshare")


class OSFDiscoveryAdapter:
    """Discovery adapter for the existing OSF helper."""

    def __init__(self, search_fn: SearchFunction | None = None) -> None:
        self._search_fn = search_fn or _default_osf_search

    async def search(
        self,
        *,
        query: str,
        source: ResearchSourceCatalogEntry,
        limit: int,
        filters: dict[str, Any],
    ) -> list[dict[str, Any]]:
        result = await _call_provider_function(
            self._search_fn,
            term=query,
            page=1,
            results_per_page=limit,
            provider=None,
            from_date=filters.get("from_date"),
        )
        return _normalize_records(_items_from_tuple_result(result), provider="osf")


def default_discovery_adapters() -> dict[str, DiscoveryProviderAdapter]:
    return {
        "openalex": OpenAlexDiscoveryAdapter(),
        "semantic_scholar": SemanticScholarDiscoveryAdapter(),
        "crossref": CrossrefDiscoveryAdapter(),
        "arxiv": ArxivDiscoveryAdapter(),
        "pubmed": PubMedDiscoveryAdapter(),
        "zenodo": ZenodoDiscoveryAdapter(),
        "figshare": FigshareDiscoveryAdapter(),
        "osf": OSFDiscoveryAdapter(),
    }


async def _call_provider_function(
    search_fn: SearchFunction,
    *args: Any,
    **kwargs: Any,
) -> object:
    try:
        return await asyncio.to_thread(search_fn, *args, **kwargs)
    except Exception as exc:
        raise DiscoveryProviderError(str(exc)) from None


def _items_from_tuple_result(result: object) -> list[dict[str, Any]]:
    if not isinstance(result, tuple):
        return _items_from_payload(result)

    if len(result) == 3:
        payload, _total, error = result
    elif len(result) == 2:
        payload, error = result
    else:
        raise DiscoveryProviderError()

    if error:
        raise DiscoveryProviderError(str(error))
    return _items_from_payload(payload)


def _items_from_semantic_scholar_result(result: object) -> list[dict[str, Any]]:
    if isinstance(result, tuple):
        if len(result) == 2:
            payload, error = result
        elif len(result) == 3:
            payload, _total, error = result
        else:
            raise DiscoveryProviderError()
        if error:
            raise DiscoveryProviderError(str(error))
    else:
        payload = result

    return _items_from_payload(payload)


def _items_from_payload(payload: object) -> list[dict[str, Any]]:
    if payload is None:
        raise DiscoveryProviderError()
    if isinstance(payload, list):
        return _items_from_list_payload(payload)
    if isinstance(payload, Mapping):
        if _is_error_shaped_payload(payload):
            raise DiscoveryProviderError()
        for key in ("data", "items", "results", "hits"):
            nested = payload.get(key)
            if isinstance(nested, list):
                return _items_from_list_payload(nested)
            if isinstance(nested, Mapping):
                nested_hits = nested.get("hits")
                if isinstance(nested_hits, list):
                    return _items_from_list_payload(nested_hits)
        if _is_record_shaped_payload(payload):
            return [dict(payload)]
        raise DiscoveryProviderError()
    raise DiscoveryProviderError()


def _items_from_list_payload(payload: list[object]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in payload:
        if not isinstance(item, dict):
            raise DiscoveryProviderError()
        if not _is_record_shaped_payload(item):
            raise DiscoveryProviderError()
        records.append(item)
    return records


def _is_error_shaped_payload(payload: Mapping[str, object]) -> bool:
    return any(str(key).casefold() in _ERROR_PAYLOAD_KEYS for key in payload)


def _is_record_shaped_payload(payload: Mapping[str, object]) -> bool:
    return any(str(key).casefold() in _RECORD_SHAPED_KEYS for key in payload)


def _normalize_records(
    records: list[dict[str, Any]],
    *,
    provider: str,
) -> list[dict[str, Any]]:
    return [_normalize_record(record, provider=provider) for record in records]


def _publication_date(record: Mapping[str, Any]) -> str | None:
    """Keep provider precision, including year-only values and PubMed seasons."""
    for key in ("published_at", "pub_date", "published_date", "publicationDate", "published", "date", "year"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if type(value) is int and 1000 <= value <= 9999:
            return str(value)
    return None


def _normalize_record(record: dict[str, Any], *, provider: str) -> dict[str, Any]:
    provider_ids = _provider_ids(record, provider=provider)
    abstract = _text(
        record.get("abstract") or record.get("snippet") or record.get("summary") or record.get("description")
    )

    arxiv_id = _text(record.get("arxiv_id") or record.get("arxiv") or _semantic_external_id(record, "ArXiv"))
    if provider == "arxiv" and not arxiv_id:
        arxiv_id = _text(record.get("id"))

    pmid = _text(record.get("pmid") or _semantic_external_id(record, "PubMed"))
    pmcid = _text(
        record.get("pmcid") or _semantic_external_id(record, "PubMedCentral") or _semantic_external_id(record, "PMCID")
    )
    doi = _text(record.get("doi") or _semantic_external_id(record, "DOI"))
    url = _text(record.get("url"))
    if provider == "arxiv" and not url and arxiv_id:
        url = f"https://arxiv.org/abs/{arxiv_id}"

    normalized: dict[str, object] = {
        "title": _text(record.get("title")) or "",
        "authors": _authors(record.get("authors")),
        "published_at": _publication_date(record),
        "abstract": abstract,
        "snippet": _text(record.get("snippet")) or abstract,
        "doi": doi,
        "pmid": pmid,
        "pmcid": pmcid,
        "arxiv_id": arxiv_id,
        "url": url,
        "pdf_url": _text(record.get("pdf_url") or _open_access_pdf_url(record)),
        "provider": provider,
        "provider_ids": provider_ids,
    }
    if provider == "openalex":
        for key in ("abstract_status", "abstract_locator", "updated_at", "journal"):
            if value := _text(record.get(key)):
                normalized[key] = value
    rank = provider_source_rank(record)
    if rank is not None:
        normalized["source_rank"] = rank
    return normalized


def _provider_ids(record: dict[str, Any], *, provider: str) -> dict[str, str]:
    provider_ids: dict[str, str] = {}
    record_id = _text(record.get("id") or record.get("paperId") or record.get("uid"))
    if record_id:
        provider_ids["id"] = record_id
        provider_ids[f"{provider}_id"] = record_id

    semantic_id = _text(record.get("paperId"))
    if semantic_id:
        provider_ids["semantic_scholar_id"] = semantic_id

    doi = _text(record.get("doi") or _semantic_external_id(record, "DOI"))
    if doi:
        provider_ids["doi"] = doi

    pmid = _text(record.get("pmid") or _semantic_external_id(record, "PubMed"))
    if pmid:
        provider_ids["pmid"] = pmid

    pmcid = _text(
        record.get("pmcid") or _semantic_external_id(record, "PubMedCentral") or _semantic_external_id(record, "PMCID")
    )
    if pmcid:
        provider_ids["pmcid"] = pmcid

    arxiv_id = _text(record.get("arxiv_id") or record.get("arxiv") or _semantic_external_id(record, "ArXiv"))
    if provider == "arxiv" and not arxiv_id:
        arxiv_id = record_id
    if arxiv_id:
        provider_ids["arxiv_id"] = arxiv_id

    return dict(sorted(provider_ids.items()))


def _authors(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        authors: list[str] = []
        for item in value:
            if isinstance(item, Mapping):
                name = _text(
                    item.get("name")
                    or item.get("full_name")
                    or " ".join(
                        part
                        for part in (
                            _text(item.get("given")),
                            _text(item.get("family")),
                        )
                        if part
                    )
                )
            else:
                name = _text(item)
            if name:
                authors.append(name)
        return tuple(authors)
    return ()


def _text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _semantic_external_id(record: dict[str, Any], key: str) -> object:
    external_ids = record.get("externalIds")
    if not isinstance(external_ids, Mapping):
        return None
    return external_ids.get(key)


def _open_access_pdf_url(record: dict[str, Any]) -> object:
    open_access_pdf = record.get("openAccessPdf")
    if isinstance(open_access_pdf, Mapping):
        return open_access_pdf.get("url")
    return None


def _default_openalex_search(*args: Any, **kwargs: Any) -> object:
    from tldw_Server_API.app.core.Third_Party.OpenAlex import search_openalex

    return search_openalex(*args, **kwargs)


def _default_semantic_scholar_search(*args: Any, **kwargs: Any) -> object:
    from tldw_Server_API.app.core.Third_Party.Semantic_Scholar import (
        search_papers_semantic_scholar,
    )

    return search_papers_semantic_scholar(*args, **kwargs)


def _default_crossref_search(*args: Any, **kwargs: Any) -> object:
    from tldw_Server_API.app.core.Third_Party.Crossref import search_crossref

    return search_crossref(*args, **kwargs)


def _default_arxiv_search(*args: Any, **kwargs: Any) -> object:
    from tldw_Server_API.app.core.Third_Party.Arxiv import search_arxiv_custom_api

    return search_arxiv_custom_api(*args, **kwargs)


def _default_pubmed_search(*args: Any, **kwargs: Any) -> object:
    from tldw_Server_API.app.core.Third_Party.PubMed import search_pubmed

    return search_pubmed(*args, **kwargs)


def _default_zenodo_search(*args: Any, **kwargs: Any) -> object:
    from tldw_Server_API.app.core.Third_Party.Zenodo import search_records

    return search_records(*args, **kwargs)


def _default_figshare_search(*args: Any, **kwargs: Any) -> object:
    from tldw_Server_API.app.core.Third_Party.Figshare import search_articles

    return search_articles(*args, **kwargs)


def _default_osf_search(*args: Any, **kwargs: Any) -> object:
    from tldw_Server_API.app.core.Third_Party.OSF import search_preprints

    return search_preprints(*args, **kwargs)
