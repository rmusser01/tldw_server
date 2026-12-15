"""Firecrawl search adapter and result parser."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _WEBSEARCH_NONCRITICAL_EXCEPTIONS,
    _enforce_provider_outbound_policy,
    _set_processing_error,
    _truncate_text,
    extract_domain,
    get_loaded_config,
)


# https://docs.firecrawl.dev/api-reference/search
def search_web_firecrawl(
    search_query: str,
    result_count: int = 10,
    content_country: str | None = None,
    date_range: str | None = None,
    firecrawl_api_key: str | None = None,
    firecrawl_api_url: str | None = None,
):
    fc_cfg = get_loaded_config().get("search_engines", {})
    if not firecrawl_api_url:
        firecrawl_api_url = fc_cfg.get("firecrawl_search_api_url") or "https://api.firecrawl.dev/v2/search"
    if not firecrawl_api_key:
        firecrawl_api_key = fc_cfg.get("firecrawl_api_key")
    if not firecrawl_api_key:
        raise ValueError("Please provide a valid Firecrawl API key")

    payload: dict[str, Any] = {"query": search_query, "limit": result_count}
    if content_country:
        payload["country"] = content_country
    if date_range:
        payload["tbs"] = date_range

    _enforce_provider_outbound_policy(
        firecrawl_api_url,
        source="websearch_firecrawl",
    )

    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {firecrawl_api_key}"}
    from tldw_Server_API.app.core.http_client import fetch_json
    return fetch_json(method="POST", url=firecrawl_api_url, headers=headers, json=payload, timeout=20.0)


def parse_firecrawl_results(firecrawl_search_results, web_search_results_dict):
    try:
        if "results" not in web_search_results_dict:
            web_search_results_dict["results"] = []

        data = firecrawl_search_results.get("data", []) if isinstance(firecrawl_search_results, dict) else []

        items: list[dict[str, Any]] = []
        if isinstance(data, dict):
            for key in ("web", "news", "images"):
                bucket = data.get(key)
                if isinstance(bucket, list):
                    items.extend(bucket)
        elif isinstance(data, list):
            items = data

        for item in items:
            title = item.get("title") or item.get("name") or ""
            url = item.get("url") or item.get("link") or ""
            snippet = item.get("markdown") or item.get("description") or item.get("content") or ""
            snippet = _truncate_text(snippet)
            published = item.get("publishedDate") or item.get("published") or None

            processed = {
                "title": title,
                "url": url,
                "content": snippet,
                "metadata": {
                    "date_published": published,
                    "author": item.get("author"),
                    "source": extract_domain(url) if url else None,
                    "language": item.get("language"),
                    "relevance_score": item.get("score"),
                    "snippet": snippet,
                },
            }
            web_search_results_dict["results"].append(processed)

        web_search_results_dict["total_results_found"] = len(web_search_results_dict["results"])
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        _set_processing_error(web_search_results_dict, "Error processing Firecrawl results")
