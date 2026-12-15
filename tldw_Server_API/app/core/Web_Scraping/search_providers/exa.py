"""Exa search adapter and result parser."""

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


# https://exa.ai/docs/reference/search
def search_web_exa(
    search_query: str,
    result_count: int = 10,
    content_country: str | None = None,
    site_blacklist: list[str] | None = None,
    site_whitelist: list[str] | None = None,
    exa_api_key: str | None = None,
    exa_api_url: str | None = None,
):
    exa_cfg = get_loaded_config().get("search_engines", {})
    if not exa_api_url:
        exa_api_url = exa_cfg.get("exa_search_api_url") or "https://api.exa.ai/search"
    if not exa_api_key:
        exa_api_key = exa_cfg.get("exa_search_api_key")
    if not exa_api_key:
        raise ValueError("Please provide a valid Exa API key")

    payload: dict[str, Any] = {
        "query": search_query,
        "numResults": result_count,
        "text": True,
    }
    if content_country:
        payload["userLocation"] = content_country
    if site_whitelist:
        payload["includeDomains"] = site_whitelist
    if site_blacklist:
        payload["excludeDomains"] = site_blacklist

    _enforce_provider_outbound_policy(exa_api_url, source="websearch_exa")

    headers = {"Content-Type": "application/json", "x-api-key": exa_api_key}
    from tldw_Server_API.app.core.http_client import fetch_json
    return fetch_json(method="POST", url=exa_api_url, headers=headers, json=payload, timeout=20.0)


def parse_exa_results(exa_search_results, web_search_results_dict):
    try:
        if "results" not in web_search_results_dict:
            web_search_results_dict["results"] = []

        items = exa_search_results.get("results", []) if isinstance(exa_search_results, dict) else []
        for item in items:
            title = item.get("title", "")
            url = item.get("url", "")
            highlights = item.get("highlights") if isinstance(item.get("highlights"), list) else []
            snippet = item.get("summary") or (highlights[0] if highlights else "") or item.get("text") or ""
            snippet = _truncate_text(snippet)

            processed = {
                "title": title,
                "url": url,
                "content": snippet,
                "metadata": {
                    "date_published": item.get("publishedDate"),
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
        _set_processing_error(web_search_results_dict, "Error processing Exa results")
