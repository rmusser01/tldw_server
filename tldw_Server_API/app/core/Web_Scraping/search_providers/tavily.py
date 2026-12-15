"""Tavily search adapter and result parser."""

from __future__ import annotations

from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _WEBSEARCH_NONCRITICAL_EXCEPTIONS,
    _enforce_provider_outbound_policy,
    _set_processing_error,
    extract_domain,
    get_loaded_config,
)
from tldw_Server_API.app.core.Web_Scraping.ua_profiles import build_browser_headers, pick_ua_profile


# https://github.com/YassKhazzan/openperplex_backend_os/blob/main/sources_searcher.py
def search_web_tavily(search_query, result_count=10, site_whitelist=None, site_blacklist=None):
    # Check if API URL is configured
    tavily_api_url = "https://api.tavily.com/search"

    tavily_api_key = get_loaded_config()['search_engines']['tavily_search_api_key']

    # Prepare the request payload
    payload = {
        "api_key": tavily_api_key,
        "query": search_query,
        "max_results": result_count
    }

    # Add optional parameters if provided
    if site_whitelist:
        payload["include_domains"] = site_whitelist
    if site_blacklist:
        payload["exclude_domains"] = site_blacklist

    _enforce_provider_outbound_policy(tavily_api_url, source="websearch_tavily")

    # Perform the search request
    try:
        headers = {"Content-Type": "application/json"}
        ua_only = build_browser_headers(pick_ua_profile("fixed"))
        if "User-Agent" in ua_only:
            headers["User-Agent"] = ua_only["User-Agent"]

        from tldw_Server_API.app.core.http_client import fetch_json
        data = fetch_json(method="POST", url=tavily_api_url, headers=headers, json=payload, timeout=15.0)
        return data
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        return {"error": "There was an error searching for content."}


def parse_tavily_results(tavily_search_results, web_search_results_dict):
    try:
        if "results" not in web_search_results_dict:
            web_search_results_dict["results"] = []

        # Tavily returns dict with key 'results': list of dicts
        items = tavily_search_results.get("results", []) if isinstance(tavily_search_results, dict) else []
        for item in items:
            title = item.get("title", "")
            url = item.get("url", "")
            content = item.get("content") or item.get("snippet") or ""
            published = item.get("publishedDate") or item.get("published_date") or None

            processed = {
                "title": title,
                "url": url,
                "content": content,
                "metadata": {
                    "date_published": published,
                    "author": item.get("author"),
                    "source": extract_domain(url) if url else None,
                    "language": item.get("language"),
                    "relevance_score": item.get("score"),
                    "snippet": content,
                },
            }
            web_search_results_dict["results"].append(processed)

        web_search_results_dict["total_results_found"] = len(web_search_results_dict["results"])
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        _set_processing_error(web_search_results_dict, "Error processing Tavily results")
