"""Brave search adapter and result parser."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.exceptions import NetworkError
from tldw_Server_API.app.core.http_client import fetch
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _WEBSEARCH_NONCRITICAL_EXCEPTIONS,
    _close_response,
    _enforce_provider_outbound_policy,
    _set_processing_error,
    get_loaded_config,
)


def brave_http_get(url: str, *, headers: dict[str, str], params: dict[str, Any]):
    return fetch(method="GET", url=url, headers=headers, params=params, timeout=15.0)


######################### Brave Search #########################
#
# https://brave.com/search/api/
# https://github.com/run-llama/llama_index/blob/main/llama-index-integrations/tools/llama-index-tools-brave-search/README.md
def search_web_brave(
    search_term,
    country,
    search_lang,
    ui_lang,
    result_count,
    safesearch="moderate",
    brave_api_key=None,
    result_filter=None,
    search_type="ai",
    date_range=None,
    site_blacklist: list[str] | None = None,
):
    search_url = "https://api.search.brave.com/res/v1/web/search"
    if search_type not in {"ai", "web"}:
        raise ValueError("Invalid search type. Please choose 'ai' or 'web'.")

    search_cfg = get_loaded_config().get("search_engines", {})
    if not brave_api_key:
        key_name = "brave_search_ai_api_key" if search_type == "ai" else "brave_search_api_key"
        brave_api_key = search_cfg.get(key_name)
    if not brave_api_key:
        raise ValueError("Please provide a valid Brave Search API subscription key")

    # Respect provided country; fallback to config default
    if not country:
        country = search_cfg.get("search_engine_country_code_brave", "US")
    if not search_lang:
        search_lang = "en"
    if not ui_lang:
        ui_lang = "en"
    if not result_count:
        result_count = search_cfg.get("search_result_max_per_query", 10)
    if not result_filter:
        result_filter = "webpages"
    safesearch = (safesearch or "moderate").capitalize()

    headers = {"Accept": "application/json", "Accept-Encoding": "gzip", "X-Subscription-Token": brave_api_key}

    # https://api.search.brave.com/app/documentation/web-search/query#WebSearchAPIQueryParameters
    params = {
        "q": search_term,
        "count": result_count,
        "freshness": date_range,
        "promote": result_filter,
        "safeSearch": safesearch,
        "source": search_type,
        "country": country,
        "search_lang": search_lang,
        "ui_lang": ui_lang,
    }

    if site_blacklist:
        params["exclude_sites"] = ",".join(site_blacklist)

    filtered_params = {key: value for key, value in params.items() if value is not None}

    _enforce_provider_outbound_policy(search_url, source="websearch_brave")

    # Response: https://api.search.brave.com/app/documentation/web-search/responses#WebSearchApiResponse
    response = brave_http_get(search_url, headers=headers, params=filtered_params)
    try:
        status_code = getattr(response, "status_code", None)
        if status_code is not None:
            code = int(status_code)
            if code < 200 or code >= 300:
                raise NetworkError(f"Brave search HTTP {code}", status_code=code)
        return response.json()
    finally:
        _close_response(response)


def parse_brave_results(raw_results: dict, output_dict: dict) -> None:
    """
    Parse Brave search results and update the output dictionary

    Args:
        raw_results (Dict): Raw Brave API response
        output_dict (Dict): Dictionary to store processed results
    """
    try:
        # Initialize results list if not present
        if "results" not in output_dict:
            output_dict["results"] = []

        # Extract query information
        if "query" in raw_results:
            query_info = raw_results["query"]
            output_dict.update({
                "search_query": query_info.get("original", ""),
                "content_country": query_info.get("country", ""),
                "city": query_info.get("city", ""),
                "state": query_info.get("state", ""),
                "more_results_available": query_info.get("more_results_available", False)
            })

        # Process web results
        if "web" in raw_results and "results" in raw_results["web"]:
            for result in raw_results["web"]["results"]:
                processed_result = {
                    "title": result.get("title", ""),
                    "url": result.get("url", ""),
                    "content": result.get("description", ""),
                    "metadata": {
                        "date_published": result.get("page_age", None),
                        "author": None,
                        "source": result.get("profile", {}).get("name", None),
                        "language": result.get("language", None),
                        "relevance_score": None,
                        "snippet": result.get("description", None),
                        "family_friendly": result.get("family_friendly", None),
                        "type": result.get("type", None),
                        "subtype": result.get("subtype", None),
                        "thumbnail": result.get("thumbnail", {}).get("src", None)
                    }
                }
                output_dict["results"].append(processed_result)

        # Update total results count
        if "mixed" in raw_results:
            output_dict["total_results_found"] = len(raw_results["mixed"].get("main", []))

        # Set family friendly status
        if "mixed" in raw_results:
            output_dict["family_friendly"] = raw_results.get("family_friendly", True)

    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        _set_processing_error(output_dict, "Error processing Brave results")
