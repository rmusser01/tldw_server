"""Google search adapter and result parser."""

from __future__ import annotations

import json
from typing import Any

from tldw_Server_API.app.core.exceptions import NetworkError, RetryExhaustedError
from tldw_Server_API.app.core.Utils.Utils import logging
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _WEBSEARCH_NONCRITICAL_EXCEPTIONS,
    _enforce_provider_outbound_policy,
    _redact_websearch_log_value,
    _set_processing_error,
    get_loaded_config,
)


######################### Google Search #########################
#
# https://developers.google.com/custom-search/v1/reference/rest/v1/cse/list
def search_web_google(
    search_query: str,
    google_search_api_key: str | None = None,
    google_search_engine_id: str | None = None,
    result_count: int | None = None,
    c2coff: str | None = None,
    results_origin_country: str | None = None,
    date_range: str | None = None,
    exactTerms: str | None = None,
    excludeTerms: str | None = None,
    filter: str | None = None,
    geolocation: str | None = None,
    ui_language: str | None = None,
    search_result_language: str | None = None,
    safesearch: str | None = None,
    google_domain: str | None = None,
    site_blacklist: str | None = None,
    siteSearch: str | None = None,
    siteSearchFilter: str | None = None,
    sort_results_by: str | None = None
) -> dict[str, Any]:
    """
    Perform a Google web search with the given parameters.

    :param search_query: The search query string
    :param google_search_api_key: Google Search API key
    :param google_search_engine_id: Google Search Engine ID
    :param result_count: Number of results to return
    :param c2coff: Enable/disable traditional Chinese search
    :param results_origin_country: Limit results to a specific country
    :param date_range: Limit results to a specific date range
    :param exactTerms: Exact terms that must appear in results
    :param excludeTerms: Terms that must not appear in results
    :param filter: Control duplicate content filter
    :param geolocation: Geolocation of the user
    :param ui_language: Language of the user interface
    :param search_result_language: Language of search results
    :param safesearch: Safe search setting
    :param google_domain: Google host/domain hint (e.g. "google.de")
    :param site_blacklist: Single Site to exclude from search
    :param siteSearch: Google CSE siteSearch parameter
    :param siteSearchFilter: Google CSE siteSearchFilter parameter (e=exclude, i=include)
    :param sort_results_by: Sorting criteria for results
    :return: JSON response from Google Search API
    """
    try:
        # Load Search API URL from config file
        search_url = get_loaded_config()['search_engines']['google_search_api_url']
        logging.info(f"Using search URL: {search_url}")

        # Initialize params dictionary
        query_value = search_query
        if site_blacklist:
            raw_domains = [domain.strip() for domain in str(site_blacklist).split(",") if domain.strip()]
            if len(raw_domains) > 1:
                cleaned_domains: list[str] = []
                for domain in raw_domains:
                    normalized_domain = domain
                    if normalized_domain.startswith("-site:"):
                        normalized_domain = normalized_domain[len("-site:"):]
                    elif normalized_domain.startswith("site:"):
                        normalized_domain = normalized_domain[len("site:"):]
                    normalized_domain = normalized_domain.strip()
                    if normalized_domain:
                        cleaned_domains.append(normalized_domain)
                if cleaned_domains:
                    query_value = " ".join(
                        [search_query, *[f"-site:{domain}" for domain in cleaned_domains]]
                    )
        params: dict[str, Any] = {"q": query_value}

        # Handle c2coff
        if c2coff is None:
            c2coff = get_loaded_config()['search_engines']['google_simp_trad_chinese']
        if c2coff is not None:
            params["c2coff"] = c2coff

        # Handle results_origin_country
        if results_origin_country is None:
            limit_country_search = get_loaded_config()['search_engines']['limit_google_search_to_country']
            if limit_country_search:
                results_origin_country = get_loaded_config()['search_engines']['google_search_country']
        if results_origin_country:
            # Google CSE expects the cr parameter in `countryXX` form.
            country_value = str(results_origin_country)
            if not country_value.lower().startswith("country"):
                country_value = f"country{country_value.upper()}"
            params["cr"] = country_value

        # Handle google_search_engine_id
        if google_search_engine_id is None:
            google_search_engine_id = get_loaded_config()['search_engines']['google_search_engine_id']
        if not google_search_engine_id:
            raise ValueError("Please set a valid Google Search Engine ID in the config file")
        params["cx"] = google_search_engine_id

        # Handle google_search_api_key
        if google_search_api_key is None:
            google_search_api_key = get_loaded_config()['search_engines']['google_search_api_key']
        if not google_search_api_key:
            raise ValueError("Please provide a valid Google Search API subscription key")
        params["key"] = google_search_api_key

        # Handle other parameters
        if result_count:
            params["num"] = result_count
        if date_range:
            params["dateRestrict"] = date_range
        if exactTerms:
            params["exactTerms"] = exactTerms
        if excludeTerms:
            params["excludeTerms"] = excludeTerms
        if filter:
            params["filter"] = filter
        if geolocation:
            params["gl"] = geolocation
        if ui_language:
            params["hl"] = ui_language
        if search_result_language:
            params["lr"] = search_result_language
        if safesearch is None:
            safesearch = get_loaded_config()['search_engines']['google_safe_search']
        if safesearch:
            params["safe"] = safesearch
        if google_domain:
            params["googlehost"] = google_domain
        if siteSearch:
            params["siteSearch"] = siteSearch
        if siteSearchFilter:
            params["siteSearchFilter"] = siteSearchFilter
        if sort_results_by:
            # Google CSE sorts by date expressions ("date", "date:r:YYYYMMDD:YYYYMMDD",
            # "date:d:s"); other values such as the configured default "relevance" fail
            # the whole request with HTTP 400, so they are dropped instead of sent.
            # ponytail: date-only allowlist; structured-data attribute sorts
            # (e.g. "metatags-pubdate:d") are dropped too -- widen if an engine needs them.
            sort_expression = str(sort_results_by).strip()
            if sort_expression == "date" or sort_expression.startswith("date:"):
                params["sort"] = sort_expression
            else:
                logging.debug(
                    "Ignoring sort_results_by={!r}: not a Google CSE date sort expression",
                    sort_results_by,
                )

        logging.info(
            f"Prepared parameters for Google Search: {_redact_websearch_log_value(params)}"
        )

        _enforce_provider_outbound_policy(search_url, source="websearch_google")

        # Make the API call with centralized client
        from tldw_Server_API.app.core.http_client import fetch_json
        google_search_results = fetch_json(method="GET", url=search_url, params=params, timeout=15.0)

        logging.info(f"Successfully retrieved search results. Items found: {len(google_search_results.get('items', []))}")

        return google_search_results

    except ValueError as ve:
        logging.error(f"Configuration error: {str(ve)}")
        raise

    except (NetworkError, RetryExhaustedError) as re:
        logging.error(f"Error during API request: {str(re)}")
        raise

    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS as e:
        logging.error(f"Unexpected error occurred: {str(e)}")
        raise


def parse_google_results(raw_results: dict, output_dict: dict) -> None:
    """
    Parse Google Custom Search API results and update the output dictionary.

    Args:
        raw_results (Dict): Raw Google API response.
        output_dict (Dict): Dictionary to store processed results.
    """
    # Lower verbosity: only log raw payload at debug level.
    logging.opt(lazy=True).debug(
        "Raw results received: {}",
        lambda: json.dumps(_redact_websearch_log_value(raw_results), indent=2),
    )
    try:
        # Initialize results list if not present
        if "results" not in output_dict:
            output_dict["results"] = []

        # Extract search information
        if "searchInformation" in raw_results:
            search_info = raw_results["searchInformation"]
            output_dict["total_results_found"] = int(search_info.get("totalResults", "0"))
            output_dict["search_time"] = float(search_info.get("searchTime", 0.0))

        # Extract spelling suggestions
        if "spelling" in raw_results:
            output_dict["spell_suggestions"] = raw_results["spelling"].get("correctedQuery")

        # Extract search parameters from queries
        if "queries" in raw_results and "request" in raw_results["queries"]:
            request = raw_results["queries"]["request"][0]
            output_dict.update({
                "search_query": request.get("searchTerms", ""),
                "search_lang": request.get("language", ""),
                "result_count": request.get("count", 0),
                "safesearch": request.get("safe", None),
                "exactTerms": request.get("exactTerms", None),
                "excludeTerms": request.get("excludeTerms", None),
                "filter": request.get("filter", None),
                "geolocation": request.get("gl", None),
                # Google CSE uses "lr" for result language; retain "hl" as fallback.
                "search_result_language": request.get("lr", request.get("hl", None)),
                "sort_results_by": request.get("sort", None)
            })
            google_host = request.get("googleHost") or request.get("googlehost")
            if google_host:
                output_dict["google_domain"] = google_host

        # Process search results
        if "items" in raw_results:
            for item in raw_results["items"]:
                processed_result = {
                    "title": item.get("title", ""),
                    "url": item.get("link", ""),
                    # IMPORTANT: 'snippet' is used as 'content'
                    "content": item.get("snippet", ""),
                    "metadata": {
                        "date_published": item.get("pagemap", {})
                                             .get("metatags", [{}])[0]
                                             .get("article:published_time"),
                        "author": item.get("pagemap", {})
                                      .get("metatags", [{}])[0]
                                      .get("article:author"),
                        "source": item.get("displayLink", None),
                        "language": item.get("language", None),
                        "relevance_score": None,  # Google doesn't provide this directly
                        "snippet": item.get("snippet", None),
                        "file_format": item.get("fileFormat", None),
                        "mime_type": item.get("mime", None),
                        "cache_url": item.get("cacheId", None)
                    }
                }

                # Extract additional metadata if available
                if "pagemap" in item:
                    pagemap = item["pagemap"]
                    if "metatags" in pagemap and pagemap["metatags"]:
                        metatags = pagemap["metatags"][0]
                        processed_result["metadata"].update({
                            "description": metatags.get("og:description",
                                                        metatags.get("description")),
                            "keywords": metatags.get("keywords"),
                            "site_name": metatags.get("og:site_name")
                        })

                output_dict["results"].append(processed_result)

        # Add pagination information
        output_dict["pagination"] = {
            "has_next": "nextPage" in raw_results.get("queries", {}),
            "has_previous": "previousPage" in raw_results.get("queries", {}),
            "current_page": raw_results.get("queries", {})
                                   .get("request", [{}])[0]
                                   .get("startIndex", 1)
        }

    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        _set_processing_error(output_dict, "Error processing Google results")
