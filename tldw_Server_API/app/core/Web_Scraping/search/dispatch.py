"""Dispatch web searches and normalize provider results."""

from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError
from tldw_Server_API.app.core.Utils.Utils import logging
from tldw_Server_API.app.core.Web_Scraping.search_providers.brave import (
    parse_brave_results,
    search_web_brave,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
    parse_deepseek_results,
    search_web_deepseek,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.duckduckgo import (
    parse_duckduckgo_results,
    search_web_duckduckgo,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.exa import (
    parse_exa_results,
    search_web_exa,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.firecrawl import (
    parse_firecrawl_results,
    search_web_firecrawl,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.fourchan import (
    parse_4chan_results,
    search_web_4chan,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.google import (
    parse_google_results,
    search_web_google,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.kagi import (
    parse_kagi_results,
    search_web_kagi,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.searx import (
    parse_searx_results,
    search_web_searx,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.serper import (
    parse_serper_results,
    search_web_serper,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.tavily import (
    parse_tavily_results,
    search_web_tavily,
)
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _WEBSEARCH_NONCRITICAL_EXCEPTIONS,
    WebSearchValidationError,
    _enforce_provider_outbound_policy,
    _set_processing_error,
    get_loaded_config,
)


def _map_searx_safesearch(value: Any) -> int:
    """Normalize safesearch values to Searx levels (0=off, 1=moderate, 2=strict)."""
    if value is None:
        return 1
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float)):
        try:
            return max(0, min(2, int(value)))
        except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
            return 1

    normalized = str(value).strip().lower()
    mapping = {
        "off": 0,
        "false": 0,
        "none": 0,
        "disabled": 0,
        "0": 0,
        "moderate": 1,
        "medium": 1,
        "active": 1,
        "on": 1,
        "true": 1,
        "1": 1,
        "strict": 2,
        "high": 2,
        "2": 2,
    }
    return mapping.get(normalized, 1)

def perform_websearch(search_engine, search_query, content_country, search_lang, output_lang, result_count, date_range=None,
                      safesearch=None, site_blacklist=None, exactTerms=None, excludeTerms=None, filter=None, geolocation=None, search_result_language=None, sort_results_by=None, search_params=None, site_whitelist=None, google_domain=None):
    try:
        if search_engine.lower() == "baidu":
            web_search_results = search_web_baidu(search_query, None, None)

        elif search_engine.lower() == "bing":
            # Provider deprecated
            raise ValueError("Bing provider is deprecated and not supported")

        elif search_engine.lower() == "brave":
            # Call using explicit keywords to avoid argument misalignment
            web_search_results = search_web_brave(
                search_term=search_query,
                country=content_country,
                search_lang=search_lang,
                ui_lang=output_lang,
                result_count=result_count,
                safesearch=safesearch or "moderate",
                date_range=date_range,
                site_blacklist=site_blacklist,
            )

        elif search_engine.lower() == "duckduckgo":
            # Prepare the arguments for search_web_duckduckgo
            ddg_args = {
                "keywords": search_query,
                "region": f"{content_country.lower()}-{search_lang.lower()}",  # Format: "us-en"
                "timelimit": date_range[0] if date_range else None,  # Use first character of date_range (e.g., "y" -> "y")
                "max_results": result_count,
            }

            # Call the search_web_duckduckgo function with the prepared arguments
            ddg_results = search_web_duckduckgo(**ddg_args)

            # Wrap the results in a dictionary to match the expected format
            web_search_results = {"results": ddg_results}

        elif search_engine.lower() == "google":
            site_whitelist_list = site_whitelist if isinstance(site_whitelist, list) else None
            site_blacklist_list = site_blacklist if isinstance(site_blacklist, list) else None
            site_whitelist_domains = (
                [domain.strip() for domain in site_whitelist.split(",") if domain.strip()]
                if isinstance(site_whitelist, str)
                else None
            )
            site_blacklist_domains = (
                [domain.strip() for domain in site_blacklist.split(",") if domain.strip()]
                if isinstance(site_blacklist, str)
                else None
            )
            site_blacklist_value: str | None
            if site_blacklist_list:
                site_blacklist_value = ",".join(site_blacklist_list)
            elif isinstance(site_blacklist, str):
                site_blacklist_value = site_blacklist
            else:
                site_blacklist_value = None

            # Prepare the arguments for search_web_google
            google_args = {
                "search_query": search_query,
                "google_search_api_key": get_loaded_config()['search_engines']['google_search_api_key'],
                "google_search_engine_id": get_loaded_config()['search_engines']['google_search_engine_id'],
                "result_count": result_count,
                "c2coff": "1",  # Default value
                "results_origin_country": content_country,
                "ui_language": output_lang,
                "search_result_language": search_result_language or "lang_en",  # Default value
                "geolocation": geolocation or "us",  # Default value
                "safesearch": safesearch or "off",  # Default value,
                "google_domain": google_domain,
            }

            # Prefer include-domain filter when present; otherwise apply exclude-domain filter.
            if site_whitelist_list and len(site_whitelist_list) == 1:
                google_args["siteSearch"] = site_whitelist_list[0]
                google_args["siteSearchFilter"] = "i"
            elif site_whitelist_domains and len(site_whitelist_domains) == 1:
                google_args["siteSearch"] = site_whitelist_domains[0]
                google_args["siteSearchFilter"] = "i"
            elif site_blacklist_list and len(site_blacklist_list) == 1:
                google_args["siteSearch"] = site_blacklist_list[0]
                google_args["siteSearchFilter"] = "e"
            elif site_blacklist_domains and len(site_blacklist_domains) == 1:
                google_args["siteSearch"] = site_blacklist_domains[0]
                google_args["siteSearchFilter"] = "e"

            # Add optional parameters only if they are provided
            if date_range:
                google_args["date_range"] = date_range
            if exactTerms:
                google_args["exactTerms"] = exactTerms
            if excludeTerms:
                google_args["excludeTerms"] = excludeTerms
            if filter:
                google_args["filter"] = filter
            if site_blacklist_value:
                google_args["site_blacklist"] = site_blacklist_value
            if sort_results_by:
                google_args["sort_results_by"] = sort_results_by

            # Call the search_web_google function with the prepared arguments
            web_search_results = search_web_google(**google_args)  # raw JSON
            # Keep Google's established normalized name at the shared result boundary.
            search_engine = "google"

        elif search_engine.lower() == "kagi":
            # Limit uses result_count; content_country is not applicable
            web_search_results = search_web_kagi(query=search_query, limit=result_count)

        elif search_engine.lower() == "serper":
            web_search_results = search_web_serper(
                search_query=search_query,
                result_count=result_count,
                content_country=content_country,
                search_lang=search_lang,
                output_lang=output_lang,
                date_range=date_range,
                safesearch=safesearch,
                site_whitelist=site_whitelist,
                site_blacklist=site_blacklist,
                exactTerms=exactTerms,
                excludeTerms=excludeTerms,
            )

        elif search_engine.lower() == "tavily":
            web_search_results = search_web_tavily(
                search_query=search_query,
                result_count=result_count,
                site_whitelist=site_whitelist,
                site_blacklist=site_blacklist,
            )

        elif search_engine.lower() == "exa":
            web_search_results = search_web_exa(
                search_query=search_query,
                result_count=result_count,
                content_country=content_country,
                site_whitelist=site_whitelist,
                site_blacklist=site_blacklist,
            )

        elif search_engine.lower() == "firecrawl":
            web_search_results = search_web_firecrawl(
                search_query=search_query,
                result_count=result_count,
                content_country=content_country,
                date_range=date_range,
            )

        elif search_engine.lower() == "deepseek":
            web_search_results = search_web_deepseek(
                search_query=search_query,
                result_count=result_count,
                site_whitelist=site_whitelist,
                site_blacklist=site_blacklist,
                exactTerms=exactTerms,
                excludeTerms=excludeTerms,
                need_content=(search_params or {}).get("deepseek_need_content"),
                ori_question=(search_params or {}).get("deepseek_ori_question"),
                localization=(search_params or {}).get("deepseek_localization"),
            )

        elif search_engine.lower() == "4chan":
            web_search_results = search_web_4chan(
                search_query=search_query,
                result_count=result_count,
                search_params=search_params,
            )

        elif search_engine.lower() == "searx":
            web_search_results = search_web_searx(
                search_query,
                language='auto',
                time_range=date_range or '',
                safesearch=_map_searx_safesearch(safesearch),
                pageno=1,
                categories='general',
                searx_url=(search_params or {}).get('searx_url'),
                json_mode=(search_params or {}).get('searx_json_mode', False),
            )

        elif search_engine.lower() == "yandex":
            web_search_results = search_web_yandex()

        elif search_engine.lower() in {"sogou", "startpage", "stract"}:
            raise ValueError(f"{search_engine} provider not implemented")

        else:
            return {"processing_error": f"Error: Invalid Search Engine Name {search_engine}"}

        # Process the raw search results
        web_search_results_dict = process_web_search_results(web_search_results, search_engine)
        results = web_search_results_dict.get("results")
        if isinstance(results, list):
            if type(result_count) is int and result_count > 0:
                web_search_results_dict["results"] = results[:result_count]
            web_search_results_dict["result_count"] = len(web_search_results_dict["results"])
        return web_search_results_dict

    except WebSearchValidationError as e:
        return {"processing_error": str(e), "error_type": "validation_error"}
    except EgressPolicyError as e:
        return {"processing_error": f"Error performing web search: Blocked by outbound policy: {e}"}
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS as e:
        error_text = str(e)
        if error_text.startswith("Blocked by outbound policy:"):
            return {"processing_error": f"Error performing web search: {error_text}"}
        if isinstance(e, NetworkError) and e.status_code is not None:
            logging.error(
                "Error performing web search (provider=%s, status_code=%s)",
                search_engine,
                e.status_code,
            )
            return {"processing_error": f"Error performing web search (HTTP {e.status_code})"}
        logging.error(
            "Error performing web search (provider=%s, error_type=%s)",
            search_engine,
            type(e).__name__,
        )
        return {"processing_error": "Error performing web search"}


#
######################### Search Result Parsing ##################################################################
#

def process_web_search_results(search_results: dict, search_engine: str) -> dict:
    """
    Processes search results from a search engine and formats them into a standardized dictionary structure.

    Args:
        search_results (Dict): The raw search results from the search engine.
        search_engine (str): The name of the search engine (e.g., "Google", "Bing").

    Returns:
        Dict: A dictionary containing the processed search results in the specified structure.

    web_search_results_dict = {
        "search_engine": search_engine,
        "search_query": search_results.get("search_query", ""),
        "content_country": search_results.get("content_country", ""),
        "search_lang": search_results.get("search_lang", ""),
        "output_lang": search_results.get("output_lang", ""),
        "result_count": search_results.get("result_count", 0),
        "date_range": search_results.get("date_range", None),
        "safesearch": search_results.get("safesearch", None),
        "site_blacklist": search_results.get("site_blacklist", None),
        "exactTerms": search_results.get("exactTerms", None),
        "excludeTerms": search_results.get("excludeTerms", None),
        "filter": search_results.get("filter", None),
        "geolocation": search_results.get("geolocation", None),
        "search_result_language": search_results.get("search_result_language", None),
        "sort_results_by": search_results.get("sort_results_by", None),
        "results": [
            {
                "title": str,
                "url": str,
                "content": str,
                "metadata": {
                    "date_published": Optional[str],
                    "author": Optional[str],
                    "source": Optional[str],
                    "language": Optional[str],
                    "relevance_score": Optional[float],
                    "snippet": Optional[str]
                }
            },
        "total_results_found": search_results.get("total_results_found", 0),
        "search_time": search_results.get("search_time", 0.0),
        "error": search_results.get("error", None),
        "processing_error": None
    }
    """
    # Validate input parameters
    if not isinstance(search_results, dict):
        raise TypeError("search_results must be a dictionary")

    # Initialize the output dictionary with default values
    web_search_results_dict = {
        "search_engine": search_engine,
        "search_query": search_results.get("search_query", ""),
        "content_country": search_results.get("content_country", ""),
        "search_lang": search_results.get("search_lang", ""),
        "output_lang": search_results.get("output_lang", ""),
        "result_count": search_results.get("result_count", 0),
        "date_range": search_results.get("date_range"),
        "safesearch": search_results.get("safesearch"),
        "site_whitelist": search_results.get("site_whitelist"),
        "site_blacklist": search_results.get("site_blacklist"),
        "exactTerms": search_results.get("exactTerms"),
        "excludeTerms": search_results.get("excludeTerms"),
        "filter": search_results.get("filter"),
        "geolocation": search_results.get("geolocation"),
        "search_result_language": search_results.get("search_result_language"),
        "sort_results_by": search_results.get("sort_results_by"),
        "google_domain": search_results.get("google_domain"),
        "results": [],
        "total_results_found": search_results.get("total_results_found", 0),
        "search_time": search_results.get("search_time", 0.0),
        "error": search_results.get("error"),
        "processing_error": None
    }
    try:
        # Parse results based on the search engine
        if search_engine.lower() == "baidu":
            pass  # Placeholder for Baidu-specific parsing
        elif search_engine.lower() == "brave":
            parse_brave_results(search_results, web_search_results_dict)
        elif search_engine.lower() == "duckduckgo":
            parse_duckduckgo_results(search_results, web_search_results_dict)
        elif search_engine.lower() == "google":
            parse_google_results(search_results, web_search_results_dict)
        elif search_engine.lower() == "kagi":
            parse_kagi_results(search_results, web_search_results_dict)
        elif search_engine.lower() == "serper":
            parse_serper_results(search_results, web_search_results_dict)
        elif search_engine.lower() == "tavily":
            parse_tavily_results(search_results, web_search_results_dict)
        elif search_engine.lower() == "exa":
            parse_exa_results(search_results, web_search_results_dict)
        elif search_engine.lower() == "firecrawl":
            parse_firecrawl_results(search_results, web_search_results_dict)
        elif search_engine.lower() == "deepseek":
            parse_deepseek_results(search_results, web_search_results_dict)
        elif search_engine.lower() == "4chan":
            parse_4chan_results(search_results, web_search_results_dict)
        elif search_engine.lower() == "searx":
            parse_searx_results(search_results, web_search_results_dict)
        elif search_engine.lower() == "yandex":
            parse_yandex_results(search_results, web_search_results_dict)
        else:
            raise ValueError(f"Error: Invalid Search Engine Name {search_engine}")

    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS as e:
        error_text = str(e)
        if error_text.startswith("Error: Invalid Search Engine Name "):
            _set_processing_error(web_search_results_dict, error_text)
        else:
            _set_processing_error(web_search_results_dict, "Error processing search results")

    return web_search_results_dict


######################### Baidu Search #########################
#
# https://cloud.baidu.com/doc/APIGUIDE/s/Xk1myz05f
# https://oxylabs.io/blog/how-to-scrape-baidu-search-results
def search_web_baidu(arg1, arg2, arg3):
    """Baidu provider stub with egress policy check."""
    _enforce_provider_outbound_policy(
        "https://www.baidu.com",
        source="websearch_baidu",
    )
    return {"error": "Baidu provider not implemented"}


######################### Yandex Search #########################
#
# https://yandex.cloud/en/docs/search-api/operations/web-search
# https://yandex.cloud/en/docs/search-api/quickstart/
# https://yandex.cloud/en/docs/search-api/concepts/response
# https://github.com/yandex-cloud/cloudapi/blob/master/yandex/cloud/searchapi/v2/search_query.proto
def search_web_yandex():
    """Yandex provider stub with egress policy check."""
    _enforce_provider_outbound_policy(
        "https://yandex.cloud",
        source="websearch_yandex",
    )
    return {"error": "Yandex provider not implemented"}


def parse_yandex_results(yandex_search_results, web_search_results_dict):
    pass
