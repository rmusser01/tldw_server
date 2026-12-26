"""Searx search adapter and result parsers."""

from __future__ import annotations

import random
import time
from urllib.parse import urlencode, urlparse

from tldw_Server_API.app.core.config import load_and_log_configs
from tldw_Server_API.app.core.exceptions import NetworkError, RetryExhaustedError
from tldw_Server_API.app.core.http_client import fetch
from tldw_Server_API.app.core.Security.egress import ConfiguredEndpointScope
from tldw_Server_API.app.core.Utils.Utils import logging
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _WEBSEARCH_NONCRITICAL_EXCEPTIONS,
    _close_response,
    _enforce_provider_outbound_policy,
    _set_processing_error,
    _websearch_browser_headers,
    extract_domain,
)

######################### SearX Search #########################
#
# https://searx.space
# https://searx.github.io/searx/dev/search_api.html
# (legacy session helper removed; using http_client directly)

def search_web_searx(
    search_query,
    language='auto',
    time_range='',
    safesearch=0,
    pageno=1,
    categories='general',
    searx_url=None,
    json_mode: bool = False,
):
    """
    Perform a search using a Searx instance.

    Args:
        search_query (str): The search query.
        language (str): Language for the search results.
        time_range (str): Time range for the search results.
        safesearch (int): Safe search level (0=off, 1=moderate, 2=strict).
        pageno (int): Page number of the results.
        categories (str): Categories to search in (e.g., 'general', 'news').
        searx_url (str): Custom Searx instance URL (optional).

    Returns:
        Dict: Dictionary containing the search results or an error message.
    """
    # Only the current server configuration can grant a local-provider origin.
    configured_url = (load_and_log_configs() or {}).get("search_engines", {}).get("searx_search_api_url")
    searx_url = searx_url or configured_url
    if not searx_url:
        return {"error": "SearX Search is disabled and no content was found. This functionality is disabled because the user has not set it up yet."}

    # Validate and construct URL
    try:
        configured_endpoint = None
        if configured_url:
            try:
                candidate_scope = ConfiguredEndpointScope.from_url(configured_url)
            except ValueError:
                pass  # Invalid server configuration cannot grant request authority.
            else:
                if candidate_scope.matches(searx_url):
                    configured_endpoint = candidate_scope
        parsed_url = urlparse(searx_url)
        params = {
            'q': search_query,
            'language': language,
            'time_range': time_range,
            'safesearch': safesearch,
            'pageno': pageno,
            'categories': categories
        }
        if json_mode:
            params['format'] = 'json'
        search_url = f"{parsed_url.scheme}://{parsed_url.netloc}{parsed_url.path}?{urlencode(params)}"
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        logging.error("Invalid URL configuration for Searx search")
        return {"error": "Invalid URL configuration."}

    # Perform the search request
    try:
        _enforce_provider_outbound_policy(search_url, source="websearch_searx", configured_endpoint=configured_endpoint)

        # Mimic browser headers via centralized UA builder
        headers = _websearch_browser_headers(accept_lang="en-US,en;q=0.5", restrict_encodings_for_requests=True)

        # Add a random delay to mimic human behavior
        delay = random.uniform(2, 5)  # Random delay between 2 and 5 seconds
        time.sleep(delay)

        response = fetch(
            method="GET",
            url=search_url,
            headers=headers,
            timeout=15.0,
            **({"configured_endpoint": configured_endpoint} if configured_endpoint is not None else {}),
        )
        try:
            status_code = getattr(response, "status_code", None)
            if status_code is not None:
                code = int(status_code)
                if code < 200 or code >= 300:
                    logging.error(f"Searx search returned HTTP {code}")
                    return {"error": f"Searx search returned HTTP {code}."}
            # Check if the response is JSON
            content_type = response.headers.get('Content-Type', '')
            if 'application/json' in content_type:
                search_data = response.json()
            else:
                # If not JSON, assume it's HTML and parse it
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(response.text, 'html.parser')
                search_data = parse_html_search_results_generic(soup)
        finally:
            _close_response(response)

        # Process results
        if isinstance(search_data, dict):
            results_iter = search_data.get("results", [])
        elif isinstance(search_data, list):
            results_iter = search_data
        else:
            results_iter = []

        data = []
        for result in results_iter:
            if not isinstance(result, dict):
                continue
            data.append({
                'title': result.get('title'),
                'link': result.get('url') or result.get('link'),
                'snippet': result.get('content') or result.get('snippet'),
                'publishedDate': result.get('publishedDate') or result.get('published'),
            })

        if not data:
            return {"error": "No information was found online for the search query."}

        return {"results": data}

    except (NetworkError, RetryExhaustedError):
        logging.error("Searx search request failed")
        return {"error": "There was an error searching for content."}


def parse_searx_results(searx_search_results, web_search_results_dict):
    try:
        if "results" not in web_search_results_dict:
            web_search_results_dict["results"] = []

        items = searx_search_results.get("results", []) if isinstance(searx_search_results, dict) else []
        for item in items:
            title = item.get("title", "")
            url = item.get("link") or item.get("url") or ""
            snippet = item.get("snippet") or item.get("content") or ""
            published = item.get("publishedDate") or item.get("published") or None

            processed = {
                "title": title,
                "url": url,
                "content": snippet,
                "metadata": {
                    "date_published": published,
                    "author": None,
                    "source": extract_domain(url) if url else None,
                    "language": None,
                    "relevance_score": None,
                    "snippet": snippet,
                },
            }
            web_search_results_dict["results"].append(processed)

        web_search_results_dict["total_results_found"] = len(web_search_results_dict["results"])
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        _set_processing_error(web_search_results_dict, "Error processing Searx results")


def parse_html_search_results_generic(soup):
    results = []
    for result in soup.select("div.result, article.result"):
        heading = result.find("h3")
        link = result.find("a", class_="url")
        if link is None and heading is not None:
            link = heading.find("a", href=True)
        url = link.get("href", "") if link is not None else ""
        if not url:
            continue
        title = heading.text if heading is not None else ""
        content = result.find('p', class_='content').text if result.find('p', class_='content') else ''
        published_date = result.find('span', class_='published_date').text if result.find('span',
                                                                                          class_='published_date') else ''

        results.append({
            'title': title,
            'url': url,
            'content': content,
            'publishedDate': published_date
        })
    return results
