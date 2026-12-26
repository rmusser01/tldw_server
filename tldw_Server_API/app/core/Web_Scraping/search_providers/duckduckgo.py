"""DuckDuckGo search adapter and result parser."""

from __future__ import annotations

import re
from html import unescape
from urllib.parse import unquote

from lxml.etree import _Element
from lxml.html import document_fromstring

from tldw_Server_API.app.core.exceptions import NetworkError
from tldw_Server_API.app.core.http_client import fetch
from tldw_Server_API.app.core.Utils.Utils import logging
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _WEBSEARCH_NONCRITICAL_EXCEPTIONS,
    _close_response,
    _enforce_provider_outbound_policy,
    _set_processing_error,
    _websearch_browser_headers,
    extract_domain,
)


######################### DuckDuckGo Search #########################
#
# https://github.com/deedy5/duckduckgo_search
# Copied request format/structure from https://github.com/deedy5/duckduckgo_search/blob/main/duckduckgo_search/duckduckgo_search.py
def search_web_duckduckgo(
    keywords: str,
    region: str = "wt-wt",
    timelimit: str | None = None,
    max_results: int | None = None,
) -> list[dict[str, str]]:
    assert keywords, "keywords is mandatory"

    payload = {
        "q": keywords,
        "s": "0",
        "o": "json",
        "api": "d.js",
        "vqd": "",
        "kl": region,
        "bing_market": region,
    }

    def _normalize_url(url: str) -> str:
        """Unquote URL and replace spaces with '+'."""
        return unquote(url).replace(" ", "+") if url else ""

    def _normalize(raw_html: str) -> str:
        """Strip HTML tags from the raw_html string."""
        REGEX_STRIP_TAGS = re.compile("<.*?>")
        return unescape(REGEX_STRIP_TAGS.sub("", raw_html)) if raw_html else ""

    if timelimit:
        payload["df"] = timelimit

    cache = set()
    results: list[dict[str, str]] = []

    ddg_url = "https://html.duckduckgo.com/html"
    _enforce_provider_outbound_policy(
        ddg_url,
        source="websearch_duckduckgo_html",
    )

    headers = _websearch_browser_headers(restrict_encodings_for_requests=True)
    for _ in range(5):
        response = fetch(method="POST", url=ddg_url, data=payload, headers=headers, timeout=10.0)
        try:
            status_code = getattr(response, "status_code", None)
            if status_code is not None:
                code = int(status_code)
                if code == 202 or code < 200 or code >= 300:
                    if results:
                        logging.warning(
                            "DuckDuckGo pagination stopped on HTTP %s after collecting %d results",
                            code,
                            len(results),
                        )
                        return results
                    if code == 202:
                        raise NetworkError(
                            "DuckDuckGo search blocked by bot challenge (HTTP 202)",
                            status_code=code,
                        )
                    raise NetworkError(f"DuckDuckGo search HTTP {code}", status_code=code)
            resp_content = response.content
        finally:
            _close_response(response)
        if b"No  results." in resp_content:
            return results

        tree = document_fromstring(resp_content)
        elements = tree.xpath("//div[h2]")
        if not isinstance(elements, list):
            return results

        for e in elements:
            if isinstance(e, _Element):
                hrefxpath = e.xpath("./a/@href")
                href = str(hrefxpath[0]) if hrefxpath and isinstance(hrefxpath, list) else None
                if (
                    href
                    and href not in cache
                    and not href.startswith(
                        ("http://www.google.com/search?q=", "https://duckduckgo.com/y.js?ad_domain")
                    )
                ):
                    cache.add(href)
                    titlexpath = e.xpath("./h2/a/text()")
                    title = str(titlexpath[0]) if titlexpath and isinstance(titlexpath, list) else ""
                    bodyxpath = e.xpath("./a//text()")
                    body = "".join(str(x) for x in bodyxpath) if bodyxpath and isinstance(bodyxpath, list) else ""
                    results.append(
                        {
                            "title": _normalize(title),
                            "href": _normalize_url(href),
                            "body": _normalize(body),
                        }
                    )
                    if max_results and len(results) >= max_results:
                        return results

        npx = tree.xpath('.//div[@class="nav-link"]')
        if not npx or not max_results:
            return results
        next_page = npx[-1] if isinstance(npx, list) else None
        if isinstance(next_page, _Element):
            names = next_page.xpath('.//input[@type="hidden"]/@name')
            values = next_page.xpath('.//input[@type="hidden"]/@value')
            if isinstance(names, list) and isinstance(values, list):
                payload = {str(n): str(v) for n, v in zip(names, values)}

    return results


def parse_duckduckgo_results(raw_results: dict, output_dict: dict) -> None:
    """
    Parse DuckDuckGo search results and update the output dictionary

    Args:
        raw_results (Dict): Raw DuckDuckGo response
        output_dict (Dict): Dictionary to store processed results
    """
    try:
        # Initialize results list if not present
        if "results" not in output_dict:
            output_dict["results"] = []

        # DuckDuckGo results are in a list of dictionaries
        results = raw_results.get("results", [])

        for result in results:
            # Extract information directly from the dictionary
            title = result.get("title", "")
            url = result.get("href", "")
            snippet = result.get("body", "")

            # Log warnings for missing data
            if not title:
                logging.warning("Missing title in result")
            if not url:
                logging.warning("Missing URL in result")
            if not snippet:
                logging.warning("Missing snippet in result")

            # Add the processed result to the output dictionary
            processed_result = {
                "title": title,
                "url": url,
                "content": snippet,
                "metadata": {
                    "date_published": None,  # DuckDuckGo doesn't typically provide this
                    "author": None,  # DuckDuckGo doesn't typically provide this
                    "source": extract_domain(url) if url else None,
                    "language": None,  # DuckDuckGo doesn't typically provide this
                    "relevance_score": None,  # DuckDuckGo doesn't typically provide this
                    "snippet": snippet
                }
            }

            output_dict["results"].append(processed_result)

        # Update total results count
        output_dict["total_results_found"] = len(output_dict["results"])

    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        _set_processing_error(output_dict, "Error processing DuckDuckGo results")
