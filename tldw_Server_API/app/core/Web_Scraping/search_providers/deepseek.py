"""DeepSeek Search API adapter and result parser.

Official Search API: POST https://api.deepseek.com/v1/tools/search
"""

from __future__ import annotations

import configparser
import ipaddress
import math
import re
from typing import Any

from tldw_Server_API.app.core.config_sections.search_engines import (
    DeepSeekSearchEnvOverrides,
    get_deepseek_search_env_overrides,
)
from tldw_Server_API.app.core.exceptions import (
    JSONDecodeError as CoreJSONDecodeError,
)
from tldw_Server_API.app.core.exceptions import (
    NetworkError,
)
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _WEBSEARCH_NONCRITICAL_EXCEPTIONS,
    WebSearchValidationError,
    _close_response,
    _enforce_provider_outbound_policy,
    _set_processing_error,
    _truncate_text,
    extract_domain,
    get_loaded_config,
)

DEEPSEEK_DEFAULT_API_URL = "https://api.deepseek.com/v1/tools/search"
DEEPSEEK_MAX_QUERY_CHARS = 128
DEEPSEEK_MAX_COUNT = 50
DEEPSEEK_MIN_COUNT = 1
DEEPSEEK_DEFAULT_TIMEOUT_S = 20.0
DEEPSEEK_CONTENT_TIMEOUT_S = 30.0
DEEPSEEK_DEFAULT_MAX_BYTES = 2 * 1024 * 1024
DEEPSEEK_CONTENT_MAX_BYTES = 10 * 1024 * 1024

_CONTROL_WS_RE = re.compile(r"[\r\n\t]+")


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return _CONTROL_WS_RE.sub(" ", str(value)).strip()


def _normalize_secret(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if stripped.startswith("<") and stripped.endswith(">") and len(stripped) >= 3:
        return None
    return stripped


def _normalize_url(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _parse_optional_bool(
    value: Any,
    *,
    field_name: str,
    validation_error: bool = True,
) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if not cleaned:
            return None
        if cleaned in configparser.ConfigParser.BOOLEAN_STATES:
            return configparser.ConfigParser.BOOLEAN_STATES[cleaned]
    if validation_error:
        raise WebSearchValidationError(f"DeepSeek {field_name} must be a boolean")
    raise ValueError(f"Invalid DeepSeek server config boolean for {field_name}")


def _as_domain_list(value: list[str] | str | None) -> list[str]:
    if value is None:
        return []
    raw_items: list[str]
    if isinstance(value, str):
        raw_items = value.split(",")
    elif isinstance(value, list):
        raw_items = [str(item) for item in value]
    else:
        return []
    domains: list[str] = []
    for item in raw_items:
        cleaned = _clean_text(item)
        if cleaned:
            domains.append(cleaned)
    return domains


def _extract_content_type(headers: Any) -> str:
    if not headers:
        return ""
    items = getattr(headers, "items", None)
    if callable(items):
        values = [str(v) for k, v in items() if str(k).lower() == "content-type"]
        if values:
            return ", ".join(values).lower()
    getter = getattr(headers, "get", None)
    if callable(getter):
        return str(getter("content-type") or getter("Content-Type") or "").lower()
    return ""


def build_deepseek_query(
    *,
    search_query: str,
    site_whitelist: list[str] | str | None = None,
    site_blacklist: list[str] | str | None = None,
    exact_terms: str | None = None,
    exclude_terms: str | None = None,
) -> str:
    """Assemble and validate a DeepSeek Search query (1..128 Unicode characters)."""
    parts: list[str] = []

    base_query = _clean_text(search_query)
    if base_query:
        parts.append(base_query)

    exact_cleaned = _clean_text(exact_terms).strip('"').strip()
    if exact_cleaned:
        parts.append(f'"{exact_cleaned}"')

    for domain in _as_domain_list(site_whitelist):
        parts.append(f"site:{domain}")
    for domain in _as_domain_list(site_blacklist):
        parts.append(f"-site:{domain}")

    exclude_cleaned = _clean_text(exclude_terms)
    if exclude_cleaned:
        for token in exclude_cleaned.split():
            cleaned_token = token.lstrip("-").strip()
            if cleaned_token:
                parts.append(f"-{cleaned_token}")

    assembled = " ".join(parts).strip()
    if not assembled:
        raise WebSearchValidationError("DeepSeek search query must not be empty")
    if len(assembled) > DEEPSEEK_MAX_QUERY_CHARS:
        raise WebSearchValidationError(
            f"DeepSeek search query exceeds the {DEEPSEEK_MAX_QUERY_CHARS}-character limit "
            f"({len(assembled)} characters)"
        )
    return assembled


def _resolve_deepseek_api_key(
    explicit_key: str | None,
    loaded_cfg: dict[str, Any],
    env_overrides: DeepSeekSearchEnvOverrides | None = None,
) -> str | None:
    overrides = env_overrides or get_deepseek_search_env_overrides()
    search_cfg = loaded_cfg.get("search_engines")
    search_cfg_dict = search_cfg if isinstance(search_cfg, dict) else {}
    llm_cfg = loaded_cfg.get("deepseek_api")
    llm_cfg_dict = llm_cfg if isinstance(llm_cfg, dict) else {}

    candidates = (
        explicit_key,
        overrides.deepseek_search_api_key,
        overrides.search_engine_api_key_deepseek,
        search_cfg_dict.get("deepseek_search_api_key"),
        overrides.deepseek_api_key,
        llm_cfg_dict.get("api_key"),
    )
    for candidate in candidates:
        resolved = _normalize_secret(candidate)
        if resolved:
            return resolved
    return None


def _resolve_deepseek_api_url(
    explicit_url: str | None,
    loaded_cfg: dict[str, Any],
    env_overrides: DeepSeekSearchEnvOverrides | None = None,
) -> str:
    overrides = env_overrides or get_deepseek_search_env_overrides()
    search_cfg = loaded_cfg.get("search_engines")
    search_cfg_dict = search_cfg if isinstance(search_cfg, dict) else {}
    candidates = (
        explicit_url,
        overrides.deepseek_search_api_url,
        overrides.search_engine_api_url_deepseek,
        search_cfg_dict.get("deepseek_search_api_url"),
    )
    for candidate in candidates:
        resolved = _normalize_url(candidate)
        if resolved:
            return resolved
    return DEEPSEEK_DEFAULT_API_URL


def _resolve_deepseek_need_content(
    explicit_need_content: Any,
    loaded_cfg: dict[str, Any],
    env_overrides: DeepSeekSearchEnvOverrides | None = None,
) -> bool:
    explicit_parsed = _parse_optional_bool(
        explicit_need_content,
        field_name="need_content",
        validation_error=True,
    )
    if explicit_parsed is not None:
        return explicit_parsed

    overrides = env_overrides or get_deepseek_search_env_overrides()
    env_parsed = _parse_optional_bool(
        overrides.deepseek_search_need_content,
        field_name="need_content",
        validation_error=False,
    )
    if env_parsed is not None:
        return env_parsed

    search_cfg = loaded_cfg.get("search_engines")
    search_cfg_dict = search_cfg if isinstance(search_cfg, dict) else {}
    cfg_parsed = _parse_optional_bool(
        search_cfg_dict.get("deepseek_search_need_content"),
        field_name="need_content",
        validation_error=False,
    )
    return bool(cfg_parsed) if cfg_parsed is not None else False


def search_web_deepseek(
    search_query: str,
    result_count: int = 10,
    site_whitelist: list[str] | str | None = None,
    site_blacklist: list[str] | str | None = None,
    exactTerms: str | None = None,
    excludeTerms: str | None = None,
    need_content: bool | str | None = None,
    ori_question: str | None = None,
    localization: str | None = None,
    deepseek_api_key: str | None = None,
    deepseek_api_url: str | None = None,
) -> dict[str, Any]:
    """Query DeepSeek's standalone Search API and return raw JSON results."""
    query = build_deepseek_query(
        search_query=search_query,
        site_whitelist=site_whitelist,
        site_blacklist=site_blacklist,
        exact_terms=exactTerms,
        exclude_terms=excludeTerms,
    )

    if type(result_count) is not int or not (DEEPSEEK_MIN_COUNT <= result_count <= DEEPSEEK_MAX_COUNT):
        raise WebSearchValidationError(
            f"DeepSeek result_count must be an integer between {DEEPSEEK_MIN_COUNT} and {DEEPSEEK_MAX_COUNT}"
        )

    raw_cfg = get_loaded_config()
    loaded_cfg = raw_cfg if isinstance(raw_cfg, dict) else {}
    env_overrides = get_deepseek_search_env_overrides()

    resolved_need_content = _resolve_deepseek_need_content(need_content, loaded_cfg, env_overrides)

    payload: dict[str, Any] = {
        "query": query,
        "count": result_count,
        "need_content": resolved_need_content,
    }

    if ori_question is not None:
        cleaned_ori = _clean_text(ori_question)
        if not cleaned_ori or len(cleaned_ori) > DEEPSEEK_MAX_QUERY_CHARS:
            raise WebSearchValidationError(
                f"DeepSeek ori_question must be between 1 and {DEEPSEEK_MAX_QUERY_CHARS} characters"
            )
        payload["ori_question"] = cleaned_ori

    if localization is not None:
        cleaned_loc = _clean_text(localization)
        if cleaned_loc:
            try:
                ipaddress.ip_address(cleaned_loc)
            except ValueError as exc:
                raise WebSearchValidationError("DeepSeek localization must be a valid IP address") from exc
            payload["localization"] = cleaned_loc

    api_key = _resolve_deepseek_api_key(deepseek_api_key, loaded_cfg, env_overrides)
    if not api_key:
        raise ValueError("Please provide a valid DeepSeek API key")

    api_url = _resolve_deepseek_api_url(deepseek_api_url, loaded_cfg, env_overrides)
    _enforce_provider_outbound_policy(api_url, source="websearch_deepseek")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    timeout = DEEPSEEK_CONTENT_TIMEOUT_S if resolved_need_content else DEEPSEEK_DEFAULT_TIMEOUT_S
    max_bytes = DEEPSEEK_CONTENT_MAX_BYTES if resolved_need_content else DEEPSEEK_DEFAULT_MAX_BYTES

    from tldw_Server_API.app.core.http_client import fetch

    resp = fetch(
        method="POST",
        url=api_url,
        headers=headers,
        json=payload,
        timeout=timeout,
        max_response_bytes=max_bytes,
        allow_redirects=False,
    )
    try:
        status_code = int(resp.status_code)
        if status_code < 200 or status_code >= 300:
            raise NetworkError(f"DeepSeek search HTTP {status_code}")
        ctype = _extract_content_type(getattr(resp, "headers", None))
        if "application/json" not in ctype:
            raise CoreJSONDecodeError("DeepSeek search response is not application/json")
        content = getattr(resp, "content", None)
        if isinstance(content, (bytes, bytearray)) and len(content) > max_bytes:
            raise CoreJSONDecodeError("DeepSeek search response exceeds max_bytes limit")
        try:
            data = resp.json()
        except CoreJSONDecodeError:
            raise
        except (ValueError, TypeError) as exc:
            raise CoreJSONDecodeError("DeepSeek search response contains invalid JSON") from exc
        if not isinstance(data, dict):
            raise CoreJSONDecodeError("DeepSeek search response must be a JSON object")
        return data
    finally:
        _close_response(resp)


def _parse_finite_score(raw_score: Any) -> float | None:
    if raw_score is None or isinstance(raw_score, bool):
        return None
    try:
        score = float(raw_score)
    except (TypeError, ValueError, OverflowError):
        return None
    return score if math.isfinite(score) else None


def parse_deepseek_results(
    deepseek_search_results: Any,
    web_search_results_dict: dict[str, Any],
) -> None:
    """Normalize DeepSeek Search API results into tldw's shared result shape."""
    try:
        if "results" not in web_search_results_dict:
            web_search_results_dict["results"] = []

        if not isinstance(deepseek_search_results, dict):
            _set_processing_error(
                web_search_results_dict,
                "Error processing DeepSeek results: invalid payload",
            )
            return

        raw_items = deepseek_search_results.get("results")
        if raw_items is None and deepseek_search_results.get("error"):
            _set_processing_error(
                web_search_results_dict,
                "Error processing DeepSeek results: provider error",
            )
            return
        if raw_items is not None and not isinstance(raw_items, list):
            _set_processing_error(
                web_search_results_dict,
                "Error processing DeepSeek results: invalid results payload",
            )
            return

        for item in raw_items or []:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            url = str(item.get("url") or "").strip()
            snippet_text = str(item.get("snippet") or "").strip()
            summary_text = str(item.get("summary") or "").strip()
            full_content = str(item.get("content") or "").strip()

            primary_content = full_content or summary_text or snippet_text
            display_snippet = snippet_text or _truncate_text(summary_text or full_content)
            metadata: dict[str, Any] = {
                "date_published": None,
                "author": None,
                "source": extract_domain(url) if url else None,
                "language": None,
                "relevance_score": _parse_finite_score(item.get("rerank_score")),
                "snippet": display_snippet,
            }
            if summary_text:
                metadata["summary"] = summary_text

            web_search_results_dict["results"].append(
                {
                    "title": title,
                    "url": url,
                    "content": primary_content,
                    "metadata": metadata,
                }
            )

        web_search_results_dict["total_results_found"] = len(web_search_results_dict["results"])
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        _set_processing_error(web_search_results_dict, "Error processing DeepSeek results")
