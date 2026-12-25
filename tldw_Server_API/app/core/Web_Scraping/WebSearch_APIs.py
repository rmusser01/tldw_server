"""Compatibility exports for web search providers, dispatch, and workflow."""

from __future__ import annotations

import asyncio as asyncio
import json as json
import random as random
import re as re
import time as time
from typing import Any as Any
from typing import TypedDict as TypedDict

from tldw_Server_API.app.core.Chat.Chat_Deps import ChatConfigurationError as ChatConfigurationError
from tldw_Server_API.app.core.Chat.chat_helpers import extract_response_content as extract_response_content
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import (
    normalize_provider as normalize_provider,
)
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import (
    split_system_message as split_system_message,
)
from tldw_Server_API.app.core.LLM_Calls.gateway import perform_chat_api_call as perform_chat_api_call
from tldw_Server_API.app.core.LLM_Calls.provider_results import raise_if_content_filtered as raise_if_content_filtered
from tldw_Server_API.app.core.Utils.Utils import logging as logging
from tldw_Server_API.app.core.Web_Scraping.search.dispatch import (
    _map_searx_safesearch as _map_searx_safesearch,
)
from tldw_Server_API.app.core.Web_Scraping.search.dispatch import (
    parse_yandex_results as parse_yandex_results,
)
from tldw_Server_API.app.core.Web_Scraping.search.dispatch import (
    perform_websearch as perform_websearch,
)
from tldw_Server_API.app.core.Web_Scraping.search.dispatch import (
    process_web_search_results as process_web_search_results,
)
from tldw_Server_API.app.core.Web_Scraping.search.dispatch import (
    search_web_baidu as search_web_baidu,
)
from tldw_Server_API.app.core.Web_Scraping.search.dispatch import (
    search_web_yandex as search_web_yandex,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    _DISCUSSION_PLATFORM_DOMAINS as _DISCUSSION_PLATFORM_DOMAINS,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    FinalAnswerDict as FinalAnswerDict,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    _build_messages as _build_messages,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    _build_result_fallback_content as _build_result_fallback_content,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    _call_adapter_text as _call_adapter_text,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    _get_llm_timeouts as _get_llm_timeouts,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    _get_relevance_jitter_ms as _get_relevance_jitter_ms,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    _get_websearch_circuit_breaker as _get_websearch_circuit_breaker,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    _sanitize_sub_questions as _sanitize_sub_questions,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    _summarize_relevant_results_for_log as _summarize_relevant_results_for_log,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    aggregate_results as aggregate_results,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    analyze as analyze,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    analyze_and_aggregate as analyze_and_aggregate,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    analyze_question as analyze_question,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    chat_api_call as chat_api_call,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    generate_and_search as generate_and_search,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    initialize_web_search_results_dict as initialize_web_search_results_dict,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    review_and_select_results as review_and_select_results,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    scrape_article as scrape_article,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    search_discussions as search_discussions,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    search_result_relevance as search_result_relevance,
)
from tldw_Server_API.app.core.Web_Scraping.search.workflow import (
    summarize as summarize,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.brave import (
    brave_http_get as brave_http_get,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.brave import (
    parse_brave_results as parse_brave_results,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.brave import (
    search_web_brave as search_web_brave,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
    build_deepseek_query as build_deepseek_query,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
    parse_deepseek_results as parse_deepseek_results,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.deepseek import (
    search_web_deepseek as search_web_deepseek,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.duckduckgo import (
    parse_duckduckgo_results as parse_duckduckgo_results,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.duckduckgo import (
    search_web_duckduckgo as search_web_duckduckgo,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.exa import (
    parse_exa_results as parse_exa_results,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.exa import (
    search_web_exa as search_web_exa,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.firecrawl import (
    parse_firecrawl_results as parse_firecrawl_results,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.firecrawl import (
    search_web_firecrawl as search_web_firecrawl,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.fourchan import (
    parse_4chan_results as parse_4chan_results,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.fourchan import (
    search_web_4chan as search_web_4chan,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.google import (
    parse_google_results as parse_google_results,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.google import (
    search_web_google as search_web_google,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.kagi import (
    parse_kagi_results as parse_kagi_results,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.kagi import (
    search_web_kagi as search_web_kagi,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.searx import (
    parse_html_search_results_generic as parse_html_search_results_generic,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.searx import (
    parse_searx_results as parse_searx_results,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.searx import (
    search_web_searx as search_web_searx,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.serper import (
    _as_list_or_empty as _as_list_or_empty,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.serper import (
    _build_serper_query as _build_serper_query,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.serper import (
    _map_serper_date_range as _map_serper_date_range,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.serper import (
    parse_serper_results as parse_serper_results,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.serper import (
    search_web_serper as search_web_serper,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.tavily import (
    parse_tavily_results as parse_tavily_results,
)
from tldw_Server_API.app.core.Web_Scraping.search_providers.tavily import (
    search_web_tavily as search_web_tavily,
)
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _WEBSEARCH_NONCRITICAL_EXCEPTIONS as _WEBSEARCH_NONCRITICAL_EXCEPTIONS,
)
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _enforce_provider_outbound_policy as _enforce_provider_outbound_policy,
)
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _redact_websearch_log_text as _redact_websearch_log_text,
)
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _redact_websearch_log_value as _redact_websearch_log_value,
)
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _set_processing_error as _set_processing_error,
)
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _truncate_text as _truncate_text,
)
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _websearch_browser_headers as _websearch_browser_headers,
)
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    extract_domain as extract_domain,
)
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    get_loaded_config as get_loaded_config,
)
