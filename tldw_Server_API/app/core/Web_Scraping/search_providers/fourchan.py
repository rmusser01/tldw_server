"""4chan catalog and archive search adapter."""

from __future__ import annotations

import os
import re
import time
from html import unescape
from typing import Any

from tldw_Server_API.app.core.Utils.coercion import parse_bool
from tldw_Server_API.app.core.Utils.Utils import logging
from tldw_Server_API.app.core.Web_Scraping.search_support import (
    _WEBSEARCH_NONCRITICAL_EXCEPTIONS,
    _enforce_provider_outbound_policy,
    _provider_outbound_policy_decision,
    _set_processing_error,
    _truncate_text,
    _websearch_browser_headers,
    extract_domain,
    get_loaded_config,
)


def _archive_flag_is_set(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "y"}
    if isinstance(value, (int, float)) and type(value) not in (bool, int, float):
        # Numeric subclasses can define inequality differently from truth testing.
        return bool(value)
    return parse_bool(value, default=False)


# https://github.com/4chan/4chan-API
def _normalize_4chan_boards(value: Any) -> list[str]:
    tokens: list[str] = []
    if isinstance(value, str):
        tokens = [part.strip().lower() for part in re.split(r"[,\s]+", value) if part.strip()]
    elif isinstance(value, list):
        tokens = [str(part).strip().lower() for part in value if str(part).strip()]
    else:
        return []

    board_pattern = re.compile(r"^[a-z0-9]{1,12}$")
    out: list[str] = []
    for token in tokens:
        if board_pattern.match(token) and token not in out:
            out.append(token)
    return out


def _clean_4chan_text(value: Any) -> str:
    if value is None:
        return ""
    text = unescape(str(value))
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</p>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _score_4chan_match(query_terms: list[str], haystack: str, full_query: str) -> float:
    text = haystack.lower()
    score = 0.0
    if not text:
        return score

    if full_query and full_query in text:
        score += 3.0

    for term in query_terms:
        if term in text:
            score += 1.0
            repeats = max(0, text.count(term) - 1)
            score += min(1.0, repeats * 0.2)

    return score


def _append_4chan_candidate(
    *,
    candidates: list[dict[str, Any]],
    board: str,
    thread: dict[str, Any],
    query_terms: list[str],
    query_text: str,
    archived: bool,
) -> None:
    thread_no = thread.get("no")
    if thread_no is None:
        return

    subject = _clean_4chan_text(thread.get("sub"))
    comment = _clean_4chan_text(thread.get("com"))
    semantic = _clean_4chan_text(thread.get("semantic_url"))
    haystack = " ".join(part for part in [subject, semantic, comment] if part)
    score = _score_4chan_match(query_terms, haystack, query_text)
    if query_terms and score <= 0:
        return

    published_epoch = thread.get("time")
    published_date = None
    if isinstance(published_epoch, (int, float)):
        try:
            published_date = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(int(published_epoch)))
        except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
            published_date = None

    thread_url = f"https://boards.4chan.org/{board}/thread/{thread_no}"
    snippet = _truncate_text(comment or semantic or subject)
    title = subject or f"/{board}/ Thread {thread_no}"

    candidates.append(
        {
            "title": title,
            "url": thread_url,
            "content": snippet,
            "publishedDate": published_date,
            "author": _clean_4chan_text(thread.get("name")) or None,
            "source": "4chan",
            "board": board,
            "thread_no": thread_no,
            "replies": thread.get("replies"),
            "images": thread.get("images"),
            "archived": archived,
            "score": round(score, 4),
            "time_epoch": int(published_epoch) if isinstance(published_epoch, (int, float)) else 0,
        }
    )


def _normalize_4chan_thread_no(value: Any) -> str:
    if isinstance(value, bool):
        return ""
    if isinstance(value, (int, float)):
        try:
            return str(int(value))
        except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
            return ""
    text = str(value).strip()
    if not text:
        return ""
    if text.isdigit():
        try:
            return str(int(text))
        except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
            return ""
    return ""


def _4chan_candidate_key(candidate: dict[str, Any]) -> tuple[str, str] | None:
    board = str(candidate.get("board") or "").strip().lower()
    if not board:
        return None
    thread_no = _normalize_4chan_thread_no(candidate.get("thread_no"))
    if not thread_no:
        return None
    return board, thread_no


def _is_4chan_placeholder_title(title: str) -> bool:
    return bool(re.match(r"^/[a-z0-9]{1,12}/\s+thread\s+\d+$", title.strip().lower()))


def _select_4chan_text(preferred: Any, secondary: Any) -> str:
    preferred_text = str(preferred or "").strip()
    secondary_text = str(secondary or "").strip()
    if not preferred_text:
        return secondary_text
    if not secondary_text:
        return preferred_text
    if len(secondary_text) > len(preferred_text):
        return secondary_text
    return preferred_text


def _select_4chan_title(preferred: Any, secondary: Any) -> str:
    preferred_title = str(preferred or "").strip()
    secondary_title = str(secondary or "").strip()
    if not preferred_title:
        return secondary_title
    if not secondary_title:
        return preferred_title
    if _is_4chan_placeholder_title(preferred_title) and not _is_4chan_placeholder_title(secondary_title):
        return secondary_title
    if len(secondary_title) > len(preferred_title):
        return secondary_title
    return preferred_title


def _to_int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            return int(value)
        except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
            return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        return None


def _merge_4chan_numeric(preferred: Any, secondary: Any) -> Any:
    preferred_num = _to_int_or_none(preferred)
    secondary_num = _to_int_or_none(secondary)
    if preferred_num is None:
        return secondary
    if secondary_num is None:
        return preferred
    return max(preferred_num, secondary_num)


def _merge_4chan_candidates(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    existing_archived = _archive_flag_is_set(existing.get("archived"))
    incoming_archived = _archive_flag_is_set(incoming.get("archived"))

    if existing_archived and not incoming_archived:
        preferred = incoming
        secondary = existing
    else:
        preferred = existing
        secondary = incoming

    merged = dict(preferred)
    merged["title"] = _select_4chan_title(preferred.get("title"), secondary.get("title"))
    merged["content"] = _select_4chan_text(preferred.get("content"), secondary.get("content"))

    preferred_score = float(preferred.get("score") or 0.0)
    secondary_score = float(secondary.get("score") or 0.0)
    merged["score"] = round(max(preferred_score, secondary_score), 4)

    preferred_time = int(preferred.get("time_epoch") or 0)
    secondary_time = int(secondary.get("time_epoch") or 0)
    if secondary_time > preferred_time:
        merged["time_epoch"] = secondary_time
        merged["publishedDate"] = secondary.get("publishedDate") or preferred.get("publishedDate")
    else:
        merged["time_epoch"] = preferred_time
        merged["publishedDate"] = preferred.get("publishedDate") or secondary.get("publishedDate")

    merged["author"] = preferred.get("author") or secondary.get("author")
    merged["replies"] = _merge_4chan_numeric(preferred.get("replies"), secondary.get("replies"))
    merged["images"] = _merge_4chan_numeric(preferred.get("images"), secondary.get("images"))

    board = str(preferred.get("board") or secondary.get("board") or "").strip().lower()
    if board:
        merged["board"] = board

    thread_no = _normalize_4chan_thread_no(preferred.get("thread_no") or secondary.get("thread_no"))
    if thread_no:
        try:
            merged["thread_no"] = int(thread_no)
        except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
            merged["thread_no"] = thread_no

    if board and thread_no:
        merged["url"] = f"https://boards.4chan.org/{board}/thread/{thread_no}"

    merged["archived"] = existing_archived and incoming_archived
    return merged


def _dedupe_4chan_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    key_to_index: dict[tuple[str, str], int] = {}

    for candidate in candidates:
        key = _4chan_candidate_key(candidate)
        if key is None:
            deduped.append(candidate)
            continue

        existing_index = key_to_index.get(key)
        if existing_index is None:
            key_to_index[key] = len(deduped)
            deduped.append(candidate)
            continue

        deduped[existing_index] = _merge_4chan_candidates(deduped[existing_index], candidate)

    return deduped


def search_web_4chan(
    search_query: str,
    result_count: int = 10,
    search_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    query_text = str(search_query or "").strip().lower()
    if not query_text:
        raise ValueError("search_query is required")

    cfg = get_loaded_config().get("search_engines", {})
    boards_raw = (
        (search_params or {}).get("boards")
        or cfg.get("4chan_boards")
        or cfg.get("fourchan_boards")
        or os.getenv("FOURCHAN_BOARDS")
        or os.getenv("FOURCHAN_DEFAULT_BOARDS")
        or ["g", "tv", "pol"]
    )
    boards = _normalize_4chan_boards(boards_raw)
    if not boards:
        boards = ["g", "tv", "pol"]

    max_threads_raw = (
        (search_params or {}).get("max_threads_per_board")
        or cfg.get("4chan_max_threads_per_board")
        or cfg.get("fourchan_max_threads_per_board")
        or 250
    )
    try:
        max_threads_per_board = int(max_threads_raw)
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        max_threads_per_board = 250
    max_threads_per_board = max(1, min(max_threads_per_board, 1000))

    try:
        limit = int(result_count)
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        limit = 10
    limit = max(1, min(limit, 50))

    include_archived_raw = (
        (search_params or {}).get("include_archived")
        if isinstance(search_params, dict)
        else None
    )
    if include_archived_raw is None:
        include_archived_raw = (
            cfg.get("4chan_include_archived")
            or cfg.get("fourchan_include_archived")
            or os.getenv("FOURCHAN_INCLUDE_ARCHIVED")
        )
    include_archived = _archive_flag_is_set(include_archived_raw)

    max_archived_raw = (
        (search_params or {}).get("max_archived_threads_per_board")
        if isinstance(search_params, dict)
        else None
    )
    if max_archived_raw is None:
        max_archived_raw = (
            cfg.get("4chan_max_archived_threads_per_board")
            or cfg.get("fourchan_max_archived_threads_per_board")
            or min(max_threads_per_board, 50)
        )
    try:
        max_archived_threads_per_board = int(max_archived_raw)
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        max_archived_threads_per_board = min(max_threads_per_board, 50)
    max_archived_threads_per_board = max(1, min(max_archived_threads_per_board, 500))

    query_terms = [t for t in re.findall(r"[a-z0-9]{2,}", query_text) if t]
    if not query_terms and query_text:
        query_terms = [query_text]

    headers = _websearch_browser_headers(accept_lang="en-US,en;q=0.5")
    from tldw_Server_API.app.core.http_client import fetch_json

    candidates: list[dict[str, Any]] = []
    board_warnings: list[dict[str, str]] = []
    successful_boards: set[str] = set()

    def _record_board_warning(board_name: str, phase: str, exc: Any) -> None:
        message = _truncate_text(str(exc), max_len=240)
        board_warnings.append(
            {
                "board": board_name,
                "phase": phase,
                "message": message,
            }
        )
        logging.warning(f"4chan board '{board_name}' {phase} failed: {message}")

    for board in boards:
        catalog_url = f"https://a.4cdn.org/{board}/catalog.json"

        try:
            _enforce_provider_outbound_policy(
                catalog_url,
                source="websearch_4chan_catalog",
                stage="board_catalog_request",
            )
            catalog_payload = fetch_json(method="GET", url=catalog_url, headers=headers, timeout=15.0)
            pages = catalog_payload if isinstance(catalog_payload, list) else []
            successful_boards.add(board)
            scanned_threads = 0

            for page in pages:
                if scanned_threads >= max_threads_per_board:
                    break
                if not isinstance(page, dict):
                    continue
                threads = page.get("threads", [])
                if not isinstance(threads, list):
                    continue

                for thread in threads:
                    if scanned_threads >= max_threads_per_board:
                        break
                    scanned_threads += 1

                    if not isinstance(thread, dict):
                        continue

                    _append_4chan_candidate(
                        candidates=candidates,
                        board=board,
                        thread=thread,
                        query_terms=query_terms,
                        query_text=query_text,
                        archived=False,
                    )
        except _WEBSEARCH_NONCRITICAL_EXCEPTIONS as exc:
            _record_board_warning(board, "catalog", exc)

        if include_archived:
            archive_url = f"https://a.4cdn.org/{board}/archive.json"
            try:
                _enforce_provider_outbound_policy(
                    archive_url,
                    source="websearch_4chan_archive",
                    stage="board_archive_request",
                )
                archive_payload = fetch_json(method="GET", url=archive_url, headers=headers, timeout=15.0)
                archive_ids = archive_payload if isinstance(archive_payload, list) else []
                successful_boards.add(board)
                archived_thread_ids = list(reversed(archive_ids))[:max_archived_threads_per_board]

                for archived_thread_id in archived_thread_ids:
                    thread_id = str(archived_thread_id).strip()
                    if not thread_id.isdigit():
                        continue

                    thread_api_url = f"https://a.4cdn.org/{board}/thread/{thread_id}.json"
                    try:
                        decision = _provider_outbound_policy_decision(
                            thread_api_url,
                            source="websearch_4chan_thread",
                            stage="thread_request",
                        )
                        if not decision.allowed:
                            continue
                    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
                        continue

                    try:
                        thread_payload = fetch_json(method="GET", url=thread_api_url, headers=headers, timeout=15.0)
                    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
                        continue

                    posts = thread_payload.get("posts", []) if isinstance(thread_payload, dict) else []
                    if not isinstance(posts, list) or not posts:
                        continue

                    op = next((post for post in posts if isinstance(post, dict)), None)
                    if not op:
                        continue
                    op_data = dict(op)
                    op_data.setdefault("no", int(thread_id))
                    op_data.setdefault(
                        "replies",
                        max(0, len([post for post in posts if isinstance(post, dict)]) - 1),
                    )
                    op_data.setdefault(
                        "images",
                        sum(1 for post in posts if isinstance(post, dict) and post.get("tim") is not None),
                    )
                    op_data.setdefault("archived", 1)

                    _append_4chan_candidate(
                        candidates=candidates,
                        board=board,
                        thread=op_data,
                        query_terms=query_terms,
                        query_text=query_text,
                        archived=True,
                    )
            except _WEBSEARCH_NONCRITICAL_EXCEPTIONS as exc:
                _record_board_warning(board, "archive", exc)

    candidates = _dedupe_4chan_candidates(candidates)
    candidates.sort(
        key=lambda item: (
            float(item.get("score") or 0.0),
            int(item.get("time_epoch") or 0),
        ),
        reverse=True,
    )

    result: dict[str, Any] = {
        "results": candidates[:limit],
        "total_results_found": len(candidates),
        "boards": boards,
        "include_archived": include_archived,
        "query": search_query,
    }
    if board_warnings:
        result["warnings"] = board_warnings
    if board_warnings and not successful_boards:
        result["error"] = "4chan search failed for all requested boards."
    return result


def parse_4chan_results(fourchan_search_results, web_search_results_dict):
    try:
        if "results" not in web_search_results_dict:
            web_search_results_dict["results"] = []

        items = fourchan_search_results.get("results", []) if isinstance(fourchan_search_results, dict) else []
        for item in items:
            if not isinstance(item, dict):
                continue

            title = item.get("title", "")
            url = item.get("url", "")
            content = item.get("content") or item.get("snippet") or ""
            published = item.get("publishedDate") or item.get("published") or item.get("date")

            processed = {
                "title": title,
                "url": url,
                "content": content,
                "metadata": {
                    "date_published": published,
                    "author": item.get("author"),
                    "source": item.get("source") or (extract_domain(url) if url else "4chan"),
                    "language": item.get("language"),
                    "relevance_score": item.get("score"),
                    "snippet": content,
                    "board": item.get("board"),
                    "thread_no": item.get("thread_no"),
                    "replies": item.get("replies"),
                    "images": item.get("images"),
                    "archived": bool(item.get("archived", False)),
                },
            }
            web_search_results_dict["results"].append(processed)

        warnings = (
            fourchan_search_results.get("warnings", [])
            if isinstance(fourchan_search_results, dict)
            else []
        )
        if isinstance(warnings, list) and warnings:
            web_search_results_dict["warnings"] = warnings

        web_search_results_dict["total_results_found"] = len(web_search_results_dict["results"])
    except _WEBSEARCH_NONCRITICAL_EXCEPTIONS:
        _set_processing_error(web_search_results_dict, "Error processing 4chan results")
