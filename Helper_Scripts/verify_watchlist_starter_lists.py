#!/usr/bin/env python3
"""Opt-in maintainer CLI to verify Watchlists starter list RSS feeds live."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tldw_Server_API.app.core.Watchlists.fetchers import fetch_rss_feed
from tldw_Server_API.app.core.Watchlists.starter_lists import (
    STARTER_LISTS_ENV_VAR,
    StarterListFeed,
    StarterListsCatalog,
    StarterListsUnavailableError,
    clear_starter_lists_cache,
    load_starter_lists_catalog,
)


def _load_catalog_from_args(catalog_file: str | None) -> StarterListsCatalog:
    if not catalog_file:
        return load_starter_lists_catalog(force_reload=True)

    previous_env = os.environ.get(STARTER_LISTS_ENV_VAR)
    os.environ[STARTER_LISTS_ENV_VAR] = str(catalog_file)
    clear_starter_lists_cache()
    try:
        return load_starter_lists_catalog(force_reload=True)
    finally:
        if previous_env is None:
            os.environ.pop(STARTER_LISTS_ENV_VAR, None)
        else:
            os.environ[STARTER_LISTS_ENV_VAR] = previous_env
        clear_starter_lists_cache()


async def _verify_single_feed(
    pack_id: str,
    feed: StarterListFeed,
    *,
    semaphore: asyncio.Semaphore,
    timeout: float,
) -> dict[str, Any]:
    async with semaphore:
        status = 0
        item_count = 0
        feed_title: str | None = None
        error: str | None = None
        try:
            result = await asyncio.wait_for(
                fetch_rss_feed(feed.url, timeout=timeout, tenant_id="default"),
                timeout=timeout,
            )
            status = int(result.get("status") or 0)
            items = result.get("items") or []
            item_count = len(items) if isinstance(items, list) else 0
            raw_title = result.get("feed_title")
            feed_title = str(raw_title).strip() if raw_title else None
            raw_error = result.get("error")
            if raw_error:
                error = str(raw_error)
            elif status != 200:
                error = f"HTTP {status}"
            elif item_count <= 0:
                error = "0 items parsed"
        except (asyncio.TimeoutError, TimeoutError):
            status = 504
            error = f"Timed out after {timeout:.1f}s"
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            status = 500
            error = f"{type(exc).__name__}: {exc}"

        return {
            "pack_id": pack_id,
            "feed_name": feed.name,
            "url": feed.url,
            "status": status,
            "item_count": item_count,
            "feed_title": feed_title,
            "error": error,
        }


async def _verify_feeds_async(
    targets: list[tuple[str, StarterListFeed]],
    *,
    concurrency: int,
    timeout: float,
) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(concurrency)
    tasks = [
        _verify_single_feed(pack_id, feed, semaphore=semaphore, timeout=timeout)
        for pack_id, feed in targets
    ]
    return list(await asyncio.gather(*tasks))


def _is_row_ok(row: dict[str, Any]) -> bool:
    return row.get("status") == 200 and int(row.get("item_count") or 0) > 0


def _format_human_table(rows: list[dict[str, Any]]) -> str:
    headers = ("pack_id", "feed_name", "status", "item_count", "feed_title", "url", "error")
    string_rows = [
        (
            str(r["pack_id"]),
            str(r["feed_name"]),
            str(r["status"]),
            str(r["item_count"]),
            str(r["feed_title"] or "-"),
            str(r["url"]),
            str(r["error"] or "-"),
        )
        for r in rows
    ]
    widths = [len(h) for h in headers]
    for sr in string_rows:
        for idx, cell in enumerate(sr):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_line(cols: tuple[str, ...]) -> str:
        return " | ".join(col.ljust(widths[idx]) for idx, col in enumerate(cols))

    lines = [
        _fmt_line(headers),
        "-+-".join("-" * w for w in widths),
        *(_fmt_line(sr) for sr in string_rows),
    ]
    passed = sum(1 for r in rows if _is_row_ok(r))
    failed = len(rows) - passed
    lines.append("")
    lines.append(f"Summary: total={len(rows)} passed={passed} failed={failed}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify Watchlists starter list RSS feeds using Watchlists' fetch_rss_feed parser."
    )
    parser.add_argument(
        "--file",
        default=None,
        help="Optional path to a starter lists YAML file (defaults to configured or shipped catalog).",
    )
    parser.add_argument(
        "--pack",
        action="append",
        dest="packs",
        default=None,
        help="Verify only the specified pack ID (repeatable).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=6,
        help="Maximum concurrent RSS fetches (default: 6).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Per-feed fetch timeout in seconds (default: 15.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Output structured JSON report instead of a human-readable table.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.concurrency < 1:
        print("Error: --concurrency must be >= 1", file=sys.stderr)
        return 2
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        print("Error: --timeout must be > 0", file=sys.stderr)
        return 2

    try:
        catalog = _load_catalog_from_args(args.file)
    except StarterListsUnavailableError as exc:
        print(f"Error: unable to load starter lists catalog ({exc})", file=sys.stderr)
        return 2

    selected_packs = catalog.packs
    if args.packs:
        requested = set(args.packs)
        available = {p.id for p in catalog.packs}
        missing = sorted(requested - available)
        if missing:
            print(f"Error: unknown pack id(s): {', '.join(missing)}", file=sys.stderr)
            return 2
        selected_packs = [p for p in catalog.packs if p.id in requested]

    targets: list[tuple[str, StarterListFeed]] = [
        (pack.id, feed) for pack in selected_packs for feed in pack.feeds
    ]
    rows = asyncio.run(
        _verify_feeds_async(targets, concurrency=args.concurrency, timeout=args.timeout)
    )
    passed = sum(1 for row in rows if _is_row_ok(row))
    failed = len(rows) - passed

    if args.json_output:
        payload = {
            "total": len(rows),
            "passed": passed,
            "failed": failed,
            "results": rows,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(_format_human_table(rows))

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
