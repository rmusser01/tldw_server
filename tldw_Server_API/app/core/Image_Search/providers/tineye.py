"""Direct TinEye search; official OpenAPI contract checked 2026-10-02."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from typing import Any

import httpx

from ..config import resolve_credential
from ..contracts import (
    IMAGE_MIME_TYPES,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    BackendCapabilities,
    BackendConfig,
    BackendSelection,
    ImageSearchError,
    ImageSearchRequest,
    Operation,
    ResolvedImage,
)
from ._common import ProviderRequest, invalid_response, validate_commercial_base, validate_submission


def capabilities() -> BackendCapabilities:
    """The direct byte cap is our conservative integration ceiling, not an upstream maximum."""
    limits = {
        "mime_types": list(IMAGE_MIME_TYPES),
        "max_image_bytes": MAX_IMAGE_BYTES,
        "max_image_pixels": MAX_IMAGE_PIXELS,
    }
    return BackendCapabilities(
        schema_version=1,
        operations=["sources"],
        max_results=25,
        input_limits={"image_url": limits, "image_base64": {**limits, "max_image_bytes": 1000000}},
        options={"sources": {"query": False, "language": False}},
    )


async def search(
    operation: Operation,
    request: ImageSearchRequest,
    selection: BackendSelection,
    image: ResolvedImage,
    submission_url: str | None,
    *,
    client: httpx.AsyncClient,
    config: BackendConfig,
) -> Mapping[str, Any]:
    """Submit original bytes or a resolved URL and preserve match/backlink order."""
    validate_submission(operation, request, selection, image, submission_url, config, capabilities())
    validate_commercial_base(config)
    credential = resolve_credential(config)
    transport = ProviderRequest(client)
    params: dict[str, str | int | None] = {"limit": selection.limit, "backlink_limit": selection.limit}
    kwargs: dict[str, Any] = {"params": params, "headers": {"X-API-KEY": credential}}
    method = "GET"
    if selection.method == "direct":
        method = "POST"
        kwargs["files"] = {"image_upload": ("image", image.data, image.mime_type)}
    else:
        params["image_url"] = submission_url
    try:
        async with asyncio.timeout(60):
            payload = await transport.json(method, config.base_url.rstrip("/") + "/rest/search/", **kwargs)
    except TimeoutError:
        raise ImageSearchError("backend_unavailable", "Provider deadline exceeded") from None
    raw_results = payload.get("results")
    if (
        payload.get("code") != 200
        or not isinstance(raw_results, Mapping)
        or not isinstance(raw_results.get("matches"), list)
    ):
        raise invalid_response()
    matches = raw_results["matches"]
    results: list[dict[str, Any]] = []
    for match in matches:
        if not isinstance(match, Mapping) or not isinstance(match.get("backlinks"), list) or not match["backlinks"]:
            results.append({})
            continue
        score = match.get("score")
        if score is not None and (type(score) not in (int, float) or not 0 <= score <= 100 or not math.isfinite(score)):
            results.append({})
            continue
        for backlink in match["backlinks"]:
            if not isinstance(backlink, Mapping):
                results.append({})
                continue
            entry = {
                "title": match.get("domain"),
                "page_url": backlink.get("backlink"),
                "image_url": backlink.get("url", match.get("image_url")),
                "width": match.get("width"),
                "height": match.get("height"),
                "match_type": "unknown",
                "first_seen_at": backlink.get("crawl_date"),
            }
            if score is not None:
                entry["score"] = {"value": score, "scale": "TinEye match score (0-100)"}
            results.append(entry)
    stats = payload.get("stats", {})
    total = stats.get("total_results") if isinstance(stats, Mapping) else None
    truncated = total is not None and type(total) in (int, float) and total > len(matches)
    return {"results": results, "truncated": truncated}
