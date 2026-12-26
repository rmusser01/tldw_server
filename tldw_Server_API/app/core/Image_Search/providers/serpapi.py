"""SerpApi Lens and Bing contracts pinned to official documentation on 2026-10-02."""

from __future__ import annotations

import asyncio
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

LENS_SECTIONS = {"sources": "exact_matches", "similar": "visual_matches"}
BING_SECTIONS = {"sources": "pages_with_this_image", "similar": "related_content", "identify": "looks_like"}


def capabilities(provider: str) -> BackendCapabilities:
    """Publish documented inputs/options; no Lens identification or Bing byte upload."""
    lens = provider == "serpapi_google_lens"
    if not lens and provider != "serpapi_bing_visual":
        raise ImageSearchError("unsupported_capability", "Unsupported SerpApi provider")
    limits = {
        "mime_types": list(IMAGE_MIME_TYPES),
        "max_image_bytes": MAX_IMAGE_BYTES,
        "max_image_pixels": MAX_IMAGE_PIXELS,
    }
    inputs = {"image_url": limits} if lens else {"image_url": {**limits, "max_width": 4000, "max_height": 4000}}
    if lens:
        inputs["image_base64"] = {**limits, "max_image_bytes": 500000}
    operations = list(LENS_SECTIONS if lens else BING_SECTIONS)
    return BackendCapabilities(
        schema_version=1,
        operations=operations,
        max_results=25,
        input_limits=inputs,
        options={op: {"query": lens and op == "similar", "language": True} for op in operations},
    )


def _match(raw: Any, *, lens: bool, operation: Operation) -> dict[str, Any]:
    """Translate allowlisted provider fields without promoting dates to first-seen."""
    if not isinstance(raw, Mapping):
        return {}
    exact = lens and operation == "sources"
    fields = {
        "title": "title",
        "page_url": "link" if lens else "source",
        "thumbnail_url": "thumbnail",
        "image_url": "image" if lens else "original",
        "width": "actual_image_width" if exact else ("image_width" if lens else "width"),
        "height": "actual_image_height" if exact else ("image_height" if lens else "height"),
    }
    result = {key: raw[source] for key, source in fields.items() if source in raw}
    if operation == "sources":
        result.update(
            match_type="exact" if lens else "unknown",
            provider_match_type=LENS_SECTIONS[operation] if lens else BING_SECTIONS[operation],
        )
    elif lens and ("price" in raw or "in_stock" in raw or "out_of_stock" in raw):
        price = raw.get("price")
        product = {"name": raw.get("title")}
        if isinstance(price, Mapping):
            product.update(price=price.get("value"), currency=price.get("currency"))
        elif price is not None:
            product["price"] = price
        if raw.get("in_stock") is True:
            product["availability"] = "in stock"
        elif raw.get("out_of_stock") is True or raw.get("in_stock") is False:
            product["availability"] = "out of stock"
        result["product"] = product
    return result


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
    """Run at most one search, with optional Lens preparation under the same deadline."""
    validate_submission(operation, request, selection, image, submission_url, config, capabilities(config.provider))
    validate_commercial_base(config)
    credential = resolve_credential(config)
    transport = ProviderRequest(client)
    lens = config.provider == "serpapi_google_lens"
    params: dict[str, str | int | None] = {"api_key": credential, "engine": "google_lens" if lens else "bing_reverse_image"}
    if lens:
        params["type"] = LENS_SECTIONS[operation]
    else:
        params["count"] = selection.limit
    if request.language is not None:
        params["hl" if lens else "mkt"] = request.language
    if request.query is not None:
        params["q"] = request.query
    try:
        async with asyncio.timeout(60):
            if selection.method == "direct":
                upload = await transport.json(
                    "POST",
                    config.base_url.rstrip("/") + "/image",
                    data={"api_key": credential},
                    files={"image": ("image", image.data, image.mime_type)},
                )
                image_id = upload.get("image_id")
                if "error" in upload or not isinstance(image_id, str) or not image_id or len(image_id) > 2048:
                    raise invalid_response()
                params["image_id"] = image_id
            else:
                params["url" if lens else "image_url"] = submission_url
            payload = await transport.json("GET", config.base_url.rstrip("/") + "/search", params=params)
    except TimeoutError:
        raise ImageSearchError("backend_unavailable", "Provider deadline exceeded") from None
    metadata = payload.get("search_metadata", {})
    if "error" in payload or not isinstance(metadata, Mapping) or metadata.get("status", "Success") != "Success":
        raise invalid_response()
    section = (LENS_SECTIONS if lens else BING_SECTIONS)[operation]
    pagination = payload.get("serpapi_pagination")
    next_page = pagination.get("next") if isinstance(pagination, Mapping) else None
    truncated = isinstance(next_page, str) and bool(next_page.strip())
    if operation == "identify":
        raw = payload.get(section)
        if raw is None and section not in payload:
            if not any(key in payload for key in ("related_content", "pages_with_this_image", "search_metadata")):
                raise invalid_response()
            return {
                "results": [],
                "truncated": truncated,
                "warnings": [
                    {
                        "code": "insufficient_identification_evidence",
                        "message": "Provider returned no sufficient identification evidence",
                    }
                ],
            }
        if not isinstance(raw, Mapping):
            raise invalid_response()
        candidate: dict[str, Any] = {"name": raw.get("title"), "entity_type": "unknown", "evidence": []}
        reference = raw.get("source", raw.get("link"))
        if reference is not None:
            candidate["evidence"] = [{"title": raw.get("title"), "page_url": reference}]
        return {"results": [candidate], "truncated": truncated}
    entries = payload.get(section)
    if entries is None and section not in payload and metadata.get("status") == "Success":
        entries = []
    if not isinstance(entries, list):
        raise invalid_response()
    return {"results": [_match(raw, lens=lens, operation=operation) for raw in entries], "truncated": truncated}
