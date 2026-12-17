"""Strict configured HTTP v1 contracts and client-owned capability snapshots."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import math
import time
import uuid
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import Field, ValidationError, model_validator

from tldw_Server_API.app.core.Security.egress import ConfiguredEndpointScope

from ..config import resolve_credential
from ..contracts import (
    BackendCapabilities,
    BackendConfig,
    BackendSelection,
    IdentificationResult,
    ImageSearchError,
    ImageSearchRequest,
    ImageSearchResult,
    Operation,
    ResolvedImage,
    SimilarResult,
    SourceResult,
    StrictModel,
    Warning,
)
from ._common import ProviderRequest, invalid_response, validate_provider_client, validate_submission


class _Request(ImageSearchRequest):
    """Only public wire fields are constructed; upload IDs never cross the boundary."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    request_id: Annotated[str, Field(min_length=32, max_length=32)]


class _Success(StrictModel):
    """The upstream owns result data, never local provider or collection identity."""

    ok: Literal[True]
    schema_version: Annotated[int, Field(ge=1, le=1)]
    results: Annotated[list[Any], Field(max_length=25)]
    truncated: bool
    warnings: Annotated[list[Warning], Field(max_length=20)]

    @model_validator(mode="before")
    @classmethod
    def literal_success(cls, raw: Any) -> Any:
        if isinstance(raw, Mapping) and raw.get("ok") is not True:
            raise ValueError("Literal success required")
        return raw


class _Failure(StrictModel):
    """A bounded upstream error whose text is never a local error message."""

    schema_version: Annotated[int, Field(ge=1, le=1)]
    ok: Literal[False]
    reason_code: Annotated[str, Field(min_length=1, max_length=64)]
    message: Annotated[str, Field(min_length=1, max_length=2000)]

    @model_validator(mode="before")
    @classmethod
    def literal_failure(cls, raw: Any) -> Any:
        if isinstance(raw, Mapping) and raw.get("ok") is not False:
            raise ValueError("Literal failure required")
        return raw


@dataclass
class _Snapshot:
    """Cache immutable facts only, with identity and monotonic expiry."""

    config_ref: weakref.ReferenceType[BackendConfig]
    identity: tuple[str, str | None, bytes]
    fetched_at: float
    facts: BackendCapabilities


def validate_capabilities(payload: Mapping[str, Any]) -> BackendCapabilities:
    """Validate v1 facts without accepting policy, credentials or collection data."""
    facts: BackendCapabilities = BackendCapabilities.model_validate(payload)
    return facts


def _identity(config: BackendConfig) -> tuple[tuple[str, str | None, bytes], dict[str, str]]:
    """Invalidate on resolved secret rotation without retaining raw secret material."""
    base = urlsplit(config.base_url)
    if (
        config.provider != "custom_http"
        or base.query
        or base.fragment
        or (base.scheme != "https" and not config.self_hosted)
    ):
        raise ImageSearchError("backend_unavailable", "Backend requires a fixed configured endpoint")
    credential = resolve_credential(config) if config.credential_ref is not None else ""
    return (config.base_url, config.credential_ref, hashlib.sha256(credential.encode("ascii")).digest()), (
        {"Authorization": "Bearer " + credential} if credential else {}
    )


def _clock(now: float) -> bool:
    """Reject booleans, nonfinite clocks and invalid monotonic values."""
    if type(now) not in (int, float) or now < 0:
        return False
    try:
        return math.isfinite(now)
    except OverflowError:
        return False


def _cache(client: httpx.AsyncClient) -> dict[int, _Snapshot]:
    """Use the application's supplied client lifetime, never a process global."""
    cache = getattr(client, "_image_search_capabilities", None)
    if cache is None:
        cache = {}
        client._image_search_capabilities = cache
    return cache


def get_cached_capabilities(
    *, client: httpx.AsyncClient, config: BackendConfig, now: float
) -> BackendCapabilities | None:
    """Read a usable copy without I/O; policy and user grants are never cached."""
    cache = _cache(client)
    entry = cache.get(id(config))
    try:
        validate_provider_client(client)
        identity, _ = _identity(config)
    except ImageSearchError:
        cache.pop(id(config), None)
        return None
    if (
        entry is None
        or entry.config_ref() is not config
        or not _clock(now)
        or entry.identity != identity
        or not entry.fetched_at <= now < entry.fetched_at + 300
    ):
        cache.pop(id(config), None)
        return None
    snapshot: BackendCapabilities = entry.facts.model_copy(deep=True)
    return snapshot


async def get_capabilities(*, client: httpx.AsyncClient, config: BackendConfig, now: float) -> BackendCapabilities:
    """Refresh at startup/expiry under the caller's lifetime and shared HTTP bounds."""
    cached = get_cached_capabilities(client=client, config=config, now=now)
    if cached is not None:
        return cached
    if not _clock(now):
        raise ImageSearchError("backend_unavailable", "Backend capability clock is invalid")
    identity, headers = _identity(config)
    scope = ConfiguredEndpointScope.from_url(config.base_url) if config.self_hosted else None
    try:
        async with asyncio.timeout(60):
            transport = ProviderRequest(client)
            payload = await transport.json(
                "GET", config.base_url.rstrip("/") + "/v1/capabilities", headers=headers, configured_endpoint=scope
            )
        facts = validate_capabilities(payload)
    except (ValidationError, TimeoutError):
        raise ImageSearchError("backend_unavailable", "Backend capabilities are unavailable") from None
    _cache(client)[id(config)] = _Snapshot(weakref.ref(config), identity, now, facts.model_copy(deep=True))
    return facts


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
    """Submit a selected input using cached facts and revalidate typed v1 results."""
    facts = get_cached_capabilities(client=client, config=config, now=time.monotonic())
    if facts is None:
        raise ImageSearchError("backend_unavailable", "Backend capabilities are unavailable")
    validate_submission(operation, request, selection, image, submission_url, config, facts)
    if selection.limit > min(25, config.max_results, facts.max_results):
        raise ImageSearchError("unsupported_option", "Requested result limit exceeds backend maximum")
    _, headers = _identity(config)
    body: dict[str, Any] = {"schema_version": 1, "request_id": uuid.uuid4().hex, "limit": selection.limit}
    for option in ("query", "language"):
        if getattr(request, option) is not None:
            body[option] = getattr(request, option)
    if selection.method == "direct":
        body.update(image_base64=base64.b64encode(image.data).decode("ascii"), mime_type=image.mime_type)
    else:
        body["image_url"] = submission_url
    body = _Request.model_validate(body).model_dump(exclude_none=True)
    scope = ConfiguredEndpointScope.from_url(config.base_url) if config.self_hosted else None
    status = 200

    def check_status(value: int) -> None:
        nonlocal status
        status = value
        if value != 200 and not 400 <= value <= 599:
            raise ImageSearchError("backend_unavailable", "Provider returned an unsuccessful status")

    try:
        async with asyncio.timeout(60):
            transport = ProviderRequest(client)
            payload = await transport.json(
                "POST",
                config.base_url.rstrip("/") + "/v1/" + operation,
                json=body,
                headers=headers,
                configured_endpoint=scope,
                status_handler=check_status,
            )
        if status != 200:
            failure = _Failure.model_validate(payload)
            safe_messages = {
                "unsupported_image": "Backend does not support this image",
                "image_limit_exceeded": "Backend image limit exceeded",
                "unsupported_option": "Backend does not support the requested option",
                "unsupported_capability": "Backend does not support this operation",
                "backend_unavailable": "Backend is unavailable",
                "rate_limited": "Provider rate limit exceeded",
            }
            if failure.reason_code not in safe_messages:
                raise invalid_response()
            reason = "rate_limited" if status == 429 else failure.reason_code
            raise ImageSearchError(reason, safe_messages[reason], retry_after_seconds=transport.retry_after_seconds)
        parsed = _Success.model_validate(payload)
        model = {"sources": SourceResult, "similar": SimilarResult, "identify": IdentificationResult}[operation]
        entries = [model.model_validate(entry) for entry in parsed.results]
        trusted = ImageSearchResult(
            operation=operation,
            backend=selection.backend_id,
            provider=config.provider,
            collection_scope=config.collection_scope,
            result_count=len(entries),
            truncated=parsed.truncated,
            results=entries,
            warnings=parsed.warnings,
        )
    except ValidationError:
        raise invalid_response() from None
    except TimeoutError:
        raise ImageSearchError("backend_unavailable", "Provider deadline exceeded") from None
    return {
        "ok": True,
        "schema_version": 1,
        "results": [entry.model_dump(exclude_none=True) for entry in trusted.results],
        "truncated": trusted.truncated,
        "warnings": [item.model_dump() for item in trusted.warnings],
    }
