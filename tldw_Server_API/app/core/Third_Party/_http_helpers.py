from __future__ import annotations

from typing import Any

from tldw_Server_API.app.core.exceptions import JSONDecodeError, ThirdPartyHTTPStatusError
from tldw_Server_API.app.core.http_client import RetryPolicy, SyncResponseLike, fetch


def check_provider_status(response: SyncResponseLike) -> None:
    """Preserve the retry hint before the provider response is closed."""
    if response.status_code >= 400:
        raise ThirdPartyHTTPStatusError(
            response.status_code,
            getattr(response, "reason_phrase", "") or None,
            retry_after=getattr(response, "headers", {}).get("retry-after"),
        )


class ProviderHTTPError(str):
    """A safe error message retaining the retry header for in-process callers."""

    retry_after: str | None

    def __new__(cls, provider: str, error: ThirdPartyHTTPStatusError) -> ProviderHTTPError:
        message = super().__new__(cls, f"{provider} HTTP Error: {error.status_code}")
        message.retry_after = error.retry_after
        return message


def fetch_json_checked(
    *,
    method: str,
    url: str,
    require_json_ct: bool = True,
    max_bytes: int | None = None,
    retry: RetryPolicy | None = None,
    **kwargs: Any,
) -> Any:
    if retry is not None:
        kwargs["retry"] = retry
    response = fetch(method=method, url=url, **kwargs)
    try:
        check_provider_status(response)
        content_type = (response.headers.get("content-type") or "").lower()
        if require_json_ct and "application/json" not in content_type:
            raise JSONDecodeError("Response is not application/json")
        if max_bytes is not None and len(response.content) > max_bytes:
            raise JSONDecodeError("JSON response exceeds configured byte limit")
        return response.json()
    finally:
        response.close()
