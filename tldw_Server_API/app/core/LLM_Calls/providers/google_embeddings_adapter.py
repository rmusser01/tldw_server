from __future__ import annotations

import os
import time
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

from loguru import logger

from tldw_Server_API.app.core import config as _config
from tldw_Server_API.app.core import http_client as _http_client
from tldw_Server_API.app.core.LLM_Calls.payload_utils import (
    EMBEDDING_REDIRECT_STATUS_CODES,
    encode_google_model_path,
    encode_provider_model_path,
    resolve_runtime_embedding_base_url,
)
from tldw_Server_API.app.core.testing import is_truthy

from .base import EmbeddingsAdapterUnavailableError, EmbeddingsProvider, EmbeddingsUpstreamError
from .embeddings_http import post_embeddings_json

GOOGLE_EMBEDDING_BATCH_LIMIT = 100


class GoogleEmbeddingsAdapter(EmbeddingsProvider):
    """Use ordered Google batches, capped at 100 inputs per HTTP request.

    Set the adapter request's max_batch_size to a smaller positive limit for
    compatible services. A value of one explicitly selects embedContent only
    and rejects more than 100 inputs before dispatch. Batch failures never
    trigger automatic per-input retries.
    """

    name = "google-embeddings"

    def capabilities(self) -> dict[str, Any]:
        return {
            "dimensions_default": None,
            "max_batch_size": GOOGLE_EMBEDDING_BATCH_LIMIT,
            "default_timeout_seconds": 60,
        }

    def _use_native_http(self) -> bool:
        return is_truthy(os.getenv("LLM_EMBEDDINGS_NATIVE_HTTP_GOOGLE"))

    def _base_url(self) -> str:
        return os.getenv("GOOGLE_GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1").rstrip("/")

    @staticmethod
    def _allow_query_key_fallback(base_url: str, api_key: object) -> bool:
        """Return whether a custom Google-compatible endpoint may retry query auth."""
        if not (isinstance(api_key, str) and api_key.strip()):
            return False
        if not is_truthy(os.getenv("GOOGLE_EMBEDDINGS_QUERY_KEY_FALLBACK", "")):
            return False
        try:
            hostname = (urlsplit(base_url).hostname or "").rstrip(".").casefold()
            return bool(hostname) and hostname != "generativelanguage.googleapis.com"
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _post_embedding(
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        api_key: object,
        allow_query_key_fallback: bool,
        timeout: float,
        deadline: float | None = None,
    ) -> Any:
        """Post once with header auth and optionally retry a custom endpoint on 401/403.

        ``http_client.fetch`` applies the egress policy (and DNS pinning) to the URL; redirects are not followed and
        each post is one attempt, as with the raw client this replaced (TASK-13950.220).
        """
        options = {"timeout": timeout, "allow_redirects": False, "retry": _http_client.RetryPolicy(attempts=1)}
        response = _http_client.fetch(method="POST", url=url, headers=headers, json=payload, **options)
        if allow_query_key_fallback and getattr(response, "status_code", None) in {401, 403}:
            retry_timeout = timeout
            if deadline is not None:
                retry_timeout = deadline - time.monotonic()
                if retry_timeout <= 0:
                    raise TimeoutError("Google embeddings request deadline exceeded")
            response = _http_client.fetch(
                method="POST",
                url=url,
                params={"key": str(api_key)},
                headers={"Content-Type": "application/json"},
                json=payload,
                timeout=retry_timeout,
                allow_redirects=False,
                retry=_http_client.RetryPolicy(attempts=1),
            )
        return response

    @staticmethod
    def _batch_size(request: dict[str, Any]) -> int:
        """A direct caller may lower the limit, including one for single-only models."""
        raw_limit = request.get("max_batch_size")
        limit = GOOGLE_EMBEDDING_BATCH_LIMIT if raw_limit is None else raw_limit
        if type(limit) is not int or limit < 1:
            raise ValueError("max_batch_size must be a positive integer")
        if limit == 1 and isinstance(request["input"], list) and len(request["input"]) > GOOGLE_EMBEDDING_BATCH_LIMIT:
            raise ValueError("Single-only Google embedding request exceeds the input limit")
        return min(limit, GOOGLE_EMBEDDING_BATCH_LIMIT)

    @staticmethod
    def _requests(
        texts: list[str], *, model_resource: str, size: int, single: bool, dimensions: int | None = None
    ) -> Iterator[tuple[str, dict[str, Any], int]]:
        """Build one bounded payload at a time, without replay on provider errors."""
        use_single = single or size == 1
        step = 1 if use_single else size
        for start in range(0, len(texts), step):
            requests = []
            for text in texts[start : start + step]:
                item: dict[str, Any] = {"content": {"parts": [{"text": text}]}}
                if not use_single:
                    item["model"] = model_resource
                if dimensions is not None:
                    item["embedContentConfig"] = {"outputDimensionality": dimensions}
                requests.append(item)
            if use_single:
                yield "embedContent", requests[0], 1
            else:
                yield "batchEmbedContents", {"requests": requests}, len(requests)

    @staticmethod
    def _rows(raw: Any, *, method: str, expected: int, offset: int) -> list[dict[str, Any]] | None:
        """Google returns positional rows. Reject a malformed chunk before appending it."""
        if not isinstance(raw, dict):
            return None
        items = raw.get("embeddings") if method == "batchEmbedContents" else [raw.get("embedding")]
        if not isinstance(items, list) or len(items) != expected:
            return None
        rows = []
        for index, item in enumerate(items, start=offset):
            if not isinstance(item, dict):
                return None
            vector = item.get("values") or item.get("embedding")
            if isinstance(vector, dict):
                vector = vector.get("values")
            if not isinstance(vector, list) or not vector:
                return None
            rows.append({"index": index, "embedding": vector})
        return rows

    def embed(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        inputs = request.get("input")
        model = request.get("model")
        api_key = request.get("api_key")
        if inputs is None or not model:
            raise ValueError("Embeddings: 'input' and 'model' are required")

        credentials_resolved = request.get("credentials_resolved") is True
        dimensions = request.get("dimensions") if credentials_resolved else None
        if dimensions is not None and (type(dimensions) is not int or dimensions <= 0):
            raise ValueError("Embeddings: 'dimensions' must be a positive integer")
        if request.get("_require_native_http") is not True and not self._use_native_http():
            msg = "GoogleEmbeddingsAdapter: native HTTP disabled (set LLM_EMBEDDINGS_NATIVE_HTTP_GOOGLE=1 to enable)"
            logger.debug(msg)
            raise EmbeddingsAdapterUnavailableError(msg)

        base = resolve_runtime_embedding_base_url(request, provider=self.name) or self._base_url()
        try:
            model_path = encode_google_model_path(model)
        except ValueError:
            from tldw_Server_API.app.core.exceptions import ChatBadRequestError

            raise ChatBadRequestError(provider=self.name, message="Invalid provider model identifier.") from None
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["x-goog-api-key"] = str(api_key)
        allow_query_key_fallback = not credentials_resolved and self._allow_query_key_fallback(base, api_key)
        texts = inputs if isinstance(inputs, list) else [inputs]
        size = self._batch_size(request)
        total_timeout = float(timeout or 60.0)
        deadline = time.monotonic() + total_timeout
        rows: list[dict[str, Any]] = []
        try:
            for method, payload, expected in self._requests(
                texts,
                model_resource=f"models/{model.removeprefix('models/')}",
                dimensions=dimensions,
                size=size,
                single=not isinstance(inputs, list) or (len(texts) == 1 and not credentials_resolved),
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Google embeddings request deadline exceeded")
                resp = self._post_embedding(
                    url=f"{base}/models/{model_path}:{method}",
                    headers=headers,
                    payload=payload,
                    api_key=api_key,
                    allow_query_key_fallback=allow_query_key_fallback,
                    timeout=remaining,
                    deadline=deadline,
                )
                if getattr(resp, "status_code", None) in EMBEDDING_REDIRECT_STATUS_CODES:
                    raise RuntimeError("Embedding provider redirected the request")
                if hasattr(resp, "raise_for_status"):
                    resp.raise_for_status()
                chunk = self._rows(resp.json(), method=method, expected=expected, offset=len(rows))
                if chunk is None:
                    if credentials_resolved:
                        # Notes owns the invalid_vectors classification. Never return a partial prefix.
                        return {"data": [], "object": "list", "model": model}
                    raise ValueError("Invalid Google embeddings response format")
                rows.extend(chunk)
            return {"data": rows, "object": "list", "model": model if isinstance(inputs, list) else None}
        except Exception:
            from tldw_Server_API.app.core.exceptions import ChatProviderError

            provider_error = ChatProviderError(provider=self.name, message="Embedding provider request failed.")
        raise provider_error

    async def aembed(self, request: dict[str, Any]) -> dict[str, Any]:
        inputs = request.get("input")
        if inputs is None:
            raise EmbeddingsUpstreamError(400, "Embeddings: 'input' is required")
        texts = inputs if isinstance(inputs, list) else [inputs]
        api_key = request.get("api_key") or _config.settings.get("GOOGLE_API_KEY")
        if not api_key:
            raise EmbeddingsUpstreamError(503, "Google API key not configured")
        raw_model = str(request.get("model") or "models/text-embedding-004").strip().removeprefix("models/")
        try:
            encoded_model = encode_provider_model_path(raw_model)
        except ValueError:
            raise EmbeddingsUpstreamError(400, "Invalid Google embedding model identifier") from None
        try:
            size = self._batch_size(request)
        except ValueError as exc:
            raise EmbeddingsUpstreamError(400, str(exc)) from None
        base = str(request.get("base_url") or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        raw_timeout = request.get("timeout")
        default_timeout = float(self.capabilities().get("default_timeout_seconds", 60.0))
        deadline: float | None = None
        if raw_timeout is None:
            parsed_timeout = default_timeout
        else:
            try:
                parsed_timeout = float(raw_timeout)
            except (TypeError, ValueError):
                parsed_timeout = default_timeout
        if parsed_timeout > 0:
            deadline = time.monotonic() + parsed_timeout
        rows: list[dict[str, Any]] = []
        for method, payload, expected in self._requests(
            texts,
            model_resource=f"models/{raw_model}",
            size=size,
            single=not isinstance(inputs, list),
        ):
            chunk_request = request
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise EmbeddingsUpstreamError(504, "Google embeddings request deadline exceeded")
                chunk_request = {**request, "timeout": remaining}
            data = await post_embeddings_json(
                chunk_request,
                url=f"{base}/models/{encoded_model}:{method}",
                headers={"Content-Type": "application/json", "x-goog-api-key": str(api_key)},
                payload=payload,
                error_message="Google embeddings error",
            )
            chunk = self._rows(data, method=method, expected=expected, offset=len(rows))
            if chunk is None:
                raise EmbeddingsUpstreamError(502, "Invalid Google embeddings response format")
            rows.extend(chunk)
        return {"data": rows, "object": "list", "model": request.get("model")}
