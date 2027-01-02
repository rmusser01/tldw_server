from __future__ import annotations

from typing import Any

from loguru import logger

from tldw_Server_API.app.core import http_client as _http_client
from tldw_Server_API.app.core.LLM_Calls.payload_utils import (
    EMBEDDING_REDIRECT_STATUS_CODES,
    encode_huggingface_model_path,
    resolve_runtime_embedding_base_url,
)
from tldw_Server_API.app.core.testing import is_truthy

from .base import EmbeddingsAdapterUnavailableError, EmbeddingsProvider, EmbeddingsUpstreamError
from .embeddings_http import post_embeddings_json
from .engine_embeddings_adapters import EngineEmbeddingsMixin


class HuggingFaceEmbeddingsAdapter(EngineEmbeddingsMixin, EmbeddingsProvider):
    name = "huggingface-embeddings"

    def capabilities(self) -> dict[str, Any]:
        return {
            "dimensions_default": None,
            "max_batch_size": 128,
            "default_timeout_seconds": 60,
        }

    def _use_native_http(self) -> bool:
        import os
        v = os.getenv("LLM_EMBEDDINGS_NATIVE_HTTP_HUGGINGFACE")
        # Off by default; opt-in in CI/tests
        return is_truthy(v)

    def _base_url(self) -> str:
        import os
        return os.getenv("HUGGINGFACE_INFERENCE_BASE_URL", "https://api-inference.huggingface.co/models").rstrip("/")

    def _headers(self, api_key: str | None) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if api_key:
            h["Authorization"] = f"Bearer {api_key}"
        return h

    def _normalize(self, raw: list[Any] | dict[str, Any], *, multi: bool) -> dict[str, Any]:
        # HF returns list[list[float]] or sometimes dict containing embeddings
        if isinstance(raw, dict) and "data" in raw:
            return raw  # already normalized by caller
        if not multi:
            vec: list[float] = []
            if isinstance(raw, list):
                # Some models return [[...]] for single input
                vec = raw[0] if raw and isinstance(raw[0], list) else raw  # type: ignore[assignment]
            elif isinstance(raw, dict) and "embeddings" in raw:
                vec = raw.get("embeddings") or []
            return {"data": [{"index": 0, "embedding": vec}], "object": "list", "model": None}
        # multi
        data: list[dict[str, Any]] = []
        if isinstance(raw, list):
            # Could be [vec1, vec2, ...] or [[...],[...]]
            arr = raw
            if arr and isinstance(arr[0], list) and arr and not any(isinstance(x, dict) for x in arr):
                # already list of vectors
                for i, vec in enumerate(arr):
                    data.append({"index": i, "embedding": vec})
            else:
                for i, vec in enumerate(arr):
                    data.append({"index": i, "embedding": vec})
        elif isinstance(raw, dict) and "embeddings" in raw:
            embs = raw.get("embeddings") or []
            for i, vec in enumerate(embs):
                data.append({"index": i, "embedding": vec})
        return {"data": data, "object": "list", "model": None}

    def embed(self, request: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        inputs = request.get("input")
        model = request.get("model")
        api_key = request.get("api_key")
        if inputs is None or not model:
            raise ValueError("Embeddings: 'input' and 'model' are required")

        if request.get("credentials_resolved") is True and not (
            isinstance(api_key, str) and api_key.strip()
        ):
            raw_base_url = request.get("base_url")
            if not (isinstance(raw_base_url, str) and raw_base_url.strip()):
                raise EmbeddingsAdapterUnavailableError(
                    "Resolved keyless Hugging Face embeddings require local fallback."
                )

            from tldw_Server_API.app.core.exceptions import ChatConfigurationError

            raise ChatConfigurationError(
                provider=self.name,
                message="Hugging Face embedding credentials are not configured.",
            )

        # Native HTTP path via centralized client (mock-friendly)
        if request.get("_require_native_http") is True or self._use_native_http():
            base_url = resolve_runtime_embedding_base_url(request, provider=self.name)
            try:
                model_path = encode_huggingface_model_path(model)
            except ValueError:
                from tldw_Server_API.app.core.exceptions import ChatBadRequestError

                raise ChatBadRequestError(
                    provider=self.name,
                    message="Invalid provider model identifier.",
                ) from None
            url = f"{base_url or self._base_url()}/{model_path}"
            headers = self._headers(api_key)
            payload: dict[str, Any]
            if isinstance(inputs, list):
                payload = {"inputs": inputs, "options": {"wait_for_model": True}}
                multi = True
            else:
                payload = {"inputs": inputs, "options": {"wait_for_model": True}}
                multi = False
            provider_error: Exception | None = None
            try:
                # fetch applies the egress policy; one attempt, no redirects, as with the raw client (TASK-13950.220).
                resp = _http_client.fetch(
                    method="POST",
                    url=url,
                    headers=headers,
                    json=payload,
                    timeout=timeout or 60.0,
                    allow_redirects=False,
                    retry=_http_client.RetryPolicy(attempts=1),
                )
                if getattr(resp, "status_code", None) in EMBEDDING_REDIRECT_STATUS_CODES:
                    raise RuntimeError("Embedding provider redirected the request")
                if hasattr(resp, "raise_for_status"):
                    resp.raise_for_status()
                data = resp.json()
                return self._normalize(data, multi=multi)
            except Exception:  # noqa: BLE001 - sanitize arbitrary provider transport failures
                from tldw_Server_API.app.core.exceptions import ChatProviderError

                provider_error = ChatProviderError(
                    provider=self.name,
                    message="Embedding provider request failed.",
                )
            if provider_error is not None:
                raise provider_error

        # Fallback: do not attempt legacy path; endpoint will fall back
        msg = (
            "HuggingFaceEmbeddingsAdapter: native HTTP disabled "
            "(set LLM_EMBEDDINGS_NATIVE_HTTP_HUGGINGFACE=1 to enable)"
        )
        logger.debug(msg)
        raise EmbeddingsAdapterUnavailableError(msg)

    async def aembed(self, request: dict[str, Any]) -> dict[str, Any]:
        texts = request["input"]
        base_url = request.get("base_url")
        if not base_url:
            return await EngineEmbeddingsMixin.aembed(self, request)
        api_key = request.get("api_key")
        if not isinstance(api_key, str) or not api_key.strip():
            raise EmbeddingsUpstreamError(503, "Hugging Face API key not configured")
        raw_model = str(request.get("model") or "").strip()
        try:
            encoded_model = encode_huggingface_model_path(raw_model)
        except ValueError:
            raise EmbeddingsUpstreamError(400, "Invalid Hugging Face embedding model identifier") from None
        data = await post_embeddings_json(
            request,
            url=f"{str(base_url).rstrip('/')}/{encoded_model}",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            payload={"inputs": texts, "options": {"wait_for_model": True}},
            error_message="Hugging Face embeddings error",
        )
        if isinstance(data, dict):
            if isinstance(data.get("data"), list):
                data = [item.get("embedding") if isinstance(item, dict) else None for item in data["data"]]
            else:
                data = data.get("embeddings")
        if len(texts) == 1 and isinstance(data, list) and data and not isinstance(data[0], list):
            data = [data]
        if (
            not isinstance(data, list)
            or len(data) != len(texts)
            or any(not isinstance(vector, list) or not vector for vector in data)
        ):
            raise EmbeddingsUpstreamError(502, "Invalid Hugging Face embeddings response format", malformed=True)
        return {
            "data": [{"index": i, "embedding": vec} for i, vec in enumerate(data)],
            "object": "list",
            "model": request.get("model"),
        }
