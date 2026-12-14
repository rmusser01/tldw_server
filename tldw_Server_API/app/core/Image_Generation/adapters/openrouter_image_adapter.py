"""OpenRouter image-generation backend adapter."""

from __future__ import annotations

import os
from typing import Any

from tldw_Server_API.app.core.http_client import fetch_json
from tldw_Server_API.app.core.Image_Generation.adapters.base import ImageGenRequest, ImageGenResult
from tldw_Server_API.app.core.Image_Generation.adapters.image_format_utils import (
    content_type_for_format,
    fetch_image_bytes,
    validate_and_convert_image_output,
)
from tldw_Server_API.app.core.Image_Generation.adapters.response_images import extract_image_content
from tldw_Server_API.app.core.Image_Generation.config import (
    DEFAULT_OPENROUTER_IMAGE_BASE_URL,
    DEFAULT_OPENROUTER_IMAGE_TIMEOUT_SECONDS,
    get_image_generation_config,
    resolve_image_generation_model,
)
from tldw_Server_API.app.core.Image_Generation.exceptions import ImageBackendUnavailableError, ImageGenerationError


class OpenRouterImageAdapter:
    name = "openrouter"
    supported_formats = {"png", "jpg", "webp"}

    def __init__(self) -> None:
        self._config = get_image_generation_config()

    def generate(self, request: ImageGenRequest) -> ImageGenResult:
        output_format = request.format.lower()
        if output_format not in self.supported_formats:
            raise ImageGenerationError(f"unsupported output format: {output_format}")

        api_key = self._resolve_api_key()
        base_url = self._resolve_base_url()
        url = self._chat_completions_url(base_url)
        payload = self._build_payload(request, output_format)

        try:
            data = fetch_json(
                max_response_bytes=self._config.acquisition_max_bytes,
                method="POST",
                url=url,
                headers=self._headers(api_key),
                json=payload,
                timeout=self._config.openrouter_image_timeout_seconds or DEFAULT_OPENROUTER_IMAGE_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            raise ImageGenerationError(f"OpenRouter request failed: {exc}") from exc

        content, content_type = self._extract_image_content(data)
        content, content_type = validate_and_convert_image_output(
            content,
            content_type,
            output_format,
            max_pixels=self._config.max_pixels,
            max_bytes=self._config.acquisition_max_bytes,
        )
        return ImageGenResult(content=content, content_type=content_type, bytes_len=len(content))

    def _resolve_api_key(self) -> str:
        api_key = (self._config.openrouter_image_api_key or "").strip()
        if not api_key:
            api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
        if not api_key:
            raise ImageBackendUnavailableError("openrouter image api key is not configured")
        return api_key

    def _resolve_base_url(self) -> str:
        raw = (
            os.getenv("OPENROUTER_BASE_URL")
            or self._config.openrouter_image_base_url
            or DEFAULT_OPENROUTER_IMAGE_BASE_URL
        )
        cleaned = str(raw).strip()
        if not cleaned:
            raise ImageBackendUnavailableError("openrouter image base URL is not configured")
        if not cleaned.startswith("http://") and not cleaned.startswith("https://"):
            cleaned = f"https://{cleaned}"
        return cleaned.rstrip("/")

    @staticmethod
    def _chat_completions_url(base_url: str) -> str:
        lower = base_url.lower()
        if lower.endswith("/v1"):
            return f"{base_url}/chat/completions"
        if lower.endswith("/chat/completions"):
            return base_url
        return f"{base_url}/v1/chat/completions"

    def _headers(self, api_key: str) -> dict[str, str]:
        site_url = os.getenv("OPENROUTER_SITE_URL") or "https://openrouter.ai"
        site_name = os.getenv("OPENROUTER_SITE_NAME") or "TLDW-API"
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": site_url,
            "X-Title": site_name,
        }

    def _build_payload(self, request: ImageGenRequest, output_format: str) -> dict[str, Any]:
        prompt = request.prompt.strip()
        if request.negative_prompt:
            prompt = f"{prompt}\n\nNegative prompt: {request.negative_prompt.strip()}"
        payload: dict[str, Any] = {
            "model": resolve_image_generation_model(self.name, request.model, self._config),
            "messages": [{"role": "user", "content": prompt}],
            "modalities": ["image", "text"],
            "stream": False,
            "image_format": {"type": content_type_for_format(output_format)},
        }
        if request.width and request.height:
            payload["size"] = f"{request.width}x{request.height}"
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.steps is not None:
            payload["steps"] = request.steps
        if request.cfg_scale is not None:
            payload["guidance_scale"] = request.cfg_scale
        if request.sampler:
            payload["sampler"] = request.sampler

        extra_params = request.extra_params or {}
        if isinstance(extra_params, dict):
            for key, value in extra_params.items():
                if key in {"messages", "prompt", "negative_prompt"}:
                    continue
                payload[key] = value
        return payload

    def _extract_image_content(self, data: Any) -> tuple[bytes, str]:
        return extract_image_content(
            data,
            provider="OpenRouter",
            containers=("images", "data", "choices", "message", "content", "output", "result"),
            fetch_url=self._fetch_image_url,
            max_bytes=self._config.acquisition_max_bytes,
        )

    def _fetch_image_url(self, raw: str) -> tuple[bytes, str]:
        return fetch_image_bytes(
            raw,
            timeout=self._config.openrouter_image_timeout_seconds or DEFAULT_OPENROUTER_IMAGE_TIMEOUT_SECONDS,
            max_bytes=self._config.acquisition_max_bytes,
        )
