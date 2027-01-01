"""Novita image-generation backend adapter."""

from __future__ import annotations

import os
import time
from typing import Any

from tldw_Server_API.app.core.http_client import fetch_json
from tldw_Server_API.app.core.Image_Generation.adapters.base import ImageGenRequest, ImageGenResult
from tldw_Server_API.app.core.Image_Generation.adapters.image_format_utils import (
    fetch_image_bytes,
    validate_and_convert_image_output,
)
from tldw_Server_API.app.core.Image_Generation.adapters.image_operation import ImageOperation
from tldw_Server_API.app.core.Image_Generation.adapters.response_images import extract_image_content
from tldw_Server_API.app.core.Image_Generation.config import (
    DEFAULT_NOVITA_IMAGE_BASE_URL,
    DEFAULT_NOVITA_IMAGE_TIMEOUT_SECONDS,
    get_image_generation_config,
    resolve_image_generation_model,
)
from tldw_Server_API.app.core.Image_Generation.exceptions import ImageBackendUnavailableError, ImageGenerationError


class NovitaImageAdapter:
    name = "novita"
    supported_formats = {"png", "jpg", "webp"}
    _DONE_STATES = {"success", "succeeded", "done", "finished", "completed"}
    _FAILED_STATES = {"failed", "error", "cancelled", "canceled"}
    _PENDING_STATES = {"pending", "queued", "running", "processing", "in_progress"}

    def __init__(self) -> None:
        self._config = get_image_generation_config()

    def generate(self, request: ImageGenRequest) -> ImageGenResult:
        output_format = request.format.lower()
        if output_format not in self.supported_formats:
            raise ImageGenerationError(f"unsupported output format: {output_format}")

        api_key = self._resolve_api_key()
        base_url = self._resolve_base_url()

        operation = self._new_operation()
        submit_url = f"{base_url}/v3/async/txt2img"
        task_id = self._submit_task(submit_url, api_key, request, operation)
        result_payload = self._poll_task_result(base_url, api_key, task_id, operation)

        content, content_type = self._extract_image_content(result_payload, operation)
        content, content_type = validate_and_convert_image_output(
            content,
            content_type,
            output_format,
            max_pixels=self._config.max_pixels,
            max_bytes=self._config.acquisition_max_bytes,
        )
        return ImageGenResult(content=content, content_type=content_type, bytes_len=len(content))

    def _resolve_api_key(self) -> str:
        api_key = (self._config.novita_image_api_key or "").strip()
        if not api_key:
            api_key = (os.getenv("NOVITA_API_KEY") or "").strip()
        if not api_key:
            raise ImageBackendUnavailableError("novita image api key is not configured")
        return api_key

    def _resolve_base_url(self) -> str:
        raw = os.getenv("NOVITA_IMAGE_BASE_URL") or self._config.novita_image_base_url or DEFAULT_NOVITA_IMAGE_BASE_URL
        cleaned = str(raw).strip()
        if not cleaned:
            raise ImageBackendUnavailableError("novita image base URL is not configured")
        if not cleaned.startswith("http://") and not cleaned.startswith("https://"):
            cleaned = f"https://{cleaned}"
        return cleaned.rstrip("/")

    @staticmethod
    def _headers(api_key: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    def _submit_task(self, submit_url: str, api_key: str, request: ImageGenRequest, operation: ImageOperation) -> str:
        payload = self._build_submit_payload(request)
        data = operation.request_json(
            fetch_json,
            "submit request failed",
            method="POST",
            url=submit_url,
            headers=self._headers(api_key),
            json=payload,
        )

        task_id = self._extract_task_id(data)
        if not task_id:
            raise ImageGenerationError("Novita submit response did not include task id")
        return task_id

    def _poll_task_result(self, base_url: str, api_key: str, task_id: str, operation: ImageOperation) -> dict[str, Any]:
        poll_interval = max(1.0, float(self._config.novita_image_poll_interval_seconds or 2))
        poll_url = f"{base_url}/v3/async/task-result"

        while True:
            data = operation.request_json(
                fetch_json,
                "task polling failed",
                method="GET",
                url=poll_url,
                headers=self._headers(api_key),
                params={"task_id": task_id},
            )

            state = self._extract_state(data)
            if state in self._DONE_STATES:
                if not isinstance(data, dict):
                    raise ImageGenerationError("Novita task-result response was not JSON")
                return data
            if state in self._FAILED_STATES:
                detail = self._extract_error_message(data) or state
                raise ImageGenerationError(f"Novita task failed: {detail}")
            time.sleep(min(poll_interval, operation.remaining()))

    def _build_submit_payload(self, request: ImageGenRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model_name": resolve_image_generation_model(self.name, request.model, self._config),
            "prompt": request.prompt,
        }
        if request.negative_prompt:
            payload["negative_prompt"] = request.negative_prompt
        if request.width is not None:
            payload["width"] = request.width
        if request.height is not None:
            payload["height"] = request.height
        if request.steps is not None:
            payload["steps"] = request.steps
        if request.cfg_scale is not None:
            payload["guidance_scale"] = request.cfg_scale
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.sampler:
            payload["sampler_name"] = request.sampler

        extra_params = request.extra_params or {}
        if isinstance(extra_params, dict):
            for key, value in extra_params.items():
                if key in {"prompt", "negative_prompt"}:
                    continue
                payload[key] = value
        return payload

    def _extract_task_id(self, data: Any) -> str | None:
        if isinstance(data, dict):
            for key in ("task_id", "taskId", "id"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            for key in ("data", "result", "output"):
                nested = data.get(key)
                task_id = self._extract_task_id(nested)
                if task_id:
                    return task_id
        return None

    def _extract_state(self, data: Any) -> str:
        if isinstance(data, dict):
            for key in ("status", "task_status", "state", "task_state"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip().lower()
            for key in ("data", "result", "output"):
                nested = data.get(key)
                nested_state = self._extract_state(nested)
                if nested_state:
                    return nested_state
        return ""

    def _extract_error_message(self, data: Any) -> str | None:
        if isinstance(data, dict):
            for key in ("message", "error", "error_message", "detail"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            for key in ("data", "result", "output"):
                nested = data.get(key)
                nested_msg = self._extract_error_message(nested)
                if nested_msg:
                    return nested_msg
        return None

    def _new_operation(self) -> ImageOperation:
        return ImageOperation(
            "Novita",
            self._config.novita_image_timeout_seconds or DEFAULT_NOVITA_IMAGE_TIMEOUT_SECONDS,
            self._config.acquisition_max_bytes,
            time.monotonic,
        )

    def _extract_image_content(self, data: Any, operation: ImageOperation | None = None) -> tuple[bytes, str]:
        budget = operation or self._new_operation()
        result = extract_image_content(
            data,
            provider="Novita",
            containers=("images", "data", "output", "result"),
            fetch_url=lambda url: budget.download(fetch_image_bytes, url),
            max_bytes=self._config.acquisition_max_bytes,
        )
        budget.remaining()
        return result
