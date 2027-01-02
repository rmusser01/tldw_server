"""Alibaba Model Studio image-generation backend adapter."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

from loguru import logger

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Image_Generation.adapters.base import ImageGenRequest, ImageGenResult
from tldw_Server_API.app.core.Image_Generation.adapters.image_format_utils import (
    decode_base64_image,
    decode_data_url,
    fetch_image_bytes,
    maybe_decode_base64_image,
    reference_image_data_url,
    validate_and_convert_image_output,
)
from tldw_Server_API.app.core.Image_Generation.adapters.image_operation import ImageOperation
from tldw_Server_API.app.core.Image_Generation.capabilities import resolve_reference_image_capability
from tldw_Server_API.app.core.Image_Generation.config import (
    DEFAULT_MODELSTUDIO_IMAGE_BASE_URL,
    DEFAULT_MODELSTUDIO_IMAGE_MODEL,
    DEFAULT_MODELSTUDIO_IMAGE_TIMEOUT_SECONDS,
    get_image_generation_config,
    resolve_image_generation_model,
)
from tldw_Server_API.app.core.Image_Generation.exceptions import ImageBackendUnavailableError, ImageGenerationError
from tldw_Server_API.app.core.Image_Generation.request_validation import effective_inline_max_bytes
from tldw_Server_API.app.core.Security.egress import evaluate_url_policy

fetch_json: Callable[..., Any] | None = None


class _ModelStudioGenerationError(ImageGenerationError):
    """Jobs must not replay a generation that may already have been billed."""

    retryable = False


class _SyncModeUnsupported(ImageGenerationError):
    """The provider explicitly rejected the request before generation."""


class ModelStudioImageAdapter:
    name = "modelstudio"
    supported_formats = {"png", "jpg", "webp"}
    _DONE_STATES = {"success", "succeeded", "done", "finished", "completed"}
    _FAILED_STATES = {"failed", "error", "cancelled", "canceled"}
    _REGION_BASE_URLS = {
        "sg": "https://dashscope-intl.aliyuncs.com/api/v1",
        "us": "https://dashscope-us.aliyuncs.com/api/v1",
        "cn": "https://dashscope.aliyuncs.com/api/v1",
    }
    _ALLOWED_IMAGE_HOST_ALLOWLIST = ("aliyuncs.com",)

    def __init__(self) -> None:
        self._config = get_image_generation_config()

    def generate(self, request: ImageGenRequest) -> ImageGenResult:
        output_format = request.format.lower()
        if output_format not in self.supported_formats:
            raise ImageGenerationError(f"unsupported output format: {output_format}")

        operation = self._new_operation()
        try:
            content, content_type = self._dispatch(request, operation)
            return self._finalize_result(content, content_type, output_format)
        except ImageBackendUnavailableError:
            raise
        except ImageGenerationError as exc:
            raise _ModelStudioGenerationError(str(exc)) from exc
        except Exception as exc:
            raise _ModelStudioGenerationError("Model Studio generation failed") from exc

    def _dispatch(self, request: ImageGenRequest, operation: ImageOperation) -> tuple[bytes, str]:
        mode = self._resolve_mode(request)
        if mode == "sync" or request.reference_image is not None:
            return self._generate_sync(request, operation)
        if mode == "async":
            return self._generate_async(request, operation)

        try:
            return self._generate_sync(request, operation)
        except _SyncModeUnsupported:
            operation.remaining()
            logger.info("Model Studio rejected synchronous generation, submitting asynchronously")
            return self._generate_async(request, operation)

    def _new_operation(self) -> ImageOperation:
        return ImageOperation(
            "Model Studio",
            self._config.modelstudio_image_timeout_seconds or DEFAULT_MODELSTUDIO_IMAGE_TIMEOUT_SECONDS,
            self._max_output_bytes(),
            time.monotonic,
        )

    def _finalize_result(self, content: bytes, content_type: str, output_format: str) -> ImageGenResult:
        content, content_type = validate_and_convert_image_output(
            content,
            content_type,
            output_format,
            max_bytes=self._max_output_bytes(),
        )
        return ImageGenResult(content=content, content_type=content_type, bytes_len=len(content))

    def _max_output_bytes(self) -> int:
        return effective_inline_max_bytes(self._config)

    def _generate_sync(self, request: ImageGenRequest, operation: ImageOperation) -> tuple[bytes, str]:
        api_key = self._resolve_api_key()
        base_url = self._resolve_base_url()
        url = self._sync_generation_url(base_url)
        payload = self._build_sync_payload(request)

        json_limit = 4 * ((operation.max_bytes + 2) // 3) + 64 * 1024
        timeout = operation.remaining()
        try:
            # fetch_json discards status, which distinguishes a mode rejection
            # from an ambiguous failure that may already have incurred a charge.
            response = http_client.fetch(
                method="POST",
                url=url,
                headers=self._headers(api_key),
                json=payload,
                timeout=timeout,
                deadline=operation.deadline,
                max_response_bytes=json_limit,
                retry=http_client.RetryPolicy(attempts=1),
                allow_redirects=False,
            )
            try:
                status = response.status_code
                if "application/json" not in response.headers.get("content-type", "").lower():
                    operation.remaining()
                    raise ImageGenerationError("Model Studio sync response was not JSON")
                data = response.json()
            finally:
                response.close()
        except ImageGenerationError:
            raise
        except Exception as exc:
            operation.remaining()
            raise ImageGenerationError("Model Studio sync request failed") from exc

        operation.remaining()
        # DashScope also uses AccessDenied for unrelated permission errors.
        if (
            status == 403
            and isinstance(data, dict)
            and data.get("code") in ("AccessDenied", "access_denied")
            and str(data.get("message")).strip().lower().removesuffix(".")
            == "current user api does not support synchronous calls"
            # Only a plain rejection is conclusive. Results, task receipts
            # and usage may appear outside the usual output envelope.
            and data.keys() <= {"code", "message", "request_id", "requestId"}
        ):
            raise _SyncModeUnsupported("Model Studio does not support synchronous calls")
        if not 200 <= status < 300:
            raise ImageGenerationError(f"Model Studio sync request failed (HTTP {status})")
        return self._extract_image_content(data, operation)

    def _generate_async(self, request: ImageGenRequest, operation: ImageOperation) -> tuple[bytes, str]:
        api_key = self._resolve_api_key()
        base_url = self._resolve_base_url()
        submit_url = self._async_submit_url(base_url)
        payload = self._build_async_payload(request)

        async_fetch_json = fetch_json or http_client.fetch_json
        submit_data = operation.request_json(
            async_fetch_json,
            "async submit failed",
            method="POST",
            url=submit_url,
            headers={**self._headers(api_key), "X-DashScope-Async": "enable"},
            retry=http_client.RetryPolicy(attempts=1),
            allow_redirects=False,
            json=payload,
        )

        task_id = self._extract_task_id(submit_data)
        if not task_id:
            raise ImageGenerationError("Model Studio submit response did not include task id")

        poll_interval = max(0.1, float(self._config.modelstudio_image_poll_interval_seconds or 2))
        poll_url = self._task_status_url(base_url, task_id)
        while True:
            poll_data = operation.request_json(
                async_fetch_json,
                "async polling failed",
                method="GET",
                url=poll_url,
                headers=self._headers(api_key),
            )
            state = self._extract_task_status(poll_data)
            if state in self._DONE_STATES:
                return self._extract_image_content(poll_data, operation)
            if state in self._FAILED_STATES:
                detail = self._extract_error_message(poll_data) or state
                raise ImageGenerationError(f"Model Studio task failed: {detail}")
            time.sleep(min(poll_interval, operation.remaining()))

    def _resolve_mode(self, request: ImageGenRequest) -> str:
        extra_mode = (request.extra_params or {}).get("mode") if isinstance(request.extra_params, dict) else None
        raw = str(extra_mode or self._config.modelstudio_image_mode or "auto").strip().lower()
        if raw not in {"sync", "async", "auto"}:
            return "auto"
        return raw

    def _resolve_api_key(self) -> str:
        api_key = (self._config.modelstudio_image_api_key or "").strip()
        if not api_key:
            api_key = (os.getenv("DASHSCOPE_API_KEY") or "").strip()
        if not api_key:
            api_key = (os.getenv("QWEN_API_KEY") or "").strip()
        if not api_key:
            raise ImageBackendUnavailableError("modelstudio image api key is not configured")
        return api_key

    def _resolve_region(self) -> str:
        env_region = (os.getenv("MODELSTUDIO_IMAGE_REGION") or "").strip().lower()
        if env_region in self._REGION_BASE_URLS:
            return env_region
        cfg_region = (self._config.modelstudio_image_region or "").strip().lower()
        if cfg_region in self._REGION_BASE_URLS:
            return cfg_region
        return "sg"

    def _resolve_base_url(self) -> str:
        raw = os.getenv("MODELSTUDIO_IMAGE_BASE_URL") or os.getenv("DASHSCOPE_BASE_URL")
        if not raw:
            raw = self._config.modelstudio_image_base_url
        if not raw:
            raw = self._REGION_BASE_URLS.get(self._resolve_region(), DEFAULT_MODELSTUDIO_IMAGE_BASE_URL)
        cleaned = str(raw).strip()
        if not cleaned:
            raise ImageBackendUnavailableError("modelstudio image base URL is not configured")
        if not cleaned.startswith("http://") and not cleaned.startswith("https://"):
            cleaned = f"https://{cleaned}"
        return cleaned.rstrip("/")

    @staticmethod
    def _headers(api_key: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    @staticmethod
    def _sync_generation_url(base_url: str) -> str:
        suffix = "/services/aigc/multimodal-generation/generation"
        if base_url.endswith(suffix):
            return base_url
        return f"{base_url}{suffix}"

    @staticmethod
    def _async_submit_url(base_url: str) -> str:
        suffix = "/services/aigc/text2image/image-synthesis"
        if base_url.endswith(suffix):
            return base_url
        return f"{base_url}{suffix}"

    @staticmethod
    def _task_status_url(base_url: str, task_id: str) -> str:
        base = base_url.rstrip("/")
        return f"{base}/tasks/{task_id}"

    def _resolve_model(self, request: ImageGenRequest) -> str:
        return resolve_image_generation_model(self.name, request.model, self._config) or DEFAULT_MODELSTUDIO_IMAGE_MODEL

    @staticmethod
    def _apply_extra_payload_fields(payload: dict[str, Any], extra_params: Any) -> None:
        if not isinstance(extra_params, dict):
            return
        for key, value in extra_params.items():
            if key in {"prompt", "negative_prompt", "mode"}:
                continue
            payload[key] = value

    def _build_sync_payload(self, request: ImageGenRequest) -> dict[str, Any]:
        prompt = request.prompt.strip()
        if request.negative_prompt:
            prompt = f"{prompt}\n\nNegative prompt: {request.negative_prompt.strip()}"

        model = self._resolve_model(request)
        if request.reference_image is not None:
            capability = resolve_reference_image_capability("modelstudio", model, config=self._config)
            if not capability.supported:
                raise ImageGenerationError(f"Model Studio reference images have unsupported model: {model}")

        content: list[dict[str, Any]] = []
        if request.reference_image is not None:
            content.append({"image": reference_image_data_url(request.reference_image)})
        content.append({"text": prompt})

        payload: dict[str, Any] = {
            "model": model,
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": content,
                    }
                ]
            },
        }
        parameters: dict[str, Any] = {}
        if request.width and request.height:
            parameters["size"] = f"{request.width}*{request.height}"
        if request.seed is not None:
            parameters["seed"] = request.seed
        if request.steps is not None:
            parameters["steps"] = request.steps
        if request.cfg_scale is not None:
            parameters["guidance_scale"] = request.cfg_scale
        if request.sampler:
            parameters["sampler"] = request.sampler
        if parameters:
            payload["parameters"] = parameters

        self._apply_extra_payload_fields(payload, request.extra_params or {})
        return payload

    def _build_async_payload(self, request: ImageGenRequest) -> dict[str, Any]:
        if request.reference_image is not None:
            raise ImageGenerationError("Model Studio reference images are only supported in sync mode")

        prompt = request.prompt.strip()
        if request.negative_prompt:
            prompt = f"{prompt}\n\nNegative prompt: {request.negative_prompt.strip()}"

        payload: dict[str, Any] = {
            "model": self._resolve_model(request),
            "input": {"prompt": prompt},
        }

        parameters: dict[str, Any] = {}
        if request.width is not None:
            parameters["width"] = request.width
        if request.height is not None:
            parameters["height"] = request.height
        if request.seed is not None:
            parameters["seed"] = request.seed
        if request.steps is not None:
            parameters["steps"] = request.steps
        if request.cfg_scale is not None:
            parameters["guidance_scale"] = request.cfg_scale
        if request.sampler:
            parameters["sampler"] = request.sampler
        if parameters:
            payload["parameters"] = parameters

        self._apply_extra_payload_fields(payload, request.extra_params or {})
        return payload

    def _extract_image_content(self, data: Any, operation: ImageOperation) -> tuple[bytes, str]:
        candidate = self._extract_from_node(data, operation)
        operation.remaining()
        if candidate:
            return candidate
        raise ImageGenerationError("Model Studio did not return image content")

    def _extract_from_node(self, node: Any, operation: ImageOperation) -> tuple[bytes, str] | None:
        if isinstance(node, dict):
            for key in ("b64_json", "image_base64", "base64", "image_b64"):
                value = node.get(key)
                if isinstance(value, str) and value.strip():
                    return decode_base64_image(value.strip(), max_bytes=self._max_output_bytes()), "image/png"

            for key in ("image_url", "url", "image"):
                if key in node:
                    extracted = self._extract_from_link_value(node.get(key), operation)
                    if extracted:
                        return extracted

            for key in ("images", "data", "choices", "message", "content", "output", "result", "results"):
                if key not in node:
                    continue
                extracted = self._extract_from_node(node.get(key), operation)
                if extracted:
                    return extracted
            return None

        if isinstance(node, list):
            for item in node:
                extracted = self._extract_from_node(item, operation)
                if extracted:
                    return extracted
            return None

        return self._extract_from_link_value(node, operation)

    def _extract_from_link_value(self, value: Any, operation: ImageOperation | None = None) -> tuple[bytes, str] | None:
        if isinstance(value, dict):
            for key in ("url", "image_url", "b64_json", "base64", "image"):
                if key in value:
                    extracted = self._extract_from_link_value(value.get(key), operation)
                    if extracted:
                        return extracted
            return None

        if not isinstance(value, str):
            return None
        raw = value.strip()
        if not raw:
            return None
        if raw.startswith("data:"):
            return decode_data_url(raw, max_bytes=self._max_output_bytes())
        if raw.startswith("http://") or raw.startswith("https://"):
            operation = operation or self._new_operation()
            self._validate_remote_image_url(raw, operation)
            return operation.download(
                fetch_image_bytes,
                raw,
                url_validator=lambda hop: self._validate_remote_image_url(hop, operation),
            )
        decoded = maybe_decode_base64_image(raw, max_bytes=self._max_output_bytes())
        if decoded is not None:
            return decoded, "image/png"
        return None

    def _validate_remote_image_url(self, raw_url: str, operation: ImageOperation) -> None:
        operation.remaining()
        if not self._is_allowed_remote_image_url(raw_url, operation.deadline, operation=operation):
            operation.remaining()
            raise ImageGenerationError("Model Studio returned unsupported image URL host")

    def _is_allowed_remote_image_url(
        self,
        raw_url: str,
        deadline: float,
        *,
        operation: ImageOperation | None = None,
    ) -> bool:
        base_host = (urlparse(self._resolve_base_url()).hostname or "").strip().lower()
        allowlist = list(self._ALLOWED_IMAGE_HOST_ALLOWLIST)
        if base_host:
            allowlist.append(base_host)
        policy_result = evaluate_url_policy(raw_url, allowlist=allowlist, deadline=deadline)
        if policy_result.allowed:
            return True
        if operation is not None and (operation.deadline - operation.clock()) <= 0:
            return False
        parsed = urlparse(raw_url)
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        host_port = f"{host}:{parsed.port}" if parsed.port is not None else host
        safe_url = f"{parsed.scheme}://{host_port}{parsed.path}"
        logger.warning(
            "Model Studio blocked remote image URL fetch url={} reason={}",
            safe_url,
            policy_result.reason or "policy_denied",
        )
        return False

    def _extract_task_id(self, data: Any) -> str | None:
        if isinstance(data, dict):
            for key in ("task_id", "taskId", "id"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            for key in ("output", "data", "result"):
                nested = data.get(key)
                task_id = self._extract_task_id(nested)
                if task_id:
                    return task_id
        return None

    def _extract_task_status(self, data: Any) -> str:
        if isinstance(data, dict):
            for key in ("task_status", "status", "state", "task_state"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip().lower()
            for key in ("output", "data", "result"):
                nested = data.get(key)
                nested_state = self._extract_task_status(nested)
                if nested_state:
                    return nested_state
        return ""

    def _extract_error_message(self, data: Any) -> str | None:
        if isinstance(data, dict):
            for key in ("message", "error", "error_message", "detail"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            for key in ("output", "data", "result"):
                nested = data.get(key)
                nested_message = self._extract_error_message(nested)
                if nested_message:
                    return nested_message
        return None
