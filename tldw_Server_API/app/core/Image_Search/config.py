"""Backend grant, capability and image-publication preflight."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal

import yaml  # type: ignore[import-untyped]  # PyYAML ships without type information in the CI environment.
from pydantic import Field, ValidationError

from .contracts import (
    IMAGE_MIME_TYPES,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PIXELS,
    BackendCapabilities,
    BackendConfig,
    BackendInventory,
    BackendSelection,
    ImageLimits,
    ImageSearchError,
    ImageSearchRequest,
    InputLimits,
    Operation,
    OperationOptions,
    SearchContext,
    StrictModel,
    SubmissionCapabilities,
    SubmissionMethod,
)


class ImageSearchSettings(StrictModel):
    """Administrator-only runtime settings; presence does not enable the feature."""

    backends: dict[Annotated[str, Field(min_length=1, max_length=64)], BackendConfig] = Field(default_factory=dict)
    defaults: dict[Operation, Annotated[str, Field(min_length=1, max_length=64)]] = Field(default_factory=dict)
    single_worker: bool = False
    private_submission: Literal["disabled", "direct", "staged"] = "disabled"
    staging_base_url: str | None = None
    max_image_bytes: Annotated[int, Field(gt=0, le=MAX_IMAGE_BYTES)] = MAX_IMAGE_BYTES
    max_image_pixels: Annotated[int, Field(gt=0, le=MAX_IMAGE_PIXELS)] = MAX_IMAGE_PIXELS

    def image_limits(self) -> ImageLimits:
        """Return provider-independent lowered hard ceilings."""
        return ImageLimits(self.max_image_bytes, self.max_image_pixels, IMAGE_MIME_TYPES)


def _configured_image_module() -> dict:
    """Read only the image entry from the shared module document."""
    path = Path(os.getenv("MCP_MODULES_CONFIG", "tldw_Server_API/Config_Files/mcp_modules.yaml"))
    if not path.is_file():
        return {}
    document = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    modules = document.get("modules", []) if isinstance(document, dict) else None
    if not isinstance(modules, list):
        raise ValueError("Invalid module document")
    return next((module for module in modules if isinstance(module, dict) and module.get("id") == "image_search"), {})


def _read_image_settings(module: dict) -> dict:
    """Apply an explicit override after establishing the caller needs settings."""
    raw = os.getenv("IMAGE_SEARCH_CONFIG")
    settings = json.loads(raw) if raw is not None else module.get("settings", {})
    if not isinstance(settings, dict):
        raise ValueError("Invalid image settings")
    return settings


def load_image_search_limits() -> ImageLimits:
    """Apply upload ceilings independently of module/provider enablement."""
    try:
        raw = _read_image_settings(_configured_image_module())
        settings: ImageSearchSettings = ImageSearchSettings.model_validate(
            {key: raw[key] for key in ("max_image_bytes", "max_image_pixels") if key in raw}
        )
        return settings.image_limits()
    except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError):
        raise ImageSearchError("backend_unavailable", "Image limits are not safely configured") from None


def load_image_search_settings() -> ImageSearchSettings | None:
    """Use explicit image module YAML opt-in, overridden by operator environment."""
    flag = os.getenv("MCP_ENABLE_IMAGE_SEARCH_MODULE")
    if flag is not None and flag.lower() in {"0", "false", "no", "off", ""}:
        return None
    try:
        if flag is not None and flag.lower() not in {"1", "true", "yes", "on"}:
            raise ValueError("Invalid enablement")
        try:
            module = _configured_image_module()
        except (OSError, ValueError, yaml.YAMLError):
            if flag is None:
                return None  # A shared document without a readable opt-in belongs to the MCP loader.
            raise
        if flag is None and module.get("enabled") is not True:
            return None
        settings: ImageSearchSettings = ImageSearchSettings.model_validate(_read_image_settings(module))
        return settings
    except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError, ValidationError):
        raise ValueError("Invalid image search configuration") from None


def resolve_credential(config: BackendConfig) -> str:
    """Resolve only an administrator's explicit env:NAME reference, never raw secrets."""
    reference = config.credential_ref
    if not isinstance(reference, str) or not re.fullmatch(r"env:[A-Za-z_][A-Za-z0-9_]*", reference):
        raise ImageSearchError("backend_unavailable", "Backend credential is unavailable")
    value = os.environ.get(reference[4:])
    if not value or any(ord(char) <= 32 or ord(char) >= 127 for char in value):
        raise ImageSearchError("backend_unavailable", "Backend credential is unavailable")
    return value


def select_backend(
    operation: Operation,
    request: ImageSearchRequest,
    context: SearchContext,
    backends: Mapping[str, BackendConfig],
    defaults: Mapping[Operation, str],
    capabilities: Mapping[str, BackendCapabilities],
    private_submission: Literal["disabled", "direct", "staged"],
    staging_available: bool,
    *,
    service_limits: ImageLimits | None = None,
) -> BackendSelection:
    """Resolve access, options and method limits before image acquisition."""
    backend_id = request.backend if request.backend is not None else defaults.get(operation)
    if not backend_id or (request.backend is None and backend_id not in backends):
        raise ImageSearchError("backend_not_configured", "No backend is configured for this operation")
    backend = backends.get(backend_id)
    if (
        backend is None
        or not context.user_id
        or not (context.user_id in backend.allowed_user_ids or context.roles.intersection(backend.allowed_roles))
    ):
        raise ImageSearchError("backend_not_found", "Backend not found")
    supported = {
        "serpapi_google_lens": {"sources", "similar"},
        "serpapi_bing_visual": {"sources", "similar", "identify"},
        "tineye": {"sources"},
        "custom_http": {"sources", "similar", "identify"},
    }[backend.provider]
    if operation not in supported or operation not in backend.operations:
        raise ImageSearchError("unsupported_capability", "Backend does not support this operation")
    facts = capabilities.get(backend_id)
    if facts is None:
        raise ImageSearchError("backend_unavailable", "Backend capabilities are unavailable")
    if operation not in facts.operations:
        raise ImageSearchError("unsupported_capability", "Backend does not support this operation")
    local_options = backend.options.get(operation)
    provider_options = facts.options.get(operation)
    for option in ("query", "language"):
        if getattr(request, option) is not None and (
            (option == "query" and operation == "sources")
            or local_options is None
            or provider_options is None
            or not getattr(local_options, option)
            or not getattr(provider_options, option)
        ):
            raise ImageSearchError("unsupported_option", "Backend does not support the requested option")
    max_results = min(25, backend.max_results, facts.max_results)
    limit = min(10, max_results) if request.limit is None else request.limit
    if limit > max_results:
        raise ImageSearchError("unsupported_option", "Requested result limit exceeds backend maximum")
    method: SubmissionMethod
    input_key: Literal["image_url", "image_base64"]
    inputs = set(backend.input_limits).intersection(facts.input_limits)
    if request.image_url is not None:
        if "image_url" in inputs:
            method, input_key = "public_url", "image_url"
        elif "image_base64" in inputs:
            method, input_key = "direct", "image_base64"
        else:
            raise ImageSearchError("unsupported_capability", "Backend has no compatible image input")
    else:
        if backend.provider == "custom_http" and not backend.allow_private_images:
            raise ImageSearchError("private_submission_denied", "Backend disallows private images")
        trusted_local = backend.provider == "custom_http" and backend.self_hosted and not backend.forwards_externally
        if private_submission not in {"disabled", "direct", "staged"}:
            raise ImageSearchError("private_submission_denied", "Invalid private submission policy")
        if "image_base64" in inputs:
            if private_submission == "disabled" and not trusted_local:
                raise ImageSearchError("private_submission_denied", "External private image submission is disabled")
            method, input_key = "direct", "image_base64"
        elif "image_url" in inputs:
            if private_submission != "staged":
                raise ImageSearchError(
                    "private_submission_denied", "Private image staging requires explicit publication permission"
                )
            if not staging_available:
                raise ImageSearchError("staging_unavailable", "Image staging is unavailable")
            method, input_key = "staged", "image_url"
        else:
            raise ImageSearchError("unsupported_capability", "Backend has no compatible image input")
    limits = _intersect_limits(backend.input_limits[input_key], facts.input_limits[input_key], service_limits)
    return BackendSelection(backend_id, backend.provider, operation, method, limits, limit)


def _intersect_limits(configured: InputLimits, provider: InputLimits, service: ImageLimits | None) -> ImageLimits:
    """Intersect every cap; administrator overrides can only narrow service ceilings."""
    service = service or ImageLimits(MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS, IMAGE_MIME_TYPES)
    mime_types = IMAGE_MIME_TYPES.intersection(service.mime_types, configured.mime_types, provider.mime_types)
    if not mime_types:
        raise ImageSearchError("unsupported_image", "Selected submission method has no compatible image format")
    widths = [value for value in (service.max_width, configured.max_width, provider.max_width) if value is not None]
    heights = [value for value in (service.max_height, configured.max_height, provider.max_height) if value is not None]
    return ImageLimits(
        min(MAX_IMAGE_BYTES, service.max_bytes, configured.max_image_bytes, provider.max_image_bytes),
        min(MAX_IMAGE_PIXELS, service.max_pixels, configured.max_image_pixels, provider.max_image_pixels),
        frozenset(mime_types),
        min(widths) if widths else None,
        min(heights) if heights else None,
    )


def backend_inventory(
    context: SearchContext,
    backends: Mapping[str, BackendConfig],
    defaults: Mapping[Operation, str],
    capabilities: Mapping[str, BackendCapabilities],
    private_submission: Literal["disabled", "direct", "staged"],
    staging_available: bool,
    *,
    service_limits: ImageLimits | None = None,
) -> list[BackendInventory]:
    """Describe usable cached facts through the same grant/policy preflight as calls.

    Probes validate arguments only: no image acquisition or upstream refresh is
    performed. Supply current, unexpired capability snapshots from the service.
    """
    probes: tuple[tuple[dict[str, str | int], list[Literal["image_url", "upload_id", "image_base64"]]], ...] = (
        ({"image_url": "https://inventory.example/image.png"}, ["image_url"]),
        ({"upload_id": 1}, ["upload_id", "image_base64"]),
    )
    inventory = []
    for backend_id, backend in backends.items():
        operations = []
        options = {}
        methods = {}
        maximum = None
        for operation in backend.operations:
            usable = False
            for source, input_types in probes:
                try:
                    selected = select_backend(
                        operation,
                        ImageSearchRequest.model_validate({"backend": backend_id, **source}),
                        context,
                        backends,
                        defaults,
                        capabilities,
                        private_submission,
                        staging_available,
                        service_limits=service_limits,
                    )
                except ImageSearchError:
                    continue
                usable = True
                maximum = min(25, backend.max_results, capabilities[backend_id].max_results)
                if selected.method not in methods:
                    limits = selected.limits
                    methods[selected.method] = SubmissionCapabilities(
                        input_types=input_types.copy(),
                        mime_types=sorted(limits.mime_types),
                        max_image_bytes=limits.max_bytes,
                        max_image_pixels=limits.max_pixels,
                        max_width=limits.max_width,
                        max_height=limits.max_height,
                    )
                methods[selected.method].input_types.extend(
                    item for item in input_types if item not in methods[selected.method].input_types
                )
            if usable:
                operations.append(operation)
                configured_options = backend.options.get(operation, OperationOptions())
                provider_options = capabilities[backend_id].options[operation]
                options[operation] = OperationOptions(
                    query=operation != "sources" and configured_options.query and provider_options.query,
                    language=configured_options.language and provider_options.language,
                )
        if operations and maximum is not None:
            inventory.append(
                BackendInventory(
                    backend=backend_id,
                    provider=backend.provider,
                    collection_scope=backend.collection_scope,
                    operations=operations,
                    options=options,
                    max_results=maximum,
                    default_limit=min(10, maximum),
                    default_operations=[operation for operation in operations if defaults.get(operation) == backend_id],
                    submission_methods=methods,
                )
            )
    return inventory
