"""Read-only generation configuration checks and output estimates."""

from collections.abc import Sequence
from typing import Literal

from loguru import logger

from tldw_Server_API.app.core.config import route_enabled
from tldw_Server_API.app.core.Image_Generation.adapter_registry import get_registry
from tldw_Server_API.app.core.Image_Generation.config import get_image_generation_config, resolve_image_generation_model
from tldw_Server_API.app.core.Image_Generation.listing import list_image_models_for_catalog
from tldw_Server_API.app.core.Image_Generation.request_validation import validate_image_generation_request
from tldw_Server_API.app.core.testing import env_flag_enabled
from tldw_Server_API.app.core.VN_Assets.concurrency import get_default_backend_generation_gate
from tldw_Server_API.app.core.VN_Assets.recipe import requested_generation_dimensions
from tldw_Server_API.app.core.VN_Assets.storage import registered_pack_storage
from tldw_Server_API.app.core.VN_Assets.vn_asset_schemas import (
    VNAssetGenerationPreflightResponse,
    VNAssetGenerationStorage,
    VNAssetItemResponse,
    VNAssetPackResponse,
    VNAssetSlotPreflight,
    VNAssetSlotResponse,
)
from tldw_Server_API.app.services import storage_quota_service
from tldw_Server_API.app.services.worker_startup_policy import worker_route_default


def local_generation_workers_enabled() -> bool:
    """Report configuration separately from observed worker activity."""
    # Match the active VN lifecycle predicates: explicit flags plus route gates.
    return (
        env_flag_enabled("VN_ASSET_JOBS_WORKER_ENABLED")
        and worker_route_default("vn-assets", default_stable=True, route_enabled=route_enabled)
        and env_flag_enabled("VN_ASSET_GENERATION_JOBS_WORKER_ENABLED")
        and worker_route_default("vn-assets-generation", default_stable=True, route_enabled=route_enabled)
    )


def generation_preflight(
    pack: VNAssetPackResponse,
    slots: Sequence[VNAssetSlotResponse],
) -> VNAssetGenerationPreflightResponse:
    """Inspect local configuration and estimate the default batch's output size."""
    registry = get_registry()
    config = get_image_generation_config()
    catalog = {entry["name"]: entry for entry in list_image_models_for_catalog()}
    local_workers_enabled = local_generation_workers_enabled()
    warnings = ["Worker health has not been checked. Separately deployed workers may use different configuration."]
    if not local_workers_enabled:
        warnings.append(
            "Local generation workers are not both enabled. Enable them or confirm that separate workers are running."
        )
    if not slots:
        warnings.append("Add asset slots before starting generation.")
    checks = []
    local_limits: dict[str, int] = {}
    gate = get_default_backend_generation_gate()
    estimated_bytes = 0
    unknown_output_count = 0
    defaults = pack.default_dimensions or {}
    for slot in slots:
        width, height = requested_generation_dimensions(defaults, width=slot.width, height=slot.height)
        if width is None or height is None or validate_image_generation_request(
            {"width": width, "height": height}, config=config,
        ):
            unknown_output_count += slot.variant_count
        else:
            # A raw RGBA estimate. Encoded size and provider output can differ.
            estimated_bytes += slot.variant_count * width * height * 4
        requested = (slot.backend_override or "").strip() or (pack.default_backend or "").strip() or None
        backend = registry.resolve_backend(requested)
        if backend and slot.variant_count:
            limit = gate.local_backend_limit(backend)
            if limit is not None:
                key, capacity = limit
                local_limits[key] = capacity
        entry = catalog.get(backend)
        status: Literal["configured", "missing_configuration", "unavailable", "unknown"]
        if backend is None:
            status = "unavailable"
            message = "Enable the selected image backend or choose an enabled backend in the pack or slot settings."
        elif entry is None:
            status = "unknown"
            message = "This backend has no configuration check. Confirm its setup on the generation worker."
        elif not entry.get("is_configured"):
            status = "missing_configuration"
            message = "Complete the image backend configuration on the generation worker before retrying."
        else:
            status = "configured"
            message = None
        checks.append(
            VNAssetSlotPreflight(
                slot_id=slot.id,
                backend=backend,
                model=resolve_image_generation_model(
                    backend,
                    (slot.model_override or "").strip() or (pack.default_model or "").strip() or None,
                    config,
                ),
                status=status,
                message=message,
            )
        )
    for key, capacity in sorted(local_limits.items()):
        warnings.append(
            f"{key} generation limit in this configuration is {capacity} per process. "
            "Workers sharing a GPU need a shared device limit or separate device assignments."
        )
    return VNAssetGenerationPreflightResponse(
        local_workers_enabled=local_workers_enabled,
        warnings=warnings,
        slots=checks,
        storage=VNAssetGenerationStorage(
            estimated_output_bytes=estimated_bytes if estimated_bytes or not unknown_output_count else None,
            unknown_output_count=unknown_output_count,
        ),
    )


async def populate_preflight_storage(
    preflight: VNAssetGenerationPreflightResponse,
    items: Sequence[VNAssetItemResponse],
    *,
    owner_user_id: int,
    pack_id: int,
) -> VNAssetGenerationPreflightResponse:
    """Populate advisory storage usage and quota fields on a preflight response."""
    storage = preflight.storage
    has_registered_items = any(item.generated_file_id is not None for item in items)
    estimate = storage.estimated_output_bytes
    if not has_registered_items:
        storage.registered_bytes = storage.approved_bytes = 0
    try:
        if has_registered_items or (estimate and storage.unknown_output_count == 0):
            storage_service = await storage_quota_service.get_storage_service()
            if has_registered_items:
                files_repo = await storage_service.get_generated_files_repo()
                storage.registered_bytes, storage.approved_bytes = await registered_pack_storage(
                    files_repo, items, owner_user_id=owner_user_id,
                )
            if estimate and storage.unknown_output_count == 0:
                storage.estimate_fits_quota, _ = await storage_service.check_combined_quota(
                    owner_user_id, estimate,
                )
    except Exception as exc:  # noqa: BLE001 - advisory quota checks must not block generation preflight.
        logger.warning("VN storage preflight unavailable for pack {} ({})", pack_id, type(exc).__name__)
    return preflight
