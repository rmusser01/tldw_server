"""Setup endpoints for the first-time configuration flow."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
import sys
import uuid
from collections.abc import Callable
from configparser import ConfigParser
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import AnyHttpUrl, BaseModel, Field, model_validator

import tldw_Server_API.app.api.v1.API_Deps.auth_deps as _auth_deps
import tldw_Server_API.app.core.config as _config
import tldw_Server_API.app.core.Setup.audio_bundle_catalog as _audio_bundle_catalog
import tldw_Server_API.app.core.Setup.first_chat_verifier as _first_chat_verifier
import tldw_Server_API.app.core.Setup.provider_validation as _provider_validation
import tldw_Server_API.app.core.Utils.egress as _egress
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    RequirePermission,
    RequireRole,
    check_rate_limit,
    get_auth_principal,
    get_db_transaction,
)
from tldw_Server_API.app.api.v1.API_Deps.setup_deps import (
    effective_setup_proxy_client_ip,
    has_setup_proxy_headers,
    require_local_setup_access,
    require_shared_audio_installer_access,
    should_trust_setup_proxy_headers,
)
from tldw_Server_API.app.api.v1.schemas.setup_schemas import (
    AudioBundleOperationResponse,
    AudioDefaultsRequest,
    AudioPackExportResponse,
    AudioPackImportResponse,
    AudioReadinessResetResponse,
    AudioRecommendationsResponse,
    FirstChatVerifyRequest,
    FirstChatVerifyResponse,
    FirstRunCompleteRequest,
    FirstRunConnectionDiagnostics,
    FirstRunMetadataResponse,
    FirstRunMultiUserExit,
    FirstRunSetupPath,
    FirstRunSkipRequest,
    FirstRunStateResponse,
    FirstRunStepSaveResponse,
    FirstRunStepUpdateRequest,
    IngestDefaultsRequest,
    McpToolsApplyRequest,
    McpToolsApplyResponse,
    McpToolsCatalogResponse,
    McpToolsValidateRequest,
    McpToolsValidateResponse,
    McpToolsValidationState,
    OptionalAdvancedRequest,
    SetupAssistantResponse,
    SetupCompleteResponse,
    SetupConfigUpdateResponse,
    SetupInstallStatusResponse,
    SetupProviderCatalogResponse,
    SetupProviderSaveRequest,
    SetupProviderSaveResponse,
    SetupProviderSaveStatus,
    SetupProviderType,
    SetupProviderValidationResponse,
    SetupReadinessPreviewRequest,
    SetupReadinessPreviewResponse,
    SetupReadinessProvisionRequest,
    SetupReadinessProvisionResponse,
    SetupReadinessVerifyRequest,
    SetupReadinessVerifyResponse,
    SetupResetResponse,
    SetupStatusResponse,
)
from tldw_Server_API.app.core.AuthNZ.permissions import SYSTEM_CONFIGURE
from tldw_Server_API.app.core.AuthNZ.principal_model import AuthPrincipal
from tldw_Server_API.app.core.config_sections.auth import load_auth_config
from tldw_Server_API.app.core.exceptions import BadRequestError, FirstRunStateReadError, InvalidFirstRunTransition
from tldw_Server_API.app.core.Setup import (
    audio_pack_service,
    audio_profile_service,
    audio_readiness_store,
    install_manager,
    readiness_store,
    setup_manager,
)
from tldw_Server_API.app.core.Setup.audio_bundle_catalog import (
    DEFAULT_AUDIO_RESOURCE_PROFILE,
)
from tldw_Server_API.app.core.Setup.first_run_mcp_tools import build_mcp_tools_catalog
from tldw_Server_API.app.core.Setup.first_run_state import (
    REQUIRED_FIRST_RUN_STEPS,
    FirstRunStateStore,
    FirstRunStatus,
)
from tldw_Server_API.app.core.Setup.install_schema import InstallPlan
from tldw_Server_API.app.core.Setup.provider_catalog import (
    get_setup_provider_catalog,
    get_setup_provider_entry,
    mask_secret,
)
from tldw_Server_API.app.core.Setup.provider_validation import (
    FAILURE_LOCAL_PROVIDER_UNREACHABLE,
    HostedProviderValidationRequest,
    LocalEndpointValidationRequest,
    validate_hosted_provider_credentials,
)
from tldw_Server_API.app.core.Setup.readiness_models import LANE_IDS, LANE_STATUSES, OVERLAY_IDS
from tldw_Server_API.app.core.Setup.readiness_profiles import build_readiness_profiles
from tldw_Server_API.app.core.Setup.readiness_service import preview_readiness_selection, verify_readiness_lanes
from tldw_Server_API.app.core.Utils.pydantic_compat import model_dump_compat
from tldw_Server_API.app.services.auth_service import mark_user_verified
from tldw_Server_API.app.services.mcp_hub_tool_registry import McpHubToolRegistryService
from tldw_Server_API.app.services.setup_mcp_tools_service import (
    McpToolsApplyRequest as ServiceMcpToolsApplyRequest,
)
from tldw_Server_API.app.services.setup_mcp_tools_service import (
    McpToolsApplyResult,
    McpToolsValidationResult,
    SetupMcpToolsService,
)

router = APIRouter(prefix="/setup", tags=["setup"], include_in_schema=True)

FIRST_RUN_STATE_PATH = setup_manager.resolve_config_root() / "first_run_state.json"
INVALID_AUDIO_BUNDLE_REQUEST_DETAIL = "Invalid audio bundle request"
INVALID_AUDIO_PACK_EXPORT_REQUEST_DETAIL = "Invalid audio pack export request"
AUDIO_BUNDLE_NOT_FOUND_DETAIL = "Audio bundle not found"
_SUSPICIOUS_SETUP_DETAIL_RE = re.compile(
    r"traceback|stack(?:\s*trace)?|exception|\/Users\/|[A-Za-z]:\\|\.py:\d+",
    re.IGNORECASE,
)
_SANITIZED_SETUP_DETAIL_MESSAGE = "Internal setup diagnostics were suppressed."
UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL = "unsupported_first_run_step_data"
_FIRST_RUN_NON_SECRET_BOOLEAN_STEP_DATA_KEYS = {
    "providers": frozenset({"default_provider_credential_configured"}),
}
_FIRST_RUN_STEP_DATA_ALLOWED_KEYS = {
    "setup_path": frozenset(
        {
            "acknowledged",
            "selected_path",
            "setup_path",
            "setup_path_key",
            "install_method",
            "deployment_mode",
            "selected_options",
        }
    ),
    "privacy_security": frozenset(
        {
            "acknowledged",
            "local_only",
            "allow_remote_setup_access",
            "selected_options",
        }
    ),
    "providers": frozenset(
        {
            "acknowledged",
            "default_provider",
            "default_model",
            "default_base_url",
            *_FIRST_RUN_NON_SECRET_BOOLEAN_STEP_DATA_KEYS["providers"],
        }
    ),
    "ingest_defaults": frozenset(
        {
            "acknowledged",
            "allow_local_file_ingest",
            "allowed_local_roots",
            "chunking_profile",
            "metadata_mode",
            "selected_options",
        }
    ),
    "audio_defaults": frozenset(
        {
            "acknowledged",
            "mode",
            "selected_options",
            "stt_provider",
            "tts_provider",
            "tts_voice",
        }
    ),
    "optional_advanced": frozenset(
        {
            "acknowledged",
            "rag",
            "selected_options",
            "storage_paths",
            "values",
        }
    ),
    "mcp_tools": frozenset(
        {
            "acknowledged",
            "selected_pack_ids",
            "selected_addon_ids",
            "confirmed_addon_ids",
            "confirmation_version",
            "validation_state",
            "profile_id",
            "assignment_id",
            "catalog_version",
            "effective_tool_count",
            "validated_at",
            "validation_message",
            "last_validation_run_id",
            "sample_tool_name",
            "external_status",
        }
    ),
}
_PUBLIC_FIRST_RUN_STEP_NAMES = frozenset(_FIRST_RUN_STEP_DATA_ALLOWED_KEYS) | {
    "first_chat",
    "state_recovery",
}
_SETUP_LIFECYCLE_CONFIG_KEYS = frozenset({"setup_completed", "enable_first_time_setup"})
_UNSAFE_FIRST_RUN_STEP_DATA_KEY_MARKERS = (
    "api_key",
    "apikey",
    "private_key",
    "access_key",
    "auth_key",
    "secret",
    "token",
    "password",
    "credential",
    "authorization",
    "bearer",
    "endpoint_config",
    "base_url",
    "value",
    "input",
)
_COMMON_PUBLIC_STEP_DATA_KEY_MARKERS = frozenset({"input", "token", "value"})
_TOKEN_KEY_MARKER = "".join(("tok", "en"))
_SENSITIVE_TOKEN_KEY_PREFIXES = frozenset(
    {"access", "api", "auth", "bearer", "private", "refresh", "secret", "session"}
)
_OPTIONAL_ADVANCED_PATH_VALUE_KEYS = frozenset(
    {
        "storagepath",
        "storagepaths",
        "storagelocation",
        "storagelocations",
        "storageroot",
        "storageroots",
    }
)
_SECRET_LIKE_FIRST_RUN_STEP_VALUE_RE = re.compile(
    r"(?i)(?:"
    r"sk-[A-Za-z0-9_-]{3,}|"
    r"xox[baprs]-[A-Za-z0-9-]{6,}|"
    r"gh[pousr]_[A-Za-z0-9_]{6,}|"
    r"github_pat_[A-Za-z0-9_]{6,}|"
    r"hf_[A-Za-z0-9]{6,}|"
    r"gsk_[A-Za-z0-9]{6,}|"
    r"pplx-[A-Za-z0-9_-]{6,}|"
    r"AIza[0-9A-Za-z_-]{6,}|"
    r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}|"
    r"bearer\s+\S{6,}|"
    r"(?:secret|token|password)[-_][A-Za-z0-9_.-]{3,}|"
    r"(?:api[_-]?key|token|password|secret)\s*[:=]\s*\S{3,}"
    r")"
)
_SECRET_LIKE_FIRST_RUN_STEP_KEY_RE = re.compile(
    r"(?i)(?:"
    r"sk-[A-Za-z0-9_-]{3,}|"
    r"xox[baprs]-[A-Za-z0-9-]{6,}|"
    r"gh[pousr]_[A-Za-z0-9_]{6,}|"
    r"github_pat_[A-Za-z0-9_]{6,}|"
    r"hf_[A-Za-z0-9]{6,}|"
    r"gsk_[A-Za-z0-9]{6,}|"
    r"pplx-[A-Za-z0-9_-]{6,}|"
    r"AIza[0-9A-Za-z_-]{6,}|"
    r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}|"
    r"bearer\s+\S{6,}"
    r")"
)
_LOCAL_PATH_LIKE_FIRST_RUN_STEP_VALUE_RE = re.compile(
    r"(?:" r"(?<![:/])/(?:[^\s,;\"']+/)+[^\s,;\"']+|" r"[A-Za-z]:\\[^\s,;\"']+" r")"
)
_SETUP_DEFAULT_PROVIDER_KEYS = {
    "llamacpp": "llama.cpp",
    "koboldcpp": "kobold",
    "oobabooga": "ooba",
    "custom_openai": "custom-openai-api",
}


class ConfigUpdates(BaseModel):
    updates: dict[str, dict[str, Any]] = Field(
        ..., description="Mapping of section -> key/value pairs to persist in config.txt"
    )


class SetupCompleteRequest(BaseModel):
    disable_first_time_setup: bool | None = Field(
        False,
        description="If true, flips enable_first_time_setup to false so the screen stays hidden",
    )
    install_plan: InstallPlan | None = Field(
        None,
        description="Backend installation instructions to execute after setup completes.",
    )


class AssistantQuestion(BaseModel):
    question: str = Field(..., min_length=1, description="Natural language question for the setup assistant")


def _legacy_pack_name(path_value: str) -> str:
    normalized = str(path_value).replace("\\", "/")
    return normalized.rsplit("/", 1)[-1]


def _first_run_store() -> FirstRunStateStore:
    return FirstRunStateStore(FIRST_RUN_STATE_PATH)


async def _run_first_run_store_call(callback: Callable[[FirstRunStateStore], Any]) -> Any:
    try:
        return await asyncio.to_thread(lambda: callback(_first_run_store()))
    except FirstRunStateReadError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail="first_run_state_unavailable") from exc


async def get_setup_mcp_tools_service() -> SetupMcpToolsService:
    """Resolve the first-run MCP tools service for setup handlers."""

    from tldw_Server_API.app.api.v1.endpoints.mcp_hub_management import get_mcp_hub_service

    return SetupMcpToolsService(
        hub=await get_mcp_hub_service(),
        tool_registry=McpHubToolRegistryService(),
    )


def _normalized_public_step_data_key(key: object) -> str:
    return "".join(character for character in str(key).lower() if character.isalnum())


def _public_step_data_key_tokens(key: object) -> list[str]:
    raw_key = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(key))
    return [token for token in re.split(r"[^A-Za-z0-9]+", raw_key.lower()) if token]


def _has_sensitive_token_key_shape(tokens: list[str]) -> bool:
    return any(
        token == _TOKEN_KEY_MARKER and index > 0 and tokens[index - 1] in _SENSITIVE_TOKEN_KEY_PREFIXES
        for index, token in enumerate(tokens)
    )


def _is_unsafe_public_step_data_key(key: object) -> bool:
    if isinstance(key, str) and (
        _SECRET_LIKE_FIRST_RUN_STEP_KEY_RE.search(key.strip()) is not None
        or _LOCAL_PATH_LIKE_FIRST_RUN_STEP_VALUE_RE.search(key.strip()) is not None
    ):
        return True
    normalized = _normalized_public_step_data_key(key)
    tokens = _public_step_data_key_tokens(key)
    for marker in _UNSAFE_FIRST_RUN_STEP_DATA_KEY_MARKERS:
        normalized_marker = _normalized_public_step_data_key(marker)
        if normalized_marker in _COMMON_PUBLIC_STEP_DATA_KEY_MARKERS:
            if normalized == normalized_marker:
                return True
            if normalized_marker == _TOKEN_KEY_MARKER and _has_sensitive_token_key_shape(tokens):
                return True
            continue
        if normalized_marker in normalized:
            return True
    return False


def _is_explicitly_allowed_unsafe_named_step_key(step: str, key: object) -> bool:
    return (step == "optional_advanced" and key == "values") or (
        step == "providers" and key == "default_base_url"
    ) or (
        key in _FIRST_RUN_NON_SECRET_BOOLEAN_STEP_DATA_KEYS.get(step, frozenset())
    )


def _is_valid_non_secret_boolean_step_data(step: str, data: dict[str, Any]) -> bool:
    keys = _FIRST_RUN_NON_SECRET_BOOLEAN_STEP_DATA_KEYS.get(step, frozenset()) & data.keys()
    return all(isinstance(data[key], bool) for key in keys)


def _is_unsafe_public_step_data_value(value: object) -> bool:
    if not isinstance(value, str):
        return False
    candidate = value.strip()
    return len(candidate) >= 6 and (
        _SECRET_LIKE_FIRST_RUN_STEP_VALUE_RE.search(candidate) is not None
        or _LOCAL_PATH_LIKE_FIRST_RUN_STEP_VALUE_RE.search(candidate) is not None
    )


def _is_public_provider_base_url(value: object) -> bool:
    """Allow only nonsecret HTTP(S) endpoint metadata in resumable progress."""
    if value is None:
        return True
    # URL parsers discard tabs/newlines; never persist those raw characters.
    if not isinstance(value, str) or any(character in value for character in "\t\r\n"):
        return False
    try:
        AnyHttpUrl(value)
        parsed = urlsplit(value)
        _ = parsed.port
        return bool(
            parsed.scheme in {"http", "https"}
            and parsed.hostname
            and not parsed.username
            and not parsed.password
            and not parsed.query
            and not parsed.fragment
            and not _SECRET_LIKE_FIRST_RUN_STEP_VALUE_RE.search(value.strip())
        )
    except ValueError:
        return False


def _is_local_setup_provider(provider: object) -> bool:
    entry = get_setup_provider_entry(provider) if isinstance(provider, str) else None
    return entry is not None and entry.provider_type == SetupProviderType.LOCAL_ENDPOINT


def _allows_path_like_first_run_step_value(step: str, key: object, value: object, data: dict[str, Any]) -> bool:
    # Local inference servers can use a filesystem-shaped string as their model
    # ID. It is opaque metadata here, not permission to read that filesystem path.
    return (step == "ingest_defaults" and key == "allowed_local_roots") or (
        step == "providers" and key == "default_base_url" and _is_public_provider_base_url(value)
    ) or (
        step == "providers"
        and key == "default_model"
        and isinstance(value, str)
        and _is_local_setup_provider(data.get("default_provider"))
    )


def _is_optional_advanced_path_value_key(key: object) -> bool:
    return _normalized_public_step_data_key(key) in _OPTIONAL_ADVANCED_PATH_VALUE_KEYS


def _path_like_child_key_predicate(step: str, key: object) -> Callable[[object], bool] | None:
    if step == "optional_advanced" and key == "values":
        return _is_optional_advanced_path_value_key
    return None


def _is_public_first_run_step_value(
    value: Any,
    *,
    allow_path_like: bool = False,
    path_like_child_key: Callable[[object], bool] | None = None,
) -> bool:
    if isinstance(value, str):
        if allow_path_like and not _SECRET_LIKE_FIRST_RUN_STEP_VALUE_RE.search(value.strip()):
            return True
        return not _is_unsafe_public_step_data_value(value)
    if value is None or isinstance(value, int | float | bool):
        return True
    if isinstance(value, list):
        return all(
            _is_public_first_run_step_value(
                item,
                allow_path_like=allow_path_like,
                path_like_child_key=path_like_child_key,
            )
            for item in value
        )
    if isinstance(value, dict):
        return all(
            isinstance(key, str)
            and not _is_unsafe_public_step_data_key(key)
            and _is_public_first_run_step_value(
                item,
                allow_path_like=(allow_path_like or (path_like_child_key(key) if path_like_child_key else False)),
                path_like_child_key=path_like_child_key,
            )
            for key, item in value.items()
        )
    return False


def _validate_ingest_allowed_local_roots(data: dict[str, Any]) -> None:
    if "allowed_local_roots" not in data:
        return
    roots = data["allowed_local_roots"]
    if not isinstance(roots, list) or any(not isinstance(root, str) for root in roots):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="invalid_allowed_local_roots",
        )
    try:
        for root in roots:
            setup_manager.validate_ingestion_source_allowed_roots(root)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="invalid_allowed_local_roots",
        ) from exc


def _strip_non_persisted_first_run_step_data(step: str, data: dict[str, Any]) -> dict[str, Any]:
    persisted_data = dict(data)
    if step == "ingest_defaults":
        persisted_data.pop("allowed_local_roots", None)
    return persisted_data


def _validated_public_first_run_step_data(step: str, data: dict[str, Any]) -> dict[str, Any]:
    allowed_keys = _FIRST_RUN_STEP_DATA_ALLOWED_KEYS.get(step)
    if allowed_keys is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL,
        )

    unsupported_keys = set(data) - allowed_keys
    unsafe_keys = [
        key
        for key in data
        if _is_unsafe_public_step_data_key(key) and not _is_explicitly_allowed_unsafe_named_step_key(step, key)
    ]
    if unsupported_keys or unsafe_keys:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL,
        )
    if "acknowledged" in data and not isinstance(data["acknowledged"], bool):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL,
        )
    if not _is_valid_non_secret_boolean_step_data(step, data):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL,
        )
    if step == "providers" and "default_base_url" in data and not _is_public_provider_base_url(data["default_base_url"]):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL,
        )
    if step == "ingest_defaults":
        _validate_ingest_allowed_local_roots(data)
    if not all(
        _is_public_first_run_step_value(
            value,
            allow_path_like=_allows_path_like_first_run_step_value(step, key, value, data),
            path_like_child_key=_path_like_child_key_predicate(step, key),
        )
        for key, value in data.items()
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL,
        )
    return _strip_non_persisted_first_run_step_data(step, data)


def _public_first_run_step_data(
    step: str, data: dict[str, Any], *, allow_local_model_paths: bool = False,
) -> dict[str, Any]:
    """Project stored step data onto the public HTTP response allowlist.

    Local model paths are hidden unless the caller has already authorized
    ``allow_local_model_paths`` and the step names a local provider. Secrets,
    unsupported fields, and local ingestion roots remain excluded.
    """
    allowed_keys = _FIRST_RUN_STEP_DATA_ALLOWED_KEYS.get(step)
    if step == "state_recovery":
        allowed_keys = frozenset({"reason", "quarantined", "message"})
    if allowed_keys is None:
        return {}

    public_data: dict[str, Any] = {}
    for key, value in data.items():
        if key not in allowed_keys:
            continue
        if step == "ingest_defaults" and key == "allowed_local_roots":
            continue
        if key in _FIRST_RUN_NON_SECRET_BOOLEAN_STEP_DATA_KEYS.get(step, frozenset()) and not isinstance(value, bool):
            continue
        if _is_unsafe_public_step_data_key(key) and not _is_explicitly_allowed_unsafe_named_step_key(step, key):
            continue
        if step == "providers" and key == "default_base_url" and not _is_public_provider_base_url(value):
            continue
        if step == "providers" and key == "default_model":
            if _is_path_like_model_identifier(value) and not (
                allow_local_model_paths and _is_local_setup_provider(data.get("default_provider"))
            ):
                continue
        if _is_public_first_run_step_value(
            value,
            allow_path_like=_allows_path_like_first_run_step_value(step, key, value, data),
            path_like_child_key=_path_like_child_key_predicate(step, key),
        ):
            public_data[key] = value
    return public_data


def _is_public_first_run_step_name(value: object) -> bool:
    return (
        isinstance(value, str)
        and value in _PUBLIC_FIRST_RUN_STEP_NAMES
        and not _is_unsafe_public_step_data_value(value)
    )


def _public_first_run_step_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [step for step in value if _is_public_first_run_step_name(step)]


def _safe_first_run_skip_reason(value: object) -> str | None:
    return value if isinstance(value, str) and _is_public_first_run_step_value(value) else None


def _safe_public_first_chat_metadata_value(value: object, *, allow_path_like: bool = False) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value if _is_public_first_run_step_value(value, allow_path_like=allow_path_like) else None


def _require_safe_first_chat_request_metadata(*, provider: str, model: str) -> None:
    if (
        _safe_public_first_chat_metadata_value(provider) is None
        or _safe_public_first_chat_metadata_value(model, allow_path_like=_is_local_setup_provider(provider)) is None
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=UNSUPPORTED_FIRST_RUN_STEP_DATA_DETAIL,
        )


def _is_path_like_model_identifier(value: object) -> bool:
    """Recognize local path IDs without hiding ordinary provider names like org/model."""
    if not isinstance(value, str):
        return False
    candidate = value.strip()
    return bool(
        candidate.startswith(("/", "\\", "~/", "~\\", "./", "../", ".\\", "..\\"))
        or PureWindowsPath(candidate).drive
        or _LOCAL_PATH_LIKE_FIRST_RUN_STEP_VALUE_RE.search(candidate)
    )


def _public_first_chat_payload(value: object, *, allow_local_model_paths: bool = False) -> dict[str, Any]:
    """Project first-chat status without exposing local model paths anonymously."""
    payload = model_dump_compat(value)
    model = payload.get("model")
    allow_model_path = allow_local_model_paths and _is_local_setup_provider(payload.get("provider"))
    if _is_path_like_model_identifier(model) and not allow_model_path:
        model = None
    return {
        "completed": payload.get("completed") is True,
        "provider": _safe_public_first_chat_metadata_value(payload.get("provider")),
        "model": _safe_public_first_chat_metadata_value(
            model, allow_path_like=allow_model_path
        ),
        "response_id": _safe_public_first_chat_metadata_value(payload.get("response_id")),
        "completed_at": payload.get("completed_at"),
    }


def _public_first_run_state(
    state: FirstRunStateResponse, *, allow_local_model_paths: bool = False,
) -> FirstRunStateResponse:
    """Return a validated public copy of persisted first-run state.

    ``allow_local_model_paths`` must reflect the HTTP caller's verified
    configuration permission; it preserves local-provider model identifiers
    in step and first-chat projections without relaxing other redaction.
    """
    payload = model_dump_compat(state)
    current_step = payload.get("current_step")
    payload["current_step"] = current_step if _is_public_first_run_step_name(current_step) else None
    payload["completed_steps"] = _public_first_run_step_list(payload.get("completed_steps"))
    payload["acknowledged_steps"] = _public_first_run_step_list(payload.get("acknowledged_steps"))
    payload["skipped_steps"] = _public_first_run_step_list(payload.get("skipped_steps"))
    payload["skip_reason"] = _safe_first_run_skip_reason(payload.get("skip_reason"))
    step_data = payload.get("step_data")
    if isinstance(step_data, dict):
        payload["step_data"] = {
            step: public_data
            for step, data in step_data.items()
            if isinstance(step, str)
            if isinstance(data, dict)
            for public_data in [_public_first_run_step_data(step, data, allow_local_model_paths=allow_local_model_paths)]
            if public_data
        }
    else:
        payload["step_data"] = {}
    payload["first_chat"] = _public_first_chat_payload(
        payload.get("first_chat"), allow_local_model_paths=allow_local_model_paths,
    )
    return FirstRunStateResponse.model_validate(payload)


async def _require_setup_write_access(request: Request) -> None:
    await require_local_setup_access(request)
    status_snapshot = setup_manager.get_status_snapshot()
    if status_snapshot.get("setup_completed") or status_snapshot.get("completed"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="setup_already_completed",
        )
    if not status_snapshot.get("enabled"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="setup_disabled",
        )
    if not status_snapshot.get("needs_setup"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="setup_already_completed",
        )


def _terminal_first_run_detail(state: FirstRunStateResponse) -> str | None:
    return {
        FirstRunStatus.COMPLETED: "setup_already_completed",
        FirstRunStatus.SKIPPED: "state_skipped",
        FirstRunStatus.BLOCKED: "state_blocked",
    }.get(state.status)


def _raise_if_terminal_first_run_state(state: FirstRunStateResponse) -> None:
    terminal_detail = _terminal_first_run_detail(state)
    if terminal_detail:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=terminal_detail,
        )


async def _require_first_run_write_access(request: Request) -> None:
    await _require_setup_write_access(request)
    state = await _run_first_run_store_call(lambda store: store.load())
    _raise_if_terminal_first_run_state(state)


def _has_system_configure_permission(principal: AuthPrincipal | None) -> bool:
    permissions = set(principal.permissions) if principal is not None else set()
    return SYSTEM_CONFIGURE in permissions or "*" in permissions


async def _require_mcp_tools_setup_or_admin_access(request: Request) -> AuthPrincipal | None:
    """Allow local first-run setup or completed-setup system configuration access."""

    status_snapshot = setup_manager.get_status_snapshot()
    if not bool(status_snapshot.get("setup_completed")):
        await _require_first_run_write_access(request)
        return None

    principal = await _auth_deps.get_auth_principal(request)
    if not _has_system_configure_permission(principal):
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="system_configure_required")
    return principal


async def _require_mcp_tools_catalog_access(request: Request) -> None:
    """Allow local catalog preview before setup or system configuration after setup."""

    status_snapshot = setup_manager.get_status_snapshot()
    if not bool(status_snapshot.get("setup_completed")):
        await require_local_setup_access(request)
        return
    await _require_system_configure_access(request)


async def _require_system_configure_access(request: Request) -> AuthPrincipal:
    principal = await _auth_deps.get_auth_principal(request)
    if not _has_system_configure_permission(principal):
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="system_configure_required")
    return principal


def _read_setup_config() -> ConfigParser:
    """Re-read config.txt on every call: the wizard rewrites it, so the shared cached load is stale."""
    parser = ConfigParser()
    try:
        parser.read(setup_manager.get_config_file_path(), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - metadata should remain best-effort
        logger.debug("Unable to read auth mode for first-run metadata: {}", type(exc).__name__)
        return ConfigParser()
    return parser


def _resolve_auth_mode(status_snapshot: dict[str, Any]) -> str:
    raw_auth_mode = status_snapshot.get("auth_mode") or load_auth_config(_read_setup_config()).mode
    return str(raw_auth_mode or "single_user").strip() or "single_user"


def _origin_from_request(request: Request) -> str | None:
    try:
        return str(request.base_url).rstrip("/")
    except Exception:  # noqa: BLE001 - diagnostics should not fail setup metadata
        return None


def _frontend_origin_from_headers(request: Request) -> str | None:
    origin = request.headers.get("origin")
    if origin:
        return origin.rstrip("/")

    referer = request.headers.get("referer")
    if not referer:
        return None
    try:
        from urllib.parse import urlsplit

        parsed = urlsplit(referer)
    except Exception:  # noqa: BLE001
        return None
    if not parsed.scheme or not parsed.netloc:
        return None
    return f"{parsed.scheme}://{parsed.netloc}"


def _is_local_host(host: str | None) -> bool:
    if not host:
        return False
    normalized = host.strip().lower().strip("[]")
    if normalized in {"localhost", "127.0.0.1", "::1", "testclient", "testserver"}:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _is_lan_host(host: str | None) -> bool:
    if not host:
        return False
    try:
        address = ipaddress.ip_address(host.strip().lower().strip("[]"))
    except ValueError:
        return False
    if address.version == 4:
        return any(
            address in network
            for network in (
                ipaddress.ip_network("10.0.0.0/8"),
                ipaddress.ip_network("172.16.0.0/12"),
                ipaddress.ip_network("192.168.0.0/16"),
                ipaddress.ip_network("169.254.0.0/16"),
            )
        )
    return address.is_private or address.is_link_local


def _effective_forwarded_client_ip(request: Request) -> str | None:
    return effective_setup_proxy_client_ip(request)


def _classify_source_host(host: str | None) -> str:
    if not host:
        return "unknown"
    if _is_local_host(host):
        return "local"
    if _is_lan_host(host):
        return "lan"
    return "remote"


def _classify_browser_access(request: Request) -> str:
    client_host = request.client.host if request.client else None
    client_access = _classify_source_host(client_host)
    if not has_setup_proxy_headers(request) or not should_trust_setup_proxy_headers(request):
        return client_access

    forwarded_host = _effective_forwarded_client_ip(request)
    if not forwarded_host:
        return "unknown"
    return _classify_source_host(forwarded_host)


def build_first_run_metadata(request: Request) -> FirstRunMetadataResponse:
    status_snapshot = setup_manager.get_status_snapshot()
    auth_mode = _resolve_auth_mode(status_snapshot)
    browser_access = _classify_browser_access(request)
    setup_completed = bool(status_snapshot.get("setup_completed") or status_snapshot.get("completed"))
    remote_setup_enabled = bool(
        status_snapshot.get("remote_access_active")
        or status_snapshot.get("allow_remote_setup_access")
        or status_snapshot.get("remote_access_env_override")
    )
    bundled_single_user_auth_available = auth_mode == "single_user" and browser_access == "local"

    return FirstRunMetadataResponse(
        auth_mode=auth_mode,
        bundled_single_user_auth_available=bundled_single_user_auth_available,
        manual_auth_required=not bundled_single_user_auth_available,
        setup_required=bool(status_snapshot.get("needs_setup")),
        setup_completed=setup_completed,
        remote_setup_enabled=remote_setup_enabled,
        connection=FirstRunConnectionDiagnostics(
            frontend_origin=_frontend_origin_from_headers(request),
            api_origin=_origin_from_request(request),
            browser_access=browser_access,
        ),
        setup_paths=[
            FirstRunSetupPath(
                key="docker_single_user",
                label="Docker single-user",
                recommended=True,
                guide_path="Docs/Getting_Started/Profile_Docker_Single_User.md",
            ),
            FirstRunSetupPath(
                key="local_single_user",
                label="Local single-user",
                guide_path="Docs/Getting_Started/Profile_Local_Single_User.md",
            ),
            FirstRunSetupPath(
                key="multi_user",
                label="Multi-user",
                guide_path="Docs/Getting_Started/Profile_Docker_Multi_User_Postgres.md",
            ),
        ],
        multi_user_exit=FirstRunMultiUserExit(
            guide_path="Docs/Getting_Started/Profile_Docker_Multi_User_Postgres.md",
            checklist_path="Docs/User_Guides/Server/Multi-User_Deployment_Guide.md",
        ),
    )


def _default_provider_config_key(provider_key: str) -> str:
    return _SETUP_DEFAULT_PROVIDER_KEYS.get(provider_key, provider_key)


def _provider_config_updates(payload: SetupProviderSaveRequest) -> dict[str, dict[str, Any]]:
    provider_key = payload.provider_key.strip().lower()
    entry = get_setup_provider_entry(provider_key)
    if entry is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="unknown_setup_provider")

    section_updates: dict[str, Any] = {}
    if payload.api_key is not None and entry.api_key_field:
        section_updates[entry.api_key_field] = payload.api_key
    if payload.base_url is not None and entry.base_url_field:
        section_updates[entry.base_url_field] = payload.base_url
    if payload.model is not None and entry.model_field:
        section_updates[entry.model_field] = payload.model

    updates: dict[str, dict[str, Any]] = {}
    if section_updates:
        updates[entry.config_section] = section_updates
    if payload.make_default:
        updates.setdefault("API", {})["default_api"] = _default_provider_config_key(provider_key)

    return updates


def _refresh_runtime_config_cache(context: str) -> bool:
    try:
        _config.clear_config_cache()
    except Exception as exc:  # noqa: BLE001 - public response must stay sanitized
        logger.warning(
            "Runtime config cache refresh failed after {}: {}",
            context,
            type(exc).__name__,
        )
        return False
    return True


async def _is_secret_configured(section: str, key: str) -> bool:
    """Return whether a setup secret is configured without blocking the event loop."""
    return await asyncio.to_thread(setup_manager.is_secret_configured, section, key)


def _sanitize_setup_payload(value: Any) -> Any:
    if isinstance(value, str):
        return _SANITIZED_SETUP_DETAIL_MESSAGE if _SUSPICIOUS_SETUP_DETAIL_RE.search(value) else value
    if isinstance(value, list):
        return [_sanitize_setup_payload(item) for item in value]
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            if key in {"details", "exception", "traceback", "stack", "stack_trace"}:
                continue
            sanitized[key] = _sanitize_setup_payload(item)
        return sanitized
    return value


def _public_validation_error_detail(_exc: ValueError, fallback: str) -> str:
    """Return a stable public validation message for setup endpoint failures."""
    return fallback


def _completion_conflict(detail: str) -> HTTPException:
    return HTTPException(status.HTTP_409_CONFLICT, detail=detail)


def _acknowledge_first_run_steps(
    store: FirstRunStateStore,
    acknowledged_steps: list[str],
) -> None:
    valid_steps = set(REQUIRED_FIRST_RUN_STEPS)
    for step in acknowledged_steps:
        if step not in valid_steps:
            continue
        existing_data = dict(store.load().step_data.get(step, {}))
        if not any(key != "acknowledged" for key in existing_data):
            continue
        existing_data["acknowledged"] = True
        store.update_step(step, existing_data)


def _first_run_step_saved(step: str) -> FirstRunStepSaveResponse:
    return FirstRunStepSaveResponse(status="saved", step=step, requires_restart=False)


def _step_payload(payload: BaseModel) -> dict[str, Any]:
    data = model_dump_compat(payload, exclude_none=True)
    data["acknowledged"] = True
    return data


def _safe_step_payload(step: str, payload: BaseModel) -> dict[str, Any]:
    return _validated_public_first_run_step_data(step, _step_payload(payload))


def _safe_ingest_defaults_payload(payload: IngestDefaultsRequest) -> dict[str, Any]:
    return _validated_public_first_run_step_data("ingest_defaults", _step_payload(payload))


def _service_mcp_tools_apply_request(payload: McpToolsApplyRequest) -> ServiceMcpToolsApplyRequest:
    return ServiceMcpToolsApplyRequest(
        selected_pack_ids=payload.selected_pack_ids,
        selected_addon_ids=payload.selected_addon_ids,
        confirmed_addon_ids=payload.confirmed_addon_ids,
        confirmation_version=payload.confirmation_version,
        conflict_resolution=payload.conflict_resolution,
        profile_id=payload.profile_id,
    )


def _mcp_tools_apply_response(result: McpToolsApplyResult) -> McpToolsApplyResponse:
    return McpToolsApplyResponse(
        status=result.status,
        profile_id=result.profile_id,
        assignment_id=result.assignment_id,
        catalog_version=result.catalog_version,
        selected_pack_ids=result.selected_pack_ids,
        selected_addon_ids=result.selected_addon_ids,
        effective_tool_count=result.effective_tool_count,
        effective_tools=result.effective_tools,
        disabled_addons=result.disabled_addons,
        validation_state=result.validation_state,
        conflict=result.conflict,
    )


def _safe_mcp_tools_step_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return _validated_public_first_run_step_data("mcp_tools", payload)


_MCP_TOOLS_SETUP_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


def _validate_mcp_tools_apply_identifier(value: str) -> None:
    stripped = value.strip()
    if stripped != value or not stripped or not _MCP_TOOLS_SETUP_IDENTIFIER_RE.fullmatch(value):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="unsupported_first_run_step_data")


def _preflight_mcp_tools_apply_payload(payload: McpToolsApplyRequest) -> None:
    for value in (
        *payload.selected_pack_ids,
        *payload.selected_addon_ids,
        *payload.confirmed_addon_ids,
    ):
        _validate_mcp_tools_apply_identifier(value)
    if payload.confirmation_version is not None:
        _validate_mcp_tools_apply_identifier(payload.confirmation_version)

    _safe_mcp_tools_step_payload(
        {
            "acknowledged": True,
            "selected_pack_ids": payload.selected_pack_ids,
            "selected_addon_ids": payload.selected_addon_ids,
            "confirmed_addon_ids": payload.confirmed_addon_ids,
            "confirmation_version": payload.confirmation_version,
            "validation_state": McpToolsValidationState.NOT_RUN.value,
            "profile_id": payload.profile_id,
            "assignment_id": None,
            "catalog_version": None,
            "effective_tool_count": 0,
        }
    )


def _safe_int_or_none(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_str_list(value: object) -> list[str]:
    if isinstance(value, str):
        cleaned = value.strip()
        return [cleaned] if cleaned else []
    if not isinstance(value, list):
        return []
    return [item for raw in value for item in [str(raw or "").strip()] if item]


def _mcp_tools_step_data_from_state(state: FirstRunStateResponse) -> dict[str, Any]:
    data = state.step_data.get("mcp_tools")
    if not isinstance(data, dict):
        return {}
    return _public_first_run_step_data("mcp_tools", data)


def _require_saved_mcp_tools_selection(state: FirstRunStateResponse) -> dict[str, Any]:
    data = _mcp_tools_step_data_from_state(state)
    if not data.get("selected_pack_ids"):
        raise HTTPException(status.HTTP_409_CONFLICT, detail="mcp_tools_selection_required")
    return data


def _mcp_tools_validation_state(value: object) -> McpToolsValidationState:
    try:
        return McpToolsValidationState(str(value))
    except ValueError:
        return McpToolsValidationState.NOT_RUN


def _mcp_tools_status_response(data: dict[str, Any], *, status_value: str) -> McpToolsValidateResponse:
    return McpToolsValidateResponse(
        status=status_value,
        validation_state=_mcp_tools_validation_state(data.get("validation_state")),
        profile_id=_safe_int_or_none(data.get("profile_id")),
        assignment_id=_safe_int_or_none(data.get("assignment_id")),
        catalog_version=str(data["catalog_version"]) if data.get("catalog_version") is not None else None,
        selected_pack_ids=_safe_str_list(data.get("selected_pack_ids")),
        selected_addon_ids=_safe_str_list(data.get("selected_addon_ids")),
        effective_tool_count=_safe_int_or_none(data.get("effective_tool_count")),
        validated_at=str(data["validated_at"]) if data.get("validated_at") is not None else None,
        validation_message=(str(data["validation_message"]) if data.get("validation_message") is not None else None),
        last_validation_run_id=(
            str(data["last_validation_run_id"]) if data.get("last_validation_run_id") is not None else None
        ),
        sample_tool_name=str(data["sample_tool_name"]) if data.get("sample_tool_name") is not None else None,
        external_status=str(data["external_status"]) if data.get("external_status") is not None else None,
    )


def _mcp_tools_validation_response(result: McpToolsValidationResult) -> McpToolsValidateResponse:
    return McpToolsValidateResponse(
        status=result.status,
        validation_state=_mcp_tools_validation_state(result.validation_state),
        profile_id=result.profile_id,
        assignment_id=result.assignment_id,
        catalog_version=result.catalog_version,
        selected_pack_ids=result.selected_pack_ids,
        selected_addon_ids=result.selected_addon_ids,
        effective_tool_count=result.effective_tool_count,
        validated_at=result.validated_at,
        validation_message=result.validation_message,
        last_validation_run_id=result.last_validation_run_id,
        sample_tool_name=result.sample_tool_name,
        external_status=result.external_status,
    )


def _install_plan_background_payload(install_plan: InstallPlan) -> dict[str, Any]:
    payload = model_dump_compat(install_plan)
    embeddings = payload.get("embeddings")
    if (
        isinstance(embeddings, dict)
        and not embeddings.get("custom")
        and embeddings.get("trusted_custom_model_acknowledged") is False
    ):
        embeddings.pop("trusted_custom_model_acknowledged", None)
    return payload


def _reject_setup_lifecycle_config_updates(updates: dict[str, dict[str, Any]]) -> None:
    for section, section_updates in updates.items():
        if section.lower() != setup_manager.SETUP_SECTION.lower():
            continue
        for key in section_updates:
            if key.lower() in _SETUP_LIFECYCLE_CONFIG_KEYS:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="setup_lifecycle_flags_not_allowed",
                )


async def _complete_setup_flow(
    payload: SetupCompleteRequest,
    background_tasks: BackgroundTasks,
) -> SetupCompleteResponse:
    try:
        await _run_first_run_store_call(lambda store: store.validate_completion_ready())
        plan_requested = False
        if payload.install_plan and not payload.install_plan.is_empty():
            plan_requested = True
            plan_dict = _install_plan_background_payload(payload.install_plan)
            background_tasks.add_task(install_manager.execute_install_plan, plan_dict)

        if payload.disable_first_time_setup:
            await asyncio.to_thread(
                setup_manager.update_config,
                {setup_manager.SETUP_SECTION: {"enable_first_time_setup": False}},
                create_backup=False,
            )

        await _run_first_run_store_call(
            lambda store: store.mark_completed_with_legacy_flag(
                mark_legacy_complete=lambda: setup_manager.mark_setup_completed(True),
            )
        )
    except InvalidFirstRunTransition as exc:
        raise _completion_conflict(str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 - public response must stay sanitized
        logger.exception("Failed to persist setup completion")
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist setup completion.",
        ) from exc

    _refresh_runtime_config_cache("setup completion")

    return SetupCompleteResponse(
        success=True,
        message="Setup marked as complete. Restart the server to load new configuration.",
        requires_restart=True,
        install_plan_submitted=plan_requested,
    )


class AudioBundleProvisionRequest(BaseModel):
    bundle_id: str = Field(..., min_length=1, description="Curated audio bundle identifier to provision.")
    resource_profile: str = Field(
        DEFAULT_AUDIO_RESOURCE_PROFILE,
        min_length=1,
        description="Selected resource profile within the curated audio bundle.",
    )
    safe_rerun: bool = Field(
        False,
        description="If true, skip bundle installation only when all expected install steps were previously completed.",
    )
    tts_choice: str | None = Field(
        None,
        description="Optional curated TTS choice for profiles that expose multiple curated TTS engines.",
    )


class AudioBundleVerificationRequest(BaseModel):
    bundle_id: str = Field(..., min_length=1, description="Curated audio bundle identifier to verify.")
    resource_profile: str = Field(
        DEFAULT_AUDIO_RESOURCE_PROFILE,
        min_length=1,
        description="Selected resource profile within the curated audio bundle.",
    )
    tts_choice: str | None = Field(
        None,
        description="Optional curated TTS choice for profiles that expose multiple curated TTS engines.",
    )


class AudioPackExportRequest(BaseModel):
    bundle_id: str = Field(..., min_length=1, description="Curated audio bundle identifier to export.")
    resource_profile: str = Field(
        DEFAULT_AUDIO_RESOURCE_PROFILE,
        min_length=1,
        description="Selected resource profile within the curated audio bundle.",
    )
    pack_name: str | None = Field(
        None,
        description="Optional filename-friendly pack name for the generated audio pack manifest.",
    )
    pack_path: str | None = Field(
        None,
        description="Optional path to write the generated audio pack manifest.",
    )
    tts_choice: str | None = Field(
        None,
        description="Optional curated TTS choice for profiles that expose multiple curated TTS engines.",
    )

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_pack_path(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("pack_name") and data.get("pack_path"):
            payload = dict(data)
            payload["pack_name"] = _legacy_pack_name(payload["pack_path"])
            return payload
        return data


class AudioPackImportRequest(BaseModel):
    pack_name: str = Field(
        ...,
        min_length=1,
        description="JSON filename inside the setup-managed audio_packs directory.",
    )

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_pack_path(cls, data: Any) -> Any:
        if isinstance(data, dict) and not data.get("pack_name") and data.get("pack_path"):
            payload = dict(data)
            payload["pack_name"] = _legacy_pack_name(payload["pack_path"])
            return payload
        return data


async def require_admin_and_system_configure(
    principal: AuthPrincipal = Depends(get_auth_principal),  # noqa: B008
) -> AuthPrincipal:
    """
    Combined dependency that enforces an admin-style principal and reuses the
    SYSTEM_CONFIGURE permission gate while resolving the AuthPrincipal once.

    Semantics:
    - Principals with ``is_admin=True`` are allowed regardless of an explicit
      SYSTEM_CONFIGURE grant (matching other admin surfaces).
    - Other principals must hold the ``admin`` role and the SYSTEM_CONFIGURE
      permission to pass.
    """
    role_checker = RequireRole("admin")
    perm_checker = RequirePermission(SYSTEM_CONFIGURE)

    principal = await role_checker(principal)
    principal = await perm_checker(principal)
    return principal


def _audio_pack_compatibility(machine_profile: audio_profile_service.MachineProfile | dict[str, Any]) -> dict[str, str]:
    """Project machine-profile data into the portable manifest compatibility shape."""
    payload = model_dump_compat(machine_profile)
    return {
        "platform": str(payload.get("platform") or ""),
        "arch": str(payload.get("arch") or ""),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
    }


def _normalize_audio_pack_name(pack_name: str) -> str:
    """Normalize a managed audio pack filename before resolving it under the setup pack directory."""
    try:
        return audio_pack_service.normalize_audio_pack_name(pack_name)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


def _raise_audio_bundle_lookup_not_found(exc: KeyError) -> None:
    raise HTTPException(status.HTTP_404_NOT_FOUND, detail=AUDIO_BUNDLE_NOT_FOUND_DETAIL) from exc


@router.get("/status", openapi_extra={"security": []}, response_model=SetupStatusResponse)
async def get_setup_status(_guard: None = Depends(require_local_setup_access)) -> SetupStatusResponse:
    """Return setup availability and placeholder diagnostics."""
    return setup_manager.get_status_snapshot()


@router.get("/first-run/state", openapi_extra={"security": []}, response_model=FirstRunStateResponse)
async def get_first_run_state(
    request: Request, _guard: None = Depends(require_local_setup_access),
) -> FirstRunStateResponse:
    """Return safe progress, preserving local model IDs for verified configuration admins."""
    allow_model_paths = False
    try:
        principal = await _auth_deps.get_auth_principal(request)
        allow_model_paths = _has_system_configure_permission(principal)
    except HTTPException as exc:
        if exc.status_code not in {401, 403}:
            raise
    state = await _run_first_run_store_call(lambda store: store.load())
    return _public_first_run_state(state, allow_local_model_paths=allow_model_paths)


@router.get("/first-run/metadata", openapi_extra={"security": []}, response_model=FirstRunMetadataResponse)
async def get_first_run_metadata(
    request: Request,
    _guard: None = Depends(require_local_setup_access),
) -> FirstRunMetadataResponse:
    return build_first_run_metadata(request)


@router.get(
    "/first-run/providers/catalog",
    openapi_extra={"security": []},
    response_model=SetupProviderCatalogResponse,
)
async def get_first_run_provider_catalog(
    _guard: None = Depends(require_local_setup_access),
) -> SetupProviderCatalogResponse:
    return get_setup_provider_catalog()


@router.get(
    "/first-run/mcp-tools/catalog",
    openapi_extra={"security": []},
    response_model=McpToolsCatalogResponse,
)
async def get_first_run_mcp_tools_catalog(
    _guard: None = Depends(_require_mcp_tools_catalog_access),
    _rate_limit: None = Depends(check_rate_limit),
    service: SetupMcpToolsService = Depends(get_setup_mcp_tools_service),
) -> McpToolsCatalogResponse:
    """Return the first-run MCP tool pack catalog with saved selections."""

    state = await _run_first_run_store_call(lambda store: store.load())
    selected_pack_ids = _safe_str_list(_mcp_tools_step_data_from_state(state).get("selected_pack_ids"))
    catalog = build_mcp_tools_catalog(
        tool_entries=await service.tool_registry.list_entries(),
        selected_pack_ids=selected_pack_ids,
    )
    return McpToolsCatalogResponse.model_validate(catalog)


@router.post(
    "/first-run/mcp-tools/apply",
    openapi_extra={"security": []},
    response_model=McpToolsApplyResponse,
)
async def apply_first_run_mcp_tools(
    payload: McpToolsApplyRequest,
    _guard: AuthPrincipal | None = Depends(_require_mcp_tools_setup_or_admin_access),
    _rate_limit: None = Depends(check_rate_limit),
    service: SetupMcpToolsService = Depends(get_setup_mcp_tools_service),
) -> McpToolsApplyResponse:
    """Apply the selected first-run MCP tool packs to MCP Hub."""

    state = await _run_first_run_store_call(lambda store: store.load())
    _raise_if_terminal_first_run_state(state)
    _preflight_mcp_tools_apply_payload(payload)
    try:
        result = await service.apply_selection(
            state=state,
            request=_service_mcp_tools_apply_request(payload),
            actor_id=_guard.user_id if _guard is not None else None,
        )
    except (BadRequestError, ValueError) as exc:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail=_public_validation_error_detail(exc, "invalid_mcp_tools_selection"),
        ) from exc

    if result.status == "conflict":
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            detail=model_dump_compat(_mcp_tools_apply_response(result)),
        )

    try:
        await _run_first_run_store_call(
            lambda store: store.update_step("mcp_tools", _safe_mcp_tools_step_payload(result.step_payload))
        )
    except InvalidFirstRunTransition as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return _mcp_tools_apply_response(result)


@router.post(
    "/first-run/mcp-tools/validate",
    openapi_extra={"security": []},
    response_model=McpToolsValidateResponse,
)
async def validate_first_run_mcp_tools(
    payload: McpToolsValidateRequest,
    _guard: AuthPrincipal | None = Depends(_require_mcp_tools_setup_or_admin_access),
    _rate_limit: None = Depends(check_rate_limit),
    service: SetupMcpToolsService = Depends(get_setup_mcp_tools_service),
) -> McpToolsValidateResponse:
    """Validate the saved first-run MCP tool pack selection."""

    del payload
    setup_completed = bool(setup_manager.get_status_snapshot().get("setup_completed"))
    state = await _run_first_run_store_call(lambda store: store.load())
    if not setup_completed:
        _raise_if_terminal_first_run_state(state)
    data = _require_saved_mcp_tools_selection(state)
    result = await service.validate_selection(saved_state=data)
    if setup_completed:
        return _mcp_tools_validation_response(result)

    validation_payload = _safe_mcp_tools_step_payload(result.step_payload)
    try:
        updated = await _run_first_run_store_call(lambda store: store.update_step("mcp_tools", validation_payload))
    except InvalidFirstRunTransition as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return _mcp_tools_status_response(
        _mcp_tools_step_data_from_state(updated),
        status_value=result.status,
    )


@router.post(
    "/first-run/providers",
    openapi_extra={"security": []},
    response_model=SetupProviderSaveResponse,
)
async def save_first_run_provider(
    payload: SetupProviderSaveRequest,
    _guard: None = Depends(_require_first_run_write_access),
) -> SetupProviderSaveResponse:
    provider_key = payload.provider_key.strip().lower()
    entry = get_setup_provider_entry(provider_key)
    if entry is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="unknown_setup_provider")
    if entry.base_url_field and payload.base_url is not None:
        base_url = payload.base_url.strip()
        if not _is_public_provider_base_url(base_url):
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                detail="Provider base URL must use HTTP(S) without credentials, query parameters, or fragments.",
            )
        payload = payload.model_copy(update={"base_url": base_url})

    credential_configured = False
    if entry.api_key_field:
        normalized_api_key = payload.api_key.strip() if payload.api_key is not None else ""
        if normalized_api_key:
            payload = payload.model_copy(update={"api_key": normalized_api_key})
            credential_configured = True
        elif await _is_secret_configured(entry.config_section, entry.api_key_field):
            payload = payload.model_copy(update={"api_key": None})
            credential_configured = True
        elif entry.provider_type is SetupProviderType.HOSTED_API_KEY:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="provider_api_key_required")
        elif payload.api_key is not None:
            payload = payload.model_copy(update={"api_key": None})

    updates = _provider_config_updates(payload)
    if not updates:
        return SetupProviderSaveResponse(
            provider_key=provider_key,
            status=SetupProviderSaveStatus.FAILED,
            failure_category="no_updates",
            message="No provider settings were supplied.",
        )

    try:
        setup_manager.update_config(updates)
    except Exception as exc:  # noqa: BLE001 - public response must stay sanitized
        logger.warning(
            "Provider setup config write failed for {}: {}",
            provider_key,
            type(exc).__name__,
        )
        return SetupProviderSaveResponse(
            provider_key=provider_key,
            status=SetupProviderSaveStatus.FAILED,
            masked_api_key=mask_secret(payload.api_key) if payload.api_key is not None else None,
            credential_configured=False,
            base_url=payload.base_url,
            model=payload.model,
            make_default=payload.make_default,
            failure_category="config_write_failed",
            message="Provider settings could not be saved.",
        )

    if not _refresh_runtime_config_cache(f"provider setup save for {provider_key}"):
        return SetupProviderSaveResponse(
            provider_key=provider_key,
            status=SetupProviderSaveStatus.SAVED,
            masked_api_key=mask_secret(payload.api_key) if payload.api_key is not None else None,
            credential_configured=credential_configured,
            base_url=payload.base_url,
            model=payload.model,
            make_default=payload.make_default,
            requires_restart=True,
            failure_category="config_cache_refresh_failed",
            message="Provider settings were saved, but a restart is required before they are active.",
        )

    return SetupProviderSaveResponse(
        provider_key=provider_key,
        status=SetupProviderSaveStatus.SAVED,
        masked_api_key=mask_secret(payload.api_key) if payload.api_key is not None else None,
        credential_configured=credential_configured,
        base_url=payload.base_url,
        model=payload.model,
        make_default=payload.make_default,
    )


@router.post(
    "/first-run/providers/validate",
    openapi_extra={"security": []},
    response_model=SetupProviderValidationResponse,
)
async def validate_first_run_provider(
    payload: SetupProviderSaveRequest,
    _guard: None = Depends(_require_first_run_write_access),
) -> SetupProviderValidationResponse:
    provider_key = payload.provider_key.strip().lower()
    entry = get_setup_provider_entry(provider_key)
    if entry is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="unknown_setup_provider")
    if entry.provider_type is SetupProviderType.HOSTED_API_KEY:
        return validate_hosted_provider_credentials(
            HostedProviderValidationRequest(
                provider_key=provider_key,
                api_key=payload.api_key,
            )
        )
    if payload.base_url is None or not payload.base_url.strip():
        return SetupProviderValidationResponse(
            provider_key=provider_key,
            status="failed",
            failure_category=FAILURE_LOCAL_PROVIDER_UNREACHABLE,
            message="Local provider endpoint is required.",
        )

    normalized_payload = LocalEndpointValidationRequest(
        provider_key=provider_key,
        base_url=payload.base_url.strip(),
        model=payload.model,
        api_key=payload.api_key,
    )
    try:
        configured_endpoint = _egress.ConfiguredEndpointScope.from_url(normalized_payload.base_url)
    except ValueError:
        return SetupProviderValidationResponse(
            provider_key=provider_key,
            status="failed",
            failure_category=FAILURE_LOCAL_PROVIDER_UNREACHABLE,
            message="Local provider endpoint is unreachable.",
        )
    if provider_key == "koboldcpp":
        return await _provider_validation.validate_native_kobold_endpoint(
            normalized_payload,
            configured_endpoint=configured_endpoint,
        )
    return await _provider_validation.validate_local_openai_endpoint(
        normalized_payload,
        configured_endpoint=configured_endpoint,
    )


@router.post(
    "/first-run/first-chat",
    openapi_extra={"security": []},
    response_model=FirstChatVerifyResponse,
)
async def verify_first_run_first_chat(
    payload: FirstChatVerifyRequest,
    _guard: None = Depends(_require_first_run_write_access),
) -> FirstChatVerifyResponse:
    _require_safe_first_chat_request_metadata(provider=payload.provider, model=payload.model)
    result = await _first_chat_verifier.verify_first_chat(
        provider=payload.provider,
        model=payload.model,
        prompt=payload.prompt,
    )
    response = FirstChatVerifyResponse.model_validate(model_dump_compat(result))
    if response.status != "ready":
        return response

    try:
        _require_safe_first_chat_request_metadata(provider=response.provider, model=response.model)
        response.response_id = _safe_public_first_chat_metadata_value(response.response_id)
        await _run_first_run_store_call(
            lambda store: store.record_first_chat_success(
                provider=response.provider,
                model=response.model,
                response_id=response.response_id,
            )
        )
    except InvalidFirstRunTransition as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return response


@router.post(
    "/first-run/ingest-defaults",
    openapi_extra={"security": []},
    response_model=FirstRunStepSaveResponse,
)
async def save_first_run_ingest_defaults(
    payload: IngestDefaultsRequest,
    _guard: None = Depends(_require_first_run_write_access),
) -> FirstRunStepSaveResponse:
    try:
        await _run_first_run_store_call(
            lambda store: store.update_step("ingest_defaults", _safe_ingest_defaults_payload(payload))
        )
    except InvalidFirstRunTransition as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return _first_run_step_saved("ingest_defaults")


@router.post(
    "/first-run/audio-defaults",
    openapi_extra={"security": []},
    response_model=FirstRunStepSaveResponse,
)
async def save_first_run_audio_defaults(
    payload: AudioDefaultsRequest,
    _guard: None = Depends(_require_first_run_write_access),
) -> FirstRunStepSaveResponse:
    try:
        await _run_first_run_store_call(
            lambda store: store.update_step("audio_defaults", _safe_step_payload("audio_defaults", payload))
        )
    except InvalidFirstRunTransition as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return _first_run_step_saved("audio_defaults")


@router.post(
    "/first-run/optional-advanced",
    openapi_extra={"security": []},
    response_model=FirstRunStepSaveResponse,
)
async def save_first_run_optional_advanced(
    payload: OptionalAdvancedRequest,
    _guard: None = Depends(_require_first_run_write_access),
) -> FirstRunStepSaveResponse:
    try:
        await _run_first_run_store_call(
            lambda store: store.update_step(
                "optional_advanced",
                _safe_step_payload("optional_advanced", payload),
            )
        )
    except InvalidFirstRunTransition as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return _first_run_step_saved("optional_advanced")


@router.post(
    "/first-run/complete",
    openapi_extra={"security": []},
    response_model=SetupCompleteResponse,
)
async def complete_first_run(
    payload: FirstRunCompleteRequest,
    background_tasks: BackgroundTasks,
    _guard: None = Depends(_require_first_run_write_access),
) -> SetupCompleteResponse:
    try:
        await _run_first_run_store_call(lambda store: _acknowledge_first_run_steps(store, payload.acknowledged_steps))
    except InvalidFirstRunTransition as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return await _complete_setup_flow(SetupCompleteRequest(), background_tasks)


@router.post("/first-run/state", openapi_extra={"security": []}, response_model=FirstRunStateResponse)
async def update_first_run_state(
    payload: FirstRunStepUpdateRequest,
    _guard: None = Depends(_require_first_run_write_access),
) -> FirstRunStateResponse:
    validated_data = _validated_public_first_run_step_data(payload.step, payload.data)
    try:
        state = await _run_first_run_store_call(lambda store: store.update_step(payload.step, validated_data))
        return _public_first_run_state(state)
    except InvalidFirstRunTransition as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post("/first-run/skip", openapi_extra={"security": []}, response_model=FirstRunStateResponse)
async def skip_first_run(
    payload: FirstRunSkipRequest,
    _guard: None = Depends(_require_first_run_write_access),
) -> FirstRunStateResponse:
    try:
        safe_reason = _safe_first_run_skip_reason(payload.reason)
        state = await _run_first_run_store_call(lambda store: store.mark_skipped(reason=safe_reason))
        return _public_first_run_state(state)
    except InvalidFirstRunTransition as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get("/config", openapi_extra={"security": []})
async def get_setup_config(_guard: None = Depends(require_local_setup_access)) -> dict[str, Any]:
    """Return the current configuration grouped by section for the setup UI."""
    status_snapshot = setup_manager.get_status_snapshot()
    if not status_snapshot["enabled"]:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Setup flow not enabled in config.txt")

    if not status_snapshot["needs_setup"]:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            detail="Setup already completed. Toggle enable_first_time_setup to revisit the wizard.",
        )

    return setup_manager.get_config_snapshot()


@router.get(
    "/install-status",
    openapi_extra={"security": []},
    response_model=SetupInstallStatusResponse,
)
async def get_install_status(_guard: None = Depends(require_local_setup_access)) -> SetupInstallStatusResponse:
    """Return the current installation plan progress if available."""

    return _get_audio_install_status()


def _ensure_audio_installer_available(*, allow_completed_when_disabled: bool) -> None:
    """Validate whether audio installer actions should remain available."""
    status_snapshot = setup_manager.get_status_snapshot()
    if status_snapshot["enabled"]:
        return

    if allow_completed_when_disabled and (status_snapshot.get("setup_completed") or status_snapshot.get("completed")):
        return

    raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Setup flow not enabled in config.txt")


def _get_audio_install_status(*, allow_completed_when_disabled: bool = False) -> dict[str, Any]:
    """Return the current audio install status payload used by legacy and admin routes."""
    _ensure_audio_installer_available(allow_completed_when_disabled=allow_completed_when_disabled)

    install_status = install_manager.get_install_status_snapshot()
    if not install_status:
        return JSONResponse({"status": "idle"})

    return JSONResponse(_sanitize_setup_payload(install_status))


def _ensure_setup_readiness_available(
    status_snapshot: dict[str, Any],
    *,
    allow_completed_when_disabled: bool = False,
) -> None:
    """Validate whether first-run setup readiness routes should be visible."""

    if status_snapshot["enabled"]:
        if status_snapshot["needs_setup"] or allow_completed_when_disabled:
            return
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            detail="Setup already completed. Use the admin setup readiness endpoints.",
        )

    if allow_completed_when_disabled and (status_snapshot.get("setup_completed") or status_snapshot.get("completed")):
        return

    raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Setup flow not enabled in config.txt")


def _build_setup_readiness_profiles_payload(
    *,
    allow_completed_when_disabled: bool = False,
) -> dict[str, Any]:
    """Build the read-only first-run setup readiness profile/status payload."""

    status_snapshot = setup_manager.get_status_snapshot()
    _ensure_setup_readiness_available(
        status_snapshot,
        allow_completed_when_disabled=allow_completed_when_disabled,
    )
    recommendations = _build_audio_recommendations_response(
        prefer_offline_runtime=True,
        allow_hosted_fallbacks=True,
        allow_completed_when_disabled=allow_completed_when_disabled,
    )
    payload = build_readiness_profiles(
        setup_status=status_snapshot,
        config_snapshot=setup_manager.get_config_snapshot(),
        audio_recommendations=recommendations,
    )
    payload["overlays"] = list(payload.get("active_overlays", []))
    return _merge_setup_readiness_store_payload(payload)


def _build_setup_readiness_status_base_payload(
    *,
    allow_completed_when_disabled: bool = False,
) -> dict[str, Any]:
    """Build the lightweight pollable readiness status payload without recommendation work."""

    status_snapshot = setup_manager.get_status_snapshot()
    _ensure_setup_readiness_available(
        status_snapshot,
        allow_completed_when_disabled=allow_completed_when_disabled,
    )
    setup_mode = "first_run" if status_snapshot.get("needs_setup") else "admin"
    overlays = ["requires_admin"] if not status_snapshot.get("needs_setup") else []
    return {
        "setup_access": {
            "mode": setup_mode,
            "needs_setup": bool(status_snapshot.get("needs_setup")),
            "setup_completed": bool(status_snapshot.get("setup_completed")),
            "remote_access_active": bool(status_snapshot.get("remote_access_active")),
        },
        "lane_ids": list(LANE_IDS),
        "supported_statuses": list(LANE_STATUSES),
        "supported_overlays": list(OVERLAY_IDS),
        "active_overlays": overlays,
        "overlays": list(overlays),
        "readiness_status": "not_started",
        "operation_id": None,
        "operation_status": None,
        "errors": [],
    }


async def _build_setup_readiness_status_payload(
    *,
    allow_completed_when_disabled: bool = False,
) -> dict[str, Any]:
    """Build a lightweight readiness status payload for frequent polling."""

    return await _merge_setup_readiness_store_payload_async(
        _build_setup_readiness_status_base_payload(
            allow_completed_when_disabled=allow_completed_when_disabled,
        )
    )


def _merge_setup_readiness_record_payload(payload: dict[str, Any], readiness: dict[str, Any]) -> dict[str, Any]:
    """Overlay one persisted readiness record onto a profile or status payload."""

    if readiness.get("status") == "not_started":
        return payload

    merged = dict(payload)
    merged["readiness_status"] = readiness.get("status")
    merged["selected_profile_id"] = readiness.get("selected_profile_id")
    merged["operation_id"] = readiness.get("operation_id")
    merged["operation_status"] = readiness.get("operation_status")
    merged["last_preview"] = readiness.get("last_preview")
    merged["last_provision"] = readiness.get("last_provision")
    merged["errors"] = readiness.get("errors", [])
    if readiness.get("lanes"):
        merged["lanes"] = readiness["lanes"]
    merged["overlays"] = list(dict.fromkeys([*merged.get("overlays", []), *readiness.get("overlays", [])]))
    return merged


def _merge_setup_readiness_store_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Overlay persisted preview/provision status onto the profile/status payload."""

    store = readiness_store.get_setup_readiness_store()
    readiness = store.load()
    return _merge_setup_readiness_record_payload(payload, readiness)


async def _load_setup_readiness(
    store: readiness_store.SetupReadinessStore,
) -> dict[str, Any]:
    return await asyncio.to_thread(store.load)


async def _save_setup_readiness(
    store: readiness_store.SetupReadinessStore,
    readiness: dict[str, Any],
) -> dict[str, Any]:
    return await asyncio.to_thread(store.save, readiness)


async def _update_setup_readiness(
    store: readiness_store.SetupReadinessStore,
    **fields: Any,
) -> dict[str, Any]:
    return await asyncio.to_thread(store.update, **fields)


async def _update_setup_config(config_updates: dict[str, dict[str, Any]]) -> Path | None:
    return await asyncio.to_thread(setup_manager.update_config, config_updates)


async def _merge_setup_readiness_store_payload_async(payload: dict[str, Any]) -> dict[str, Any]:
    """Async-safe status merge that keeps store writes off the event loop."""

    store = readiness_store.get_setup_readiness_store()
    readiness = await _load_setup_readiness(store)
    readiness = await _refresh_setup_readiness_operation_status_async(readiness, store)
    return _merge_setup_readiness_record_payload(payload, readiness)


def _readiness_status_for_completed_install(
    readiness: dict[str, Any],
    install_status: dict[str, Any],
) -> str:
    """Derive final readiness after installer completion without promoting warnings to ready."""

    if install_status.get("errors") or readiness.get("errors") or readiness.get("overlays"):
        return "ready_with_warnings"
    return "ready"


async def _refresh_setup_readiness_operation_status_async(
    readiness: dict[str, Any],
    store: readiness_store.SetupReadinessStore,
) -> dict[str, Any]:
    """Async-safe installer status refresh for pollable readiness endpoints."""

    if readiness.get("operation_status") not in {"queued", "running"}:
        return readiness

    last_provision = readiness.get("last_provision")
    expected_plan = last_provision.get("install_plan") if isinstance(last_provision, dict) else None
    if not expected_plan:
        return readiness

    install_status = install_manager.get_install_status_snapshot()
    if not install_status or install_status.get("plan") != expected_plan:
        return readiness

    installer_status = install_status.get("status")
    operation_status = readiness.get("operation_status")
    readiness_status = readiness.get("status")
    if installer_status == "in_progress":
        operation_status = "running"
        readiness_status = "provisioning"
    elif installer_status == "completed":
        operation_status = "completed"
        readiness_status = _readiness_status_for_completed_install(readiness, install_status)
    elif installer_status == "failed":
        operation_status = "failed"
        readiness_status = "failed"

    if operation_status == readiness.get("operation_status") and readiness_status == readiness.get("status"):
        return readiness

    last_provision = dict(last_provision)
    last_provision["operation_status"] = operation_status
    last_provision["install_status"] = install_status
    return await _update_setup_readiness(
        store,
        status=readiness_status,
        operation_status=operation_status,
        last_provision=last_provision,
        errors=install_status.get("errors", []),
    )


def _new_setup_readiness_preview_id() -> str:
    return f"preview-{uuid.uuid4().hex}"


def _new_setup_readiness_operation_id() -> str:
    return f"setup-readiness-{uuid.uuid4().hex}"


def _resolve_setup_readiness_profile_selection(
    selection: Any,
    *,
    allow_completed_when_disabled: bool = False,
) -> dict[str, Any]:
    """Expand a curated profile-only selection into concrete lane inputs."""

    payload = model_dump_compat(selection, exclude_none=True)
    if payload.get("lanes"):
        return payload

    profile_id = str(payload.get("profile_id") or "").strip()
    if not profile_id:
        return payload

    profiles_payload = _build_setup_readiness_profiles_payload(
        allow_completed_when_disabled=allow_completed_when_disabled,
    )
    profile = next(
        (
            item
            for item in profiles_payload.get("profiles", [])
            if isinstance(item, dict) and item.get("profile_id") == profile_id
        ),
        None,
    )
    if not profile:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown setup readiness profile: {profile_id}",
        )

    resolved = dict(payload)
    resolved["lanes"] = profile.get("lanes") or {}
    return resolved


def _preview_lanes_as_list(preview: dict[str, Any]) -> list[dict[str, Any]]:
    lanes = preview.get("lanes") or {}
    return [lane for lane in lanes.values() if isinstance(lane, dict)]


def _preview_has_blockers(preview: dict[str, Any]) -> bool:
    return any(lane.get("status") == "blocked" for lane in _preview_lanes_as_list(preview))


def _provision_lanes_from_preview(preview: dict[str, Any], *, install_plan_submitted: bool) -> list[dict[str, Any]]:
    lanes: list[dict[str, Any]] = []
    for lane in _preview_lanes_as_list(preview):
        lane_payload = dict(lane)
        if lane_payload.get("status") == "previewed" and install_plan_submitted:
            lane_payload["status"] = "provisioning"
        lanes.append(lane_payload)
    return lanes


def _secret_config_keys_from_preview(preview: dict[str, Any]) -> set[tuple[str, str]]:
    """Return config update keys that correspond to submitted secret fields."""

    secret_keys: set[tuple[str, str]] = set()
    for field in preview.get("secret_fields") or []:
        if not isinstance(field, dict) or field.get("state") != "submitted":
            continue
        section = str(field.get("section") or "").strip()
        key = str(field.get("key") or "").strip()
        if section and key:
            secret_keys.add((section, key))
    return secret_keys


def _raise_if_preview_lost_submitted_secrets(preview: dict[str, Any]) -> None:
    """Reject provisioning previews that acknowledge secrets without retaining values."""

    config_updates = preview.get("config_updates") or {}
    missing = [
        f"{section}.{key}"
        for section, key in sorted(_secret_config_keys_from_preview(preview))
        if key not in (config_updates.get(section) or {})
    ]
    if missing:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail=(
                "Submitted secret values are not retained after preview. "
                "Re-submit the readiness selection during provisioning."
            ),
        )


def _stored_setup_readiness_preview(preview: dict[str, Any]) -> dict[str, Any]:
    """Return a preview payload safe for persistence in the readiness store."""

    stored = dict(preview)
    config_updates = {
        section: dict(updates)
        for section, updates in (preview.get("config_updates") or {}).items()
        if isinstance(updates, dict)
    }
    for section, key in _secret_config_keys_from_preview(preview):
        section_updates = config_updates.get(section)
        if not section_updates:
            continue
        section_updates.pop(key, None)
        if not section_updates:
            config_updates.pop(section, None)
    stored["config_updates"] = config_updates
    return stored


def _readiness_status_after_provision(preview: dict[str, Any], *, install_plan_submitted: bool) -> str:
    if install_plan_submitted:
        return "provisioning"
    if preview.get("overlays"):
        return "ready_with_warnings"
    return "ready"


def _resolve_setup_readiness_preview(
    payload: SetupReadinessProvisionRequest,
    store: readiness_store.SetupReadinessStore,
    *,
    allow_completed_when_disabled: bool = False,
) -> dict[str, Any]:
    """Return the preview payload selected for provisioning."""

    if payload.selection:
        selection = _resolve_setup_readiness_profile_selection(
            payload.selection,
            allow_completed_when_disabled=allow_completed_when_disabled,
        )
        preview = preview_readiness_selection(selection, include_secret_config_updates=True)
        preview["preview_id"] = _new_setup_readiness_preview_id()
        return preview

    preview_id = (payload.preview_id or "").strip()
    stored_preview = store.load().get("last_preview")
    if not preview_id or not isinstance(stored_preview, dict) or stored_preview.get("preview_id") != preview_id:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="A current readiness preview is required before provisioning.",
        )
    preview = dict(stored_preview)
    _raise_if_preview_lost_submitted_secrets(preview)
    return preview


def _resolve_setup_readiness_verification_selection(
    payload: SetupReadinessVerifyRequest,
    store: readiness_store.SetupReadinessStore,
    *,
    allow_completed_when_disabled: bool = False,
) -> dict[str, Any]:
    """Return an inline or stored readiness selection for explicit verification."""

    if payload.selection:
        return _resolve_setup_readiness_profile_selection(
            payload.selection,
            allow_completed_when_disabled=allow_completed_when_disabled,
        )

    stored_preview = store.load().get("last_preview")
    preview_id = (payload.preview_id or "").strip()
    if isinstance(stored_preview, dict) and (not preview_id or stored_preview.get("preview_id") == preview_id):
        return dict(stored_preview)

    raise HTTPException(
        status.HTTP_400_BAD_REQUEST,
        detail="A readiness selection or current preview is required before verification.",
    )


@router.get("/audio/recommendations", openapi_extra={"security": []}, response_model=AudioRecommendationsResponse)
async def get_audio_recommendations(
    prefer_offline_runtime: bool = True,
    allow_hosted_fallbacks: bool = True,
    _guard: None = Depends(require_local_setup_access),
) -> AudioRecommendationsResponse:
    """Return machine profile information and ranked audio setup bundle recommendations."""

    return _build_audio_recommendations_response(
        prefer_offline_runtime=prefer_offline_runtime,
        allow_hosted_fallbacks=allow_hosted_fallbacks,
    )


@router.get("/readiness/profiles", openapi_extra={"security": []})
async def get_setup_readiness_profiles(
    _guard: None = Depends(require_local_setup_access),
) -> dict[str, Any]:
    """Return first-run setup readiness profiles and current lane summaries."""

    return _build_setup_readiness_profiles_payload()


@router.get("/readiness/status", openapi_extra={"security": []})
async def get_setup_readiness_status(
    _guard: None = Depends(require_local_setup_access),
) -> dict[str, Any]:
    """Return the current first-run setup readiness status snapshot."""

    return await _build_setup_readiness_status_payload()


@router.post(
    "/readiness/preview",
    openapi_extra={"security": []},
    response_model=SetupReadinessPreviewResponse,
)
async def preview_setup_readiness(
    payload: SetupReadinessPreviewRequest,
    _guard: None = Depends(require_local_setup_access),
    _rate_limit: None = Depends(check_rate_limit),
) -> SetupReadinessPreviewResponse:
    """Preview setup readiness changes without writing config or provisioning assets."""

    return await _preview_setup_readiness(payload)


async def _preview_setup_readiness(
    payload: SetupReadinessPreviewRequest,
    *,
    allow_completed_when_disabled: bool = False,
) -> dict[str, Any]:
    """Shared first-run/admin readiness preview implementation."""

    status_snapshot = setup_manager.get_status_snapshot()
    _ensure_setup_readiness_available(
        status_snapshot,
        allow_completed_when_disabled=allow_completed_when_disabled,
    )
    selection = _resolve_setup_readiness_profile_selection(
        payload,
        allow_completed_when_disabled=allow_completed_when_disabled,
    )
    preview = preview_readiness_selection(selection)
    preview["preview_id"] = _new_setup_readiness_preview_id()
    await _save_setup_readiness(
        readiness_store.get_setup_readiness_store(),
        {
            "status": "previewed",
            "selected_profile_id": preview.get("profile_id"),
            "lanes": _preview_lanes_as_list(preview),
            "overlays": preview.get("overlays", []),
            "last_preview": preview,
        },
    )
    return preview


@router.post(
    "/readiness/provision",
    openapi_extra={"security": []},
    response_model=SetupReadinessProvisionResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def provision_setup_readiness(
    payload: SetupReadinessProvisionRequest,
    background_tasks: BackgroundTasks,
    _guard: None = Depends(require_local_setup_access),
    _rate_limit: None = Depends(check_rate_limit),
) -> JSONResponse:
    """Persist previewed config changes and queue any selected setup provisioning work."""

    return await _provision_setup_readiness(payload, background_tasks)


async def _provision_setup_readiness(
    payload: SetupReadinessProvisionRequest,
    background_tasks: BackgroundTasks,
    *,
    allow_completed_when_disabled: bool = False,
) -> JSONResponse:
    """Shared first-run/admin readiness provisioning implementation."""

    status_snapshot = setup_manager.get_status_snapshot()
    _ensure_setup_readiness_available(
        status_snapshot,
        allow_completed_when_disabled=allow_completed_when_disabled,
    )
    if not payload.confirmed:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Provisioning requires explicit confirmation.")

    store = readiness_store.get_setup_readiness_store()
    preview = _resolve_setup_readiness_preview(
        payload,
        store,
        allow_completed_when_disabled=allow_completed_when_disabled,
    )
    if _preview_has_blockers(preview):
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            detail="Resolve blocked readiness lanes before provisioning.",
        )

    backup_path = None
    config_updates = preview.get("config_updates") or {}
    if config_updates:
        backup_path = await _update_setup_config(config_updates)

    install_plan = InstallPlan.model_validate(preview.get("install_plan") or {})
    install_plan_submitted = not install_plan.is_empty()
    install_plan_payload = model_dump_compat(install_plan)
    if install_plan_submitted:
        background_tasks.add_task(install_manager.execute_install_plan, _install_plan_background_payload(install_plan))

    operation_id = _new_setup_readiness_operation_id()
    operation_status = "queued" if install_plan_submitted else "completed"
    readiness_status = _readiness_status_after_provision(
        preview,
        install_plan_submitted=install_plan_submitted,
    )
    lanes = _provision_lanes_from_preview(preview, install_plan_submitted=install_plan_submitted)
    stored_preview = _stored_setup_readiness_preview(preview)
    provision_payload = {
        "operation_id": operation_id,
        "operation_status": operation_status,
        "status": readiness_status,
        "preview_id": preview.get("preview_id"),
        "install_plan_submitted": install_plan_submitted,
        "config_updates_applied": bool(config_updates),
        "backup_path": str(backup_path) if backup_path else None,
        "install_plan": install_plan_payload if install_plan_submitted else None,
    }
    saved = await _save_setup_readiness(
        store,
        {
            "status": readiness_status,
            "selected_profile_id": preview.get("profile_id"),
            "lanes": lanes,
            "overlays": preview.get("overlays", []),
            "last_preview": stored_preview,
            "last_provision": provision_payload,
            "operation_id": operation_id,
            "operation_status": operation_status,
        },
    )

    status_url = (
        "/api/v1/setup/admin/readiness/status" if allow_completed_when_disabled else "/api/v1/setup/readiness/status"
    )
    response = {
        "operation_id": operation_id,
        "operation_status": operation_status,
        "status_url": status_url,
        "status": saved["status"],
        "lanes": saved["lanes"],
        "overlays": saved["overlays"],
        "install_plan_submitted": install_plan_submitted,
        "config_updates_applied": bool(config_updates),
        "backup_path": str(backup_path) if backup_path else None,
    }
    return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=response)


@router.post(
    "/readiness/verify",
    openapi_extra={"security": []},
    response_model=SetupReadinessVerifyResponse,
)
async def verify_setup_readiness(
    payload: SetupReadinessVerifyRequest,
    _guard: None = Depends(require_local_setup_access),
    _rate_limit: None = Depends(check_rate_limit),
) -> SetupReadinessVerifyResponse:
    """Explicitly verify selected setup readiness lanes."""

    return await _verify_setup_readiness(payload)


async def _verify_setup_readiness(
    payload: SetupReadinessVerifyRequest,
    *,
    allow_completed_when_disabled: bool = False,
) -> dict[str, Any]:
    """Shared first-run/admin readiness verification implementation."""

    status_snapshot = setup_manager.get_status_snapshot()
    _ensure_setup_readiness_available(
        status_snapshot,
        allow_completed_when_disabled=allow_completed_when_disabled,
    )

    store = readiness_store.get_setup_readiness_store()
    selection = _resolve_setup_readiness_verification_selection(
        payload,
        store,
        allow_completed_when_disabled=allow_completed_when_disabled,
    )
    verification = _sanitize_setup_payload(await verify_readiness_lanes(selection))
    await _update_setup_readiness(
        store,
        status=verification["status"],
        selected_profile_id=verification.get("profile_id"),
        lanes=list(verification.get("lanes", {}).values()),
        overlays=verification.get("overlays", []),
        last_verification=verification,
    )
    return verification


@router.get("/admin/readiness/profiles")
async def get_admin_setup_readiness_profiles(
    _guard: None = Depends(require_shared_audio_installer_access),
) -> dict[str, Any]:
    """Return admin-gated setup readiness profiles after first-run setup."""

    return _build_setup_readiness_profiles_payload(allow_completed_when_disabled=True)


@router.get("/admin/readiness/status")
async def get_admin_setup_readiness_status(
    _guard: None = Depends(require_shared_audio_installer_access),
) -> dict[str, Any]:
    """Return admin-gated setup readiness status after first-run setup."""

    return await _build_setup_readiness_status_payload(allow_completed_when_disabled=True)


@router.post("/admin/readiness/preview", response_model=SetupReadinessPreviewResponse)
async def preview_admin_setup_readiness(
    payload: SetupReadinessPreviewRequest,
    _guard: None = Depends(require_shared_audio_installer_access),
    _rate_limit: None = Depends(check_rate_limit),
) -> SetupReadinessPreviewResponse:
    """Preview setup readiness changes through the admin setup surface."""

    return await _preview_setup_readiness(payload, allow_completed_when_disabled=True)


@router.post(
    "/admin/readiness/provision",
    response_model=SetupReadinessProvisionResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def provision_admin_setup_readiness(
    payload: SetupReadinessProvisionRequest,
    background_tasks: BackgroundTasks,
    _guard: None = Depends(require_shared_audio_installer_access),
    _rate_limit: None = Depends(check_rate_limit),
) -> JSONResponse:
    """Provision setup readiness changes through the admin setup surface."""

    return await _provision_setup_readiness(
        payload,
        background_tasks,
        allow_completed_when_disabled=True,
    )


@router.post("/admin/readiness/verify", response_model=SetupReadinessVerifyResponse)
async def verify_admin_setup_readiness(
    payload: SetupReadinessVerifyRequest,
    _guard: None = Depends(require_shared_audio_installer_access),
    _rate_limit: None = Depends(check_rate_limit),
) -> SetupReadinessVerifyResponse:
    """Verify setup readiness lanes through the admin setup surface."""

    return await _verify_setup_readiness(payload, allow_completed_when_disabled=True)


@router.get("/admin/mcp-tools/status", response_model=McpToolsValidateResponse)
async def get_admin_mcp_tools_status(
    _guard: AuthPrincipal = Depends(_require_system_configure_access),
    _rate_limit: None = Depends(check_rate_limit),
    service: SetupMcpToolsService = Depends(get_setup_mcp_tools_service),
) -> McpToolsValidateResponse:
    """Return the saved first-run MCP tool setup status through the admin surface."""

    state = await _run_first_run_store_call(lambda store: store.load())
    data = _mcp_tools_step_data_from_state(state)
    if data.get("selected_pack_ids"):
        recovery_status = await service.recovery_status(saved_state=data)
        if recovery_status is not None:
            return _mcp_tools_validation_response(recovery_status)
    return _mcp_tools_status_response(
        data,
        status_value="saved" if data.get("selected_pack_ids") else "not_saved",
    )


@router.post("/admin/mcp-tools/validate", response_model=McpToolsValidateResponse)
async def validate_admin_mcp_tools(
    payload: McpToolsValidateRequest,
    _guard: AuthPrincipal = Depends(_require_system_configure_access),
    _rate_limit: None = Depends(check_rate_limit),
    service: SetupMcpToolsService = Depends(get_setup_mcp_tools_service),
) -> McpToolsValidateResponse:
    """Validate saved first-run MCP tool setup through the admin surface."""

    del payload
    state = await _run_first_run_store_call(lambda store: store.load())
    data = _require_saved_mcp_tools_selection(state)
    result = await service.validate_selection(saved_state=data)
    return _mcp_tools_validation_response(result)


def _build_audio_recommendations_response(
    *,
    prefer_offline_runtime: bool,
    allow_hosted_fallbacks: bool,
    allow_completed_when_disabled: bool = False,
) -> dict[str, Any]:
    """Build the shared audio recommendations payload."""
    _ensure_audio_installer_available(allow_completed_when_disabled=allow_completed_when_disabled)

    machine_profile = audio_profile_service.detect_machine_profile()
    recommendations = audio_profile_service.recommend_audio_bundles(
        machine_profile,
        prefer_offline_runtime=prefer_offline_runtime,
        allow_hosted_fallbacks=allow_hosted_fallbacks,
    )
    catalog = _audio_bundle_catalog.get_audio_bundle_catalog()
    bundle_lookup = {
        bundle.bundle_id: bundle.model_dump() if hasattr(bundle, "model_dump") else dict(bundle)
        for bundle in catalog.bundles
    }
    for recommendation in recommendations.get("recommendations", []):
        bundle_id = recommendation.get("bundle_id")
        if bundle_id in bundle_lookup:
            recommendation["bundle"] = bundle_lookup[bundle_id]
            resource_profile = recommendation.get("resource_profile")
            if resource_profile:
                recommendation["profile"] = bundle_lookup[bundle_id].get("resource_profiles", {}).get(resource_profile)
    for excluded_bundle in recommendations.get("excluded", []):
        bundle_id = excluded_bundle.get("bundle_id")
        if bundle_id in bundle_lookup:
            excluded_bundle["bundle"] = bundle_lookup[bundle_id]

    return {
        "machine_profile": (
            machine_profile.model_dump() if hasattr(machine_profile, "model_dump") else dict(machine_profile)
        ),
        "catalog": list(bundle_lookup.values()),
        **recommendations,
    }


@router.get(
    "/audio/readiness", openapi_extra={"security": []}, response_model=audio_readiness_store.AudioReadinessRecord
)
async def get_audio_readiness(
    _guard: None = Depends(require_local_setup_access),
) -> audio_readiness_store.AudioReadinessRecord:
    """Return the persisted setup audio readiness snapshot."""

    status_snapshot = setup_manager.get_status_snapshot()
    if not status_snapshot["enabled"]:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Setup flow not enabled in config.txt")

    return audio_readiness_store.get_audio_readiness_store().load()


@router.post("/audio/readiness/reset", openapi_extra={"security": []}, response_model=AudioReadinessResetResponse)
async def reset_audio_readiness(
    _guard: None = Depends(require_local_setup_access),
) -> AudioReadinessResetResponse:
    """Reset the persisted setup audio readiness snapshot."""

    status_snapshot = setup_manager.get_status_snapshot()
    if not status_snapshot["enabled"]:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Setup flow not enabled in config.txt")

    readiness = audio_readiness_store.get_audio_readiness_store().reset()
    return {
        "success": True,
        "audio_readiness": readiness,
    }


@router.post("/audio/provision", openapi_extra={"security": []}, response_model=AudioBundleOperationResponse)
async def provision_audio_bundle(
    payload: AudioBundleProvisionRequest,
    _guard: None = Depends(require_local_setup_access),
) -> AudioBundleOperationResponse:
    """Expand and provision a curated audio bundle."""

    return await _execute_audio_bundle_provision(payload)


async def _execute_audio_bundle_provision(
    payload: AudioBundleProvisionRequest,
    *,
    allow_completed_when_disabled: bool = False,
) -> dict[str, Any]:
    """Execute the bundle provisioning flow shared by legacy and admin routes."""
    _ensure_audio_installer_available(allow_completed_when_disabled=allow_completed_when_disabled)

    try:
        return await asyncio.to_thread(
            install_manager.execute_audio_bundle,
            payload.bundle_id,
            resource_profile=payload.resource_profile,
            tts_choice=payload.tts_choice,
            safe_rerun=payload.safe_rerun,
        )
    except ValueError as exc:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail=_public_validation_error_detail(exc, INVALID_AUDIO_BUNDLE_REQUEST_DETAIL),
        ) from None
    except KeyError:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            detail=AUDIO_BUNDLE_NOT_FOUND_DETAIL,
        ) from None


@router.post("/audio/verify", openapi_extra={"security": []}, response_model=AudioBundleOperationResponse)
async def verify_audio_bundle(
    payload: AudioBundleVerificationRequest,
    _guard: None = Depends(require_local_setup_access),
) -> AudioBundleOperationResponse:
    """Verify the primary STT/TTS paths for a curated audio bundle."""

    result = await _execute_audio_bundle_verification(payload)
    return _sanitize_setup_payload(result)


async def _execute_audio_bundle_verification(
    payload: AudioBundleVerificationRequest,
    *,
    allow_completed_when_disabled: bool = False,
) -> dict[str, Any]:
    """Execute bundle verification shared by legacy and admin routes."""
    _ensure_audio_installer_available(allow_completed_when_disabled=allow_completed_when_disabled)

    try:
        return await install_manager.verify_audio_bundle_async(
            payload.bundle_id,
            resource_profile=payload.resource_profile,
            tts_choice=payload.tts_choice,
        )
    except ValueError as exc:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail=_public_validation_error_detail(exc, INVALID_AUDIO_BUNDLE_REQUEST_DETAIL),
        ) from None
    except KeyError:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            detail=AUDIO_BUNDLE_NOT_FOUND_DETAIL,
        ) from None
    except Exception as exc:  # noqa: BLE001 - public response must stay sanitized
        logger.warning(
            "Audio bundle verification failed for {}: {}",
            payload.bundle_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to verify audio bundle.",
        ) from exc


@router.get("/admin/install-status")
async def get_admin_install_status(
    _guard: None = Depends(require_shared_audio_installer_access),
) -> dict[str, Any]:
    """Return installer status for the shared admin audio installer."""

    return _get_audio_install_status(allow_completed_when_disabled=True)


@router.get("/admin/audio/recommendations")
async def get_admin_audio_recommendations(
    prefer_offline_runtime: bool = True,
    allow_hosted_fallbacks: bool = True,
    _guard: None = Depends(require_shared_audio_installer_access),
) -> dict[str, Any]:
    """Return admin-gated audio bundle recommendations for the shared installer UI."""

    return _build_audio_recommendations_response(
        prefer_offline_runtime=prefer_offline_runtime,
        allow_hosted_fallbacks=allow_hosted_fallbacks,
        allow_completed_when_disabled=True,
    )


@router.post("/admin/audio/provision")
async def provision_admin_audio_bundle(
    payload: AudioBundleProvisionRequest,
    _guard: None = Depends(require_shared_audio_installer_access),
) -> dict[str, Any]:
    """Provision a curated audio bundle through the shared admin installer UI."""

    return await _execute_audio_bundle_provision(payload, allow_completed_when_disabled=True)


@router.post("/admin/audio/verify")
async def verify_admin_audio_bundle(
    payload: AudioBundleVerificationRequest,
    _guard: None = Depends(require_shared_audio_installer_access),
) -> dict[str, Any]:
    """Verify a curated audio bundle through the shared admin installer UI."""

    result = await _execute_audio_bundle_verification(
        payload,
        allow_completed_when_disabled=True,
    )
    return _sanitize_setup_payload(result)


@router.post("/audio/packs/export", openapi_extra={"security": []}, response_model=AudioPackExportResponse)
async def export_audio_pack(
    payload: AudioPackExportRequest,
    _guard: None = Depends(require_local_setup_access),
) -> AudioPackExportResponse:
    """Export a v1 audio bundle pack manifest for the selected bundle/profile."""

    return await asyncio.to_thread(_export_audio_pack, payload)


def _export_audio_pack(payload: AudioPackExportRequest) -> AudioPackExportResponse:
    """Build the manifest, including file hashes, on a worker thread."""
    status_snapshot = setup_manager.get_status_snapshot()
    if not status_snapshot["enabled"]:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Setup flow not enabled in config.txt")

    pack_name = _normalize_audio_pack_name(payload.pack_name) if payload.pack_name else None
    readiness = audio_readiness_store.get_audio_readiness_store().load()
    machine_profile = audio_profile_service.detect_machine_profile()
    compatibility = _audio_pack_compatibility(machine_profile)

    try:
        if pack_name:
            manifest = audio_pack_service.write_audio_pack_manifest(
                pack_name=pack_name,
                bundle_id=payload.bundle_id,
                resource_profile=payload.resource_profile,
                tts_choice=getattr(payload, "tts_choice", None),
                installed_assets=readiness.get("installed_asset_manifests"),
                compatibility=compatibility,
            )
        else:
            manifest = audio_pack_service.build_audio_pack_manifest(
                bundle_id=payload.bundle_id,
                resource_profile=payload.resource_profile,
                tts_choice=getattr(payload, "tts_choice", None),
                installed_assets=readiness.get("installed_asset_manifests"),
                compatibility=compatibility,
            )
    except ValueError as exc:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail=_public_validation_error_detail(exc, INVALID_AUDIO_PACK_EXPORT_REQUEST_DETAIL),
        ) from None
    except KeyError:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            detail=AUDIO_BUNDLE_NOT_FOUND_DETAIL,
        ) from None

    return {
        "success": True,
        "manifest": manifest,
        "pack_path": str(Path(audio_pack_service.AUDIO_PACKS_DIRNAME) / pack_name) if pack_name else None,
    }


@router.post("/audio/packs/import", openapi_extra={"security": []}, response_model=AudioPackImportResponse)
async def import_audio_pack(
    payload: AudioPackImportRequest,
    _guard: None = Depends(require_local_setup_access),
) -> AudioPackImportResponse:
    """Validate and register a v1 audio bundle pack manifest."""

    return await asyncio.to_thread(_import_audio_pack, payload)


def _import_audio_pack(payload: AudioPackImportRequest) -> AudioPackImportResponse:
    """Validate local files and publish the readiness update on a worker thread."""
    status_snapshot = setup_manager.get_status_snapshot()
    if not status_snapshot["enabled"]:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Setup flow not enabled in config.txt")

    pack_name = getattr(payload, "pack_name", None)
    if not pack_name:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Audio pack name is required.")
    pack_reference = _normalize_audio_pack_name(pack_name)
    machine_profile = audio_profile_service.detect_machine_profile()
    compatibility = _audio_pack_compatibility(machine_profile)
    machine_profile_payload = model_dump_compat(machine_profile)
    readiness_store = audio_readiness_store.get_audio_readiness_store()

    try:
        result = audio_pack_service.register_imported_audio_pack(
            pack_reference,
            readiness_store=readiness_store,
            machine_profile=machine_profile_payload,
            python_version=compatibility["python_version"],
        )
    except FileNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Audio pack not found.") from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Audio pack manifest is not valid JSON.") from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return result


@router.post("/config", openapi_extra={"security": []}, response_model=SetupConfigUpdateResponse)
async def update_setup_config(
    payload: ConfigUpdates,
    _guard: None = Depends(_require_setup_write_access),
) -> SetupConfigUpdateResponse:
    """Persist configuration updates coming from the setup UI."""
    _reject_setup_lifecycle_config_updates(payload.updates)
    try:
        backup_path = setup_manager.update_config(payload.updates)
        _refresh_runtime_config_cache("setup config update")
        return {
            "success": True,
            "backup_path": str(backup_path) if backup_path else None,
            "requires_restart": True,
        }
    except ValueError as exc:
        logger.exception("Setup config validation failed via setup endpoint")
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to write configuration via setup endpoint")
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist setup configuration.",
        ) from exc


@router.post("/complete", openapi_extra={"security": []}, response_model=SetupCompleteResponse)
async def mark_setup_complete(
    payload: SetupCompleteRequest,
    background_tasks: BackgroundTasks,
    _guard: None = Depends(_require_setup_write_access),
) -> SetupCompleteResponse:
    """Mark the setup workflow as complete and optionally disable future prompts."""
    return await _complete_setup_flow(payload, background_tasks)


@router.post("/assistant", openapi_extra={"security": []}, response_model=SetupAssistantResponse)
async def ask_setup_assistant(
    payload: AssistantQuestion,
    _guard: None = Depends(require_local_setup_access),
) -> SetupAssistantResponse:
    """Provide contextual help for setup questions using local configuration knowledge."""
    try:
        return setup_manager.answer_setup_question(payload.question)
    except ValueError as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post(
    "/reset",
    summary="Reset first-time setup flags (admin)",
    description=(
        "Admin-only recovery endpoint to re-enable the guided setup flow by setting "
        "enable_first_time_setup=true and setup_completed=false. Requires server restart."
    ),
    response_model=SetupResetResponse,
)
async def reset_setup_flags(
    _principal: AuthPrincipal = Depends(require_admin_and_system_configure),  # noqa: B008
) -> SetupResetResponse:
    """Admin-only: reset first-time setup flags for recovery.

    Sets `enable_first_time_setup = true` and `setup_completed = false` in config.txt.
    """
    try:
        setup_manager.reset_setup_flags()
    except Exception as exc:
        logger.exception("Failed to reset setup flags")
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to reset setup flags.",
        ) from exc

    return {
        "success": True,
        "message": "Setup flags reset. Restart the server and revisit /setup.",
        "requires_restart": True,
    }


@router.post(
    "/self-verify",
    summary="Mark current user as verified (initial setup)",
    description=(
        "Local-only helper to mark the authenticated user as verified during initial setup. "
        "Requires that the setup wizard is still enabled and not completed. Accepts either "
        "Bearer JWT (Authorization header) or X-API-KEY for multi-user SQLite setups."
    ),
)
async def setup_self_verify(
    principal: AuthPrincipal = Depends(get_auth_principal),  # noqa: B008
    db=Depends(get_db_transaction),
    _guard: None = Depends(require_local_setup_access),
) -> dict[str, Any]:
    """Mark the authenticated account as verified when setup is in progress."""
    status_snapshot = setup_manager.get_status_snapshot()
    if not status_snapshot["needs_setup"]:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            detail="Self-verify is only available while initial setup is in progress.",
        )

    raw_id = principal.user_id
    try:
        user_id = int(raw_id)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="Invalid user context",
        ) from exc
    if user_id <= 0:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Invalid user context")

    try:
        await mark_user_verified(
            db,
            user_id=user_id,
            now_utc=datetime.now(timezone.utc),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to self-verify during setup")
        # Avoid leaking raw DB/driver errors to clients; keep detail generic.
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to mark account as verified; please try again.",
        ) from exc

    return {"success": True, "user_id": user_id, "message": "Account marked as verified."}
