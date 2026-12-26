# config_admin.py - Effective config diagnostics (admin-only)
"""Admin-only endpoints for effective configuration diagnostics."""

from __future__ import annotations

import configparser
import os
import re
from collections.abc import AsyncIterator, Iterable
from typing import Any
from urllib.parse import unquote_plus

from fastapi import APIRouter, Depends, HTTPException, Query, status
from loguru import logger

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import RequireRole, check_rate_limit
from tldw_Server_API.app.api.v1.schemas.config_schemas import (
    ConfigValue,
    EffectiveConfigResponse,
)
from tldw_Server_API.app.core.config_paths import (
    resolve_config_file,
    resolve_config_root,
    resolve_module_yaml,
    resolve_prompts_dir,
)
from tldw_Server_API.app.core.Embeddings.simplified_config import (
    get_config as get_embeddings_config,
)
from tldw_Server_API.app.core.Embeddings.simplified_config import (
    get_config_sources as get_embeddings_sources,
)
from tldw_Server_API.app.core.Evaluations.config_manager import get_config_snapshot as get_evaluations_snapshot
from tldw_Server_API.app.core.TTS.tts_config import get_tts_config_manager

router = APIRouter(
    prefix="/admin/config",
    tags=["admin", "config"],
    dependencies=[Depends(check_rate_limit), Depends(RequireRole("admin"))],
)

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(api[_-]?key|access[_-]?key|token|secret|password|private[_-]?key|signing[_-]?key|encryption[_-]?key)",
    re.IGNORECASE,
)
_ALLOWED_SOURCES = {"env", "config", "yaml", "default"}
_REDACTED_VALUE = "<redacted>"
_TOKEN_BUDGET = re.compile(r"(?<![a-z0-9])max_tokens$", re.IGNORECASE)
_URI_USERINFO = re.compile(r"(?:^|:)//[^/?#]*@")
_CONNECTION_OPTION = re.compile(r"(?:^|[?&#;,\s])([\w.-]+)\s*=")
_PRIVATE_OPTIONS = {
    "auth",
    "authorization",
    "credential",
    "credentials",
    "key",
    "pass",
    "passphrase",
    "passwd",
    "pw",
    "pwd",
    "sig",
    "signature",
    "user",
    "username",
}
_PRIVATE_OPTION_SUFFIXES = (
    "-signature",
    "_signature",
    "-credential",
    "_credential",
    "-credentials",
    "_credentials",
)


def _is_sensitive(path: str) -> bool:
    """Retain secret-bearing parent keys while allowing numeric token budget settings."""
    return bool(_SENSITIVE_KEY_PATTERN.search(_TOKEN_BUDGET.sub("", path)))


def _contains_credentials(value: Any) -> bool:
    """Recognize URI userinfo and connection options without parsing or logging the host."""
    if not isinstance(value, str):
        return False
    # Check encoded option names too. Malformed host syntax must not prevent masking.
    decoded = unquote_plus(value)
    if _URI_USERINFO.search(value) or _URI_USERINFO.search(decoded):
        return True
    for match in _CONNECTION_OPTION.finditer(decoded):
        name = match.group(1).lower()
        if _is_sensitive(name) or name in _PRIVATE_OPTIONS or name.endswith(_PRIVATE_OPTION_SUFFIXES):
            return True
    return False


def _display_value(path: str, value: Any, source: str) -> ConfigValue:
    """Apply the same redaction to effective settings and section edit responses."""
    redacted = _is_sensitive(path) or _contains_credentials(value)
    return ConfigValue(
        value=_REDACTED_VALUE if redacted else value, source=_normalize_source(source), redacted=redacted
    )


def _normalize_source(raw: str | None) -> str:
    if raw in _ALLOWED_SOURCES:
        return raw
    return "default"


def _flatten_values(
    data: Any,
    sources: Any,
    prefix: str,
    out: dict[str, ConfigValue],
) -> None:
    if isinstance(data, dict):
        for key, value in data.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            branch = sources.get(key) if isinstance(sources, dict) else sources
            _flatten_values(value, branch, path, out)
        return

    if isinstance(data, list):
        for idx, value in enumerate(data):
            path = f"{prefix}[{idx}]"
            branch = sources[idx] if isinstance(sources, list) and idx < len(sources) else sources
            _flatten_values(value, branch, path, out)
        return

    if not prefix:
        return

    out[prefix] = _display_value(prefix, data, sources if isinstance(sources, str) else "default")


def _filter_defaults(
    values: dict[str, ConfigValue],
    include_defaults: bool,
) -> dict[str, ConfigValue]:
    if include_defaults:
        return values
    return {key: val for key, val in values.items() if val.source != "default"}


def _build_config_txt_values() -> dict[str, ConfigValue]:
    values: dict[str, ConfigValue] = {}
    config_parser = _config.load_comprehensive_config()
    if not hasattr(config_parser, "sections"):
        return values

    try:
        sections = config_parser.sections()
    except configparser.Error:
        logger.error("Error reading config sections")
        sections = []

    for section in sections:
        try:
            items = config_parser.items(section)
        except configparser.Error:
            logger.error("Error reading config items")
            items = []
        for key, raw_value in items:
            path = f"{section}.{key}"
            values[path] = _display_value(path, raw_value, "config")
    return values


def _build_tts_values() -> dict[str, ConfigValue]:
    manager = get_tts_config_manager()
    data = manager.to_dict()
    sources = manager.get_sources()
    values: dict[str, ConfigValue] = {}
    _flatten_values(data, sources, "", values)
    return values


def _build_embeddings_values() -> dict[str, ConfigValue]:
    config = get_embeddings_config()
    data = config.to_dict()
    sources = get_embeddings_sources()
    values: dict[str, ConfigValue] = {}
    _flatten_values(data, sources, "", values)
    return values


def _build_evaluations_values() -> dict[str, ConfigValue]:
    snapshot = get_evaluations_snapshot()
    data = snapshot.get("config", {})
    sources = snapshot.get("sources", {})
    values: dict[str, ConfigValue] = {}
    _flatten_values(data, sources, "", values)
    return values


def _normalize_sections(sections: Iterable[str] | None) -> list[str]:
    if not sections:
        return ["config_txt", "tts", "embeddings", "evaluations"]
    normalized = []
    for section in sections:
        if not section:
            continue
        key = section.strip().lower()
        if key == "config":
            key = "config_txt"
        normalized.append(key)
    return normalized


@router.get(
    "/effective",
    response_model=EffectiveConfigResponse,
    summary="Get effective configuration with redaction",
)
async def get_effective_config(
    sections: list[str] | None = Query(
        None,
        description="Limit response to specific config namespaces (e.g., tts, embeddings)",
    ),
    include_defaults: bool = Query(
        True,
        description="Include default values when true",
    ),
) -> EffectiveConfigResponse:
    """
    Return the effective configuration with sensitive fields redacted.

    Args:
        sections: Optional list of namespaces to include (e.g., tts, embeddings).
        include_defaults: Whether to include default values in the response.

    Returns:
        EffectiveConfigResponse containing the resolved configuration snapshot.

    Raises:
        HTTPException: If config resolution fails.
    """
    try:
        config_root = resolve_config_root()
        config_file = resolve_config_file()
        prompts_dir = resolve_prompts_dir()
    except FileNotFoundError as exc:
        logger.debug("Effective config resolution failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to resolve effective configuration",
        ) from exc

    tts_yaml = resolve_module_yaml("tts")
    embeddings_yaml = resolve_module_yaml(
        "embeddings",
        filename_override=os.getenv("EMBEDDINGS_CONFIG_PATH"),
    )
    evaluations_yaml = resolve_module_yaml(
        "evaluations",
        filename_override=os.getenv("EVALUATIONS_CONFIG_PATH"),
    )
    module_yaml = {
        "tts": str(tts_yaml) if tts_yaml else None,
        "embeddings": str(embeddings_yaml) if embeddings_yaml else None,
        "evaluations": str(evaluations_yaml) if evaluations_yaml else None,
    }

    builders = {
        "config_txt": _build_config_txt_values,
        "tts": _build_tts_values,
        "embeddings": _build_embeddings_values,
        "evaluations": _build_evaluations_values,
    }
    selected_sections = _normalize_sections(sections)
    values: dict[str, dict[str, ConfigValue]] = {}
    unknown_sections = sorted({section for section in selected_sections if section not in builders})

    for section in selected_sections:
        builder = builders.get(section)
        if not builder:
            continue
        section_values = builder()
        values[section] = _filter_defaults(section_values, include_defaults)

    return EffectiveConfigResponse(
        config_root=str(config_root),
        config_file=str(config_file) if config_file else None,
        prompts_dir=str(prompts_dir) if prompts_dir else None,
        module_yaml=module_yaml,
        values=values,
        unknown_sections=unknown_sections,
    )


# ---------------------------------------------------------------------------
# Config Profiles & Editing (Items 8, 10, 16)
# ---------------------------------------------------------------------------

from pydantic import BaseModel, Field

import tldw_Server_API.app.core.config as _config


class ConfigSectionUpdateRequest(BaseModel):
    values: dict[str, str] = Field(..., description="Key-value pairs to set in the section")


class ConfigProfileSaveRequest(BaseModel):
    name: str = Field(..., description="Profile name")
    description: str = Field(default="", description="Optional description")


class ConfigImportRequest(BaseModel):
    sections: dict[str, dict[str, str]] = Field(..., description="Sections to import (section_name -> {key: value})")


async def _profile_store() -> AsyncIterator[Any]:
    from tldw_Server_API.app.services import admin_config_profiles_service as profiles

    try:
        yield await profiles.get_config_profile_store()
    except profiles.ConfigProfileInputError:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Invalid INI section or value") from None
    except profiles.ConfigProfileError:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Configuration profile operation failed") from None


@router.get("/profiles")
async def list_config_profiles(store=Depends(_profile_store)) -> dict[str, Any]:
    """List saved config profiles."""
    profiles = await store.list_profiles()
    return {"profiles": profiles}


@router.post("/profiles/snapshot")
async def snapshot_config_profile(payload: ConfigProfileSaveRequest, store=Depends(_profile_store)) -> dict[str, Any]:
    """Save the current config.txt as a named profile (snapshot)."""
    profile = await store.snapshot_current_config(payload.name, payload.description)
    return {"status": "ok", "profile": {"name": profile["name"], "created_at": profile["created_at"]}}


@router.get("/profiles/{profile_name}")
async def get_config_profile(profile_name: str, store=Depends(_profile_store)) -> dict[str, Any]:
    """Get a specific config profile."""
    profile: dict[str, Any] | None = await store.get_profile(profile_name)
    if not profile:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="profile_not_found")
    return profile


@router.post("/profiles/{profile_name}/restore")
async def restore_config_profile(profile_name: str, store=Depends(_profile_store)) -> dict[str, Any]:
    """Restore config.txt from a saved profile.

    Creates a 'pre_restore' snapshot before applying changes.
    """
    result = await store.restore_profile(profile_name)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="profile_not_found")
    return {"status": "ok", "restored_from": profile_name, **result}


@router.delete("/profiles/{profile_name}")
async def delete_config_profile(profile_name: str, store=Depends(_profile_store)) -> dict[str, str]:
    """Delete a config profile."""
    deleted = await store.delete_profile(profile_name)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="profile_not_found")
    return {"status": "ok"}


@router.put("/sections/{section}")
async def update_config_section(section: str, payload: ConfigSectionUpdateRequest, store=Depends(_profile_store)) -> dict[str, Any]:
    """Update values in a config.txt section.

    Creates an auto-snapshot before applying changes.
    """
    updated = await store.update_config_section(section, payload.values)
    visible = {key: _display_value(f"{section}.{key}", value, "config").value for key, value in updated.items()}
    return {"status": "ok", "section": section, "values": visible}


@router.get("/export")
async def export_config(store=Depends(_profile_store)) -> dict[str, Any]:
    """Export the current config.txt as JSON."""
    exported: dict[str, Any] = await store.export_config()
    return exported


@router.post("/import")
async def import_config(payload: ConfigImportRequest, store=Depends(_profile_store)) -> dict[str, Any]:
    """Import config sections from JSON, overwriting existing values.

    Creates an auto-snapshot before applying changes.
    """
    result = await store.import_config(payload.sections)
    return {"status": "ok", **result}
