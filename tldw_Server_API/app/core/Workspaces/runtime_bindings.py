"""Secret-safe Workspace runtime binding descriptor helpers."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import PurePath, PureWindowsPath
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Workspaces.models import (
    WORKSPACE_RUNTIME_BINDING_KINDS,
    WORKSPACE_RUNTIME_BINDING_OWNER_DOMAINS,
    WORKSPACE_RUNTIME_BINDING_PORTABILITY,
    WORKSPACE_RUNTIME_BINDING_STATUSES,
)

WORKSPACE_RUNTIME_BINDING_MAX_METADATA_BYTES = 16 * 1024
WORKSPACE_RUNTIME_BINDING_MAX_REDACTION_BYTES = 8 * 1024

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_STATUS_ALIASES = {
    "inspect_only": "inspect-only",
    "runtime_missing": "runtime-missing",
}
_PORTABILITY_ALIASES = {
    "metadata_only": "metadata-only",
    "local_only": "local-only",
}
_SECRET_KEY_RE = re.compile(
    r"(^|[_\-.])("
    r"api[_\-.]?key|access[_\-.]?key|secret|token|password|passwd|pwd|"
    r"credential|credentials|private[_\-.]?key|client[_\-.]?secret|"
    r"bearer|authorization|auth[_\-.]?header|env[_\-.]?vars?|environment[_\-.]?variables?"
    r")($|[_\-.])",
    re.IGNORECASE,
)
_SECRET_VALUE_RE = re.compile(
    r"(-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"\bsk-[A-Za-z0-9_\-]{12,}|"
    r"\b(?:ghp|github_pat|xox[baprs])_[A-Za-z0-9_\-]{12,})",
    re.IGNORECASE,
)
_PATH_METADATA_KEY_RE = re.compile(
    r"(^|[_\-.])("
    r"absolute[_\-.]?root|root|paths?|mount[_\-.]?path|workspace[_\-.]?path|"
    r"repo[_\-.]?path|local[_\-.]?path|project[_\-.]?root|dir|directory"
    r")($|[_\-.])",
    re.IGNORECASE,
)
_WRITE_STATUSES = WORKSPACE_RUNTIME_BINDING_STATUSES - {"archived"}
_RUNTIME_BINDING_STATE_FIELDS = (
    "binding_kind",
    "owner_domain",
    "locator_ref",
    "label",
    "status",
    "path_hint",
    "portability",
    "metadata",
    "redaction_report",
)


def _input_error(message: str) -> ValueError:
    """Return the DB-layer input exception without importing it at module load."""
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import InputError

    return InputError(message)


def normalize_runtime_binding_payload(data: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize and sanitize a runtime binding descriptor for storage or response."""
    binding_id = _required_identifier(data.get("binding_id"), "binding_id")
    binding_kind = _enum_value(
        data.get("binding_kind"),
        "binding_kind",
        WORKSPACE_RUNTIME_BINDING_KINDS,
    )
    owner_domain = _enum_value(
        data.get("owner_domain"),
        "owner_domain",
        WORKSPACE_RUNTIME_BINDING_OWNER_DOMAINS,
    )
    locator_ref = _required_string(data.get("locator_ref"), "locator_ref", max_length=512)
    label = _optional_string(data.get("label"), "label", max_length=512)
    status = _enum_value(
        data.get("status"),
        "status",
        _WRITE_STATUSES,
        aliases=_STATUS_ALIASES,
        extra_guidance="Use DELETE to archive a runtime binding.",
    )
    portability = _enum_value(
        data.get("portability"),
        "portability",
        WORKSPACE_RUNTIME_BINDING_PORTABILITY,
        aliases=_PORTABILITY_ALIASES,
    )
    raw_path_hint = _optional_string(data.get("path_hint"), "path_hint", max_length=1024)
    path_hint = redacted_path_hint(raw_path_hint) if raw_path_hint is not None else None
    # Check size and secrets before redaction so shortening a path cannot
    # bring an oversized descriptor under the raw input limit.
    original_metadata, metadata_json = normalize_runtime_binding_json_object(
        data.get("metadata", data.get("metadata_json")),
        field_name="metadata",
        max_bytes=WORKSPACE_RUNTIME_BINDING_MAX_METADATA_BYTES,
        reject_secrets=True,
    )
    metadata, metadata_redacted_fields = _redact_path_like_metadata(original_metadata, "metadata")
    if metadata != original_metadata:
        metadata, metadata_json = normalize_runtime_binding_json_object(
            metadata,
            field_name="metadata",
            max_bytes=WORKSPACE_RUNTIME_BINDING_MAX_METADATA_BYTES,
            reject_secrets=True,
        )
    redaction_report = _default_redaction_report()
    redacted_fields = list(redaction_report.get("redacted_fields") or [])
    for field_name in metadata_redacted_fields:
        if field_name not in redacted_fields:
            redacted_fields.append(field_name)
    if raw_path_hint is not None and path_hint != raw_path_hint and "path_hint" not in redacted_fields:
        redacted_fields.append("path_hint")
    redaction_report["redacted_fields"] = redacted_fields
    redaction_report["redacted"] = bool(redacted_fields or redaction_report.get("rejected_fields"))
    redaction_report, redaction_report_json = normalize_runtime_binding_json_object(
        redaction_report,
        field_name="redaction_report",
        max_bytes=WORKSPACE_RUNTIME_BINDING_MAX_REDACTION_BYTES,
        reject_secrets=True,
    )

    return {
        "binding_id": binding_id,
        "binding_kind": binding_kind,
        "owner_domain": owner_domain,
        "locator_ref": locator_ref,
        "label": label,
        "status": status,
        "path_hint": path_hint,
        "portability": portability,
        "metadata": metadata,
        "metadata_json": metadata_json,
        "redaction_report": redaction_report,
        "redaction_report_json": redaction_report_json,
    }


def runtime_binding_response_payload(row: Mapping[str, Any]) -> dict[str, Any]:
    """Return a public runtime binding response payload from a DB row-like mapping."""
    item = dict(row)
    item["metadata"] = load_runtime_binding_json_object(
        item.get("metadata", item.get("metadata_json")),
        field_name="metadata_json",
    )
    item["redaction_report"] = load_runtime_binding_json_object(
        item.get("redaction_report", item.get("redaction_report_json")),
        field_name="redaction_report_json",
    ) or _default_redaction_report()
    if item.get("path_hint"):
        item["path_hint"] = redacted_path_hint(item["path_hint"])
    item["deleted"] = bool(item.get("deleted", False))
    item["version"] = int(item.get("version") or 1)
    # PostgreSQL returns UTC timestamps as naive datetimes; SQLite returns ISO strings.
    for field in ("created_at", "updated_at"):
        value = item.get(field)
        if isinstance(value, datetime):
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            item[field] = value.isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return item


class ValidatedRuntimeBinding:
    """Keep a server-normalized snapshot independent of mutable request fields."""

    __slots__ = ("__payload",)

    def __init__(self, data: Mapping[str, Any]) -> None:
        self.__payload = normalize_runtime_binding_payload(data)

    def as_dict(self) -> dict[str, Any]:
        """Expose normalized fields without sharing nested data with the request."""
        return deepcopy(self.__payload)

    def storage_values(self) -> dict[str, str | None]:
        """Bind scalar fields and already serialized JSON, never caller-supplied reports."""
        return {key: value for key, value in self.__payload.items() if key not in {"metadata", "redaction_report"}}

    def matches_active(self, row: Mapping[str, Any]) -> bool:
        """Compare a stored descriptor with this snapshot, including derived redactions."""
        return not row.get("deleted") and all(
            row.get(key) == self.__payload[key] for key in _RUNTIME_BINDING_STATE_FIELDS
        )


def record_runtime_binding_activity_event(
    db: Any,
    workspace_id: str,
    event_type: str,
    binding: Mapping[str, Any],
    *,
    user_id: str,
) -> None:
    """Record best-effort runtime binding activity without coupling endpoints to payload details."""
    recorder = getattr(getattr(db, "workspace_store", None), "record_workspace_activity_event", None)
    if not callable(recorder):
        return
    try:
        recorder(
            workspace_id,
            {
                "event_type": event_type,
                "category": "runtime_binding",
                "resource_type": "workspace_runtime_binding",
                "resource_id": str(binding.get("binding_id") or ""),
                "summary": "Updated workspace runtime binding",
                "metadata": {
                    "binding_kind": str(binding.get("binding_kind") or ""),
                    "owner_domain": str(binding.get("owner_domain") or ""),
                    "status": str(binding.get("status") or ""),
                },
            },
            user_id=user_id,
            return_row=False,
        )
    except Exception:  # noqa: BLE001 - activity is an inspection aid, not write-path authority.
        logger.opt(exception=True).warning(
            "Failed to record Workspace runtime binding activity workspace={} event_type={} binding_id={}",
            workspace_id,
            event_type,
            binding.get("binding_id"),
        )


def redacted_path_hint(value: Any) -> str:
    """Reduce absolute or segmented paths to a safe display hint."""
    raw_value = str(value or "").strip()
    if not raw_value:
        return "project_root"
    windows_path = PureWindowsPath(raw_value)
    if raw_value.startswith(("/", "~", "\\\\")) or windows_path.is_absolute():
        if windows_path.is_absolute() or raw_value.startswith("\\\\"):
            return windows_path.name or "project_root"
        return PurePath(raw_value).name or "project_root"
    if "/" in raw_value or "\\" in raw_value:
        return windows_path.name or PurePath(raw_value).name or "project_root"
    return raw_value


def normalize_runtime_binding_json_object(
    value: Any,
    *,
    field_name: str,
    max_bytes: int,
    reject_secrets: bool,
) -> tuple[dict[str, Any], str]:
    """Normalize and serialize a bounded descriptor JSON object once."""
    if value is None:
        normalized: dict[str, Any] = {}
    elif isinstance(value, str):
        if not value.strip():
            normalized = {}
        else:
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError as exc:
                raise _input_error(f"{field_name} must be valid JSON.") from exc
            if not isinstance(parsed, Mapping):
                raise _input_error(f"{field_name} must be a JSON object.")
            normalized = dict(parsed)
    elif isinstance(value, Mapping):
        normalized = dict(value)
    else:
        raise _input_error(f"{field_name} must be a JSON object.")

    if reject_secrets:
        _reject_secret_like_json(normalized, field_name)
    try:
        dumped = json.dumps(
            normalized,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise _input_error(f"{field_name} must be JSON serializable.") from exc
    if len(dumped.encode("utf-8")) > max_bytes:
        raise _input_error(f"{field_name} exceeds {max_bytes} bytes.")
    return normalized, dumped


def load_runtime_binding_json_object(raw: Any, *, field_name: str) -> dict[str, Any]:
    """Load descriptor JSON with warning on corruption instead of silent loss."""
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning(
                "Failed to decode workspace runtime binding JSON field {} ({} chars); raw value omitted.",
                field_name,
                len(raw),
            )
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return {}


def _redaction_report(value: Any) -> dict[str, Any]:
    """Normalize a stored redaction report into the public report shape."""
    report, _report_json = normalize_runtime_binding_json_object(
        value,
        field_name="redaction_report",
        max_bytes=WORKSPACE_RUNTIME_BINDING_MAX_REDACTION_BYTES,
        reject_secrets=True,
    )
    if not report:
        return _default_redaction_report()
    return {
        "redacted": bool(report.get("redacted", False)),
        "redacted_fields": _string_list(report.get("redacted_fields")),
        "rejected_fields": _string_list(report.get("rejected_fields")),
    }


def _default_redaction_report() -> dict[str, Any]:
    """Return the default server-generated redaction report."""
    return {"redacted": False, "redacted_fields": [], "rejected_fields": []}


def _string_list(value: Any) -> list[str]:
    """Return a de-duplicated list of non-empty string values."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        result: list[str] = []
        for item in value:
            normalized = str(item or "").strip()
            if normalized and normalized not in result:
                result.append(normalized)
        return result
    return []


def _reject_secret_like_json(value: Any, field_path: str) -> None:
    """Reject secret-looking keys or values in a JSON-like structure."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key)
            child_path = f"{field_path}.{key_text}"
            if _SECRET_KEY_RE.search(key_text):
                raise _input_error(f"{field_path} contains secret-looking field '{child_path}'.")
            _reject_secret_like_json(item, child_path)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, item in enumerate(value):
            _reject_secret_like_json(item, f"{field_path}[{index}]")
        return
    if isinstance(value, str) and _SECRET_VALUE_RE.search(value):
        raise _input_error(f"{field_path} contains a secret-looking value.")


def _redact_path_like_metadata(
    value: Any,
    field_path: str,
    *,
    path_context: bool = False,
) -> tuple[Any, list[str]]:
    """Redact path-like metadata values and report the fields changed."""
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        redacted_fields: list[str] = []
        for key, item in value.items():
            key_text = str(key)
            child_path = f"{field_path}.{key_text}"
            child_path_context = bool(_PATH_METADATA_KEY_RE.search(key_text))
            redacted_item, child_fields = _redact_path_like_metadata(
                item,
                child_path,
                path_context=child_path_context,
            )
            result[key_text] = redacted_item
            redacted_fields.extend(child_fields)
        return result, redacted_fields
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        result_list: list[Any] = []
        redacted_fields = []
        for index, item in enumerate(value):
            redacted_item, child_fields = _redact_path_like_metadata(
                item,
                f"{field_path}[{index}]",
                path_context=path_context,
            )
            result_list.append(redacted_item)
            redacted_fields.extend(child_fields)
        return result_list, redacted_fields
    if path_context and isinstance(value, str):
        redacted = redacted_path_hint(value)
        if redacted != value:
            return redacted, [field_path]
    return value, []


def _required_identifier(value: Any, field_name: str) -> str:
    """Return a required bounded identifier or raise a contract error."""
    normalized = _required_string(value, field_name, max_length=128)
    if not _IDENTIFIER_RE.fullmatch(normalized):
        raise _input_error(f"{field_name} contains unsupported characters.")
    return normalized


def _required_string(value: Any, field_name: str, *, max_length: int) -> str:
    """Return a required bounded string or raise a contract error."""
    normalized = str(value if value is not None else "").strip()
    if not normalized:
        raise _input_error(f"{field_name} is required.")
    if len(normalized) > max_length:
        raise _input_error(f"{field_name} exceeds {max_length} characters.")
    return normalized


def _optional_string(value: Any, field_name: str, *, max_length: int) -> str | None:
    """Return an optional bounded string or None."""
    if value is None:
        return None
    normalized = str(value).strip()
    if not normalized:
        return None
    if len(normalized) > max_length:
        raise _input_error(f"{field_name} exceeds {max_length} characters.")
    return normalized


def _enum_value(
    value: Any,
    field_name: str,
    allowed: frozenset[str],
    *,
    aliases: Mapping[str, str] | None = None,
    extra_guidance: str | None = None,
) -> str:
    """Normalize a string enum value, applying aliases before validation."""
    normalized = str(value if value is not None else "").strip().lower()
    if aliases:
        normalized = aliases.get(normalized, normalized)
    if normalized not in allowed:
        allowed_values = ", ".join(sorted(allowed))
        message = f"{field_name} must be one of: {allowed_values}."
        if extra_guidance:
            message = f"{message} {extra_guidance}"
        raise _input_error(message)
    return normalized
