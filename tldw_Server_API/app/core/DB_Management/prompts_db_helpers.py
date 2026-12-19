"""Pure helper functions for prompt database record handling."""

import json
import re
import unicodedata
from contextlib import suppress
from typing import Any, Optional

from tldw_Server_API.app.core.Prompt_Management.structured_prompts.authoring import (
    parse_stored_prompt_definition,
    reject_recipe_runtime_values,
    render_authored_snapshot,
)
from tldw_Server_API.app.core.Prompt_Management.structured_prompts.authoring import (
    reject_misplaced_prompt_identity as reject_misplaced_prompt_identity,
)
from tldw_Server_API.app.core.Prompt_Management.structured_prompts.models import (
    SINGLE_TEXT_RECIPE_LIMITS,
    PromptDefinition,
)

LEGACY_PROMPT_TEXT_LIMIT = 20000


def validate_prompt_text_fields(system_prompt: Any, user_prompt: Any, *, is_recipe: bool = False) -> None:
    """Bound transport/storage text without including authored content in errors."""
    limit = SINGLE_TEXT_RECIPE_LIMITS["max_rendered_output_length"] if is_recipe else LEGACY_PROMPT_TEXT_LIMIT
    for value in (system_prompt, user_prompt):
        if value is not None and (not isinstance(value, str) or len(value) > limit):
            raise ValueError("invalid_prompt_text")


def prepare_recipe_storage_fields(
    prompt_format: str,
    schema_version: Any,
    definition: Any,
    *,
    system_prompt: Any = None,
    user_prompt: Any = None,
) -> dict[str, Any]:
    """Validate definitions at DB ingestion, compiling only v2 authored snapshots.

    V1 bytes and legacy fields remain caller-owned as before; v2 snapshots are
    always derived so a direct DB caller cannot persist a filled instance there.
    """
    if definition is None:
        validate_prompt_text_fields(system_prompt, user_prompt)
        if schema_version not in (None, 1):
            raise ValueError("invalid_prompt_definition")
        return {}
    parsed = parse_stored_prompt_definition(definition, schema_version=schema_version)
    validate_prompt_text_fields(system_prompt, user_prompt, is_recipe=True)
    if isinstance(parsed, PromptDefinition):
        if schema_version not in (None, 1):
            raise ValueError("prompt_schema_version must match prompt_definition.schema_version.")
        # API-authored v1 snapshots may exceed the old request-field bound.
        # Verify exact derivation rather than trusting a caller-provided flag.
        oversized = {
            key: value
            for key, value in {"system_prompt": system_prompt, "user_prompt": user_prompt}.items()
            if value is not None and len(value) > LEGACY_PROMPT_TEXT_LIMIT
        }
        if oversized:
            snapshot = render_authored_snapshot(parsed)
            if any(value != getattr(snapshot, key) for key, value in oversized.items()):
                raise ValueError("invalid_prompt_text")
        return {}
    if prompt_format != "structured":
        raise ValueError("invalid_recipe_prompt_format")
    if schema_version != parsed.schema_version:
        raise ValueError("prompt_schema_version must match prompt_definition.schema_version.")
    snapshot = render_authored_snapshot(parsed)
    return {
        "prompt_definition": parsed.model_dump(),
        "prompt_schema_version": parsed.schema_version,
        "system_prompt": snapshot.system_prompt,
        "user_prompt": snapshot.user_prompt,
    }


def serialize_prompt_definition(prompt_definition: Any) -> Optional[str]:
    """Serialize structured prompt definition payloads for storage."""
    if prompt_definition is None:
        return None
    if isinstance(prompt_definition, str):
        try:
            reject_recipe_runtime_values(json.loads(prompt_definition))
        except json.JSONDecodeError:
            pass  # Preserve the existing standalone opaque-string serializer contract.
        except RecursionError as error:
            raise ValueError("invalid_prompt_definition_structure") from error
        return prompt_definition
    reject_recipe_runtime_values(prompt_definition)
    try:
        return json.dumps(prompt_definition, sort_keys=True)
    except (ValueError, TypeError, RecursionError) as error:
        raise ValueError("invalid_prompt_definition") from error


PROMPT_BODY_FIELDS = frozenset({
    "system_prompt", "user_prompt", "prompt_format", "prompt_schema_version", "prompt_definition",
})


def native_artifact_type(definition: Any) -> str:
    """Classify the two formats an ordinary server save can author."""
    if isinstance(definition, str):
        try:
            definition = json.loads(definition)
        except (ValueError, RecursionError):
            return "prompt"
    return "recipe" if isinstance(definition, dict) and definition.get("definition_kind") == "single_text_recipe" else "prompt"


def compatibility_only(record: dict) -> bool:
    """Identify documents this editor can display but cannot rewrite or render."""
    definition = record.get("prompt_definition")
    kind = record.get("artifact_type", native_artifact_type(definition))
    if record.get("prompt_format", "legacy") == "legacy":
        if definition is None:
            return kind != "prompt" or record.get("prompt_schema_version") not in (None, 1)
        # Older native DB writers accepted a v1 authored definition alongside the legacy lanes.
        if kind != "prompt" or not isinstance(definition, dict) or definition.get("schema_version", 1) != 1:
            return True
    if not isinstance(definition, dict) or kind != native_artifact_type(definition):
        return True
    try:
        parse_stored_prompt_definition(definition, schema_version=record.get("prompt_schema_version"))
    except (ValueError, RecursionError):
        return True
    return False


def deserialize_prompt_record(prompt_data: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Hydrate a prompt row dict with a decoded ``prompt_definition`` field."""
    if not prompt_data:
        return prompt_data

    record = dict(prompt_data)
    record["prompt_format"] = record.get("prompt_format") or "legacy"

    raw = record.pop("prompt_definition_json", None)
    definition = raw
    if isinstance(raw, str):
        try:
            definition = json.loads(raw)
        except (ValueError, RecursionError):
            definition = raw
    record["prompt_definition"] = definition
    record.setdefault("artifact_type", native_artifact_type(definition))
    record["compatibility_only"] = compatibility_only(record)
    if record["compatibility_only"]:
        record["stored_definition_text"] = raw if isinstance(raw, str) else None
    return record


def build_structured_prompt_searchable_text(prompt_definition: Any) -> str:
    """Build searchable text from structured prompt variables and blocks."""
    if prompt_definition is None:
        return ""

    definition_payload = prompt_definition
    if isinstance(prompt_definition, str):
        with suppress(TypeError, ValueError, json.JSONDecodeError):
            definition_payload = json.loads(prompt_definition)

    if not isinstance(definition_payload, dict):
        return ""

    # Recipes are searched through their compiled authored legacy snapshot.
    # Do not add variable declarations or block labels to the v1 FTS detail text.
    if definition_payload.get("schema_version") == 2:
        return ""

    parts: list[str] = []

    variables = definition_payload.get("variables")
    if isinstance(variables, list):
        for variable in variables:
            if not isinstance(variable, dict):
                continue
            for key in ("name", "label", "description"):
                value = variable.get(key)
                if isinstance(value, str) and value.strip():
                    parts.append(value.strip())

    blocks = definition_payload.get("blocks")
    if isinstance(blocks, list):
        for block in blocks:
            if not isinstance(block, dict) or block.get("enabled") is False:
                continue
            for key in ("name", "role", "content"):
                value = block.get(key)
                if isinstance(value, str) and value.strip():
                    parts.append(value.strip())

    normalized_parts: list[str] = []
    seen: set[str] = set()
    for part in parts:
        if part in seen:
            continue
        normalized_parts.append(part)
        seen.add(part)
    return "\n".join(normalized_parts)


def normalize_keyword(keyword: str) -> str:
    """Normalize keyword while preserving case for round-trip display/export."""
    normalized = keyword.strip()
    return re.sub(r"\s+", " ", normalized).strip()


def normalize_text_for_search(val: Any) -> str:
    """Normalize text for robust case-insensitive search comparisons."""
    normalized = "" if val is None else str(val)
    normalized = normalized.replace("İ", "I").replace("ı", "i")
    normalized = normalized.casefold()
    normalized = unicodedata.normalize("NFKD", normalized)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
