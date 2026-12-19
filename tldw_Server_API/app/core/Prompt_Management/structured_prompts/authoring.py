"""Pure validation and authored snapshots for structured prompt writes and previews."""

import json
from collections.abc import Collection, Iterator, Mapping
from typing import Any

from pydantic import BaseModel, TypeAdapter, ValidationError

from .legacy_renderer import render_legacy_snapshot
from .models import PromptDefinition, PromptLegacySnapshot, SingleTextRecipeDefinitionV2, parse_prompt_definition
from .single_text_renderer import render_single_text_recipe_template
from .validator import validate_prompt_definition

_RUNTIME_VALUE_KEYS = frozenset({"runtime_values", "variable_values", "resolved_values"})
_RECIPE_MARKER_KEYS = frozenset({"definition_kind", "assembly_mode", "target_role", "render_format", "section_key"})
_PROMPT_ENVELOPE_FIELDS = frozenset({"prompt_definition", "prompt_schema_version", "prompt_format"})
_DEFINITION_IDENTITY_KEYS = _RECIPE_MARKER_KEYS | {"schema_version", "assembly_config", "blocks"}
_LEGACY_SCHEMA_VERSION = TypeAdapter(int)
# Bound every save envelope/definition walk, including direct Python callers.
# Repeated containers are rejected (not skipped): JSON would expand aliases.
PROMPT_STRUCTURE_MAX_DEPTH = 32
PROMPT_STRUCTURE_MAX_NODES = 10000


def _walk_prompt_containers(value: Any) -> Iterator[Any]:
    """Visit a JSON-shaped tree with bounded work; reject cycles and all aliases."""
    stack = [(iter((value,)), 0)]
    seen: set[int] = set()
    nodes = 0
    while stack:
        iterator, depth = stack[-1]
        try:
            item = next(iterator)
        except StopIteration:
            stack.pop()
            continue
        nodes += 1
        if nodes > PROMPT_STRUCTURE_MAX_NODES:
            raise ValueError("invalid_prompt_definition_structure")
        children: Collection[Any]
        if isinstance(item, BaseModel):
            children = vars(item).values()
        elif isinstance(item, Mapping):
            children = item.values()
        elif isinstance(item, (list, tuple)):
            children = item
        elif item is None or isinstance(item, (str, int, float, bool)):
            continue
        else:
            raise ValueError("invalid_prompt_definition")
        if id(item) in seen or depth > PROMPT_STRUCTURE_MAX_DEPTH or len(children) > PROMPT_STRUCTURE_MAX_NODES - nodes:
            raise ValueError("invalid_prompt_definition_structure")
        seen.add(id(item))
        yield item
        stack.append((iter(children), depth + 1))


def reject_recipe_runtime_values(value: Any) -> None:
    """Reject structural ephemeral-value keys, never words inside authored text."""
    for item in _walk_prompt_containers(value):
        if isinstance(item, Mapping):
            if any(key in item for key in _RUNTIME_VALUE_KEYS):
                raise ValueError("invalid_recipe_runtime_values")


def has_recipe_markers(value: Any) -> bool:
    """Recognize recipe-only keys regardless of their values or missing identity."""
    return any(
        isinstance(item, Mapping) and any(key in item for key in _RECIPE_MARKER_KEYS | _PROMPT_ENVELOPE_FIELDS)
        for item in _walk_prompt_containers(value)
    )


def has_prompt_identity(value: Mapping) -> bool:
    """Recognize schema/transport identity without interpreting authored strings."""
    return any(key in value for key in _DEFINITION_IDENTITY_KEYS | {"prompt_definition", "prompt_schema_version"}) or (
        any(key in value and value[key] != "legacy" for key in ("format", "prompt_format"))
    )


def reject_malformed_prompt_envelope(value: Any) -> None:
    """Reject root/batch shape errors before framework validation can echo input."""
    if not isinstance(value, Mapping):
        raise ValueError("invalid_prompt_definition")
    if "prompts" in value and (
        not isinstance(value["prompts"], list) or any(not isinstance(item, Mapping) for item in value["prompts"])
    ):
        raise ValueError("invalid_prompt_definition")


def reject_misplaced_prompt_identity(value: Mapping, *, allow_preview_variables: bool = False) -> None:
    """Only prompt_definition may carry schema identity in a prompt envelope."""
    reject_malformed_prompt_envelope(value)
    allowed_fields = set(_PROMPT_ENVELOPE_FIELDS)
    if allow_preview_variables:
        allowed_fields.add("variables")
    outside_definition = {key: item for key, item in value.items() if key not in allowed_fields}
    for item in _walk_prompt_containers(outside_definition):
        if isinstance(item, Mapping) and has_prompt_identity(item):
            raise ValueError("invalid_prompt_definition")


def reject_legacy_prompt_identity(value: Any) -> None:
    """Fail closed on unsupported identity anywhere in a legacy-only envelope."""
    reject_malformed_prompt_envelope(value)
    for item in _walk_prompt_containers(value):
        if isinstance(item, Mapping) and has_prompt_identity(item):
            raise ValueError("structured_prompt_not_supported_on_legacy_route")


def parse_stored_prompt_definition(
    value: Any, *, schema_version: Any = None
) -> PromptDefinition | SingleTextRecipeDefinitionV2:
    """Parse/validate a storage definition without leaking recipe content in errors."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except RecursionError as error:
            raise ValueError("invalid_prompt_definition_structure") from error
        except (ValueError, TypeError) as error:
            raise ValueError("invalid_prompt_definition") from error
    reject_recipe_runtime_values(value)
    if isinstance(value, (PromptDefinition, SingleTextRecipeDefinitionV2)):
        try:
            value = value.model_dump()
        except (ValueError, TypeError, RecursionError) as error:
            raise ValueError("invalid_prompt_definition") from error
    if not isinstance(value, Mapping):
        raise ValueError("invalid_prompt_definition")
    reject_recipe_runtime_values(value)
    recipe_like = has_recipe_markers(value)
    # Preserve the original v1 int-field acceptance only when it selects v1.
    try:
        version = _LEGACY_SCHEMA_VERSION.validate_python(value.get("schema_version", 1))
    except ValidationError:
        version = None
    if version == 1:
        value = {**value, "schema_version": 1}
    else:
        issues = validate_prompt_definition(value)
        if issues:
            raise ValueError(issues[0].code)
    # Non-v1 validation above has content-free codes (including future versions).
    # Resolve the outer identity before any value-rich v1 parse/semantic errors.
    if schema_version is not None and schema_version != version:
        raise ValueError("prompt_schema_version must match prompt_definition.schema_version.")
    try:
        definition = parse_prompt_definition(value)
    except ValidationError as error:
        if version == 1 and not recipe_like:
            raise ValueError(f"Invalid prompt_definition: {error}") from error
        raise ValueError("invalid_prompt_definition") from error
    issues = validate_prompt_definition(definition)
    if issues:
        raise ValueError(issues[0].message if version == 1 else issues[0].code)
    return definition


def coerce_structured_definition(
    value: Any, *, schema_version: int | None
) -> PromptDefinition | SingleTextRecipeDefinitionV2:
    """Require both parts of a structured write before parsing storage-compatible data."""
    if schema_version is None:
        raise ValueError("Structured prompts require prompt_schema_version.")
    if not isinstance(value, dict):
        raise ValueError("Structured prompts require prompt_definition.")
    return parse_stored_prompt_definition(value, schema_version=schema_version)


def render_authored_snapshot(definition: PromptDefinition | SingleTextRecipeDefinitionV2) -> PromptLegacySnapshot:
    """Keep authored placeholders intact, with stable ordering for tied blocks."""
    if isinstance(definition, SingleTextRecipeDefinitionV2):
        return render_single_text_recipe_template(definition).legacy
    messages = [
        {"role": block.role, "content": block.content}
        for block in sorted(definition.blocks, key=lambda item: item.order)
        if block.enabled
    ]
    return render_legacy_snapshot(messages, definition)
