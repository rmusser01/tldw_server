"""Normalise the stored prompt fields for a legacy or structured prompt record."""

from __future__ import annotations

from typing import Any, Optional

from tldw_Server_API.app.core.DB_Management.Prompts_DB import InputError
from tldw_Server_API.app.core.DB_Management.prompts_db_helpers import validate_prompt_text_fields
from tldw_Server_API.app.core.Prompt_Management.structured_prompts import SingleTextRecipeDefinitionV2
from tldw_Server_API.app.core.Prompt_Management.structured_prompts.authoring import (
    coerce_structured_definition,
    render_authored_snapshot,
)


def _prepare_prompt_record_fields(
    *,
    prompt_format: Optional[str],
    prompt_schema_version: Optional[int],
    prompt_definition: Optional[Any],
    system_prompt: Optional[str],
    user_prompt: Optional[str],
    current_prompt: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    effective_format = prompt_format or (
        current_prompt.get("prompt_format") if current_prompt else "legacy"
    ) or "legacy"

    if effective_format == "structured":
        effective_schema_version = prompt_schema_version
        if effective_schema_version is None and current_prompt:
            effective_schema_version = current_prompt.get("prompt_schema_version")
        effective_definition = prompt_definition
        if effective_definition is None and current_prompt:
            effective_definition = current_prompt.get("prompt_definition")

        try:
            definition = coerce_structured_definition(effective_definition, schema_version=effective_schema_version)
            if isinstance(definition, SingleTextRecipeDefinitionV2):
                validate_prompt_text_fields(system_prompt, user_prompt, is_recipe=True)
            snapshot = render_authored_snapshot(definition)
        except ValueError as exc:
            raise InputError(str(exc)) from exc  # noqa: TRY003

        return {
            "prompt_format": "structured",
            "prompt_schema_version": definition.schema_version,
            "prompt_definition": definition.model_dump(),
            "system_prompt": snapshot.system_prompt,
            "user_prompt": snapshot.user_prompt,
        }

    if prompt_definition is not None:
        raise InputError("Legacy prompts cannot include prompt_definition.")  # noqa: TRY003
    if prompt_schema_version is not None:
        raise InputError("Legacy prompts cannot include prompt_schema_version.")  # noqa: TRY003

    return {
        "prompt_format": "legacy",
        "prompt_schema_version": None,
        "prompt_definition": None,
        "system_prompt": (
            system_prompt
            if system_prompt is not None
            else current_prompt.get("system_prompt") if current_prompt else None
        ),
        "user_prompt": (
            user_prompt
            if user_prompt is not None
            else current_prompt.get("user_prompt") if current_prompt else None
        ),
    }
