"""Workflow adapter for selecting canonical fields from a completed deep research bundle."""

from __future__ import annotations

import json
from typing import Any

from tldw_Server_API.app.core.Workflows.adapters._common import resolve_context_user_id
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.research._config import (
    DeepResearchSelectBundleFieldsConfig,
)
from tldw_Server_API.app.core.Workflows.adapters.research._deep_research import (
    _build_research_service,
    _resolve_run_id,
    write_research_artifact,
)

MAX_SELECTED_FIELDS_BYTES = 256 * 1024


def _serialize_selected_fields(selected_fields: dict[str, Any]) -> str:
    serialized = json.dumps(selected_fields, sort_keys=True)
    if len(serialized.encode("utf-8")) > MAX_SELECTED_FIELDS_BYTES:
        raise RuntimeError(
            "deep_research_select_bundle_fields output exceeds inline size limit; "
            "select fewer fields or use deep_research_load_bundle"
        )
    return serialized


@registry.register(
    "deep_research_select_bundle_fields",
    category="research",
    description=(
        "Loads selected canonical bundle fields from a completed deep research run and "
        "returns null for missing allowed fields"
    ),
    parallelizable=False,
    tags=["research", "deep-research", "bundle", "selection"],
    config_model=DeepResearchSelectBundleFieldsConfig,
)
async def run_deep_research_select_bundle_fields_adapter(
    config: dict[str, Any],
    context: dict[str, Any],
) -> dict[str, Any]:
    """Select a fixed allowlist of top-level fields from a completed research bundle."""
    validated = DeepResearchSelectBundleFieldsConfig.model_validate(config or {})
    owner_user_id = resolve_context_user_id(context)
    if not owner_user_id:
        raise ValueError("missing_user_id")

    run_id = _resolve_run_id(validated, context)
    service = _build_research_service()
    session = service.get_session(owner_user_id=owner_user_id, session_id=run_id)
    if session.status != "completed":
        raise RuntimeError("deep_research_select_bundle_fields is for completed runs only")

    bundle = service.get_bundle(owner_user_id=owner_user_id, session_id=run_id)
    selected_fields = {field_name: bundle.get(field_name) for field_name in validated.fields}
    _serialize_selected_fields(selected_fields)

    result = {
        "run_id": session.id,
        "status": session.status,
        "selected_fields": selected_fields,
    }

    write_research_artifact(
        result,
        context,
        artifact_type="deep_research_selected_fields",
        save_artifact=validated.save_artifact,
        default_step_run_id="deep_research_select_bundle_fields",
    )

    return result
