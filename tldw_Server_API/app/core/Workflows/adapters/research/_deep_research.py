"""Shared run references, service construction and artifacts for deep research steps."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string
from tldw_Server_API.app.core.Workflows.adapters._common import resolve_artifacts_dir

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Research.service import ResearchService
    from tldw_Server_API.app.core.Workflows.adapters.research._config import (
        DeepResearchLoadBundleConfig,
        DeepResearchSelectBundleFieldsConfig,
        DeepResearchWaitConfig,
    )


def _build_research_service() -> ResearchService:
    """Load the service only when a workflow actually needs a research session."""
    from tldw_Server_API.app.core.Research.service import ResearchService

    return ResearchService(research_db_path=None, outputs_dir=None, job_manager=None)


def _resolve_run_id(
    validated: DeepResearchWaitConfig | DeepResearchLoadBundleConfig | DeepResearchSelectBundleFieldsConfig,
    context: dict[str, Any],
) -> str:
    """Prefer a rendered ID, then take the literal ID from a previous step's output."""
    run_id = (apply_template_to_string(validated.run_id, context) or "").strip()
    if not run_id:
        run_id = str((validated.run or {}).get("run_id") or "").strip()
    if not run_id:
        raise ValueError("run_id must not be empty")
    return run_id


def write_research_artifact(
    result: dict[str, Any],
    context: dict[str, Any],
    *,
    artifact_type: str,
    save_artifact: bool | None,
    default_step_run_id: str | None = None,
) -> None:
    """Write and register the step's JSON result when workflow artifacts are enabled."""
    add_artifact = context.get("add_artifact")
    if save_artifact is False or not callable(add_artifact):
        return

    step_run_id = context.get("step_run_id") or default_step_run_id or artifact_type
    artifact_dir = resolve_artifacts_dir(str(step_run_id))
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / f"{artifact_type}.json"
    artifact_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    add_artifact(
        type=artifact_type,
        uri=f"file://{artifact_path}",
        size_bytes=artifact_path.stat().st_size,
        mime_type="application/json",
    )
