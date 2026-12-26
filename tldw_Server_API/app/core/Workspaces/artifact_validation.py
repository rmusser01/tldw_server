"""Shared validation checks for generated workspace artifacts."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from tldw_Server_API.app.core.exceptions import WorkspaceArtifactExportStateError

_GENERATED_ARTIFACT_ALIASES: Mapping[str, tuple[str, ...]] = {
    "quiz": ("quiz",),
    "flashcards": ("flashcard",),
    "audio_summary": ("audio_summary", "audio_brief", "audio_overview", "podcast"),
    "adaptive_table": ("adaptive_table", "data_table", "adata_table"),
    "slides": ("slides", "slide_deck", "presentation"),
    "mindmap": ("mindmap", "mind_map"),
}

_EXACT_PLACEHOLDER_CONTENT = {
    "invalid",
    "placeholder",
    "todo",
    "tbd",
}

_PLACEHOLDER_PHRASES = (
    "this is a test",
    "slides go here",
    "content goes here",
    "quiz goes here",
    "flashcards go here",
    "audio summary goes here",
    "table goes here",
    "mindmap goes here",
    "lorem ipsum",
)

_WRAPPER_RE = re.compile(r"[^\w]+", re.UNICODE)
_FAIL_STATUSES = {"failed", "fail", "error", "rejected", "invalid"}
_PASS_STATUSES = {"passed", "pass", "ok", "success", "succeeded", "valid"}


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _metadata_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "required", "on"}
    return False


def _normalize_type(value: Any) -> str:
    return _WRAPPER_RE.sub("_", str(value or "").lower()).strip("_")


def _artifact_family(artifact: Mapping[str, Any]) -> str | None:
    normalized_type = _normalize_type(artifact.get("artifact_type"))
    if not normalized_type:
        return None
    for family, aliases in _GENERATED_ARTIFACT_ALIASES.items():
        if any(alias in normalized_type for alias in aliases):
            return family
    return None


def _normalize_content(value: Any) -> str:
    content = str(value or "").strip()
    if content.startswith("```"):
        lines = content.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        content = "\n".join(lines).strip()
    return _WRAPPER_RE.sub(" ", content.lower()).strip()


def _reject_placeholder_content(artifact: Mapping[str, Any], family: str | None) -> None:
    if family is None:
        return

    content = str(artifact.get("content") or "")
    if not content.strip():
        raise WorkspaceArtifactExportStateError("workspace_artifact_missing_content")

    normalized = _normalize_content(content)
    if normalized in _EXACT_PLACEHOLDER_CONTENT:
        raise WorkspaceArtifactExportStateError("workspace_artifact_placeholder_content")

    if len(normalized) <= 160 and any(phrase in normalized for phrase in _PLACEHOLDER_PHRASES):
        raise WorkspaceArtifactExportStateError("workspace_artifact_placeholder_content")


def _claims_validation_required(artifact: Mapping[str, Any]) -> bool:
    producer_metadata = _as_mapping(artifact.get("producer_metadata"))
    validation = _as_mapping(producer_metadata.get("validation"))
    claims_validation = _as_mapping(producer_metadata.get("claims_validation"))
    return any(
        (
            _metadata_bool(producer_metadata.get("claims_validation_required")),
            _metadata_bool(producer_metadata.get("requires_claims_validation")),
            _metadata_bool(producer_metadata.get("source_pack_claims_validation_required")),
            _metadata_bool(validation.get("claims_required")),
            _metadata_bool(validation.get("source_pack_claims_required")),
            _metadata_bool(claims_validation.get("required")),
        )
    )


def _walk_mapping(root: Mapping[str, Any], path: Sequence[str]) -> Mapping[str, Any]:
    current: Any = root
    for key in path:
        current = _as_mapping(current).get(key)
    return _as_mapping(current)


def _has_claims_signal(report: Mapping[str, Any]) -> bool:
    return any(
        key in report
        for key in (
            "validator",
            "validator_name",
            "model",
            "model_name",
            "llm_model",
            "unsupported_claim_count",
            "unsupported_claims",
            "warnings",
            "status",
        )
    )


def _find_claims_report(artifact: Mapping[str, Any]) -> Mapping[str, Any]:
    paths = (
        ("claims_validation",),
        ("validation", "claims"),
        ("post_verification",),
        ("verification_summary",),
    )
    for root_name in ("review_metadata", "version_metadata", "producer_metadata"):
        root = _as_mapping(artifact.get(root_name))
        for path in paths:
            report = _walk_mapping(root, path)
            if _has_claims_signal(report):
                return report
    return {}


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _unsupported_claim_count(report: Mapping[str, Any]) -> int | None:
    count = _int_or_none(report.get("unsupported_claim_count"))
    if count is not None:
        return count
    unsupported_claims = report.get("unsupported_claims")
    if isinstance(unsupported_claims, Sequence) and not isinstance(unsupported_claims, (str, bytes)):
        return len(unsupported_claims)
    return None


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return list(value)
    return [value]


def _claims_validation_metadata(
    artifact: Mapping[str, Any],
    report: Mapping[str, Any],
) -> dict[str, Any] | None:
    if not report:
        return None

    producer_metadata = _as_mapping(artifact.get("producer_metadata"))
    status = str(report.get("status") or "").strip().lower()
    unsupported_count = _unsupported_claim_count(report)
    return {
        "status": status or "passed",
        "validator": (
            report.get("validator")
            or report.get("validator_name")
            or producer_metadata.get("claims_validator")
            or "claims_source_pack_v1"
        ),
        "model": (
            report.get("model")
            or report.get("model_name")
            or report.get("llm_model")
            or producer_metadata.get("claims_validator_model")
        ),
        "unsupported_claim_count": unsupported_count,
        "warnings": _as_list(report.get("warnings") or report.get("unresolved_warnings")),
    }


def _reject_failed_claims_report(report: Mapping[str, Any]) -> None:
    status = str(report.get("status") or "").strip().lower()
    unsupported_count = _unsupported_claim_count(report)
    if status in _FAIL_STATUSES or (unsupported_count is not None and unsupported_count > 0):
        raise WorkspaceArtifactExportStateError("workspace_artifact_claims_validation_failed")


def render_source_quote(quote: str) -> str:
    """Quote source text in Markdown so that none of its lines can leave the blockquote."""
    return "  > " + re.sub(r"\r(?!\n)|\n", r"\g<0>  > ", quote)


def _check_section_citations(artifact: Mapping[str, Any]) -> None:
    """Revalidate legacy and accepted versions against their own section evidence."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_syntax import section_references

    analysis = _walk_mapping(artifact, ("version_metadata", "workspaceClient", "data", "sectionAnalysis"))
    if not analysis:
        return

    def records(parent: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
        rows = parent.get(key, [])
        if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
            raise WorkspaceArtifactExportStateError("workspace_artifact_unresolved_citation")
        return rows

    def check(text: Any, receipt: Any, allowed: set[str]) -> None:
        findings = records(_as_mapping(receipt), "findings")
        numeric = {key for key, value in _walk_mapping(_as_mapping(receipt), ("evidence",)).items()
                   if isinstance(key, str) and key.isdecimal() and isinstance(value, Mapping)}
        if section_references(str(text or ""), supplied) - allowed - numeric or any(
            _as_mapping(item).get("reason") in {"citation_not_resolved", "citation_source_changed_or_unresolved"}
            for item in findings
        ):
            raise WorkspaceArtifactExportStateError("workspace_artifact_unresolved_citation")

    body = str(artifact.get("content") or "") + "\n"  # The last quote may end the text.
    all_ids: set[str] = set()
    # Only text of the source. An indented list of numbers has no "[1]" on one line.
    supplied = json.dumps([analysis.get("title"), [
        [section.get("title"), section.get("attribution_contexts"),
         [entry.get("quote") for batch in records(section, "batches") for entry in records(batch, "evidence")]]
        for section in records(analysis, "sections")
    ]], ensure_ascii=False, indent=0, default=str)
    for section in records(analysis, "sections"):
        local: set[str] = set()
        for batch in records(section, "batches"):
            for entry in records(batch, "evidence"):
                identifier = entry.get("id")
                if isinstance(identifier, str) and re.fullmatch(r"E\d+\.\d+\.\d+", identifier):
                    local.add(identifier)
                    # The renderer appends literal PDF excerpts, including source footnotes.
                    quote = entry.get("quote")
                    if isinstance(quote, str) and section_references(quote):
                        # Outputs saved earlier prefixed only the first line of a quote.
                        for rendered in (render_source_quote(quote), f"  > {quote}"):
                            body = body.replace(f"\n{rendered}\n", "\n")
        check(section.get("content"), section.get("claim_verification"), local)
        all_ids.update(local)
    check(analysis.get("synthesis"), analysis.get("synthesis_verification"), all_ids)
    check(body, None, all_ids)


def validate_workspace_artifact_for_export(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a workspace artifact immediately before export."""
    if str(artifact.get("review_state") or "draft") != "accepted":
        raise WorkspaceArtifactExportStateError("workspace_artifact_not_accepted")

    family = _artifact_family(artifact)
    _reject_placeholder_content(artifact, family)

    _check_section_citations(artifact)
    claims_required = _claims_validation_required(artifact)
    claims_report = _find_claims_report(artifact)
    if claims_required and not claims_report:
        raise WorkspaceArtifactExportStateError("workspace_artifact_claims_validation_missing")
    if claims_report:
        _reject_failed_claims_report(claims_report)

    checks = ["accepted_review_state"]
    if family is not None:
        checks.extend(("content_present", "placeholder_rejected"))
    if claims_required or claims_report:
        checks.append("claims_validation")

    return {
        "status": "passed",
        "validator": "workspace_artifact_export_v1",
        "artifact_family": family,
        "checks": checks,
        "claims_validation_required": claims_required,
        "claims_validation": _claims_validation_metadata(artifact, claims_report),
    }
