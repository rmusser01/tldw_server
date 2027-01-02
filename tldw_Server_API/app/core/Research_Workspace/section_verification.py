"""Adapt exact section evidence and owned provider calls to strict Claims checks."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import Any

from tldw_Server_API.app.core.Claims_Extraction.citation_protocol import SUPPORT_PROTOCOL, compatible_finding
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
)
from tldw_Server_API.app.core.Research_Workspace.section_attribution import (
    contributor_heading,
    render_attribution_context,
)
from tldw_Server_API.app.core.Sync_Contracts.citation_support_types import validate_claim_verification


def section_evidence_map(section: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Resolve saved evidence against the current, fingerprint-checked owned source."""
    evidence = {}
    source = snapshot["content"]
    for batch in section["batches"]:
        for item in batch.get("evidence", []):
            start, end = item.get("start_char"), item.get("end_char")
            if (
                type(start) is not int or type(end) is not int or not 0 <= start < end <= len(source)
                or source[start:end] != item.get("quote")
            ):
                continue  # Missing bindings become explicit unknown-citation findings.
            evidence[item["id"]] = {
                "text": source[start:end], "source_id": section["source_id"], "media_id": section["media_id"],
                "start_char": start, "end_char": end, "navigation_version": section["navigation_version"],
                "page_spans": item.get("page_spans", []),
                "contributor_heading": contributor_heading(section.get("attribution_contexts", []), start, end),
                "attribution_context": render_attribution_context(section.get("attribution_contexts", []), start, end),
            }
    return evidence


def without_echoed_passages(claim: str, passages: list[str]) -> str:
    """Remove only a complete terminal echo of the supplied IDs, retaining punctuation."""
    label = r"P[1-9]\d{0,5}"
    separate = rf"\[{label}\](?:[ \t]*\[{label}\])*"
    grouped = rf"\[{label}(?:,[ \t]*{label})+\]"
    match = re.fullmatch(rf"([^\[\]]+)({separate}|{grouped})([.!?]?)\s*", claim)
    if match and re.findall(label, match[2]) == passages and any(c.isalnum() for c in match[1]):
        return match[1].rstrip() + match[3]
    # Older extraction drafts may have used a single consecutive pair range.
    match = re.fullmatch(rf"([^\[\]]+)\[({label})[-–]({label})\]\s*", claim)
    if not match or not match[1].strip():
        return claim
    if int(match[3][1:]) != int(match[2][1:]) + 1:
        return claim
    return match[1].rstrip() if passages == [match[2], match[3]] else claim


def _claim_groups(batch: dict[str, Any]) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for item in batch.get("evidence", []):
        fields = tuple(str(item.get(key) or "") for key in ("claim", "author", "interpretation", "limitations"))
        groups.setdefault(fields, []).append(item)
    return groups


def batch_claim_text(batch: dict[str, Any], *, repair_resolved: set[str] | None = None) -> str:
    """Build verification text and optionally repair matching labels in source-checked rows."""
    return "\n\n".join(batch_claim_lines(batch, repair_resolved=repair_resolved))


def batch_claim_lines(batch: dict[str, Any], *, repair_resolved: set[str] | None = None) -> list[str]:
    """Keep each complete claim with its own qualifications and all its evidence IDs."""
    lines = []
    for (claim, author, interpretation, limitations), items in _claim_groups(batch).items():
        # Existing drafts may still contain temporary labels alongside saved evidence IDs.
        text = without_echoed_passages(claim, [item.get("source_span_id", "") for item in items])
        ids = [item["id"] for item in items]
        if text != claim and repair_resolved is not None and repair_resolved.issuperset(ids):
            # The offline reader also scans the evidence rows in the rendered report.
            for item in items:
                item["claim"] = text
        for label, value in (("Attributed to", author), ("Interpretation", interpretation), ("Limitations", limitations)):
            if value:
                text += f" {label}: {value}."
        lines.append(text + " " + " ".join(f"[{item}]" for item in dict.fromkeys(ids)))
    return lines


def _compact_extraction_context(
    batch: dict[str, Any], contexts: list[dict[str, Any]], evidence: dict[str, dict[str, Any]],
) -> None:
    """Bind contiguous extraction spans to one source projection without changing chapter evidence."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import _evidence_for_unit

    for items in _claim_groups(batch).values():
        ids = [item["id"] for item in items]
        if len(ids) < 2 or not all(key in evidence for key in ids):
            continue
        rows = [evidence[key] for key in ids]
        # Preserve the projection hashed into existing receipts. Only use the
        # reference table at verification time if this projection still overflows.
        _, _, error = _evidence_for_unit({"evidence_ids": ids}, evidence, allow_reference_table=False)
        if error != "cited_evidence_limit":
            continue
        # The map was resolved from one section and snapshot. A gap would bring
        # uncited material or a neighbouring byline into the shared projection.
        if any(a["end_char"] != b["start_char"] for a, b in zip(rows, rows[1:])):
            continue
        shared = render_attribution_context(
            contexts, rows[0]["start_char"], rows[-1]["end_char"], tabulate_footnotes=True,
        )
        if any(row["attribution_context"] for row in rows) and (not shared or '"omitted":true' in shared):
            continue
        for key, row in zip(ids, rows):
            evidence[key] = {**row, "attribution_context": shared, "extraction_group": ids}


async def verify_section_batches(section: dict[str, Any], snapshot: dict[str, Any], verify: Any) -> dict[str, Any]:
    """Check completed extraction claims while retaining failed or unread portions."""
    evidence = section_evidence_map(section, snapshot)
    for index, batch in enumerate(section["batches"], 1):
        if batch["status"] != "completed":
            continue
        own_evidence = {item["id"]: evidence[item["id"]] for item in batch.get("evidence", []) if item["id"] in evidence}
        _compact_extraction_context(batch, section.get("attribution_contexts", []), own_evidence)
        batch["verification_text"] = batch_claim_text(batch, repair_resolved=set(own_evidence))
        await verify(batch, "claim_verification", batch["verification_text"], own_evidence,
                     f"{section['title']}, extracted claims in portion {index}")
    return evidence


def evidence_digest(evidence: dict[str, Any]) -> str:
    """Bind reuse to exact evidence and the citation-to-context prompt protocol."""
    serialized = json.dumps(evidence, sort_keys=True, ensure_ascii=False)
    if any(isinstance(item.get("attribution_context"), str) and item["attribution_context"] for item in evidence.values()):
        # Earlier prompts supplied these contexts without their citation bindings.
        serialized = "citation-attribution-bindings-v1\n" + serialized
    return hashlib.sha256(serialized.encode()).hexdigest()


def _matches_inputs(
    report: Any, text: str, evidence: dict[str, Any], *, provider: str | None, model: str | None,
) -> bool:
    """Validate the full report identity independently of pending checks."""
    try:
        validate_claim_verification(report)
    except ValueError:
        return False
    if (
        not report["findings"] or report["provider"] != provider or report["model"] != model
        or report["text_sha256"] != hashlib.sha256(text.encode()).hexdigest()
        or report.get("evidence_sha256") != evidence_digest(evidence)
    ):
        return False
    previous_end = 0
    for finding in report["findings"]:
        start, end = finding["start"], finding["end"]
        if (end > len(text) or text[start:end] != finding["text"]
                or any(character.isalnum() for character in text[previous_end:start])):
            return False
        previous_end = end
    return not any(character.isalnum() for character in text[previous_end:])


def retryable_check(finding: Mapping[str, object]) -> bool:
    """Only unfinished provider work can benefit from another window on identical inputs."""
    if finding["status"] == "not_checked":
        return finding["reason"] == "verification_deadline"
    return finding["status"] == "error" and finding["reason"] in {
        "judge_timeout", "judge_provider_failed", "judge_completion_unconfirmed", "judge_response_invalid",
    }


def _terminal(finding: dict[str, Any], evidence: dict[str, Any]) -> bool:
    """Keep negative decisions and unchanged input limits as well as approvals."""
    if finding["status"] == "not_checked" and finding["reason"] == "cited_evidence_limit":
        from tldw_Server_API.app.core.Claims_Extraction.citation_support import _evidence_for_unit

        # Reopen old limits only when the exact cited group now fits.
        if len(finding["evidence_ids"]) > 1:
            return _evidence_for_unit(finding, evidence)[2] is not None
    return finding["status"] in {"supported", "unsupported", "contradicted", "uncited"} or (
        finding["status"] == "not_checked" and finding["reason"] in {
            "text_or_unit_limit", "cited_evidence_limit", "report_size_limit",
        }
    )


def _compatible_unit(protocol: str | None, row: dict[str, Any], evidence: dict[str, Any]) -> bool:
    return compatible_finding(protocol, row["text"], {
        key: evidence[key] for key in row["evidence_ids"] if key in evidence
    }, refusal=(row.get("reason") or "") if row.get("status") == "unsupported" else "")


def _compatible_report(report: dict[str, Any], evidence: dict[str, Any]) -> bool:
    protocol = report.get("context", {}).get("support_protocol")
    return all(_compatible_unit(protocol, row, evidence) for row in report["findings"])


def verification_is_current(
    report: Any, text: str, evidence: dict[str, Any], *, provider: str | None, model: str | None,
) -> bool:
    """Skip an entire receipt only if all findings are terminal for these inputs."""
    return (
        _matches_inputs(report, text, evidence, provider=provider, model=model)
        and _compatible_report(report, evidence) and all(_terminal(finding, evidence) for finding in report["findings"])
    )


def can_resume_verification(
    report: Any, text: str, evidence: dict[str, Any], *, provider: str | None, model: str | None,
    allow_partial_upgrade: bool = False,
) -> bool:
    """Require unchanged parsed units, evidence receipts and settings for selective retry."""
    if not report or not _matches_inputs(report, text, evidence, provider=provider, model=model):
        return False
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import matching_receipt_units

    return (allow_partial_upgrade or _compatible_report(report, evidence)) and matching_receipt_units(report, text, evidence)


def unavailable_verification(text: str, *, provider: str | None, model: str | None) -> dict[str, Any]:
    """Retain a bounded, credential-free failure receipt instead of losing a draft."""
    return {
        "version": 1, "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "verdict": "unverified",
        "provider": provider, "model": model,
        "coverage": {"total": 1, "evaluated": 0, "supported": 0, "uncovered": 1, "complete": False},
        "findings": [{"id": "C1", "text": text, "start": 0, "end": len(text), "evidence_ids": [],
                      "status": "error", "reason": "Citation support could not be checked. Retry verification."}],
        "evidence": {}, "limits": {}, "context": {},
    }


async def verify_section_text(
    text: str, evidence_by_id: dict[str, Any], *, settings: Any, provider_credentials: Any,
    chat_fn: Any, on_provider_success: Any = None, context: dict[str, Any] | None = None,
    previous_report: dict[str, Any] | None = None, automatic_retry: bool = False,
) -> dict[str, Any]:
    """Reuse the Job's already resolved credential and the accounted chat gateway."""
    from tldw_Server_API.app.core.Claims_Extraction.citation_support import verification_options, verify_cited_text

    async def analyze(
        api_endpoint: str | None, input_data: Any, prompt: str | None, api_key: str | None,
        system_message: str | None, temp: float | None = None, *args: Any, **kwargs: Any,
    ) -> Any:
        response = await chat_fn(
            api_endpoint=settings.provider, model=settings.model,
            messages_payload=[{"role": "user", "content": prompt or str(input_data)}],
            system_message=system_message, temp=0, streaming=False,
            **verification_options(settings.provider, settings.model, settings.max_tokens),
            **{PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY: provider_credentials},
            **({"response_format": {"type": "json_object"}} if settings.provider in {"openai", "deepseek"} else {}),
        )
        if on_provider_success is not None:
            await on_provider_success()
        return response

    retained = {}
    if previous_report and can_resume_verification(
        previous_report, text, evidence_by_id, provider=settings.provider, model=settings.model,
        allow_partial_upgrade=True,
    ):
        protocol = previous_report.get("context", {}).get("support_protocol")
        retained = {
            i: row for i, row in enumerate(previous_report["findings"])
            if (_terminal(row, evidence_by_id) or (automatic_retry and not retryable_check(row)))
            and _compatible_unit(protocol, row, evidence_by_id)
        }

    result = await verify_cited_text(
        text, evidence_by_id, provider=settings.provider, model=settings.model, analyze_fn=analyze,
        context={**(context or {}), "support_protocol": SUPPORT_PROTOCOL},
        retained_findings=retained,
    )
    if (previous_report and retained and _compatible_report(previous_report, evidence_by_id)
            and any(row["reason"] == "report_size_limit" for row in result["findings"])):
        return previous_report
    return result


def render_claim_verification(report: Any) -> str:
    """Include visible support findings in ordinary Markdown and portable exports."""
    if not isinstance(report, dict):
        return "Citation support: not checked."
    label = {"supported": "supported by cited passages", "needs_revision": "needs review", "unverified": "not fully checked"}.get(
        report.get("verdict", ""), "not checked"
    )
    coverage = report.get("coverage") or {}
    lines = [f"**Citation support: {label}.** {coverage.get('evaluated', 0)} of {coverage.get('total', 0)} text units checked. "
             "Automated source-support assessment; separate from human review."]
    descriptions = {
        "shared_trailing_citation": "Independent statements share a citation. Cite each statement locally.",
        "missing_citation": "Add a citation to this statement.",
        "unknown_citation": "This citation could not be resolved.",
        "citation_without_claim": "Attach this citation to its claim.",
        "text_or_unit_limit": "Split the text to finish checking citations.",
    }
    for gap in report.get("citation_review", []):
        if isinstance(gap, dict) and gap.get("reason") in descriptions:
            lines.append(f"- Characters {gap.get('start')}–{gap.get('end')}. {descriptions[gap['reason']]}")
    for finding in report.get("findings", []):
        if finding.get("status") == "supported":
            continue
        citations = " ".join(f"[{value}]" for value in finding.get("evidence_ids", []))
        lines.append(f"- {finding.get('status', 'not_checked')}: {finding.get('text', '')} {citations}\n"
                     f"  Reason: {finding.get('reason', 'Support has not been established.')}")
    return "\n\n".join(lines)
