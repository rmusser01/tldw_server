"""Resolve current selected Media and bind verifier passages without storing source text."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from ..AuthNZ.account_lock import is_security_locked
from ..AuthNZ.permissions import MEDIA_READ
from ..AuthNZ.rbac import user_has_permission
from ..AuthNZ.repos.users_repo import AuthnzUsersRepo
from ..Claims_Extraction import artifact_verification as verifier
from ..Claims_Extraction.claims_engine import _find_offsets
from ..Claims_Extraction.runtime_config import resolve_claims_llm_config, resolve_claims_verification_llm_config
from ..DB_Management.media_db import api as media
from ..RAG.rag_service.types import Document, VerificationStatus
from .artifact_generation import _table_units
from .claim_ledger import (
    CannotCheck,
    Finding,
    Head,
    Inputs,
    InvalidReview,
    Passage,
    ReviewConflict,
    ReviewUnavailable,
    Source,
    canonical,
    digest,
    table_rows,
)

PARSER = "studio-table-v1"


async def owner_can_read(owner: int) -> bool:
    """Revalidate the durable account and Media grant for workers and worksheet delivery."""
    repo = await AuthnzUsersRepo.from_pool()
    user = await repo.get_user_by_id(owner)
    return bool(
        user
        and user.get("is_active")
        and not is_security_locked(user)
        and not user.get("deleted")
        and await asyncio.to_thread(user_has_permission, owner, MEDIA_READ)
    )


@dataclass(frozen=True)
class Evidence:
    """Short-lived owner-visible documents. Only Inputs may enter a durable record."""

    inputs: Inputs
    documents: dict[str, Document] = field(repr=False)
    provider: str
    model: str | None

    def passages(self, raw: list[dict]) -> tuple[Passage, ...]:
        """Only a unique exact substring or a verified explicit locator supports a decision."""
        by_id = {doc.id: (key, doc.content) for key, doc in self.documents.items()}
        passages = []
        for item in raw:
            pair = by_id.get(item.get("doc_id") or "")
            snippet = item.get("snippet")
            if not pair or not isinstance(snippet, str) or not snippet.strip() or len(snippet) > 4000:
                continue
            source_id, text = pair
            start, end = item.get("start_offset"), item.get("end_offset")
            if start is None and end is None:
                # The Claims judge adds a display ellipsis to long excerpts.
                # Pass an empty assertion to forbid matching a different span as fallback.
                start, end = _find_offsets(text, "", snippet)
                snippet = text[start:end]
                if not snippet or text.find(snippet, start + 1) >= 0:
                    continue
            if type(start) is int and type(end) is int and 0 <= start < end <= len(text) and text[start:end] == snippet:
                passages.append(Passage(source_id, start, end, digest(snippet)))
        return tuple(passages)

    def cited(self, claim: dict) -> tuple[Passage, ...]:
        """Passages the judge quoted. The report's evidence list is only what the judge was shown."""
        texts = {doc.id: doc.content for doc in self.documents.values()}
        quoted = []
        for ref in claim.get("citations") or []:
            text, start, end = texts.get(ref.get("doc_id")), ref.get("start"), ref.get("end")
            if text and type(start) is int and type(end) is int and 0 <= start < end <= len(text):
                quoted.append({"doc_id": ref["doc_id"], "snippet": text[start:end]})
        return self.passages(quoted)

    def quote(self, ref: Passage) -> dict:
        """Read one checked range from the live document, or refuse if its words changed."""
        doc = self.documents.get(ref.source_id)
        if not doc or not (0 <= ref.start < ref.end <= len(doc.content)):
            raise ReviewConflict
        snippet = doc.content[ref.start : ref.end]
        if digest(snippet) != ref.passage_digest:
            raise ReviewConflict
        return {"source_id": ref.source_id, "start": ref.start, "end": ref.end, "snippet": snippet}

    def present(self, row: dict) -> dict:
        """Rehydrate only checked ranges under the current authorization."""
        raw = row["evidence_json"]
        if digest(raw) != row["evidence_digest"]:
            raise ReviewConflict
        excerpts = [self.quote(Passage(**value)) for value in json.loads(raw)]
        fields = (
            "occurrence_id",
            "unit_key",
            "unit_ordinal",
            "machine_status",
            "checked_at",
            "review_version",
            "action",
            "actor",
            "reason",
            "decided_at",
            "origin_run_id",
            "origin_occurrence_id",
        )
        return {**{k: row.get(k) for k in fields}, "evidence": excerpts, "issues": json.loads(row["issues_json"])}


def read_owned_media(media_db: Any, media_id: int, owner_id: str) -> dict:
    """Load one live document the owner may read. Every refusal looks the same."""
    row = media.get_media_by_id(media_db, media_id, include_deleted=False, include_trash=False)
    if (
        not row
        or row.get("id") != media_id
        or row.get("deleted")
        or row.get("is_trash")
        or row.get("system_operation_id")
        or not row.get("uuid")
        or not row.get("version")
        or (
            row.get("visibility", "personal") == "personal"
            and row.get("owner_user_id") is not None
            and str(row["owner_user_id"]) != owner_id
        )
    ):
        raise ReviewUnavailable
    return row


def bind_source(link: dict, row: dict) -> tuple[Source, Document]:
    """Fingerprint one selected link and its document text."""
    mid, text = link["media_id"], row["content"]
    source = Source(
        link["id"],
        link["version"],
        mid,
        str(row["uuid"]),
        str(row["version"]),
        digest(text),
        source_type=link["source_type"] or "media",
    )
    metadata = {"source_type": "media", "source_id": str(mid), "media_id": mid}
    return source, Document(id=f"media:{mid}", content=text, metadata=metadata)


def judge_config() -> tuple[str, str | None, float]:
    """Choose the verification model. A model never carries over to a different provider."""
    provider, model, temperature = resolve_claims_llm_config()
    override, override_model = resolve_claims_verification_llm_config()
    if override and override != provider:
        model = None
    return override or provider, override_model or model, temperature


def resolve(db: Any, media_db: Any, head: Head) -> Evidence:
    """Resolve the ordered selected association set. Never fall back to an unrelated summary."""
    store = db.workspace_store
    if db.owner_user_id != head.owner_id:
        raise ReviewUnavailable
    selected = [s for s in store.list_workspace_sources(head.workspace_id) if s["selected"]]
    if not selected:
        raise CannotCheck("no_sources")
    if len(selected) > 120:
        raise CannotCheck("too_many_sources")
    sources, documents, seen = [], {}, set()
    total = 0
    for link in selected:
        mid = link["media_id"]
        if mid in seen:
            raise CannotCheck("duplicate_document")
        seen.add(mid)
        try:
            if not mid:
                raise ReviewUnavailable
            row = read_owned_media(media_db, mid, head.owner_id)
        except ReviewUnavailable:
            # One word for missing, deleted and somebody else's, so it does not say which.
            raise CannotCheck("source_unavailable") from None
        text = row.get("content")
        if not isinstance(text, str) or not text.strip():
            raise CannotCheck("empty_source")
        total += len(text.encode())
        if total > 8 * 1024 * 1024:
            raise CannotCheck("sources_too_large")
        source, documents[link["id"]] = bind_source(link, row)
        sources.append(source)
    provider, model, temperature = judge_config()
    policy = digest(
        canonical(
            [
                PARSER,
                "cited-passage-v2",
                provider,
                model,
                temperature,
                verifier._MAX_UNITS_BY_ARTIFACT["data_table"],
                verifier._MAX_TEXT_CHARS_BY_ARTIFACT["data_table"],
                verifier._MAX_CLAIMS_PER_UNIT_BY_ARTIFACT["data_table"],
            ]
        )
    )
    return Evidence(Inputs(tuple(sources), policy), documents, provider, model)


def saved_units(db: Any, base: Head) -> list[verifier.ArtifactVerificationUnit]:
    """Verify the exact saved Markdown. Do not regenerate or accept client-supplied units."""
    card = db.workspace_store.get_workspace_artifact(base.workspace_id, base.artifact_id)
    if (
        not card
        or card["artifact_version_id"] != base.artifact_version_id
        or digest(card["content"]) != base.content_digest
    ):
        raise ReviewConflict
    rows = table_rows(card["content"])
    if len(rows) - 1 > verifier._MAX_UNITS_BY_ARTIFACT["data_table"]:
        raise CannotCheck("too_many_rows")
    units = _table_units(card["content"])
    if any(len(unit.text) > verifier._MAX_TEXT_CHARS_BY_ARTIFACT["data_table"] for unit in units):
        raise CannotCheck("row_too_long")
    return units


async def check(units: list[verifier.ArtifactVerificationUnit], evidence: Evidence) -> tuple[Finding, ...]:
    """Validate both directions of the verifier's unit-to-claim mapping."""
    result = await verifier.verify_generated_artifact_against_sources(
        artifact_type="data_table",
        units=units,
        source_documents=list(evidence.documents.values()),
        generation_provider=None,
        generation_model=None,
        verification_provider=evidence.provider,
        verification_model=evidence.model,
    )
    claims = result.report.get("claims") or []
    if len(result.unit_results) != len(units) or len(claims) != len(units) or result.metadata.get("cap_hit"):
        raise InvalidReview("Incomplete verifier response.")
    indexed = {claim["claim_id"]: claim for claim in claims}
    findings = []
    for unit, report in zip(units, result.unit_results, strict=True):
        if (
            unit.unit_id != report.unit_id
            or len(report.claim_ids) != 1
            or report.metadata.get("text_truncated")
            or report.metadata.get("claims_truncated")
        ):
            raise InvalidReview("Ambiguous verification unit.")
        claim_id = report.claim_ids[0]
        claim = indexed.pop(claim_id, None)
        if (
            not claim
            or claim["claim_text"] != unit.text
            or [claim["status"]] != report.statuses
            or claim_id != f"{unit.unit_id}:c1"
        ):
            raise InvalidReview("Unmapped claim.")
        # Support needs the judge's own quote. Other results keep the excerpt it was shown, for inspection.
        verified = claim["status"] == VerificationStatus.VERIFIED.value
        passages = evidence.cited(claim) if verified else evidence.passages(claim.get("evidence", []))
        issues = ("external_knowledge",) if claim.get("requires_external_knowledge") else ()
        findings.append(
            Finding(
                unit.unit_id,
                unit.metadata["row_index"],
                claim_id,
                digest(unit.text),
                digest(canonical([unit.unit_id, unit.text])),
                claim["status"],
                passages,
                issues,
            )
        )
    return tuple(findings)
