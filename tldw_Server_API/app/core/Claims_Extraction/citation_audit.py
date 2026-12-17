"""Citation placement and support share units, never a success flag.

A source can resolve without supporting its claim. Neither fact establishes
that the writer answered the whole question. Only a rubric can assess that.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .citation_syntax import CITATION_RUN


def assessment(text: str, allowed: set[str], statuses: Iterable[str]) -> dict[str, Any]:
    """Report original unit counts, including skipped units in the placement denominator."""
    from .citation_support import LIMITS, _units, local_citation_gaps

    if len(text) > LIMITS["max_text_chars"]:
        return {"citation_review": [{"start": 0, "end": len(text), "reason": "text_or_unit_limit"}],
                "quality": {"citation_completeness": None, "citation_correctness": None,
                            "answer_completeness": None}}
    units = _units(text, LIMITS["max_units"])
    gaps = local_citation_gaps(text, allowed)
    judged = [s for s in statuses if s in {"supported", "contradicted", "unsupported"}]
    return {
        "citation_review": gaps,
        "quality": {
            "citation_completeness": {"passed": len(units) - len(gaps), "total": len(units)},
            "citation_correctness": {"passed": judged.count("supported"), "total": len(judged)},
            "answer_completeness": None,
        },
    }


class NumberedEvidence:
    """Bind numeric RAG references to the exact prompt order, before reranking or retrieval."""

    def __init__(self, answer: str, documents: Sequence[Any]) -> None:
        from .citation_support import LIMITS, _units

        self.answer = answer
        self.documents = {str(n): doc for n, doc in enumerate(documents, 1)
                          if isinstance(getattr(doc, "content", None), str) and doc.content.strip()}
        self.units = _units(answer, LIMITS["max_units"]) if len(answer) <= LIMITS["max_text_chars"] else []
        self.bindings = {unit["id"]: unit["evidence_ids"] for unit in self.units}

    def claims(self, maximum: int) -> list[Any]:
        """Keep exact offsets for placement. Citation numbers are never quantities in a claim."""
        from .claims_engine import Claim

        return [
            Claim(id=row["id"], text=CITATION_RUN.sub("", row["text"]).strip(),
                  span=(row["start"], row["end"]), requires_semantic_verification=True)
            for row in self.units[:max(0, maximum)]
        ]

    def selected(self, claim_id: str) -> list[Any]:
        ids = self.bindings[claim_id]
        if not ids or not self.documents.keys() >= set(ids):
            return []
        return [self.documents[key] for key in ids]

    def report(self, verifications: Sequence[Any]) -> dict[str, Any]:
        from tldw_Server_API.app.core.RAG.rag_service.types import VerificationStatus

        labels = {VerificationStatus.VERIFIED: "supported", VerificationStatus.REFUTED: "contradicted",
                  VerificationStatus.NUMERICAL_ERROR: "unsupported", VerificationStatus.MISQUOTED: "unsupported",
                  VerificationStatus.MISLEADING: "unsupported"}
        return assessment(self.answer, set(self.documents), (labels.get(v.status, "") for v in verifications))


def resolved_ids(evidence: Mapping[str, Any]) -> set[str]:
    """Exclude placeholders retained for missing or stale workspace sources."""
    return {key for key, entry in evidence.items() if isinstance(entry, Mapping)
            and not entry.get("resolution_error") and isinstance(entry.get("text"), str) and entry["text"].strip()}
