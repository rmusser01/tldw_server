"""Citation placement and support share units, never a success flag.

A source can resolve without supporting its claim. Neither fact establishes
that the writer answered the whole question. Only a rubric can assess that.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .citation_syntax import _BRACKET, CITATION_RUN, bracket_groups, extract_citation_ids, wrong_page

# The label that the RAG prompt puts above each source. Models copy it as a citation.
_SOURCE_LABEL = re.compile(r"\[Source ([1-9]\d*):[^\[\]\n]*\]")
# "[1]", "[1, 2]", "[1-3]", "[Source 1]" or "[1, PDF p. 12]". A year, a link, "[sic]" or "[1,200]" is text.
_NUMBERED = re.compile(r"\s*(?:Source )?[1-9]\d{0,2}\s*(?:[,;](?!\d{3}\b).*|[-–]\s*\d{1,3}\s*)?")
# Characters that no text uses stand in for a text's own brackets, so that every offset stays the same.
_AS_TEXT = str.maketrans("[]", "\ufdd0\ufdd1")
_AS_WRITTEN = str.maketrans("\ufdd0\ufdd1", "[]")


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

        self.documents = {str(n): doc for n, doc in enumerate(documents, 1)
                          if isinstance(getattr(doc, "content", None), str) and doc.content.strip()}
        markers = set().union(*(bracket_groups(doc.content) for doc in self.documents.values()))

        def known(numbers: str) -> bool:
            return self.documents.keys() >= set(re.findall(r"\d+", numbers))

        def bracket(match: Any) -> str:
            text: str = match[0]
            group = text[1:-1]
            # A number that names no source can be the source's own note marker.
            if _NUMBERED.fullmatch(group) and (known(group) or "".join(group.split()) not in markers):
                return text
            return text.translate(_AS_TEXT)

        # Read a copied label as its number.
        answer = _SOURCE_LABEL.sub(lambda m: f"[{m[1]}".ljust(len(m[0]) - 1) + "]", answer)
        self.answer = answer = _BRACKET.sub(bracket, answer)
        ids = extract_citation_ids(answer)
        # "[1-3]" cannot be matched. If all its sources exist and nothing else is cited, extract the claims instead.
        self.cited = any(key in self.documents or not known(key) for key in ids)
        self.units = _units(answer, LIMITS["max_units"]) if len(answer) <= LIMITS["max_text_chars"] else []
        self.bindings = {unit["id"]: unit["evidence_ids"] for unit in self.units}

    def claims(self, maximum: int) -> list[Any]:
        """Keep exact offsets for placement. Citation numbers are never quantities in a claim."""
        from .claims_engine import Claim

        return [
            Claim(id=row["id"], text=CITATION_RUN.sub("", row["text"]).strip().translate(_AS_WRITTEN),
                  span=(row["start"], row["end"]), requires_semantic_verification=True)
            for row in self.units[:max(0, maximum)]
        ]

    def selected(self, claim_id: str) -> list[Any]:
        ids = self.bindings[claim_id]
        if not ids or not self.documents.keys() >= set(ids):
            return []
        text = next(unit["text"] for unit in self.units if unit["id"] == claim_id)
        if wrong_page(text, {key: (self.documents[key].metadata or {}).get("page_spans") for key in ids}):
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
