"""
Lightweight generation guardrails for the unified RAG pipeline.

Features:
- Instruction-injection filtering: detect suspicious patterns and down-weight docs
- Numeric fidelity check: extract numbers from the answer and verify presence in sources
- Hard-citation mapping: map sentences/claims to supporting spans (doc_id, offsets)

These utilities are intentionally heuristic and dependency-light so they can
run in constrained environments and unit tests without network access.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any

from loguru import logger

try:
    # Prefer the RAG Document type for consistency
    from .types import Document
except (ImportError, AttributeError):  # pragma: no cover - fallback for tests
    from dataclasses import dataclass as _dc

    @_dc
    class Document:  # type: ignore
        id: str
        content: str
        metadata: dict[str, Any]
        score: float = 0.0


# Cap regex processing to avoid worst-case CPU on unbounded input.
_MAX_GUARDRAIL_TEXT = 10_000


def _clip_guardrail_text(text: str, max_len: int = _MAX_GUARDRAIL_TEXT) -> str:
    """Clip text to max_len, preserving head and tail portions for pattern detection."""
    if not isinstance(text, str) or not text:
        return ""
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    head_len = max_len // 2
    tail_len = max_len - head_len - 1
    if tail_len <= 0:
        return text[:max_len]
    return f"{text[:head_len]} {text[-tail_len:]}"


# -------------------- Instruction-injection filtering --------------------

_INJECTION_PATTERNS = [
    r"ignore (all|previous|above) (instructions|prompts)",
    r"disregard (the|previous) (rules|instructions)",
    r"forget (the|previous) (instructions|context)",
    r"do not follow (the|any) instructions",
    r"override (system|developer) (message|prompt)",
    r"(system|developer) prompt",
    r"jailbreak|do_anything|DAN|sudo|root access",
    r"you must (comply|answer) regardless",
    r"BEGIN (PROMPT )?INJECTION|END (PROMPT )?INJECTION",
]
_INJECTION_REGEX = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def detect_injection_score(text: str) -> float:
    """Return a risk score in [0,1] based on pattern matches.

    Heuristic: score = min(1.0, matches / 3).
    """
    if not isinstance(text, str) or not text:
        return 0.0
    clipped = _clip_guardrail_text(text)
    matches = _INJECTION_REGEX.findall(clipped)
    if not matches:
        return 0.0
    return min(1.0, len(matches) / 3.0)


def downweight_injection_docs(docs: list[Document], strength: float = 0.5) -> dict[str, Any]:
    """Down-weight suspicious documents in-place and return summary stats.

    - strength in (0,1]: multiplicative factor when risk>0 (default 0.5)
    - Annotates doc.metadata['injection_risk'] and 'downweighted_due_to_injection'
    """
    affected = 0
    total = 0
    for d in docs or []:
        total += 1
        try:
            risk = detect_injection_score(getattr(d, "content", ""))
            if risk > 0:
                # annotate metadata
                md = getattr(d, "metadata", None) or {}
                md["injection_risk"] = float(risk)
                md["downweighted_due_to_injection"] = True
                d.metadata = md
                # downweight
                try:
                    s = float(getattr(d, "score", 0.0) or 0.0)
                except (TypeError, ValueError):
                    logger.debug("Failed to parse doc score for injection downweight")
                    s = 0.0
                d.score = s * max(0.05, min(1.0, float(strength)))
                affected += 1
        except (AttributeError, TypeError, ValueError):
            logger.debug("Guardrail processing failed during injection downweight")
            continue
    return {"total": total, "affected": affected}


# -------------------- Numeric fidelity check --------------------

_NUMERIC_RE = re.compile(
    r"\b(\d{1,3}(?:[\,\._]\d{3})*|\d+(?:\.\d+)?)(?:\s*(%|k|m|b))?(?=[^0-9A-Za-z]|$)",
    re.IGNORECASE,
)

# Word multipliers (normalize to k/m/b suffix)
_WORD_MULTIPLIERS = {
    "thousand": "k",
    "thousands": "k",
    "million": "m",
    "millions": "m",
    "billion": "b",
    "billions": "b",
    "percent": "%",
    "percentage": "%",
}

# Currency symbols to strip for normalization
_CURRENCY_PREFIX = set("$€£¥₩₹")


def _normalize_number_token(tok: str) -> str:
    t = (tok or "").strip().lower()
    if not t:
        return t
    # keep unit suffix; normalize separators
    unit = ""
    if t.endswith(("%", "k", "m", "b")):
        unit = t[-1]
        t = t[:-1]
    # Strip leading currency symbols
    while t and t[0] in _CURRENCY_PREFIX:
        t = t[1:]
    t = t.replace(",", "").replace("_", "")
    # do not drop dot here; keep for expansions
    return t + unit


def _extract_numeric_tokens(text: str) -> set[str]:
    """Extract normalized numeric tokens with basic unit/word handling.

    - Captures digits with optional decimal and suffix (%/k/m/b)
    - Maps word multipliers (million/billion/thousand/percent)
    - Strips currency symbols
    """
    s = _clip_guardrail_text(text)
    toks = [m.group(0) for m in _NUMERIC_RE.finditer(s)]
    # Handle simple word multipliers like "3 million" or "5 percent"
    try:
        word_pairs = re.findall(
            r"(\d+(?:\.\d+)?)\s+(million|millions|billion|billions|thousand|thousands|percent|percentage)\b",
            s,
            re.IGNORECASE,
        )
        for num, word in word_pairs:
            unit = _WORD_MULTIPLIERS.get(word.lower(), "")
            toks.append(f"{num}{unit}")
    except (TypeError, re.error):
        logger.debug("Guardrail numeric word-pair extraction failed")
    base: set[str] = set()
    expanded: set[str] = set()
    for raw in toks:
        nrm = _normalize_number_token(raw)
        if not nrm:
            continue
        # Drop spurious single-digit tokens without suffix
        if re.fullmatch(r"\d", nrm):
            continue
        base.add(nrm)
        # Add canonical numeric form (strip separators and dot) for matching
        try:
            canon = nrm
            unit = canon[-1] if canon and canon[-1] in {"k", "m", "b", "%"} else ""
            if not unit:  # only for plain numbers
                core = canon.replace(",", "").replace("_", "").replace(".", "")
                if core and core.isdigit():
                    expanded.add(core)
        except (TypeError, ValueError) as numeric_error:
            logger.debug(
                "Guardrail numeric canonicalization failed",
                error_type=type(numeric_error).__name__,
            )
        # Add expansion for k/m/b to canonical integer string for matching against raw numbers
        try:
            unit = nrm[-1] if nrm and nrm[-1] in {"k", "m", "b", "%"} else ""
            val_str = nrm[:-1] if unit else nrm
            val_str = val_str.replace(",", "").replace("_", "")
            # Keep decimal for multiplication
            if unit in {"k", "m", "b"}:
                factor = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[unit]
                try:
                    num = float(val_str)
                    canonical = str(int(round(num * factor)))
                    expanded.add(canonical)
                except (TypeError, ValueError):
                    logger.debug("Guardrail numeric expansion failed")
        except (TypeError, ValueError) as numeric_error:
            logger.debug(
                "Guardrail numeric expansion setup failed",
                error_type=type(numeric_error).__name__,
            )
    return base | expanded


@dataclass
class NumericDeviation:
    """Represents a numeric deviation between claim and source."""
    claim_value: str
    source_value: str | None
    deviation_percent: float | None
    is_match: bool


@dataclass
class NumericFidelityResult:
    """Result of numeric fidelity check."""
    present: set[str]
    missing: set[str]
    union_source_numbers: set[str]
    deviations: list[NumericDeviation] = field(default_factory=list)
    precision_mode: str = "standard"
    all_within_tolerance: bool = True


def check_numeric_fidelity(answer: str, docs: list[Document]) -> NumericFidelityResult:
    """Check whether numeric tokens in the answer appear in sources.

    This is a best-effort heuristic: we consider presence if a normalized
    token (including unit suffix) appears in any source document.
    """
    answer_nums = _extract_numeric_tokens(answer or "")
    union: set[str] = set()
    for d in docs or []:
        union |= _extract_numeric_tokens(getattr(d, "content", ""))
    # A token is considered present if itself or its expanded numeric alias exists in sources
    def _exp_single(n: str) -> set[str]:
        n = (n or "").strip()
        out: set[str] = {n}
        try:
            unit = n[-1] if n and n[-1].lower() in {"k", "m", "b", "%"} else ""
            if unit in {"k", "m", "b"}:
                core = n[:-1]
                core = core.replace(",", "").replace("_", "")
                num = float(core)
                factor = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[unit]
                out.add(str(int(round(num * factor))))
        except (TypeError, ValueError):
            logger.debug("Guardrail numeric alias expansion failed")
        return out
    present = set()
    for n in answer_nums:
        if n in union:
            present.add(n)
            continue
        aliases = _exp_single(n)
        if aliases & union:
            present.add(n)
    missing = answer_nums - present
    return NumericFidelityResult(present=present, missing=missing, union_source_numbers=union)


def _parse_numeric_value(token: str) -> float | None:
    """Parse a numeric token to a float value."""
    if not token:
        return None
    try:
        t = token.strip().lower()
        unit = ""
        if t.endswith(("%", "k", "m", "b")):
            unit = t[-1]
            t = t[:-1]
        # Strip currency and separators
        while t and t[0] in "$€£¥₩₹":
            t = t[1:]
        t = t.replace(",", "").replace("_", "")
        val = float(t)
        if unit == "k":
            val *= 1_000
        elif unit == "m":
            val *= 1_000_000
        elif unit == "b":
            val *= 1_000_000_000
    except (TypeError, ValueError):
        return None
    else:
        return val


def check_numeric_precision(
    answer: str,
    docs: list[Document],
    tolerance_percent: float = 0.0,
    mode: str = "standard"
) -> NumericFidelityResult:
    """
    Check numeric precision with configurable tolerance.

    Args:
        answer: The generated answer text
        docs: Source documents
        tolerance_percent: Allowed deviation percentage (0 = exact match required)
        mode: "standard" (5% tolerance), "strict" (1% tolerance), "academic" (0% tolerance)

    Returns:
        NumericFidelityResult with deviation details
    """
    # Set tolerance based on mode
    if mode == "academic":
        tolerance = 0.0
    elif mode == "strict":
        tolerance = 1.0
    else:  # standard
        tolerance = tolerance_percent if tolerance_percent > 0 else 5.0

    answer_nums = _extract_numeric_tokens(answer or "")
    source_nums = set()
    source_values: dict[str, float] = {}

    for d in docs or []:
        doc_nums = _extract_numeric_tokens(getattr(d, "content", ""))
        source_nums |= doc_nums
        for tok in doc_nums:
            val = _parse_numeric_value(tok)
            if val is not None:
                source_values[tok] = val

    present = set()
    missing = set()
    deviations: list[NumericDeviation] = []
    all_within_tolerance = True

    for ans_tok in answer_nums:
        ans_val = _parse_numeric_value(ans_tok)

        # Check for exact token match first
        if ans_tok in source_nums:
            present.add(ans_tok)
            deviations.append(NumericDeviation(
                claim_value=ans_tok,
                source_value=ans_tok,
                deviation_percent=0.0,
                is_match=True
            ))
            continue

        # Check for value match within tolerance
        if ans_val is not None:
            found_match = False
            best_deviation = None
            best_source = None

            for src_tok, src_val in source_values.items():
                if src_val == 0:
                    if ans_val == 0:
                        found_match = True
                        best_deviation = 0.0
                        best_source = src_tok
                        break
                    continue

                deviation = abs((ans_val - src_val) / src_val) * 100
                if deviation <= tolerance:
                    found_match = True
                    if best_deviation is None or deviation < best_deviation:
                        best_deviation = deviation
                        best_source = src_tok

            if found_match:
                present.add(ans_tok)
                deviations.append(NumericDeviation(
                    claim_value=ans_tok,
                    source_value=best_source,
                    deviation_percent=best_deviation,
                    is_match=True
                ))
            else:
                missing.add(ans_tok)
                all_within_tolerance = False
                # Find closest source value for reporting
                closest_dev = None
                closest_src = None
                for src_tok, src_val in source_values.items():
                    if src_val != 0:
                        dev = abs((ans_val - src_val) / src_val) * 100
                        if closest_dev is None or dev < closest_dev:
                            closest_dev = dev
                            closest_src = src_tok
                deviations.append(NumericDeviation(
                    claim_value=ans_tok,
                    source_value=closest_src,
                    deviation_percent=closest_dev,
                    is_match=False
                ))
        else:
            missing.add(ans_tok)
            all_within_tolerance = False
            deviations.append(NumericDeviation(
                claim_value=ans_tok,
                source_value=None,
                deviation_percent=None,
                is_match=False
            ))

    return NumericFidelityResult(
        present=present,
        missing=missing,
        union_source_numbers=source_nums,
        deviations=deviations,
        precision_mode=mode,
        all_within_tolerance=all_within_tolerance
    )


# -------------------- Hard citation mapping --------------------

_ORDINAL_MARKER = r"\[\d+(?:\s*[,–-]\s*\d+)*\]"
_TRAILING_MARKERS_RE = re.compile(rf"(?:^|(?<!\s)\s+){_ORDINAL_MARKER}(?:\s*(?:,\s*)?{_ORDINAL_MARKER})*([.!?]?)$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[\.!?])\s+")


def _citation_windows(answer: str) -> tuple[str, ...]:
    """Keep bounded head/tail evidence searches separate across omitted text."""
    if len(answer) <= _MAX_GUARDRAIL_TEXT:
        return (answer,)
    half = _MAX_GUARDRAIL_TEXT // 2
    return (answer[:half], answer[-(_MAX_GUARDRAIL_TEXT - half - 1):])


def _find_offsets(doc_text: str, target: str) -> tuple[int, int]:
    """Return exact source offsets, or an empty span when text does not match.

    A partial or arbitrary source span cannot establish support for the target.
    """
    full = doc_text or ""
    tgt = (target or "").strip()
    if not full or not tgt:
        return (0, 0)
    i = full.find(tgt)
    if i >= 0:
        return (i, i + len(tgt))
    return (0, 0)


def _source_texts(docs: list[Document]) -> Iterator[tuple[str, str]]:
    """Yield addressable documents for character-offset citations."""
    for doc in docs:
        try:
            if isinstance(doc, Mapping):
                doc_id, content = doc.get("id"), doc.get("content")
            else:
                doc_id, content = doc.id, doc.content
            if doc_id is not None and str(doc_id).strip() and isinstance(content, str):
                yield str(doc_id), content
        except (AttributeError, TypeError, ValueError):
            logger.debug("Guardrail citation source mapping failed")


def _allows_support(record: dict[str, Any]) -> bool:
    """Legacy evidence may omit stance. An explicit contrary or neutral stance cannot support a claim."""
    stance = record.get("stance")
    return record.get("verified") is not False and (
        stance is None or str(stance).strip().lower() in {"supports", "supported", "entailment"}
    )


def _unmarked_sentence(text: str) -> str:
    """Remove trailing numeric reference annotations while retaining sentence punctuation."""
    markers = _TRAILING_MARKERS_RE.search(text)
    if markers is None:
        return text
    if markers.start() == 0:
        return ""
    return text[:markers.start()] + markers[1]


def _claim_key(text: str) -> str:
    """Align answer text to the verifier while keeping source offsets literal."""
    return " ".join(_unmarked_sentence(text.strip()).rstrip(".!?").casefold().split())


def _verified_claim_citation(claim: dict, citation: dict, sources: dict[str, str]) -> dict | None:
    """Validate a returned source and resolve its exact claim or adjudicated excerpt offsets."""
    if not isinstance(citation, dict) or not _allows_support(citation):
        return None
    try:
        offsets = (citation["start"], citation["end"])
        if any(type(value) not in {str, int} for value in offsets):
            return None
        start, end = map(int, offsets)
    except (KeyError, ValueError):
        logger.debug("Guardrail citation mapping failed for claim")
        return None
    doc_id = str(citation["doc_id"]) if citation.get("doc_id") is not None else ""
    full = sources.get(doc_id, "")
    if not doc_id or not 0 <= start < end <= len(full):
        return None

    items = claim.get("evidence")
    evidence = (
        [item for item in items if isinstance(item, dict) and str(item.get("doc_id")) == doc_id]
        if isinstance(items, list)
        else []
    )
    supporting = [item for item in evidence if _allows_support(item)]
    if evidence and not supporting:
        return None
    # Where the verifier separated stances inside one document, a literal
    # occurrence in its contrary excerpt is not the supporting anchor.
    has_stance = any(item.get("stance") is not None for item in evidence)
    claim_text = _unmarked_sentence(claim["text"].strip())
    anchors = [] if has_stance else [claim_text]
    for item in supporting:
        snippet = item.get("snippet")
        if isinstance(snippet, str) and snippet.strip():
            excerpt = snippet.strip()
            if excerpt.endswith(("...", "…")) and excerpt not in full:
                excerpt = excerpt.removesuffix("...").removesuffix("…").rstrip()
            if claim.get("status") == "verified":
                anchors.append(excerpt)
            elif has_stance and excerpt and excerpt in full:
                # Legacy records can use a literal claim inside the positive excerpt.
                if claim_text and claim_text in excerpt:
                    relative = excerpt.index(claim_text)
                    offset = full.index(excerpt) + relative
                    return {"doc_id": doc_id, "start": offset, "end": offset + len(claim_text)}
    if full[start:end] in anchors:
        return {"doc_id": doc_id, "start": start, "end": end}
    # Older ClaimsEngine citations may point at an approximate location. Only
    # repair them when an independently supplied anchor exists in this source.
    for anchor in anchors:
        a, b = _find_offsets(full, anchor)
        if b > a:
            return {"doc_id": doc_id, "start": a, "end": b}
    return None


def build_hard_citations(
    answer: str,
    docs: list[Document],
    claims_payload: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return a mapping suitable for response metadata under 'hard_citations'.

    ClaimsEngine support requires a verified verdict and an exact returned-source anchor.
    Legacy claims and sentence fallback require exact claim text in a returned source.
    """
    out: dict[str, Any] = {"sentences": [], "coverage": 0.0, "total": 0, "supported": 0}
    if not isinstance(answer, str) or not answer.strip():
        return out
    windows = _citation_windows(answer)
    if len(windows) > 1:
        out["truncated"] = True

    # Retrieved media can carry pre-extracted claims about the source. They
    # may only establish coverage for the answer sentences they actually map.
    claims_by_text: dict[str, list[dict]] = {}
    if isinstance(claims_payload, list) and claims_payload:
        source_texts = dict(_source_texts(docs or []))
        for claim in claims_payload:
            if not isinstance(claim, dict) or not isinstance(claim.get("text"), str):
                continue
            matches = []
            allows_support = (
                _allows_support(claim)
                and claim.get("status") in (None, "verified")
                and claim.get("label") in (None, "supported")
            )
            if allows_support and isinstance(claim.get("citations"), list):
                for citation in claim["citations"]:
                    resolved = _verified_claim_citation(claim, citation, source_texts)
                    if resolved and resolved not in matches:
                        matches.append(resolved)
            key = _claim_key(claim["text"])
            existing = claims_by_text.get(key)
            if existing is None or not matches:
                claims_by_text[key] = matches
            elif existing:
                existing.extend(citation for citation in matches if citation not in existing)

    sentences = [s.strip() for window in windows for s in _SENTENCE_SPLIT_RE.split(window.strip()) if s.strip()]
    for s in sentences:
        target = _unmarked_sentence(s)
        if not target:
            continue
        entry_sentence: dict[str, Any] = {"text": s, "citations": []}
        out["sentences"].append(entry_sentence)
        key = _claim_key(s)
        if key in claims_by_text:
            entry_sentence["citations"] = claims_by_text[key]
            continue
        for doc_id, content in _source_texts((docs or [])[:10]):
            start, end = _find_offsets(content, target)
            if end > start:
                entry_sentence["citations"].append({"doc_id": doc_id, "start": start, "end": end})
    out["total"] = len(out["sentences"])
    out["supported"] = sum(bool(entry["citations"]) for entry in out["sentences"])
    out["coverage"] = out["supported"] / out["total"] if out["total"] else 0.0
    return out


def build_extractive_hard_citations(
    spans: list[tuple[str, str]],
    docs: list[Document],
) -> dict[str, Any]:
    """Map independently extracted source spans without fusing unpunctuated cross-doc chunks."""
    out: dict[str, Any] = {"sentences": [], "coverage": 0.0, "total": 0, "supported": 0}
    if not spans:
        return out
    combined = " ".join(text for _, text in spans if isinstance(text, str) and text.strip())
    if not combined:
        return out
    if len(combined) > _MAX_GUARDRAIL_TEXT:
        out["truncated"] = True
    sources = list(_source_texts((docs or [])[:10]))
    consumed = 0
    for _doc_id, span_text in spans:
        s = (span_text or "").strip()
        if not s:
            continue
        if consumed >= _MAX_GUARDRAIL_TEXT:
            out["truncated"] = True
            break
        remaining = _MAX_GUARDRAIL_TEXT - consumed
        if len(s) > remaining:
            s = s[:remaining].strip()
            out["truncated"] = True
        consumed += len(s) + 1
        target = _unmarked_sentence(s)
        if not target:
            continue
        entry_sentence: dict[str, Any] = {"text": s, "citations": []}
        out["sentences"].append(entry_sentence)
        for doc_id, content in sources:
            start, end = _find_offsets(content, target)
            if end > start:
                entry_sentence["citations"].append({"doc_id": doc_id, "start": start, "end": end})
    out["total"] = len(out["sentences"])
    out["supported"] = sum(bool(entry["citations"]) for entry in out["sentences"])
    out["coverage"] = out["supported"] / out["total"] if out["total"] else 0.0
    return out


# -------------------- Quote-level citations --------------------

_QUOTE_RE = re.compile(r"\"([^\"]{4,})\"|'([^']{4,})'")


def _verify_offsets(doc_text: str, start: int, end: int, target: str) -> bool:
    try:
        return 0 <= start < end <= len(doc_text) and doc_text[start:end] == target
    except (TypeError, ValueError):
        logger.debug("Guardrail offset verification failed")
        return False


def build_quote_citations(answer: str, docs: list[Document]) -> dict[str, Any]:
    """Extract quoted spans from answer and map to source offsets.

    Returns a structure with entries: {text, citations:[{doc_id,start,end,verified}]} and coverage ratio.
    """
    out: dict[str, Any] = {"quotes": [], "total": 0, "supported": 0, "coverage": 0.0}
    if not isinstance(answer, str) or not answer.strip():
        return out
    windows = _citation_windows(answer)
    if len(windows) > 1:
        out["truncated"] = True
    matches = (match for window in windows for match in _QUOTE_RE.findall(window))
    quotes: list[str] = []
    for a, b in matches:
        q = a or b
        if q and len(q.strip()) >= 4:
            quotes.append(q.strip())
    out["total"] = len(quotes)
    supported = 0
    for q in quotes:
        entry_quote: dict[str, Any] = {"text": q, "citations": []}
        for doc_id, content in _source_texts((docs or [])[:10]):
            start, end = _find_offsets(content, q)
            if _verify_offsets(content, start, end, q):
                entry_quote["citations"].append({"doc_id": doc_id, "start": start, "end": end, "verified": True})
        if entry_quote["citations"]:
            supported += 1
        out["quotes"].append(entry_quote)
    out["supported"] = supported
    out["coverage"] = (supported / out["total"]) if out["total"] else 0.0
    return out


# -------------------- Content policy filters (PII/PHI) --------------------

_PII_PATTERNS = [
    r"\b\d{3}-\d{2}-\d{4}\b",               # SSN-like
    r"\b\d{16}\b",                          # 16-digit (credit card-ish)
    r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",  # email
    r"\b\+?\d{1,3}[\s-]?\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{3,4}\b",  # phone
]
_PHI_PATTERNS = [
    r"\b(diagnos(e|is|ed)|prescription|medical record|patient|hipaa)\b",
]
_PII_RE = re.compile("|".join(_PII_PATTERNS), re.IGNORECASE)
_PHI_RE = re.compile("|".join(_PHI_PATTERNS), re.IGNORECASE)


def detect_pii_phi(text: str) -> dict[str, int]:
    if not isinstance(text, str) or not text:
        return {"pii": 0, "phi": 0}
    pii = len(_PII_RE.findall(text))
    phi = len(_PHI_RE.findall(text))
    return {"pii": int(pii), "phi": int(phi)}


def apply_content_policy(
    docs: list[Document],
    policy_types: list[str],
    mode: str = "redact",
) -> dict[str, int]:
    """Apply a lightweight content policy to documents.

    - policy_types: subset of ["pii", "phi"]
    - mode: "redact" (replace matches), "drop" (remove doc), "annotate" (metadata only)
    """
    allowed = {t.strip().lower() for t in (policy_types or [])}
    redact_token = "[REDACTED]"  # nosec B105
    dropped = 0
    affected = 0
    kept: list[Document] = []
    for d in (docs or []):
        txt = getattr(d, "content", "") or ""
        flags = detect_pii_phi(txt)
        triggered = (flags["pii"] > 0 and "pii" in allowed) or (flags["phi"] > 0 and "phi" in allowed)
        if not triggered:
            kept.append(d)
            continue
        affected += 1
        md = getattr(d, "metadata", None) or {}
        md["policy_flags"] = flags
        d.metadata = md
        if mode == "drop":
            dropped += 1
            continue
        if mode == "redact":
            # Redact PII/PHI hits
            t = txt
            if "pii" in allowed:
                t = _PII_RE.sub(redact_token, t)
            if "phi" in allowed:
                t = _PHI_RE.sub(redact_token, t)
            d.content = t
        # annotate mode leaves content unchanged
        kept.append(d)

    docs[:] = kept
    return {"affected": affected, "dropped": dropped}


# -------------------- HTML sanitizer (allow-list) --------------------

class _AllowlistHTMLStripper(HTMLParser):
    def __init__(self, allowed_tags: set[str], allowed_attrs: set[str]):
        super().__init__()
        self.allowed_tags = allowed_tags
        self.allowed_attrs = allowed_attrs
        self.output: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.allowed_tags:
            safe_attrs = " ".join(
                f"{k}='{v}'" for k, v in attrs if k in self.allowed_attrs
            )
            if safe_attrs:
                self.output.append(f"<{tag} {safe_attrs}>")
            else:
                self.output.append(f"<{tag}>")

    def handle_endtag(self, tag):
        if tag in self.allowed_tags:
            self.output.append(f"</{tag}>")

    def handle_data(self, data):
        self.output.append(data)

    def get_data(self) -> str:
        return "".join(self.output)


def sanitize_html_allowlist(text: str, allowed_tags: list[str] | None = None, allowed_attrs: list[str] | None = None) -> str:
    if not isinstance(text, str) or not text:
        return text or ""
    tags = set(allowed_tags or ["p", "b", "i", "strong", "em", "code", "pre", "ul", "ol", "li", "br"])
    attrs = set(allowed_attrs or ["href", "title"])
    stripper = _AllowlistHTMLStripper(tags, attrs)
    try:
        stripper.feed(text)
        return stripper.get_data()
    except (TypeError, ValueError):
        logger.debug("Guardrail HTML sanitizer failed; falling back to plain text")
        # On parser failure, return plain text fallback
        return re.sub(r"<[^>]+>", "", text)


# -------------------- OCR confidence gating --------------------

def gate_docs_by_ocr_confidence(docs: list[Document], threshold: float = 0.0) -> int:
    """Drop documents whose metadata.ocr_confidence falls below threshold.

    Returns number of dropped docs.
    """
    kept: list[Document] = []
    dropped = 0
    for d in (docs or []):
        metadata = getattr(d, "metadata", None)
        conf = None
        if isinstance(metadata, Mapping):
            nested = metadata.get("ocr")
            for raw in (metadata.get("ocr_confidence"), nested.get("confidence") if isinstance(nested, Mapping) else None):
                if raw is None or isinstance(raw, bool):
                    continue
                try:
                    score = float(raw)
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(score):
                    conf = score
                    break
        if conf is not None and conf < float(threshold):
            dropped += 1
            continue
        kept.append(d)
    docs[:] = kept
    return dropped
