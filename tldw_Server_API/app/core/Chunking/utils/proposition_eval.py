"""
Proposition extraction evaluation utilities.

Provides simple precision/recall/F1 metrics against a reference set and
diagnostics such as density and average length. Designed to be dependency-light
but can use scikit-learn TF-IDF for semantic matching when available.
"""

import asyncio
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from tldw_Server_API.app.core.Evaluations.proposition_limits import validate_proposition_work
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import SYNC_ADAPTER_CALL_POOL, await_bounded_sync_call

# At most 512 KiB of float64 pair scores per block, including for the widest allowed reference list.
MAX_SIMILARITY_CELLS = 65_536

try:
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
    from sklearn.metrics.pairwise import cosine_similarity  # type: ignore

    _SKLEARN_AVAILABLE = True
except Exception:
    _SKLEARN_AVAILABLE = False


@dataclass
class PropositionEvalResult:
    precision: float
    recall: float
    f1: float
    matched: int
    total_extracted: int
    total_reference: int
    claim_density_per_100_tokens: float
    avg_prop_len_tokens: float
    dedup_rate: float
    details: dict[str, float | str]


def simple_tokenize(s: str) -> list[str]:
    """Split on whitespace for claim-length diagnostics and Jaccard scoring."""
    return s.split()


def _semantic_rows(extracted: list[str], reference: list[str]) -> Iterator[Iterable[float]] | None:
    """Fit one shared vocabulary, then yield bounded blocks in extraction order."""
    try:
        vectors = TfidfVectorizer().fit_transform(reference + extracted)
    except ValueError as exc:
        # The default analyzer ignores punctuation and one-character words.
        if "empty vocabulary" in str(exc):
            return None
        raise

    def rows() -> Iterator[Iterable[float]]:
        width = len(reference)
        block_size = max(1, MAX_SIMILARITY_CELLS // width)
        references = vectors[:width]
        for start in range(width, vectors.shape[0], block_size):
            block = cosine_similarity(vectors[start : start + block_size], references)
            # Sparse dot products of identical vectors can round just below the exact-match threshold.
            block[block >= 1.0 - 1e-12] = 1.0
            yield from block

    return rows()


def _jaccard_rows(extracted_tokens: list[list[str]], reference: list[str]) -> Iterator[Iterable[float]]:
    """Construct each token set once. Only the intersection needs to be materialized."""
    references = [set(simple_tokenize(claim.lower())) for claim in reference]

    def scores(words: set[str]) -> Iterator[float]:
        for other in references:
            common = len(words & other)
            yield common / (len(words) + len(other) - common) if common else 0.0

    for tokens in extracted_tokens:
        yield scores({token.lower() for token in tokens})


def _greedy_match(
    rows: Iterable[Iterable[float]], width: int, threshold: float, cancel_event: threading.Event | None
) -> int:
    """Assign each claim to its best eligible reference. Input order breaks equal-score ties."""
    used: set[int] = set()
    for row in rows:
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError
        best = None
        best_score = threshold
        for index, score in enumerate(row):
            if index not in used and (score > best_score or (best is None and score == best_score)):
                best, best_score = index, score
        if best is not None:
            used.add(best)
            if len(used) == width:
                break
    return len(used)


def evaluate_propositions(
    extracted: list[str],
    reference: list[str],
    method: str = "semantic",
    threshold: float = 0.7,
    *,
    cancel_event: threading.Event | None = None,
) -> PropositionEvalResult:
    """Measure one-to-one claim matches and report the actual scoring policy."""
    validate_proposition_work([(extracted, reference)])
    ex = [claim.strip() for claim in extracted if claim.strip()]
    ref = [claim.strip() for claim in reference if claim.strip()]
    total_ex = len(ex)
    total_ref = len(ref)
    effective = "semantic" if method == "semantic" and _SKLEARN_AVAILABLE else "jaccard"
    matched = 0
    token_count = 0
    if ex and ref:
        tokens = [simple_tokenize(claim) for claim in ex]
        token_count = sum(map(len, tokens))
        rows = _semantic_rows(ex, ref) if effective == "semantic" else None
        if rows is None:
            effective = "jaccard"
            rows = _jaccard_rows(tokens, ref)
        matched = _greedy_match(rows, total_ref, threshold, cancel_event)

    details: dict[str, float | str] = {
        "matched_reference_indices": matched,
        "threshold": threshold,
        "method": 1.0 if effective == "semantic" else 0.0,
        "requested_method": method,
        "effective_method": effective,
    }
    if not ex or not ref:
        score = 1.0 if not ex and not ref else 0.0
        return PropositionEvalResult(score, score, score, 0, total_ex, total_ref, 0.0, 0.0, 0.0, details)

    precision = matched / total_ex
    recall = matched / total_ref
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return PropositionEvalResult(
        precision=precision,
        recall=recall,
        f1=f1,
        matched=matched,
        total_extracted=total_ex,
        total_reference=total_ref,
        claim_density_per_100_tokens=total_ex / token_count * 100,
        avg_prop_len_tokens=token_count / total_ex,
        dedup_rate=1 - len({e.lower() for e in ex}) / total_ex,
        details=details,
    )


async def evaluate_propositions_async(
    extracted: list[str], reference: list[str], method: str, threshold: float
) -> PropositionEvalResult:
    """Run a bounded scoring call and drain the worker before propagating cancellation."""
    stop = threading.Event()
    result: PropositionEvalResult = await await_bounded_sync_call(
        lambda: evaluate_propositions(extracted, reference, method, threshold, cancel_event=stop),
        pool=SYNC_ADAPTER_CALL_POOL,
        exhaustion_message="Proposition scoring capacity is exhausted",
        cancel_event=stop,
    )
    return result
