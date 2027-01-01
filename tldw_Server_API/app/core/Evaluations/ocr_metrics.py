"""Exact character and word edit-distance metrics for OCR evaluation."""

import re
from collections.abc import Iterable, Sequence

_WORD = re.compile(r"\S+")


def _levenshtein(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Return exact edit distance using one row along the shorter sequence."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    return _distance_rows(seq_a, seq_b)


def _distance_rows(longer: Iterable[str], shorter: Sequence[str]) -> int:
    """Stream the long axis and retain only the current row."""
    row = list(range(len(shorter) + 1))
    for i, left in enumerate(longer, 1):
        diagonal, row[0] = row[0], i
        for j, right in enumerate(shorter, 1):
            above = row[j]
            row[j] = min(above + 1, row[j - 1] + 1, diagonal + (left != right))
            diagonal = above
    return row[-1]


def char_error_rate(hyp: str, ref: str) -> float:
    """Character Error Rate (CER) using Levenshtein distance over characters."""
    if not ref:
        return float(bool(hyp))
    return _levenshtein(hyp or "", ref) / len(ref)


def word_error_rate(hyp: str, ref: str) -> float:
    """Word Error Rate (WER) using Levenshtein distance over whitespace tokens."""
    hyp, ref = hyp or "", ref or ""
    ref_count = sum(1 for _ in _WORD.finditer(ref))
    if not ref_count:
        return float(_WORD.search(hyp) is not None)
    hyp_count = sum(1 for _ in _WORD.finditer(hyp))
    if not hyp_count:
        return 1.0
    longer, shorter = (hyp, ref) if hyp_count >= ref_count else (ref, hyp)
    distance = _distance_rows((match[0] for match in _WORD.finditer(longer)), shorter.split())
    return distance / ref_count
