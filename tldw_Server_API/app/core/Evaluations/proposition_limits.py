"""Shared per-request work limits for proposition scoring, including batch admission."""

from collections.abc import Iterable

MAX_CLAIMS = 4_096
MAX_CLAIM_CHARS = 8_192
MAX_TOTAL_CHARS = 250_000
MAX_COMPARISONS = 1_000_000


def validate_proposition_work(pairs: Iterable[tuple[list[str], list[str]]]) -> None:
    """Reject oversized inputs before sanitization, tokenization or pairwise scoring."""
    claims = characters = comparisons = 0
    for extracted, reference in pairs:
        if not isinstance(extracted, list) or not isinstance(reference, list):
            raise ValueError("Propositions require lists of claims")
        claims += len(extracted) + len(reference)
        if claims > MAX_CLAIMS:
            raise ValueError(f"At most {MAX_CLAIMS} claims are allowed in total")
        comparisons += len(extracted) * len(reference)
        if comparisons > MAX_COMPARISONS:
            raise ValueError(f"At most {MAX_COMPARISONS} proposition comparisons are allowed")
        for items in (extracted, reference):
            for claim in items:
                if not isinstance(claim, str) or len(claim) > MAX_CLAIM_CHARS:
                    raise ValueError(f"Each claim must be a string of at most {MAX_CLAIM_CHARS} characters")
                characters += len(claim)
                if characters > MAX_TOTAL_CHARS:
                    raise ValueError(f"At most {MAX_TOTAL_CHARS} proposition characters are allowed in total")
