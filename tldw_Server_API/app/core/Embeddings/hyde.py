"""
hyde.py - HYDE/doc2query helper utilities

Provides a minimal question generator and normalization/hash helpers for
Option A HYDE integration (generated inside the embedding worker).

Generation is best-effort and returns an empty list on failure or when
provider/model are not configured. The embedding worker should treat HYDE
as optional and never block baseline embeddings.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

from loguru import logger

_DEFAULT_PROMPT = (
    "Generate {n} concise, user-style questions that a researcher might ask "
    "and that can be answered by the following text. Avoid duplicates. "
    "Keep each question 6-20 words. Write one question per line ending in a question mark."
)


def normalize_question(text: str) -> str:
    """Normalize question text for hashing/dedup.

    Steps: NFC normalize, lowercase, collapse whitespace, strip trailing
    punctuation/closers like .,;:!? ) ] ' " and dashes.
    """
    try:
        if not isinstance(text, str):
            text = str(text or "")
        s = unicodedata.normalize("NFC", text).strip().lower()
        # Collapse whitespace
        s = re.sub(r"\s+", " ", s)
        # Strip trailing punctuation and closers (em/en dashes via \u2013/\u2014)
        s = re.sub(r"""[\s\-\u2013\u2014]*[.;:!?\)\]\}"']*$""", "", s)
        return s
    except Exception:
        return (text or "").strip().lower()


def question_hash(text: str) -> str:
    """Return SHA256 hex digest of normalized question text."""
    norm = normalize_question(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _build_prompt(n: int, language: str | None) -> str:
    base = _DEFAULT_PROMPT.format(n=max(1, int(n)))
    if language and language not in ("auto", ""):
        return base + f" Generate the questions in {language}."
    return base


def _split_lines(output: str) -> list[str]:
    # Split into non-empty lines; strip bullets/numbers
    lines: list[str] = []
    for raw in (output or "").splitlines():
        t = raw.strip()
        if not t:
            continue
        t = re.sub(r"^[\-\*\u2022\d\.\)\s]+", "", t)
        if t:
            lines.append(t)
    return lines


def _dedupe_and_trim(items: list[str], n: int) -> list[str]:
    seen = set()
    out: list[str] = []
    for q in items:
        norm = normalize_question(q)
        if not norm:
            continue
        if norm in seen:
            continue
        seen.add(norm)
        out.append(q.strip())
        if len(out) >= n:
            break
    return out


def generate_questions(
    text: str,
    n: int,
    provider: str | None = None,
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 96,
    language: str | None = None,
    prompt_version: int | None = None,
) -> list[str]:
    """Generate up to N HYDE questions for a chunk of text.

    Returns empty list on any error or when provider/model are not set.
    """
    try:
        if not provider or not model or n <= 0 or max_tokens <= 0:
            return []
        from tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib import analyze

        prompt = _build_prompt(n, language)
        # system_message can be light; keep instructions in custom prompt
        system_message = "You create short, useful research questions."
        out = analyze(
            provider,
            input_data=text,
            custom_prompt_arg=prompt,
            api_key=None,
            system_message=system_message,
            temp=temperature,
            streaming=False,
            recursive_summarization=False,
            chunked_summarization=False,
            chunk_options=None,
            model_override=model,
            max_tokens=max_tokens,
            input_is_literal_text=True,
            raise_on_error=True,
        )
        if not isinstance(out, str) or out.lstrip().lower().startswith("error:"):
            return []
        # Keep the existing allowance around the 6–20 word target for space-delimited
        # scripts while accepting non-whitespace scripts (e.g. CJK/Japanese/Thai)
        # including mixed script+ASCII technical queries. Filter before deduplication
        # so invalid lines never hide valid ones.
        def _is_non_whitespace_script_char(ch: str) -> bool:
            cp = ord(ch)
            return (
                0x3040 <= cp <= 0x30FF  # Hiragana & Katakana
                or 0x31F0 <= cp <= 0x31FF  # Katakana Phonetic Extensions
                or 0x3400 <= cp <= 0x4DBF  # CJK Unified Ideographs Ext A
                or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
                or 0xF900 <= cp <= 0xFAFF  # CJK Compatibility Ideographs
                or 0x20000 <= cp <= 0x2FA1F  # CJK Extensions B-F / Compatibility
                or 0x0E00 <= cp <= 0x0EFF  # Thai & Lao
                or 0x1000 <= cp <= 0x109F  # Myanmar
                or 0x1780 <= cp <= 0x17FF  # Khmer
            )

        def _valid_question_length(question: str) -> bool:
            words = question.split()
            if any(_is_non_whitespace_script_char(ch) for ch in question):
                body = question.rstrip("?？؟").strip()
                alnum_count = sum(1 for ch in body if unicodedata.category(ch)[0] in ("L", "N"))
                return 4 <= alnum_count <= 120 and len(words) <= 24
            return 3 <= len(words) <= 24

        bounded = [
            question for question in _split_lines(out)
            if len(question) <= 160
            and _valid_question_length(question)
            and question.endswith(("?", "？", "؟"))
            and not question.lower().startswith("error:")
        ]
        return _dedupe_and_trim(bounded, n)
    except Exception as exc:
        logger.debug("HYDE generation failed ({})", type(exc).__name__)
        return []
