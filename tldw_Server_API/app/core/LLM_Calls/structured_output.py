"""Parse and normalize structured JSON output returned by LLM calls.

The module accepts raw model payloads (for example plain text, fenced JSON, or
already-parsed dict/list objects), extracts candidate JSON, and returns
JSON-compatible Python values. In lenient mode it may strip ``<think>`` tags,
inspect fenced blocks, and probe balanced JSON fragments; strict mode limits
recovery and enforces tighter schema expectations.

Behavior is controlled by :class:`StructuredOutputOptions`, and parsing/schema
failures are reported through the centralized structured-output exceptions
imported from ``app.core.exceptions``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from tldw_Server_API.app.core.exceptions import (
    StructuredOutputNoPayloadError,
    StructuredOutputParseError,
    StructuredOutputSchemaError,
)


@dataclass(frozen=True)
class StructuredOutputOptions:
    """Configuration for structured-output parsing and item extraction.

    Attributes:
        parse_mode: Parsing mode. ``"lenient"`` (default) enables recovery
            heuristics; ``"strict"`` minimizes candidate rewriting/probing.
        strip_think_tags: Whether lenient candidate building strips
            completed ``<think>...</think>`` regions outside JSON strings before
            fence and fragment recovery. Intact JSON is tried unchanged first.
        wrapper_key: Preferred container key expected to hold extracted item
            lists when normalizing object payloads.
        allow_top_level_list: Whether a top-level list is accepted without
            requiring ``wrapper_key`` wrapping.
        max_fragments: Maximum number of balanced JSON fragments to probe from
            free-form text in lenient mode. Completed containers count in
            opening order, including children of incomplete parents.

    Notes:
        ``strict`` behavior is derived from ``parse_mode`` via the ``strict``
        property.
    """

    parse_mode: str = "lenient"
    strip_think_tags: bool = True
    wrapper_key: str | None = None
    allow_top_level_list: bool = True
    max_fragments: int = 8

    @property
    def strict(self) -> bool:
        """Return whether strict parsing behavior should be applied.

        Returns:
            bool: ``True`` when ``parse_mode`` resolves to ``"strict"``,
            otherwise ``False`` for lenient behavior.
        """
        return str(self.parse_mode or "lenient").strip().lower() == "strict"


# Consume escapes so a broken string cannot restart at every escaped quote.
# A quoted example can contain a literal tag. In prose, reject a closing
# quote just after a container opener or whitespace. It may be the first
# key of the visible answer following an unmatched quote in the reasoning.
_THINK_TOKENS = re.compile(
    r'\\["\\]|"</?think>"'
    r'|"(?:[^"\\\x00-\x1f]|\\.)*'
    r'(?:"(?=\s*(?:[:,\]}]|```|</?think>|$))|(?<![{\[\s])"(?=\s|[.!?;]))'
    r'|</?think>',
    re.IGNORECASE,
)


def _strip_think_tags(text: str) -> str:
    """Remove completed reasoning regions, preserving literal tags and unclosed text."""
    if "<" not in text:
        return text
    depth = cursor = start = 0
    visible: list[str] = []
    for token in _THINK_TOKENS.finditer(text):
        if text[token.start()] != "<":
            continue
        if text[token.start() + 1] != "/":
            if not depth:
                start = token.start()
            depth += 1
        elif depth:
            depth -= 1
            if not depth:
                visible.append(text[cursor:start])
                cursor = token.end()
    if not cursor:
        return text
    visible.append(text[cursor:])
    return "".join(visible).strip()


def _extract_fenced_blocks(text: str) -> Iterator[str]:
    """Yield triple-backtick fenced blocks in source order."""
    cursor = 0
    while True:
        start = text.find("```", cursor)
        if start < 0:
            return
        end = text.find("```", start + 3)
        if end < 0:
            return
        payload = text[start + 3 : end]
        if payload[:4].lower() == "json" and (len(payload) == 4 or payload[4].isspace()):
            payload = payload[4:]
        yield payload.strip()
        cursor = end + 3


def _extract_balanced_json_fragments(text: str, *, max_fragments: int) -> Iterator[str]:
    """Match delimiters once, then probe completed containers in opening order.

    A broken or unfinished parent does not consume a slot or hide complete
    children. Delay slicing until a fragment is requested, even for deep input.
    """
    pairs = {"{": "}", "[": "]"}
    stack: list[tuple[int, str]] = []
    ends: dict[int, int] = {}
    in_string = escaped = False
    for idx, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch in '"\r\n':
                in_string = False
        elif ch == '"' and stack:
            in_string = True
        elif ch in pairs:
            ends[idx] = 0
            stack.append((idx, pairs[ch]))
        elif ch in "}]" and stack:
            start, expected = stack.pop()
            if expected == ch:
                ends[start] = idx + 1
            else:
                stack.clear()

    for start, end in ends.items():
        if end:
            yield text[start:end]
            max_fragments -= 1
            if max_fragments <= 0:
                return


def _build_parse_candidates(text: str, *, options: StructuredOutputOptions) -> Iterator[str]:
    """Try intact JSON first in stripping mode, then recover only from visible text.

    Strict and explicit no-strip modes retain their original fence-first order.
    """
    strip = options.strip_think_tags and not options.strict
    if strip:
        yield text
    visible = _strip_think_tags(text) if strip else text
    if not visible:
        return
    yield from _extract_fenced_blocks(visible)
    if not strip or visible != text:
        yield visible
    if not options.strict:
        yield from _extract_balanced_json_fragments(visible, max_fragments=max(1, int(options.max_fragments)))


def parse_structured_output(
    payload: Any,
    *,
    options: StructuredOutputOptions | None = None,
) -> Any:
    """Parse a model payload into a JSON-compatible Python value.

    Args:
        payload: Raw model output (text, dict, list, or None).
        options: Optional parser configuration. Defaults to lenient mode.

    Returns:
        Parsed JSON as native Python structures.

    Raises:
        StructuredOutputNoPayloadError: No parseable JSON candidate was found.
    """

    resolved = options or StructuredOutputOptions()
    if isinstance(payload, (dict, list)):
        return payload
    if payload is None:
        raise StructuredOutputNoPayloadError("Model output was empty.")

    text = str(payload).strip()
    if not text:
        raise StructuredOutputNoPayloadError("Model output was empty or whitespace-only.")

    candidates = _build_parse_candidates(text, options=resolved)

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (RecursionError, TypeError, ValueError) as exc:
            last_error = exc

    raise StructuredOutputNoPayloadError(f"Unable to parse JSON payload: {last_error}")


def _judgment_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate keys before the decoder silently replaces an earlier judgment."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise StructuredOutputNoPayloadError("The judgment contains duplicate JSON keys.")
    return result


def _reject_nonfinite_number(token: str) -> None:
    """The Python decoder accepts NaN and Infinity as extensions to JSON."""
    raise StructuredOutputNoPayloadError(f"{token} is not a JSON number.")


_JUDGMENT_DECODER = json.JSONDecoder(object_pairs_hook=_judgment_object, parse_constant=_reject_nonfinite_number)
_JUDGMENT_BOUNDARY = re.compile(r"```|[\[\]{}]")
_OPEN_JSON_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n\s*", re.IGNORECASE)


def _judgment_prose(text: str) -> bool:
    """Distinguish a prose wrapper from JSON tokens outside the answer."""
    words = text.strip()
    if not words or words in {".", "!"}:
        return True
    if words[0] in "\"'`,:;" or re.match(r"(?:true|false|null|NaN|-?Infinity)\b", words):
        return False
    if words.count('"') % 2 or re.search(r':\s*"[^"]*"\s*:$', words):
        return False
    if re.fullmatch(r"[+-]?\d[\d.eE+-]*", words):
        return False
    return any(char.isalpha() for char in words)


def _nonempty_string_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(isinstance(item, str) for item in value)


def parse_first_json_container(payload: Any) -> dict[str, Any] | list[Any]:
    """Read one complete judgment, including supported model prose and JSON fences.

    For historical claim extraction, prose can introduce another nonempty list of
    strings after the first. Adjacent values, competing verdicts and incomplete
    containers have no unambiguous judgment.
    """
    if isinstance(payload, (dict, list)):
        return payload
    if not isinstance(payload, str):
        raise StructuredOutputNoPayloadError("Expected a JSON payload.")

    text = payload.strip()
    while text.lower().startswith("<think>"):
        end = text.lower().find("</think>", len("<think>"))
        if end < 0:
            raise StructuredOutputNoPayloadError("Unclosed reasoning block before the judgment.")
        text = text[end + len("</think>") :].lstrip()

    opening = _JUDGMENT_BOUNDARY.search(text)
    if opening is None:
        raise StructuredOutputNoPayloadError("Expected a JSON judgment.")
    offset = opening.start()
    preamble = text[:offset]
    if not _judgment_prose(preamble) or (preamble and preamble[-1].isalnum()):
        raise StructuredOutputNoPayloadError("Unexpected content before the JSON judgment.")
    fenced = opening.group() == "```"
    if fenced:
        fence = _OPEN_JSON_FENCE.match(text, offset)
        if fence is None:
            raise StructuredOutputNoPayloadError("Expected a JSON fence.")
        offset = fence.end()

    first = None
    while True:
        try:
            value, end = _JUDGMENT_DECODER.raw_decode(text, offset)
        except (ValueError, RecursionError) as exc:
            raise StructuredOutputNoPayloadError("The JSON judgment is incomplete or invalid.") from exc
        if not isinstance(value, (dict, list)):
            raise StructuredOutputSchemaError("Expected a JSON object or array.")
        if first is None:
            first = value
        elif not _nonempty_string_list(value):
            raise StructuredOutputNoPayloadError("The response contains competing judgments.")

        if fenced:
            close = re.match(r"\s*```", text[end:])
            if close is None:
                raise StructuredOutputNoPayloadError("The fenced judgment contains extra content or is unclosed.")
            end += close.end()

        boundary = _JUDGMENT_BOUNDARY.search(text, end)
        prose = text[end : boundary.start() if boundary else len(text)]
        if not _judgment_prose(prose) or (prose and not prose[0].isspace() and prose[0] not in ".!?"):
            raise StructuredOutputNoPayloadError("Unexpected content after the JSON judgment.")
        if boundary is None:
            return first
        if (
            fenced or boundary.group() != "[" or not any(char.isalpha() for char in prose)
            or not _nonempty_string_list(first)
        ):
            raise StructuredOutputNoPayloadError("The response contains extra JSON syntax.")
        offset = boundary.start()


def extract_items(
    payload: Any,
    *,
    wrapper_key: str | None = None,
    strict: bool = False,
    allow_top_level_list: bool = True,
    allow_string_items: bool = False,
    fallback_wrapper_keys: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    """Normalize parsed output into a list of item objects.

    Behavior differs by mode:
    - Strict mode enforces exact wrapper/list expectations and rejects fallback keys.
    - Lenient mode may fall back to alternate wrapper keys, wrap a top-level object
      as a single-item list, and optionally coerce string items to `{"text": ...}`.

    Args:
        payload: Parsed JSON value (usually from `parse_structured_output`).
        wrapper_key: Preferred key that should contain the list of items.
        strict: If `True`, enforce strict structure checks.
        allow_top_level_list: Whether list payloads are accepted without a wrapper.
        allow_string_items: Whether lenient mode should coerce string list items.
        fallback_wrapper_keys: Alternate keys to probe in lenient mode.
    """

    items: Any = payload
    selected_wrapper = wrapper_key

    if isinstance(payload, Mapping):
        if wrapper_key and wrapper_key in payload:
            items = payload.get(wrapper_key)
        else:
            matched_fallback = None
            if not strict:
                for alt_key in fallback_wrapper_keys:
                    if alt_key and alt_key in payload:
                        matched_fallback = alt_key
                        break
            if matched_fallback is not None:
                items = payload.get(matched_fallback)
                selected_wrapper = matched_fallback
            elif strict and wrapper_key:
                raise StructuredOutputSchemaError(
                    f"Expected wrapper key '{wrapper_key}' in strict mode."
                )
            else:
                items = [payload]
    elif isinstance(payload, list):
        if strict and wrapper_key and not allow_top_level_list:
            raise StructuredOutputSchemaError(
                f"Expected wrapper key '{wrapper_key}' in strict mode."
            )
        if not allow_top_level_list and wrapper_key:
            raise StructuredOutputSchemaError(
                f"Content must be wrapped under '{wrapper_key}'."
            )
        items = payload
    else:
        if selected_wrapper:
            raise StructuredOutputSchemaError(
                f"Content must be a list or wrapped object under '{selected_wrapper}'."
            )
        raise StructuredOutputSchemaError("Content must be a list or object.")

    if not isinstance(items, list):
        target = selected_wrapper or wrapper_key
        if target:
            raise StructuredOutputSchemaError(f"Wrapper '{target}' must contain a list.")
        raise StructuredOutputSchemaError("Expected a list.")

    normalized: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, Mapping):
            normalized.append(dict(item))
            continue
        if allow_string_items and isinstance(item, str) and not strict:
            normalized.append({"text": item})
            continue
        raise StructuredOutputSchemaError(
            "Each item must be an object."
            if strict
            else "Each item must be an object (or string in lenient mode)."
        )
    return normalized


__all__ = [
    "StructuredOutputNoPayloadError",
    "StructuredOutputOptions",
    "StructuredOutputParseError",
    "StructuredOutputSchemaError",
    "extract_items",
    "parse_first_json_container",
    "parse_structured_output",
]
