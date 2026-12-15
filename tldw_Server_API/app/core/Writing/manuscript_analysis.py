"""Manuscript analysis service -- structured LLM analysis of writing content."""
from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from pydantic import Field, TypeAdapter
from typing_extensions import TypedDict

from loguru import logger

from tldw_Server_API.app.core.exceptions import (
    LLMPolicyRefusal, LLMQuotaExceededError, ManuscriptAnalysisUnavailable, StructuredOutputSchemaError,
)
from tldw_Server_API.app.core.LLM_Calls.provider_results import raise_if_content_filtered
from tldw_Server_API.app.core.Writing.manuscript_limits import (
    NARRATIVE_CHARS,
    PACING_CHARS,
    REFERENCE_CHARS,
)

PACING_PROMPT = """Analyze the pacing of the following text. Return a JSON object with:
- "pacing": float 0-1 (0=very slow, 1=very fast)
- "tension": float 0-1 (0=no tension, 1=maximum)
- "atmosphere": float 0-1 (0=flat, 1=rich)
- "engagement": float 0-1 (0=boring, 1=gripping)
- "assessment": string (1-2 sentence summary)
- "beats": list of strings (key story beats found)

Text:
{text}

Return ONLY valid JSON, no markdown fences."""


PLOT_HOLES_PROMPT = """Analyze the following manuscript for plot holes and inconsistencies.

Characters: {characters}
World Info: {world_info}

Manuscript text:
{text}

Return a JSON object with:
- "plot_holes": list of objects with "title" (string), "description" (string), "severity" ("low"/"medium"/"high"/"critical"), "location_hint" (string)
- "inconsistencies": list of strings describing each inconsistency

Return ONLY valid JSON, no markdown fences."""


CONSISTENCY_PROMPT = """Check the following manuscript for character and world-building consistency.

Characters: {characters}
World Info: {world_info}

Manuscript text:
{text}

Return a JSON object with:
- "character_issues": list of objects with "character_name", "issue", "severity" ("low"/"medium"/"high")
- "world_issues": list of objects with "entity_name", "issue", "severity"
- "timeline_issues": list of strings
- "overall_score": float 0-1 (1=perfectly consistent)

Return ONLY valid JSON, no markdown fences."""


_SYSTEM_MESSAGE = (
    "You are a literary analysis assistant. "
    "Respond ONLY with valid JSON. No explanatory text."
)


_Score = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class _Pacing(TypedDict, total=False):
    pacing: _Score
    tension: _Score
    atmosphere: _Score
    engagement: _Score
    assessment: str
    beats: list[str]


class _PlotHole(TypedDict):
    title: str
    description: str
    severity: Literal["low", "medium", "high", "critical"]
    location_hint: str


class _PlotHoles(TypedDict, total=False):
    plot_holes: list[_PlotHole]
    inconsistencies: list[str]


class _CharacterIssue(TypedDict):
    character_name: str
    issue: str
    severity: Literal["low", "medium", "high"]


class _WorldIssue(TypedDict):
    entity_name: str
    issue: str
    severity: str


class _Consistency(TypedDict, total=False):
    character_issues: list[_CharacterIssue]
    world_issues: list[_WorldIssue]
    timeline_issues: list[str]
    overall_score: _Score


_PACING_RESULT = TypeAdapter(_Pacing)
_PLOT_RESULT = TypeAdapter(_PlotHoles)
_CONSISTENCY_RESULT = TypeAdapter(_Consistency)


async def analyze_pacing(
    text: str,
    *,
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Analyze pacing, tension, atmosphere of text."""
    return await _run_structured_analysis(
        PACING_PROMPT.format(text=text[:PACING_CHARS]),
        validator=_PACING_RESULT,
        provider=provider,
        model=model,
    )


async def analyze_plot_holes(
    text: str,
    characters: str = "",
    world_info: str = "",
    *,
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Detect plot holes and inconsistencies."""
    return await _run_structured_analysis(
        PLOT_HOLES_PROMPT.format(
            text=text[:NARRATIVE_CHARS],
            characters=characters[:REFERENCE_CHARS],
            world_info=world_info[:REFERENCE_CHARS],
        ),
        validator=_PLOT_RESULT,
        provider=provider,
        model=model,
    )


async def analyze_consistency(
    text: str,
    characters: str = "",
    world_info: str = "",
    *,
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Check character/world consistency."""
    return await _run_structured_analysis(
        CONSISTENCY_PROMPT.format(
            text=text[:NARRATIVE_CHARS],
            characters=characters[:REFERENCE_CHARS],
            world_info=world_info[:REFERENCE_CHARS],
        ),
        validator=_CONSISTENCY_RESULT,
        provider=provider,
        model=model,
    )


async def _run_structured_analysis(
    prompt: str,
    *,
    validator: TypeAdapter,
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Send structured analysis prompt to LLM and parse JSON response."""
    try:
        from tldw_Server_API.app.core.Chat.chat_service import perform_chat_api_call_async
    except ImportError:
        logger.warning("Chat service not available for manuscript analysis")
        raise ManuscriptAnalysisUnavailable("Analysis service unavailable") from None

    kwargs: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "system_message": _SYSTEM_MESSAGE,
        "temp": 0.3,
    }
    if provider:
        kwargs["api_endpoint"] = provider
    if model:
        kwargs["model"] = model

    try:
        response = await perform_chat_api_call_async(**kwargs, llm_surface="writing.manuscript")
        raise_if_content_filtered(response)
    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise
    except Exception as exc:  # noqa: BLE001 - provider adapters have heterogeneous transport errors
        logger.bind(error_type=type(exc).__name__).warning("Manuscript analysis provider call failed")
        raise ManuscriptAnalysisUnavailable("Analysis service unavailable") from None

    try:
        content = _strip_markdown_fences(_extract_content(response))
        result = json.loads(content)
        # Accept partial results with recognized fields and preserve extra provider metadata.
        if not validator.validate_python(result, strict=True) or "error" in result:
            raise ValueError("No successful manuscript analysis fields")
        # Reject non-finite numbers or invalid Unicode in additional fields, too.
        json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, RecursionError) as exc:
        logger.bind(error_type=type(exc).__name__).warning("Invalid manuscript analysis provider output")
        raise StructuredOutputSchemaError("Provider returned an invalid manuscript analysis") from None
    return result


def _extract_content(response: Any) -> str:
    """Extract text content from various LLM response formats."""
    if isinstance(response, str):
        return response
    if isinstance(response, list):
        parts: list[str] = []
        for part in response:
            extracted = _extract_content_block(part)
            if extracted:
                parts.append(extracted)
        return "".join(parts)
    if isinstance(response, dict):
        choices = response.get("choices", [])
        if isinstance(choices, list) and choices:
            choice = choices[0]
            if isinstance(choice, dict):
                msg = choice.get("message", {})
                if isinstance(msg, dict):
                    content = msg.get("content", "")
                    extracted = _extract_content_block(content)
                    if extracted:
                        return extracted
        content = response.get("content", "")
        extracted = _extract_content_block(content)
        if extracted:
            return extracted
        return ""
    return _extract_content_block(response) or str(response)


def _extract_content_block(content: Any, *, _depth: int = 0, max_depth: int = 20) -> str:
    """Extract text from a content block, list of blocks, or nested payload.

    Parameters
    ----------
    content:
        The value to extract text from.
    _depth:
        Current recursion depth (internal use).
    max_depth:
        Maximum recursion depth to prevent stack overflow on malformed data.
    """
    if _depth >= max_depth:
        logger.warning(
            f"_extract_content_block: max recursion depth ({max_depth}) reached; "
            "returning str(content) to avoid stack overflow"
        )
        return str(content) if content is not None else ""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    next_depth = _depth + 1
    if isinstance(content, list):
        parts = [_extract_content_block(part, _depth=next_depth, max_depth=max_depth) for part in content]
        return "".join(part for part in parts if part)
    if isinstance(content, dict):
        text = content.get("text")
        if isinstance(text, str):
            return text
        nested_content = content.get("content")
        if nested_content is not None:
            extracted = _extract_content_block(nested_content, _depth=next_depth, max_depth=max_depth)
            if extracted:
                return extracted
        message = content.get("message")
        if message is not None:
            extracted = _extract_content_block(message, _depth=next_depth, max_depth=max_depth)
            if extracted:
                return extracted
        value = content.get("value")
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            return _extract_content_block(value, _depth=next_depth, max_depth=max_depth)
        return ""
    text = getattr(content, "text", None)
    if isinstance(text, str):
        return text
    nested_content = getattr(content, "content", None)
    if nested_content is not None:
        return _extract_content_block(nested_content, _depth=next_depth, max_depth=max_depth)
    return ""


def _strip_markdown_fences(text: str) -> str:
    """Remove ```json ... ``` wrapping if present."""
    text = text.strip()
    if text.startswith("```"):
        # Remove opening fence
        first_newline = text.find("\n")
        text = text[first_newline + 1:] if first_newline != -1 else text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    if text.startswith("json"):
        text = text[4:].strip()
    return text
