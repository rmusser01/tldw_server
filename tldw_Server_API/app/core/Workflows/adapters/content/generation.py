"""Content generation adapters.

This module includes adapters for various content generation operations:
- flashcard_generate: Generate flashcards
- quiz_generate: Generate quizzes
- outline_generate: Generate content outlines
- mindmap_generate: Generate mind maps
- glossary_extract: Extract glossary terms
- slides_generate: Generate presentation slides
- report_generate: Generate reports
- newsletter_generate: Generate newsletters
- diagram_generate: Generate diagrams
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal, LLMQuotaExceededError
from tldw_Server_API.app.core.Notes.studio_markdown import (
    canonical_studio_sections,
)
from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string
from tldw_Server_API.app.core.Workflows.adapters._common import extract_openai_content
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.content._config import (
    DiagramGenerateConfig,
    FlashcardGenerateConfig,
    GlossaryExtractConfig,
    MindmapGenerateConfig,
    NewsletterGenerateConfig,
    NotesStudioGenerateConfig,
    OutlineGenerateConfig,
    QuizGenerateConfig,
    ReportGenerateConfig,
    SlidesGenerateConfig,
)
from tldw_Server_API.app.core.Workflows.failures import TerminalAdapterFailure

try:
    from tldw_Server_API.app.core.Chat.chat_service import perform_chat_api_call_async
except ImportError:
    async def perform_chat_api_call_async(*args: Any, llm_surface: str | None = None, **kwargs: Any) -> dict[str, Any]:
        raise ImportError("chat_service_unavailable")

_GENERATION_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    ImportError,
    LookupError,
    OSError,
    RuntimeError,
    Exception,
    TypeError,
    UnicodeError,
    ValueError,
    json.JSONDecodeError,
)
_LOCAL_STUDIO_PROVIDER = "tldw"
_LOCAL_DIAGRAM_MODEL = "diagram-deterministic-v1"


def _build_notes_studio_payload(
    *,
    excerpt_text: str,
    source_note_id: str | None,
    source_title: str | None,
    derived_title: str | None,
    template_type: str,
    handwriting_mode: str | None = None,
) -> dict[str, Any]:
    excerpt = str(excerpt_text or "").strip()
    source_title_text = str(source_title or "").strip()
    note_title = str(derived_title or "").strip() or "Untitled Study Notes"

    summary_text = excerpt.splitlines()[0].strip() if excerpt else ""
    if not summary_text:
        summary_text = "Review the source excerpt and restate it in your own words."

    cue_items = [
        f"What is the main idea of '{source_title_text or 'this excerpt'}'?",
        "Which detail should you be able to explain without rereading the source?",
    ]
    if str(template_type).strip().lower() == "cornell":
        cue_items.append("Recall prompt: Explain the key idea from memory before checking the notes.")
        cue_items.append("Fill in the blank: ______ is the central concept highlighted by this excerpt.")

    return {
        "meta": {
            "source_note_id": source_note_id,
            "title": note_title,
        },
        "layout": {
            "template_type": template_type,
            "handwriting_mode": str(handwriting_mode or "accented"),
            "render_version": 1,
        },
        "sections": [
            {
                "id": "cue-1",
                "kind": "cue",
                "title": "Key Questions",
                "items": cue_items,
            },
            {
                "id": "notes-1",
                "kind": "notes",
                "title": "Notes",
                "content": excerpt,
            },
            {
                "id": "summary-1",
                "kind": "summary",
                "title": "Summary",
                "content": summary_text,
            },
        ],
    }


def _sanitize_notes_studio_llm_payload(payload: object) -> dict[str, Any] | None:
    """Return only contract-valid LLM sections and supported outer-state aliases."""
    if not isinstance(payload, Mapping) or "sections" not in payload:
        return None
    try:
        sections = {"sections": canonical_studio_sections(payload["sections"])}
    except (TypeError, ValueError):
        return None

    sanitized: dict[str, Any] = sections
    raw_meta = payload.get("meta")
    if isinstance(raw_meta, Mapping):
        meta: dict[str, Any] = {}
        title = raw_meta.get("title")
        if isinstance(title, str) and title.strip():
            meta["title"] = title.strip()
        source_note_id = raw_meta.get("source_note_id")
        if source_note_id is None or isinstance(source_note_id, str):
            meta["source_note_id"] = source_note_id
        if meta:
            sanitized["meta"] = meta
    return sanitized


def _build_fallback_diagram(content: str, diagram_type: str) -> str:
    lines = [line.strip(" -") for line in str(content or "").splitlines() if line.strip()]
    labels = lines[:3] or ["Key idea", "Supporting detail", "Summary"]
    sanitized = [label.replace('"', "'") for label in labels]
    mermaid_lines = ["flowchart TD", f'    A["{sanitized[0]}"]']
    for index, label in enumerate(sanitized[1:], start=1):
        node_id = chr(ord("A") + index)
        mermaid_lines.append(f'    A --> {node_id}["{label}"]')
    if diagram_type == "sequence":
        return "\n".join(
            [
                "sequenceDiagram",
                f'    participant Source as "{sanitized[0]}"',
                f'    participant Notes as "{sanitized[1] if len(sanitized) > 1 else "Notes"}"',
                '    Source->>Notes: "Explain the relationship"',
            ]
        )
    return "\n".join(mermaid_lines)


@registry.register(
    "flashcard_generate",
    category="content",
    description="Generate flashcards",
    parallelizable=True,
    tags=["content", "education"],
    config_model=FlashcardGenerateConfig,
)
async def run_flashcard_generate_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Generate flashcards from content using LLM."""
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    text = config.get("text") or ""
    if isinstance(text, str):
        text = apply_template_to_string(text, context) or text
    text = str(text).strip()

    if not text:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            text = prev.get("text") or prev.get("content") or prev.get("transcript") or ""
        text = str(text).strip()

    if not text:
        return {"error": "missing_text", "flashcards": [], "count": 0}

    raw_num_cards = config.get("num_cards", 10)
    if type(raw_num_cards) is not int or raw_num_cards <= 0:
        return {"error": "invalid_num_cards", "flashcards": [], "count": 0}
    num_cards = raw_num_cards
    format_card_type = {"cloze": "cloze", "definition": "basic", "qa": "basic"}.get(str(config.get("format", "qa")).lower(), "basic")
    card_type = str(config.get("card_type") or format_card_type).lower()
    difficulty = str(config.get("difficulty", "medium")).lower()
    raw_focus_topics = config.get("focus_topics")
    if isinstance(raw_focus_topics, (list, tuple, set)):
        focus_topics = [str(topic).strip() for topic in raw_focus_topics if str(topic).strip()]
    elif raw_focus_topics:
        topic = str(raw_focus_topics).strip()
        focus_topics = [topic] if topic else []
    else:
        focus_topics = []
    provider = config.get("provider")
    model = config.get("model")

    type_instructions = {
        "basic": "Create question/answer flashcards: the front asks a question; the back directly answers the front question using only the supplied source.",
        "cloze": "Create cloze deletion cards.",
        "basic_reverse": "Create bidirectional cards.",
        "true_false": "Create true/false cards with a short explanation in the back.",
    }
    difficulty_hints = {
        "easy": "Focus on basic concepts.",
        "medium": "Include intermediate concepts.",
        "hard": "Focus on complex details."
    }
    topics_hint = f"\nFocus on: {', '.join(focus_topics)}" if focus_topics else ""
    valid_generation_types = {"basic", "basic_reverse", "cloze", "true_false"}
    card_plan = config.get("card_plan")
    normalized_plan: list[dict[str, Any]] = []
    invalid_plan = False
    seen_plan_types: set[str] = set()
    if isinstance(card_plan, list):
        for row in card_plan:
            if not isinstance(row, dict):
                invalid_plan = True
                continue
            if set(row) != {"card_type", "count"}:
                invalid_plan = True
            plan_type = str(row.get("card_type") or "").strip().lower()
            if plan_type not in valid_generation_types:
                invalid_plan = True
                continue
            if plan_type in seen_plan_types:
                invalid_plan = True
            seen_plan_types.add(plan_type)
            count = row.get("count")
            if type(count) is not int or count <= 0:
                invalid_plan = True
                count = 0
            normalized_plan.append({"card_type": plan_type, "count": count})
    elif card_plan is not None:
        invalid_plan = True
    planned_request = card_plan is not None
    if planned_request and (
        invalid_plan
        or not normalized_plan
        or sum(row["count"] for row in normalized_plan) != num_cards
    ):
        return {"error": "invalid_card_plan", "flashcards": [], "count": 0}

    if planned_request:
        plan_lines = "\n".join(
            f"- exactly {row['count']} {row['card_type']} flashcard"
            f"{'' if row['count'] == 1 else 's'}: {type_instructions[row['card_type']]}"
            for row in normalized_plan
        )
        system_prompt = (
            f"Generate {num_cards} flashcards with these exact counts:\n"
            f"{plan_lines}\n"
            f"{difficulty_hints.get(difficulty, difficulty_hints['medium'])}{topics_hint}\n"
            "Every JSON object must include generation_type set to one of: basic, basic_reverse, cloze, true_false.\n"
            'Return only a JSON array of distinct source-supported flashcards. Each object must have front (string) and back (string) following the matching card-type instruction; tags (array of strings); generation_type (string): the requested generation type.'
        )
    else:
        system_prompt = (
            f"Generate {num_cards} flashcards.\n"
            f"{type_instructions.get(card_type, type_instructions['basic'])}\n"
            f"{difficulty_hints.get(difficulty, difficulty_hints['medium'])}{topics_hint}\n"
            'Return only a JSON array of distinct source-supported flashcards. Each object must have front (string) and back (string) following the requested card-type instruction; tags (array of strings).'
        )

    system_prompt += (
        "\nUse only facts explicitly stated in the source. Do not add outside knowledge, "
        "inferred details, or explanations absent from it, including in notes or extra fields. "
        "Keep answers concise and self-contained; use complete source-supported statements "
        "instead of isolated terms where possible."
    )

    try:
        from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
            PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
        )

        provider_credentials = context.get("provider_credentials")
        messages = [{"role": "user", "content": f"Generate flashcards from:\n\n{text[:8000]}"}]
        response = await perform_chat_api_call_async(
            llm_surface="workflows.step",
            messages=messages,
            api_provider=provider,
            model=model,
            system_message=system_prompt,
            max_tokens=4000,
            temperature=0.7,
            **({PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY: provider_credentials} if provider_credentials is not None else {}),
        )
        response_text = extract_openai_content(response) or "[]"
        try:
            json_match = re.search(r'\[[\s\S]*\]', response_text)
            flashcards = json.loads(json_match.group()) if json_match else []
        except json.JSONDecodeError:
            flashcards = []
        if not isinstance(flashcards, list):
            flashcards = []
        cleaned_flashcards = []
        seen_pairs: set[tuple[str, str, str]] = set()
        for card in flashcards:
            if not isinstance(card, dict):
                continue
            front = str(card.get("front") or "").strip()
            back = str(card.get("back") or "").strip()
            if not front or not back:
                continue
            card["front"] = front
            card["back"] = back
            raw_generation_type = str(card.get("generation_type") or "").strip().lower()
            if planned_request:
                if raw_generation_type in valid_generation_types:
                    card["generation_type"] = raw_generation_type
                else:
                    continue
            else:
                raw_generation_type = card_type
                card["generation_type"] = raw_generation_type
            pair = (
                " ".join(front.split()).casefold(),
                " ".join(back.split()).casefold(),
                raw_generation_type,
            )
            if pair in seen_pairs:
                return {"error": "duplicate_flashcards", "flashcards": [], "count": 0}
            seen_pairs.add(pair)
            card["model_type"] = "basic" if raw_generation_type == "true_false" else raw_generation_type or "basic"
            cleaned_flashcards.append(card)
        if planned_request:
            expected_counts = {row["card_type"]: row["count"] for row in normalized_plan}
            actual_counts: dict[str, int] = {}
            for card in cleaned_flashcards:
                generation_type = card["generation_type"]
                actual_counts[generation_type] = actual_counts.get(generation_type, 0) + 1
            if actual_counts != expected_counts:
                return {"error": "card_plan_mismatch", "flashcards": [], "count": 0}
        return {"flashcards": cleaned_flashcards, "count": len(cleaned_flashcards)}
    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise
    except _GENERATION_NONCRITICAL_EXCEPTIONS:
        logger.exception("Flashcard generate adapter error")
        return {"error": "flashcard_generate_error", "flashcards": [], "count": 0}


@registry.register(
    "quiz_generate",
    category="content",
    description="Generate quizzes",
    parallelizable=True,
    tags=["content", "education"],
    config_model=QuizGenerateConfig,
)
async def run_quiz_generate_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Generate quiz questions from content using LLM."""
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    text = config.get("text") or ""
    if isinstance(text, str):
        text = apply_template_to_string(text, context) or text
    text = str(text).strip()

    if not text:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            text = prev.get("text") or prev.get("content") or prev.get("transcript") or ""
        text = str(text).strip()

    if not text:
        return {"error": "missing_text", "questions": [], "count": 0}

    num_questions = int(config.get("num_questions", 10))
    question_types = config.get("question_types", ["multiple_choice"])
    if isinstance(question_types, str):
        question_types = [question_types]
    difficulty = str(config.get("difficulty", "medium")).lower()
    provider = config.get("provider")
    model = config.get("model")

    system_prompt = (
        f"Generate {num_questions} quiz questions. Types: {', '.join(question_types)}. "
        f"Difficulty: {difficulty}.\n"
        'Return JSON: [{"question_type": "multiple_choice", "question_text": "Q", '
        '"options": ["A","B","C","D"], "correct_answer": 0, "explanation": "Why", "points": 1}]'
    )

    try:
        messages = [{"role": "user", "content": f"Generate quiz from:\n\n{text[:8000]}"}]
        response = await perform_chat_api_call_async(
            llm_surface="workflows.step",
            messages=messages,
            api_provider=provider,
            model=model,
            system_message=system_prompt,
            max_tokens=4000,
            temperature=0.7
        )
        response_text = extract_openai_content(response) or "[]"
        try:
            json_match = re.search(r'\[[\s\S]*\]', response_text)
            questions = json.loads(json_match.group()) if json_match else []
        except json.JSONDecodeError:
            questions = []
        return {"questions": questions, "count": len(questions)}
    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise
    except _GENERATION_NONCRITICAL_EXCEPTIONS:
        logger.exception("Quiz generate adapter error")
        return {"error": "quiz_generate_error", "questions": [], "count": 0}


@registry.register(
    "outline_generate",
    category="content",
    description="Generate content outlines",
    parallelizable=True,
    tags=["content", "generation"],
    config_model=OutlineGenerateConfig,
)
async def run_outline_generate_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Generate a hierarchical outline from content."""
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    text = config.get("text") or ""
    if isinstance(text, str):
        text = apply_template_to_string(text, context) or text
    text = str(text).strip()
    if not text:
        prev = context.get("prev") or context.get("last") or {}
        text = str(prev.get("text") or prev.get("content") or "") if isinstance(prev, dict) else ""

    if not text:
        return {"error": "missing_text", "outline": {}, "outline_text": ""}

    max_depth = int(config.get("max_depth", 3))
    provider, model = config.get("provider"), config.get("model")
    system_prompt = (
        f"Create outline. Max depth: {max_depth}. "
        'Return JSON: {"sections": [{"title": "Section", "level": 1, "subsections": []}]}'
    )

    try:
        response = await perform_chat_api_call_async(
            llm_surface="workflows.step",
            messages=[{"role": "user", "content": f"Outline:\n\n{text[:8000]}"}],
            api_provider=provider,
            model=model,
            system_message=system_prompt,
            max_tokens=2000,
            temperature=0.5
        )
        response_text = extract_openai_content(response) or ""
        outline = {}
        try:
            json_match = re.search(r'\{[\s\S]*"sections"[\s\S]*\}', response_text)
            outline = json.loads(json_match.group()) if json_match else {}
        except json.JSONDecodeError:
            pass
        return {"outline": outline, "outline_text": response_text, "sections": len(outline.get("sections", []))}
    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise
    except _GENERATION_NONCRITICAL_EXCEPTIONS:
        logger.exception("Outline generate error")
        return {"error": "outline_generate_error", "outline": {}, "outline_text": ""}


@registry.register(
    "glossary_extract",
    category="content",
    description="Extract glossary terms",
    parallelizable=True,
    tags=["content", "extraction"],
    config_model=GlossaryExtractConfig,
)
async def run_glossary_extract_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Extract key terms and definitions from content."""
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    text = config.get("text") or ""
    if isinstance(text, str):
        text = apply_template_to_string(text, context) or text
    text = str(text).strip()
    if not text:
        prev = context.get("prev") or context.get("last") or {}
        text = str(prev.get("text") or prev.get("content") or "") if isinstance(prev, dict) else ""

    if not text:
        return {"error": "missing_text", "glossary": [], "count": 0}

    max_terms = int(config.get("max_terms", 20))
    provider, model = config.get("provider"), config.get("model")
    system_prompt = f'Extract up to {max_terms} key terms. Return JSON: [{{"term": "Name", "definition": "Def"}}]'

    try:
        response = await perform_chat_api_call_async(
            llm_surface="workflows.step",
            messages=[{"role": "user", "content": f"Extract glossary:\n\n{text[:8000]}"}],
            api_provider=provider,
            model=model,
            system_message=system_prompt,
            max_tokens=3000,
            temperature=0.5
        )
        response_text = extract_openai_content(response) or "[]"
        try:
            json_match = re.search(r'\[[\s\S]*\]', response_text)
            glossary = json.loads(json_match.group()) if json_match else []
        except json.JSONDecodeError:
            glossary = []
        return {"glossary": glossary, "count": len(glossary)}
    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise
    except _GENERATION_NONCRITICAL_EXCEPTIONS:
        logger.exception("Glossary extract error")
        return {"error": "glossary_extract_error", "glossary": [], "count": 0}


@registry.register(
    "mindmap_generate",
    category="content",
    description="Generate mind maps",
    parallelizable=True,
    tags=["content", "visualization"],
    config_model=MindmapGenerateConfig,
)
async def run_mindmap_generate_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Generate a mindmap structure from content."""
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    text = config.get("text") or ""
    if isinstance(text, str):
        text = apply_template_to_string(text, context) or text
    text = str(text).strip()
    if not text:
        prev = context.get("prev") or context.get("last") or {}
        text = str(prev.get("text") or prev.get("content") or "") if isinstance(prev, dict) else ""

    if not text:
        return {"error": "missing_text", "mindmap": {}, "mermaid": ""}

    max_branches = int(config.get("max_branches", 6))
    provider, model = config.get("provider"), config.get("model")
    system_prompt = (
        f"Create mindmap. Max {max_branches} branches. "
        'Return JSON: {"central": "Topic", "branches": [{"topic": "Branch", "children": []}]}'
    )

    try:
        response = await perform_chat_api_call_async(
            llm_surface="workflows.step",
            messages=[{"role": "user", "content": f"Mindmap:\n\n{text[:8000]}"}],
            api_provider=provider,
            model=model,
            system_message=system_prompt,
            max_tokens=2000,
            temperature=0.6
        )
        response_text = extract_openai_content(response) or ""
        mindmap = {}
        try:
            json_match = re.search(r'\{[\s\S]*"central"[\s\S]*\}', response_text)
            mindmap = json.loads(json_match.group()) if json_match else {}
        except json.JSONDecodeError:
            pass
        return {"mindmap": mindmap, "mermaid": "", "node_count": 0}
    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise
    except _GENERATION_NONCRITICAL_EXCEPTIONS:
        logger.exception("Mindmap generate error")
        return {"error": "mindmap_generate_error", "mindmap": {}, "mermaid": ""}


@registry.register(
    "slides_generate",
    category="content",
    description="Generate presentation slides",
    parallelizable=True,
    tags=["content", "generation"],
    config_model=SlidesGenerateConfig,
)
async def run_slides_generate_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Generate slide deck structure.

    Config:
      - content: str - Content to create slides from
      - title: str - Presentation title
      - num_slides: int - Target number of slides (default: 10)
      - style: str - "professional", "educational", "casual" (default: "professional")
      - provider: str - LLM provider
      - model: str - Model to use
    Output:
      - slides: list[dict] - Slide content with title, bullets, notes
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    content = config.get("content") or ""
    if isinstance(content, str):
        content = apply_template_to_string(content, context) or content

    if not content:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            content = prev.get("text") or prev.get("content") or ""

    if not content:
        return {"slides": [], "error": "missing_content"}

    title = config.get("title", "Presentation")
    num_slides = int(config.get("num_slides", 10))
    style = config.get("style", "professional")

    try:
        prompt = f"""Create a {num_slides}-slide presentation outline titled "{title}".
Style: {style}

Return as JSON array with this format:
[{{"slide_number": 1, "title": "Slide Title", "bullets": ["Point 1", "Point 2"], "speaker_notes": "Notes for presenter"}}]

Content:
{content[:5000]}"""

        messages = [{"role": "user", "content": prompt}]
        response = await perform_chat_api_call_async(
            llm_surface="workflows.step",
            messages=messages,
            api_provider=config.get("provider"),
            model=config.get("model"),
            system_message="Generate presentation slides as JSON.",
            max_tokens=3000,
            temperature=0.5,
        )

        result_text = extract_openai_content(response) or ""
        try:
            start = result_text.find("[")
            end = result_text.rfind("]") + 1
            if start >= 0 and end > start:
                slides = json.loads(result_text[start:end])
                if isinstance(slides, list) and slides and all(isinstance(slide, dict) and slide for slide in slides):
                    return {"slides": slides, "title": title, "slide_count": len(slides)}
        except json.JSONDecodeError:
            pass

        return TerminalAdapterFailure("json_parse_failed", slides=[], raw_text=result_text, error="json_parse_failed")

    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise
    except _GENERATION_NONCRITICAL_EXCEPTIONS as exc:
        logger.error("Slides generate error (error_type={})", type(exc).__name__)
        return TerminalAdapterFailure("slides_generate_error", slides=[], error="slides_generate_error")


@registry.register(
    "report_generate",
    category="content",
    description="Generate reports",
    parallelizable=True,
    tags=["content", "generation"],
    config_model=ReportGenerateConfig,
)
async def run_report_generate_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Generate a structured report from content.

    Config:
      - content: str - Content to generate report from
      - title: str - Report title
      - sections: list[str] - Section headings (default: auto-generated)
      - format: str - "markdown", "html", or "plain" (default: "markdown")
      - provider: str - LLM provider
      - model: str - Model to use
    Output:
      - report: str
      - title: str
      - sections: list[str]
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    content = config.get("content") or ""
    if isinstance(content, str):
        content = apply_template_to_string(content, context) or content

    if not content:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            content = prev.get("text") or prev.get("content") or ""

    if not content:
        return {"report": "", "error": "missing_content"}

    title = config.get("title", "Report")
    if isinstance(title, str):
        title = apply_template_to_string(title, context) or title

    sections = config.get("sections")
    output_format = config.get("format", "markdown")

    try:
        sections_str = ""
        if sections:
            sections_str = f"\n\nInclude these sections: {', '.join(sections)}"

        prompt = f"""Generate a structured report titled "{title}" from this content.
Format: {output_format}{sections_str}

Content:
{content[:6000]}"""

        messages = [{"role": "user", "content": prompt}]
        response = await perform_chat_api_call_async(
            llm_surface="workflows.step",
            messages=messages,
            api_provider=config.get("provider"),
            model=config.get("model"),
            system_message="Generate well-structured reports with clear sections.",
            max_tokens=3000,
            temperature=0.5,
        )

        report = extract_openai_content(response) or ""
        return {"report": report, "text": report, "title": title, "format": output_format}

    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise
    except _GENERATION_NONCRITICAL_EXCEPTIONS:
        logger.exception("Report generate error")
        return {"report": "", "error": "report_generate_error"}


@registry.register(
    "newsletter_generate",
    category="content",
    description="Generate newsletters",
    parallelizable=True,
    tags=["content", "generation"],
    config_model=NewsletterGenerateConfig,
)
async def run_newsletter_generate_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Generate newsletter from content/items.

    Config:
      - items: list[dict] - Items to include (title, summary, url)
      - content: str - Alternative: raw content to summarize
      - title: str - Newsletter title
      - intro: str - Introduction text
      - format: str - "markdown" or "html" (default: "markdown")
      - provider: str - LLM provider
      - model: str - Model to use
    Output:
      - newsletter: str
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    items = config.get("items") or []
    content = config.get("content") or ""

    if not items and not content:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            items = prev.get("items") or []
            content = prev.get("text") or prev.get("content") or ""

    if not items and not content:
        return {"newsletter": "", "error": "missing_items_or_content"}

    title = config.get("title", "Newsletter")
    if isinstance(title, str):
        title = apply_template_to_string(title, context) or title

    intro = config.get("intro", "")
    if isinstance(intro, str):
        intro = apply_template_to_string(intro, context) or intro

    output_format = config.get("format", "markdown")

    try:
        items_text = ""
        if items:
            for i, item in enumerate(items[:20]):
                item_title = item.get("title", f"Item {i + 1}")
                item_summary = item.get("summary", "")
                item_url = item.get("url", "")
                items_text += f"\n- {item_title}: {item_summary}"
                if item_url:
                    items_text += f" ({item_url})"

        content_block = f"Content:\n{content[:5000]}"
        prompt = f"""Generate a newsletter titled "{title}".
Format: {output_format}

{f'Introduction: {intro}' if intro else ''}
{f'Items:{items_text}' if items_text else content_block}

Include a header, brief intro, main content sections, and a closing."""

        messages = [{"role": "user", "content": prompt}]
        response = await perform_chat_api_call_async(
            llm_surface="workflows.step",
            messages=messages,
            api_provider=config.get("provider"),
            model=config.get("model"),
            system_message="Generate engaging newsletters with clear sections.",
            max_tokens=2500,
            temperature=0.6,
        )

        newsletter = extract_openai_content(response) or ""
        return {"newsletter": newsletter, "text": newsletter, "title": title}

    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise
    except _GENERATION_NONCRITICAL_EXCEPTIONS:
        logger.exception("Newsletter generate error")
        return {"newsletter": "", "error": "newsletter_generate_error"}


@registry.register(
    "notes_studio_generate",
    category="content",
    description="Generate structured Notes Studio payloads",
    parallelizable=True,
    tags=["content", "notes", "education"],
    config_model=NotesStudioGenerateConfig,
)
async def run_notes_studio_generate_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Generate a stable Notes Studio payload, with deterministic fallback by default."""
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    excerpt_text = str(config.get("excerpt_text") or "").strip()
    if not excerpt_text:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            excerpt_text = str(prev.get("excerpt_text") or prev.get("text") or "").strip()
    if not excerpt_text:
        return {"payload": {}, "error": "missing_excerpt_text"}

    fallback_payload = _build_notes_studio_payload(
        excerpt_text=excerpt_text,
        source_note_id=config.get("source_note_id"),
        source_title=config.get("source_title"),
        derived_title=config.get("derived_title"),
        template_type=str(config.get("template_type") or "lined"),
        handwriting_mode=str(config.get("handwriting_mode") or "accented"),
    )

    provider = config.get("provider")
    model = config.get("model")
    if not provider or not model:
        return {"payload": fallback_payload, "source": "deterministic_fallback"}

    try:
        prompt = (
            "Return JSON with shape "
            '{"meta":{"source_note_id":"...","title":"..."},"layout":{"template_type":"lined","handwriting_mode":"accented","render_version":1},"sections":[{"id":"cue-1","kind":"cue","title":"Key Questions","items":[]},{"id":"notes-1","kind":"notes","title":"Notes","content":"..."},{"id":"summary-1","kind":"summary","title":"Summary","content":"..."}]} '
            f"from this excerpt:\n\n{excerpt_text[:4000]}"
        )
        response = await perform_chat_api_call_async(
            llm_surface="workflows.step",
            messages=[{"role": "user", "content": prompt}],
            api_provider=provider,
            model=model,
            system_message="Generate structured study-note JSON only.",
            max_tokens=2000,
            temperature=0.2,
        )
        response_text = extract_openai_content(response) or ""
        json_match = re.search(r"\{[\s\S]*\}", response_text)
        if json_match is None:
            return {"payload": fallback_payload, "source": "deterministic_fallback"}
        payload = json.loads(json_match.group())
        sanitized_payload = _sanitize_notes_studio_llm_payload(payload)
        if sanitized_payload is None:
            return {"payload": fallback_payload, "source": "deterministic_fallback"}
        return {"payload": sanitized_payload, "source": "llm"}
    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise
    except _GENERATION_NONCRITICAL_EXCEPTIONS:
        logger.warning("Notes Studio generate fallback engaged")
        return {"payload": fallback_payload, "source": "deterministic_fallback", "warning": "notes_studio_generate_warning"}


@registry.register(
    "diagram_generate",
    category="content",
    description="Generate diagrams",
    parallelizable=True,
    tags=["content", "visualization"],
    config_model=DiagramGenerateConfig,
)
async def run_diagram_generate_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Generate diagram code (mermaid/graphviz).

    Config:
      - content: str - Content to visualize
      - diagram_type: str - "flowchart", "sequence", "class", "er", "mindmap" (default: "flowchart")
      - format: str - "mermaid" or "graphviz" (default: "mermaid")
      - provider: str - LLM provider
      - model: str - Model to use
    Output:
      - diagram: str - Diagram code
      - format: str
    """
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    content = config.get("content") or ""
    if isinstance(content, str):
        content = apply_template_to_string(content, context) or content

    if not content:
        prev = context.get("prev") or context.get("last") or {}
        if isinstance(prev, dict):
            content = prev.get("text") or prev.get("content") or ""

    if not content:
        return {"diagram": "", "error": "missing_content"}

    diagram_type = config.get("diagram_type", "flowchart")
    output_format = config.get("format", "mermaid")

    provider = config.get("provider")
    model = config.get("model")
    if not provider or not model:
        diagram = _build_fallback_diagram(str(content), str(diagram_type))
        return {
            "diagram": diagram.strip(),
            "format": output_format,
            "diagram_type": diagram_type,
            "source": "deterministic_fallback",
            "provider": _LOCAL_STUDIO_PROVIDER,
            "model": _LOCAL_DIAGRAM_MODEL,
        }

    try:
        format_examples = {
            "mermaid": "```mermaid\nflowchart TD\n    A --> B\n```",
            "graphviz": "digraph G {\n    A -> B;\n}",
        }

        prompt = f"""Create a {diagram_type} diagram from this content using {output_format} syntax.

Example format:
{format_examples.get(output_format, format_examples['mermaid'])}

Return ONLY the diagram code, no explanations.

Content:
{content[:4000]}"""

        messages = [{"role": "user", "content": prompt}]
        response = await perform_chat_api_call_async(
            llm_surface="workflows.step",
            messages=messages,
            api_provider=provider,
            model=model,
            system_message=f"Generate {output_format} diagrams. Return only diagram code.",
            max_tokens=1500,
            temperature=0.3,
        )

        diagram = extract_openai_content(response) or ""
        # Clean up code blocks
        if "```" in diagram:
            lines = diagram.split("\n")
            cleaned = []
            in_code = False
            for line in lines:
                if line.startswith("```"):
                    in_code = not in_code
                    continue
                if in_code or not line.startswith("```"):
                    cleaned.append(line)
            diagram = "\n".join(cleaned)

        accepted_diagram = diagram.strip()
        if not accepted_diagram:
            return {"diagram": "", "error": "diagram_generate_error"}
        return {
            "diagram": accepted_diagram,
            "format": output_format,
            "diagram_type": diagram_type,
            "source": "llm",
            "provider": str(provider),
            "model": str(model),
        }

    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise
    except _GENERATION_NONCRITICAL_EXCEPTIONS:
        logger.exception("Diagram generate error")
        return {"diagram": "", "error": "diagram_generate_error"}
