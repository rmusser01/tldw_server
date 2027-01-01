"""LLM-based extraction of character memories from conversation history.

Provides:
- ``build_extraction_prompt`` — builds the system+user messages for memory extraction
- ``parse_extraction_response`` — parses the LLM JSON output
- ``deduplicate_memories`` — filters out near-duplicate entries
- ``extract_character_memories`` — end-to-end orchestrator
"""
from __future__ import annotations

import difflib
import json
import re
from typing import TYPE_CHECKING, Any

from loguru import logger

from tldw_Server_API.app.core.exceptions import ChatProviderError, LLMPolicyRefusal, LLMQuotaExceededError
from tldw_Server_API.app.core.LLM_Calls.provider_results import extract_response_content

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_VALID_CATEGORIES = frozenset({"fact", "relationship", "event", "preference"})

_EXTRACTION_SYSTEM_PROMPT = (
    "You are a memory analyst.  Given the recent conversation between {user_name} "
    "and {character_name}, extract noteworthy information about the user that the "
    "character should remember across sessions.\n\n"
    "For each memory, provide:\n"
    "- category: one of \"fact\", \"relationship\", \"event\", \"preference\"\n"
    "- content: concise statement (1-2 sentences max)\n"
    "- salience: float 0.0-1.0 indicating importance (0.8+ = very important)\n\n"
    "Already known memories (do not duplicate):\n{existing_memories}\n\n"
    "Respond ONLY with a JSON object:\n"
    "{{\"memories\": [{{\"category\": \"...\", \"content\": \"...\", \"salience\": 0.8}}]}}\n"
    "If nothing new, respond: {{\"memories\": []}}"
)


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

def build_extraction_prompt(
    messages: list[dict[str, Any]],
    char_name: str,
    user_name: str,
    existing_memories: list[dict[str, Any]],
) -> tuple[str, str]:
    """Return ``(system_message, user_message)`` for the extraction LLM call.

    *messages* is a list of chat messages (dicts with ``role``/``sender`` and ``content``).
    """
    # Format existing memories as bullet list
    existing_lines: list[str] = []
    for mem in existing_memories:
        cat = mem.get("memory_type", "unknown")
        content = mem.get("content", "")
        existing_lines.append(f"- [{cat}] {content}")
    existing_block = "\n".join(existing_lines) if existing_lines else "(none)"

    system_msg = _EXTRACTION_SYSTEM_PROMPT.format(
        user_name=user_name,
        character_name=char_name,
        existing_memories=existing_block,
    )

    # Build conversation transcript for the user message
    transcript_lines: list[str] = []
    for msg in messages:
        role = msg.get("role") or msg.get("sender") or "unknown"
        content = msg.get("content", "")
        if role in ("user", "human"):
            speaker = user_name
        elif role in ("assistant", "ai"):
            speaker = char_name
        else:
            speaker = role
        transcript_lines.append(f"{speaker}: {content}")

    user_msg = (
        "Extract memories from this conversation:\n\n"
        + "\n".join(transcript_lines)
    )
    return system_msg, user_msg


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def _memory_list(payload: Any, *, strict: bool) -> list[dict[str, Any]] | None:
    """Distinguish an explicitly empty memory array from a malformed provider payload."""
    items = payload.get("memories") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        return None
    if strict and any(
        not isinstance(item, dict) or not isinstance(item.get("content"), str) or not item["content"].strip()
        for item in items
    ):
        raise ChatProviderError("Memory extraction provider returned an invalid memory")
    return _validate_memory_list(items)


def parse_extraction_response(raw_text: str, *, strict: bool = False) -> list[dict[str, Any]]:
    """Parse the LLM extraction response into a list of memory dicts.

    Handles:
    - Clean JSON arrays
    - JSON embedded in markdown code fences
    - Partial/malformed JSON gracefully
    """
    text = raw_text.strip()

    # Strip markdown code fences
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    # Read complete objects/arrays, including JSON embedded in surrounding prose.
    decoder = json.JSONDecoder()
    next_offset = 0
    for match in re.finditer(r"[\[{]", text):
        if match.start() < next_offset:
            continue
        try:
            parsed, next_offset = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            if strict:
                break
            continue
        memories = _memory_list(parsed, strict=strict)
        if memories is not None:
            return memories

    if strict:
        raise ChatProviderError("Memory extraction provider returned invalid JSON memory data")
    logger.warning("Failed to parse extraction response as JSON memory payload")
    return []


def _validate_memory_list(items: list[Any]) -> list[dict[str, Any]]:
    """Filter and normalize extracted memory items."""
    result: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        category = str(item.get("category", "fact")).strip().lower()
        if category not in _VALID_CATEGORIES:
            category = "fact"
        try:
            salience = float(item.get("salience", 0.5))
            salience = max(0.0, min(1.0, salience))
        except (TypeError, ValueError):
            salience = 0.5
        result.append({
            "category": category,
            "content": content,
            "salience": salience,
        })
    return result


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

_SIMILARITY_THRESHOLD = 0.85


def deduplicate_memories(
    new_memories: list[dict[str, Any]],
    existing_memories: list[dict[str, Any]],
    threshold: float = _SIMILARITY_THRESHOLD,
) -> list[dict[str, Any]]:
    """Return only *new_memories* that are not near-duplicates of *existing_memories*."""
    existing_contents = [m.get("content", "") for m in existing_memories]
    unique: list[dict[str, Any]] = []
    for mem in new_memories:
        content = mem.get("content", "")
        is_dup = False
        for existing in existing_contents:
            if difflib.SequenceMatcher(None, content.lower(), existing.lower()).ratio() >= threshold:
                is_dup = True
                break
        if not is_dup:
            unique.append(mem)
            existing_contents.append(content)
    return unique


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def persist_extracted_memories(
    db: CharactersRAGDB, memories: list[dict[str, Any]], *, user_id: str, persona_id: str, chat_id: str,
) -> list[dict[str, Any]]:
    """Commit the accepted facts together and return their canonical rows in provider order."""
    return db.persona_state_store.add_persona_memory_entries([
        {
            "persona_id": persona_id,
            "user_id": user_id,
            "memory_type": mem["category"],
            "content": mem["content"],
            "salience": mem["salience"],
            "source_conversation_id": chat_id,
        }
        for mem in memories
    ])


class ExtractionResult:
    """Result of memory extraction with dedup stats."""
    __slots__ = ("unique", "total_parsed", "duplicates_skipped")

    def __init__(self, unique: list[dict[str, Any]], total_parsed: int, duplicates_skipped: int):
        self.unique = unique
        self.total_parsed = total_parsed
        self.duplicates_skipped = duplicates_skipped


def extract_character_memories(
    messages: list[dict[str, Any]],
    char_name: str,
    user_name: str,
    existing_memories: list[dict[str, Any]],
    *,
    api_endpoint: str,
    api_key: str | None = None,
    model: str | None = None,
    app_config: dict[str, Any] | None = None,
) -> ExtractionResult:
    """Run extraction end-to-end: build prompt → call LLM → parse → dedup.

    Returns an ``ExtractionResult`` with unique memories and dedup stats.
    Uses ``chat_api_call`` from the chat orchestrator.
    """
    from tldw_Server_API.app.core.Chat.chat_orchestrator import chat_api_call

    system_msg, user_msg = build_extraction_prompt(
        messages, char_name, user_name, existing_memories,
    )

    try:
        result = chat_api_call(
            api_endpoint=api_endpoint,
            messages_payload=[{"role": "user", "content": user_msg}],
            system_message=system_msg,
            api_key=api_key,
            model=model,
            temp=0.3,
            max_tokens=1024,
            response_format={"type": "json_object"},
            app_config=app_config,
            llm_surface="character.memory_extraction",
        )
    except (LLMQuotaExceededError, LLMPolicyRefusal):
        raise  # the user's limit or a moderation refusal, not "no memories found"
    except Exception:
        raise ChatProviderError("Memory extraction provider request failed") from None

    parsed = _memory_list(result, strict=True)
    if parsed is None:
        try:
            raw_text = extract_response_content(result)
        except (AttributeError, KeyError, IndexError, TypeError):
            raise ChatProviderError("Memory extraction provider returned an invalid completion") from None
        if not isinstance(raw_text, str):
            raise ChatProviderError("Memory extraction provider returned no text")
        parsed = parse_extraction_response(raw_text, strict=True)
    unique = deduplicate_memories(parsed, existing_memories)
    duplicates_skipped = len(parsed) - len(unique)
    logger.info(
        "Character memory extraction: parsed={}, unique={}, dupes={} (for {}/{})",
        len(parsed), len(unique), duplicates_skipped, char_name, user_name,
    )
    return ExtractionResult(
        unique=unique, total_parsed=len(parsed), duplicates_skipped=duplicates_skipped,
    )
