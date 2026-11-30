"""Context assembly and prompt helpers for flashcard and quiz study assistance."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, ConflictError, InputError
from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase
from tldw_Server_API.app.core.Prompt_Management.service_prompts import (
    get_service_prompt_definition,
    resolve_service_prompt,
)
from tldw_Server_API.app.core.StudyPacks.provenance import FlashcardProvenanceStore

try:
    from tldw_Server_API.app.core.Chat.chat_service import perform_chat_api_call_async
except ImportError:  # pragma: no cover - fallback for limited test imports

    async def perform_chat_api_call_async(*args: Any, llm_surface: str | None = None, **kwargs: Any) -> dict[str, Any]:
        raise ImportError("chat_service_unavailable")


from tldw_Server_API.app.core.Workflows.adapters._common import extract_openai_content

STUDY_ASSISTANT_ACTIONS = ("explain", "mnemonic", "follow_up", "fact_check", "freeform")
DEFAULT_MAX_HISTORY_MESSAGES = 8
DEFAULT_MAX_FIELD_CHARS = 1200
STUDY_ASSISTANT_PROMPT_IDS = {
    "explain": "study.assistant.explain",
    "mnemonic": "study.assistant.mnemonic",
    "follow_up": "study.assistant.followup",
    "freeform": "study.assistant.freeform",
}


def resolve_study_assistant_guidance(database: PromptsDatabase, action: str) -> str:
    """Resolve one action's immutable guidance and close its storage connection.

    Args:
        database: Authenticated-owner prompt storage. The caller runs this
            function on a worker; its thread-local connection is closed here
            on that same worker, including when resolution fails.
        action: explain, mnemonic, follow_up or freeform, normalized by
            normalize_study_assistant_action.

    Returns:
        The selected action's saved or packaged literal guidance.

    Raises:
        InputError: The action is unknown.
        KeyError: The action has no editable prompt (fact_check).
        ServicePromptCorruptOverride: Saved guidance is invalid or corrupt.
        DatabaseError: Prompt storage lookup or connection acquisition fails.
    """
    try:
        prompt_id = STUDY_ASSISTANT_PROMPT_IDS[normalize_study_assistant_action(action)]
        return resolve_service_prompt(database, prompt_id).parts["guidance"]
    finally:
        database.close_connection()


def normalize_study_assistant_action(action: str) -> str:
    """Normalize and validate a study-assistant action name."""
    normalized = str(action or "").strip().lower()
    if normalized not in STUDY_ASSISTANT_ACTIONS:
        raise InputError(  # noqa: TRY003
            f"Invalid study assistant action '{action}'. Allowed: {', '.join(STUDY_ASSISTANT_ACTIONS)}"
        )
    return normalized


def _truncate_text(value: Any, max_chars: int) -> str | None:
    if value is None:
        return None
    text = str(value)
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3] + "..."


def _normalize_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value if item is not None]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return [stripped]
        if isinstance(parsed, list):
            return [str(item) for item in parsed if item is not None]
    return [str(value)]


def _normalize_history(messages: list[dict[str, Any]], *, max_field_chars: int) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in messages:
        normalized.append(
            {
                "id": item.get("id"),
                "thread_id": item.get("thread_id"),
                "role": item.get("role"),
                "action_type": item.get("action_type"),
                "input_modality": item.get("input_modality"),
                "content": _truncate_text(item.get("content"), max_field_chars),
                "structured_payload": item.get("structured_payload") or {},
                "context_snapshot": item.get("context_snapshot") or {},
                "provider": item.get("provider"),
                "model": item.get("model"),
                "created_at": item.get("created_at"),
                "client_id": item.get("client_id"),
            }
        )
    return normalized


def _normalize_thread(thread: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(thread)
    normalized["deleted"] = bool(normalized.get("deleted"))
    return normalized


def build_flashcard_assistant_context(
    db: CharactersRAGDB,
    flashcard_uuid: str,
    *,
    max_history_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
    max_field_chars: int = DEFAULT_MAX_FIELD_CHARS,
) -> dict[str, Any]:
    """Build server-side assistant context for a single flashcard."""
    flashcard = db.flashcard_store.get_flashcard(flashcard_uuid)
    if not flashcard:
        raise ConflictError("Flashcard not found", entity="flashcards", identifier=flashcard_uuid)  # noqa: TRY003

    thread = db.get_or_create_study_assistant_thread(
        context_type="flashcard",
        flashcard_uuid=flashcard_uuid,
    )
    history = db.list_study_assistant_messages(thread["id"], limit=max_history_messages, latest=True)
    provenance_store = FlashcardProvenanceStore(db)
    provenance = provenance_store.read_flashcard_provenance(flashcard_uuid)
    study_pack_summary = provenance_store.get_study_pack_summary(flashcard_uuid)

    existing_context = {
        "context_type": "flashcard",
        "thread": _normalize_thread(thread),
        "flashcard": {
            "uuid": str(flashcard.get("uuid")),
            "deck_id": flashcard.get("deck_id"),
            "deck_name": flashcard.get("deck_name"),
            "front": _truncate_text(flashcard.get("front"), max_field_chars),
            "back": _truncate_text(flashcard.get("back"), max_field_chars),
            "notes": _truncate_text(flashcard.get("notes"), max_field_chars),
            "extra": _truncate_text(flashcard.get("extra"), max_field_chars),
            "tags": _normalize_string_list(flashcard.get("tags_json")),
            "source_ref_type": flashcard.get("source_ref_type"),
            "source_ref_id": flashcard.get("source_ref_id"),
            "model_type": flashcard.get("model_type"),
            "reverse": bool(flashcard.get("reverse")),
            "version": flashcard.get("version"),
        },
        "history": _normalize_history(history, max_field_chars=max_field_chars),
        "available_actions": list(STUDY_ASSISTANT_ACTIONS),
    }
    return {
        **existing_context,
        "study_pack": study_pack_summary,
        "citations": provenance["citations"],
        "primary_citation": provenance["primary_citation"],
        "deep_dive_target": provenance["deep_dive_target"],
    }


def build_quiz_attempt_question_context(
    db: CharactersRAGDB,
    quiz_attempt_id: int,
    question_id: int,
    *,
    max_history_messages: int = DEFAULT_MAX_HISTORY_MESSAGES,
    max_field_chars: int = DEFAULT_MAX_FIELD_CHARS,
) -> dict[str, Any]:
    """Build server-side assistant context for one quiz-attempt question."""
    attempt = db.get_attempt(int(quiz_attempt_id), include_questions=True, include_answers=True)
    if not attempt:
        raise ConflictError("Quiz attempt not found", entity="quiz_attempts", identifier=quiz_attempt_id)  # noqa: TRY003

    questions = attempt.get("questions") or []
    question = next((item for item in questions if int(item.get("id")) == int(question_id)), None)
    if not question:
        raise ConflictError("Quiz question not found in attempt", entity="quiz_questions", identifier=question_id)  # noqa: TRY003

    answers = attempt.get("answers") or []
    answer = next((item for item in answers if int(item.get("question_id")) == int(question_id)), None)
    thread = db.get_or_create_study_assistant_thread(
        context_type="quiz_attempt_question",
        quiz_attempt_id=int(quiz_attempt_id),
        question_id=int(question_id),
    )
    history = db.list_study_assistant_messages(thread["id"], limit=max_history_messages, latest=True)

    return {
        "context_type": "quiz_attempt_question",
        "thread": _normalize_thread(thread),
        "attempt": {
            "id": int(attempt.get("id")),
            "quiz_id": attempt.get("quiz_id"),
            "score": attempt.get("score"),
            "total_possible": attempt.get("total_possible"),
            "completed_at": attempt.get("completed_at"),
        },
        "question": {
            "id": int(question.get("id")),
            "question_type": question.get("question_type"),
            "question_text": _truncate_text(question.get("question_text"), max_field_chars),
            "options": question.get("options") or [],
            "correct_answer": question.get("correct_answer"),
            "explanation": _truncate_text(question.get("explanation"), max_field_chars),
            "source_citations": question.get("source_citations") or [],
            "user_answer": answer.get("user_answer") if answer else None,
            "is_correct": bool(answer.get("is_correct")) if answer else None,
            "points_awarded": answer.get("points_awarded") if answer else None,
            "hint_used": bool(answer.get("hint_used")) if answer else False,
        },
        "history": _normalize_history(history, max_field_chars=max_field_chars),
        "available_actions": list(STUDY_ASSISTANT_ACTIONS),
    }


def save_study_assistant_turn(
    db: CharactersRAGDB,
    *,
    thread_id: int,
    action: str,
    input_modality: str,
    user_content: str,
    context_snapshot: dict[str, Any],
    provider: str | None,
    model: str | None,
    expected_thread_version: int | None,
    reply: Mapping[str, Any],
) -> dict[str, Any]:
    """Publish a generated pair and its thread version together after inference."""
    structured_payload = reply.get("structured_payload") or {}
    with db.transaction():
        user_message = db.append_study_assistant_message(
            thread_id=thread_id,
            role="user",
            action_type=action,
            input_modality=input_modality,
            content=user_content,
            structured_payload={"action": action},
            context_snapshot=context_snapshot,
            provider=provider,
            model=model,
            expected_thread_version=expected_thread_version,
        )
        assistant_message = db.append_study_assistant_message(
            thread_id=thread_id,
            role="assistant",
            action_type=action,
            input_modality="text",
            content=str(reply.get("assistant_text") or "").strip(),
            structured_payload=structured_payload,
            context_snapshot=context_snapshot,
            provider=str(reply.get("provider") or provider or "default"),
            model=reply.get("model") or model,
        )
        thread = db.get_study_assistant_thread(thread_id)
        if thread is None:
            raise ConflictError(
                "Study assistant thread not found", entity="study_assistant_threads", identifier=thread_id
            )
    return {
        "thread": thread,
        "user_message": user_message,
        "assistant_message": assistant_message,
        "structured_payload": structured_payload,
        "context_snapshot": context_snapshot,
    }


def normalize_fact_check_payload(raw_payload: Mapping[str, Any] | None, *, assistant_text: str = "") -> dict[str, Any]:
    """Normalize fact-check structured payloads to the required response contract."""
    payload = dict(raw_payload or {})
    verdict = str(payload.get("verdict") or "partially_correct").strip().lower()
    if verdict not in {"correct", "partially_correct", "incorrect"}:
        verdict = "partially_correct"

    corrections = _normalize_string_list(payload.get("corrections"))
    missing_points = _normalize_string_list(payload.get("missing_points"))
    next_prompt = str(payload.get("next_prompt") or "").strip()
    if not next_prompt:
        if verdict == "correct":
            next_prompt = "What related detail would you like to reinforce next?"
        elif missing_points:
            next_prompt = f"Want to review this next: {missing_points[0]}"
        elif corrections:
            next_prompt = f"Want to practice this correction next: {corrections[0]}"
        elif assistant_text:
            next_prompt = f"Want to turn this into a quick recall prompt: {assistant_text[:80]}"
        else:
            next_prompt = "What part would you like to review next?"

    return {
        "verdict": verdict,
        "corrections": corrections,
        "missing_points": missing_points,
        "next_prompt": next_prompt,
    }


def _bound_prompt_json_value(
    value: Any,
    *,
    max_string_chars: int,
    max_list_items: int,
) -> Any:
    """Return a JSON-friendly value with nested strings and lists bounded."""
    if isinstance(value, str):
        return _truncate_text(value, max_string_chars)
    if isinstance(value, Mapping):
        return {
            str(key): _bound_prompt_json_value(
                nested_value,
                max_string_chars=max_string_chars,
                max_list_items=max_list_items,
            )
            for key, nested_value in value.items()
        }
    if isinstance(value, list):
        bounded_items = [
            _bound_prompt_json_value(
                item,
                max_string_chars=max_string_chars,
                max_list_items=max_list_items,
            )
            for item in value[:max_list_items]
        ]
        if len(value) > max_list_items:
            bounded_items.append({"truncated_items": len(value) - max_list_items})
        return bounded_items
    return value


def _compact_prompt_context(context: Mapping[str, Any], *, max_chars: int = 6000) -> str:
    """Serialize bounded study context as valid JSON for prompt grounding."""
    context_type = str(context.get("context_type") or "flashcard")
    if context_type == "quiz_attempt_question":
        payload = {
            "context_type": context_type,
            "attempt": context.get("attempt") or {},
            "question": context.get("question") or {},
            "history": context.get("history") or [],
        }
    else:
        payload = {
            "context_type": context_type,
            "flashcard": context.get("flashcard") or {},
            "study_pack": context.get("study_pack"),
            "citations": context.get("citations") or [],
            "primary_citation": context.get("primary_citation"),
            "deep_dive_target": context.get("deep_dive_target"),
            "history": context.get("history") or [],
        }

    rendered = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    if len(rendered) <= max_chars:
        return rendered

    max_string_chars = max(64, min(1000, max_chars // 4))
    bounded_payload = _bound_prompt_json_value(
        payload,
        max_string_chars=max_string_chars,
        max_list_items=8,
    )
    rendered = json.dumps(bounded_payload, ensure_ascii=False, sort_keys=True, default=str)
    if len(rendered) <= max_chars:
        return rendered

    fallback = {"context_type": context_type, "truncated": True}
    return json.dumps(fallback, ensure_ascii=False, sort_keys=True)


def build_study_assistant_prompt_package(
    *,
    action: str,
    context: Mapping[str, Any],
    user_message: str | None = None,
    guidance: str | None = None,
) -> dict[str, str]:
    """Build a narrow action-specific prompt package for downstream LLM calls."""
    normalized_action = normalize_study_assistant_action(action)
    context_type = str(context.get("context_type") or "flashcard")
    if context_type == "quiz_attempt_question":
        target = context.get("question") or {}
        anchor_text = target.get("question_text") or ""
    else:
        target = context.get("flashcard") or {}
        anchor_text = target.get("front") or ""

    if normalized_action == "fact_check":
        action_instruction = (
            "Fact-check the learner explanation against the provided study context and return structured corrections."
        )
    else:
        action_instruction = (
            guidance
            if guidance is not None
            else get_service_prompt_definition(STUDY_ASSISTANT_PROMPT_IDS[normalized_action]).default_parts["guidance"]
        )

    return {
        "action": normalized_action,
        "system_prompt": (
            "You are a focused study assistant. Stay strictly within the provided flashcard or quiz-question context. "
            "Do not broaden to unrelated material or invent external facts. "
            f"{action_instruction}"
        ),
        "user_prompt": (
            f"Context type: {context_type}\n"
            f"Anchor: {anchor_text}\n"
            f"Study context JSON:\n{_compact_prompt_context(context)}\n"
            f"Learner message: {(user_message or '').strip() or '[none provided]'}"
        ),
    }


def _extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = str(text or "").strip()
    if not stripped:
        return None
    candidates = [stripped]
    match = re.search(r"\{[\s\S]*\}", stripped)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _render_fact_check_text(payload: Mapping[str, Any]) -> str:
    verdict = str(payload.get("verdict") or "partially_correct").replace("_", " ")
    corrections = payload.get("corrections") or []
    missing_points = payload.get("missing_points") or []
    parts = [f"Verdict: {verdict}."]
    if corrections:
        parts.append("Corrections: " + " ".join(str(item) for item in corrections))
    if missing_points:
        parts.append("Missing points: " + " ".join(str(item) for item in missing_points))
    next_prompt = str(payload.get("next_prompt") or "").strip()
    if next_prompt:
        parts.append(next_prompt)
    return " ".join(part for part in parts if part).strip()


async def generate_study_assistant_reply(
    *,
    action: str,
    context: Mapping[str, Any],
    message: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    guidance: str | None = None,
    provider_credentials: Any = None,
) -> dict[str, Any]:
    """Generate an assistant reply for the provided card/question context.

    A ``provider_credentials`` handle (the user's own key, TASK-15426) runs the call on that key;
    without one it runs on the server's.
    """
    from tldw_Server_API.app.core.Chat.Chat_Deps import ChatConfigurationError
    from tldw_Server_API.app.core.Chat.chat_target_resolution import resolve_chat_target
    from tldw_Server_API.app.core.LLM_Calls.capability_registry import ProviderCallPolicy
    from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
    from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
        PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
    )
    from tldw_Server_API.app.core.Usage.llm_call_context import USER_KEY_SOURCE

    prompt_package = build_study_assistant_prompt_package(
        action=action,
        context=context,
        user_message=message,
        guidance=guidance,
    )
    normalized_action = str(prompt_package["action"])
    system_prompt = prompt_package["system_prompt"]
    if normalized_action == "fact_check":
        system_prompt += (
            " Return a JSON object with keys: verdict, corrections, missing_points, next_prompt, response_text."
        )

    try:
        target = resolve_chat_target(
            requested_provider=provider,
            requested_model=model,
            allowlist=getattr(provider_credentials, "credential_source", None) != USER_KEY_SOURCE,
        )
    except ByokResolutionError as exc:
        raise ChatConfigurationError(message="Provider configuration is unavailable.") from exc
    response = await perform_chat_api_call_async(
        messages=[{"role": "user", "content": prompt_package["user_prompt"]}],
        api_provider=target.provider,
        model=target.model,
        system_message=system_prompt,
        call_policy=ProviderCallPolicy(privacy_safe_errors=True),
        max_tokens=1000,
        temperature=0.3,
        llm_surface="study.assistant",
        **({PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY: provider_credentials} if provider_credentials is not None else {}),
    )
    response_text = (extract_openai_content(response) or "").strip()

    if normalized_action == "fact_check":
        parsed = _extract_json_object(response_text) or {}
        assistant_text = str(parsed.get("response_text") or "").strip()
        structured_payload = normalize_fact_check_payload(parsed, assistant_text=assistant_text or response_text)
        if not assistant_text:
            assistant_text = _render_fact_check_text(structured_payload)
    else:
        structured_payload = {}
        assistant_text = response_text or "I couldn't generate a study response."

    return {
        "assistant_text": assistant_text.strip(),
        "structured_payload": structured_payload,
        "provider": target.provider,
        "model": target.model,
    }
