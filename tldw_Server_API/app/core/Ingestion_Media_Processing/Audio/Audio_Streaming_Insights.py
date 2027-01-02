"""
Audio_Streaming_Insights.py
-------------------------------------------------
Live meeting insight generation for streaming transcription sessions.

This module augments the real-time transcription pipeline with dynamic
meeting summaries, action items, and decision tracking similar to
granola-style assistants. It consumes finalized transcript segments and,
optionally, the full transcript at the end of a session to produce
structured insights via the existing chat LLM abstraction layer.
"""

from __future__ import annotations

import asyncio
import configparser
import contextlib
import json
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable

from loguru import logger

from tldw_Server_API.app.core.Chat.Chat_Deps import ChatConfigurationError
from tldw_Server_API.app.core.Chat.chat_helpers import extract_response_content
from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import (
    ensure_app_config,
    normalize_provider,
    split_system_message,
)
from tldw_Server_API.app.core.LLM_Calls.gateway import perform_chat_api_call
from tldw_Server_API.app.core.LLM_Calls.provider_results import raise_if_content_filtered

from .stt_policy import RedactingWebSocketProxy

MAX_SEGMENTS = 256
MAX_LIVE_CHARS = 24_000
MAX_FINAL_CHARS = 48_000

LIVE_INSIGHTS_RUNTIME_EXCEPTIONS = (
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    asyncio.TimeoutError,
    json.JSONDecodeError,
)

LIVE_SYSTEM_PROMPT = (
    "You are a meticulous meeting notes assistant. "
    "Given a chronological transcript excerpt, identify the most important new information "
    "and express it as objective, factual notes."
)

LIVE_PROMPT_TEMPLATE = """
You are producing real-time insights for an ongoing meeting.

Instructions:
- Work only with the transcript excerpt below (chronological order).
- Focus on NEW information since the previous summary.
- Use concise, professional language.
- If a field should be empty, return an empty array.

Return a JSON object with the following keys:
  "summary": array of 1-5 bullet strings summarizing the excerpt.
  "action_items": array of objects with keys "description" and "owner".
                  Owner should be null if not specified in the transcript.
  "decisions": array of concise statements describing decisions or approvals.
  "topics": array of short topic labels (strings).

{action_instruction}
{decision_instruction}
{topics_instruction}

Transcript excerpt:
{transcript}
"""

FINAL_PROMPT_TEMPLATE = """
{scope}

Summarize the supplied transcript using the following JSON schema:
  "summary": array of concise bullet strings describing the supplied text.
  "action_items": array of objects with keys "description" and "owner".
  "decisions": array of concise statements describing final decisions or agreements.
  "topics": array of high-level topic labels covering the main areas discussed.

Ensure the notes are comprehensive, well-organized, and avoid redundancy.
If a category has no content, return an empty array.

Transcript:
{transcript}
"""


def _bounded_limit(value: Any, default: int, maximum: int) -> int:
    """Default invalid or nonpositive limits and clamp large positive values."""
    try:
        limit = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return min(limit, maximum) if limit > 0 else default


@dataclass
class LiveInsightSettings:
    """Configuration for live insight generation."""

    enabled: bool = False
    provider: str | None = None
    model: str | None = None
    summary_interval_seconds: float = 90.0
    context_window_segments: int = 6
    max_context_chars: int = 6000
    final_summary_max_chars: int = 12000
    generate_action_items: bool = True
    generate_decisions: bool = True
    emit_topics: bool = True
    live_updates: bool = True
    final_summary: bool = True
    response_format_json: bool = True
    temperature: float = 0.2

    def __post_init__(self) -> None:
        """Apply identical server ceilings to direct and client-created settings."""
        self.context_window_segments = _bounded_limit(self.context_window_segments, 6, MAX_SEGMENTS)
        self.max_context_chars = _bounded_limit(self.max_context_chars, 6000, MAX_LIVE_CHARS)
        self.final_summary_max_chars = _bounded_limit(self.final_summary_max_chars, 12000, MAX_FINAL_CHARS)

    @classmethod
    def from_client_payload(cls, payload: dict[str, Any]) -> LiveInsightSettings:
        """Build settings from a client-supplied configuration dictionary."""
        if not isinstance(payload, dict):
            return cls()
        settings = cls(
            context_window_segments=payload.get("context_window_segments", 6),
            max_context_chars=payload.get("max_context_chars", 6000),
            final_summary_max_chars=payload.get("final_summary_max_chars", 12000),
        )

        if "enabled" in payload:
            settings.enabled = bool(payload.get("enabled"))
        else:
            settings.enabled = True  # payload present implies explicit opt-in

        if payload.get("provider"):
            settings.provider = str(payload["provider"]).strip()
        if payload.get("model"):
            settings.model = str(payload["model"]).strip()

        def _optional_float(key: str, default: float) -> float:
            value = payload.get(key, default)
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        settings.summary_interval_seconds = max(
            0.0, _optional_float("summary_interval_seconds", settings.summary_interval_seconds)
        )
        settings.temperature = max(0.0, _optional_float("temperature", settings.temperature))

        for key, attr in [
            ("generate_action_items", "generate_action_items"),
            ("generate_decisions", "generate_decisions"),
            ("emit_topics", "emit_topics"),
            ("live_updates", "live_updates"),
            ("final_summary", "final_summary"),
            ("response_format_json", "response_format_json"),
        ]:
            if key in payload:
                setattr(settings, attr, bool(payload.get(key)))

        return settings


class LiveMeetingInsights:
    """Generate live and final meeting summaries from streaming transcription segments."""

    def __init__(
        self,
        websocket,
        settings: LiveInsightSettings,
        *,
        chat_call: Callable[..., Any] | None = None,
    ):
        self.websocket = websocket
        self.settings = settings
        self._chat_call = chat_call or self._adapter_chat_call
        self._app_config = ensure_app_config()
        self._segments: deque[dict[str, Any]] = deque()
        self._retained_chars = 0
        self._total_segments = 0
        self._total_chars = 0
        self._first_source: dict[str, Any] | None = None
        self._live_requested = False
        self._missing_history = False
        self._loop = asyncio.get_running_loop()
        self._lock = asyncio.Lock()
        self._pending: set[asyncio.Task] = set()
        self._closed = False
        self._last_summary_segment_id = 0
        self._last_summary_end = 0.0
        self._insight_id = 0

        provider, model = self._resolve_provider_and_model()
        self.provider = provider
        self.model = model
        self.api_endpoint = provider.lower()

    @staticmethod
    def _adapter_chat_call(
        *,
        api_endpoint: str,
        messages_payload: list[dict[str, Any]],
        model: str | None,
        temp: float,
        max_tokens: int,
        response_format: dict[str, Any] | None = None,
        app_config: dict[str, Any] | None = None,
        **extra_kwargs: Any,
    ) -> Any:
        provider_name = normalize_provider(api_endpoint)
        if not provider_name:
            raise ChatConfigurationError(provider=api_endpoint, message="LLM provider is required.")
        system_message, cleaned_messages = split_system_message(messages_payload or [])
        extra_kwargs.pop("llm_surface", None)  # R10
        # The gateway runs the moderation hooks, quota and model validation (surface audio.insights).
        return perform_chat_api_call(
            api_provider=provider_name,
            messages=cleaned_messages,
            system_message=system_message,
            model=model,
            temperature=temp,
            max_tokens=max_tokens,
            response_format=response_format,
            app_config=app_config,
            **extra_kwargs,
            llm_surface="audio.insights",
        )

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #

    def describe(self) -> dict[str, Any]:
        """Return a snapshot of the active insight configuration."""
        return {
            "enabled": self.settings.enabled,
            "provider": self.provider,
            "model": self.model,
            "summary_interval_seconds": self.settings.summary_interval_seconds,
            "context_window_segments": self.settings.context_window_segments,
            "max_context_chars": self.settings.max_context_chars,
            "final_summary_max_chars": self.settings.final_summary_max_chars,
            "live_updates": self.settings.live_updates,
            "final_summary": self.settings.final_summary,
        }

    async def on_transcript(self, segment: dict[str, Any]) -> None:
        """Ingest a finalized transcript segment."""
        if self._closed or not self.settings.enabled or not segment or not segment.get("is_final"):
            return
        if not self.settings.live_updates and not self.settings.final_summary:
            return
        # Apply the policy to the whole record before slicing. A character limit
        # must never turn an identifiable value into an unrecognized fragment.
        text = self._build_transcript_text([segment])
        if not text:
            return
        authorized = await self._authorized_text(text, stage="live")
        if authorized is None:
            self._missing_history = True
            self._total_segments += 1
            return
        self._remember(segment, authorized)
        if self.settings.live_updates and self._should_emit_live(segment):
            self._live_requested = True
            if not any(not task.done() for task in self._pending):
                self._schedule_task(self._emit_live_update)

    async def _authorized_text(self, text: str, *, stage: str) -> str | None:
        """Do not retain, send, or log unverified text if a policy check fails."""
        if not isinstance(self.websocket, RedactingWebSocketProxy):
            return text
        try:
            [safe] = await self.websocket.redact_final_fields([text])
            return safe
        except LIVE_INSIGHTS_RUNTIME_EXCEPTIONS as exc:
            logger.warning("Insight redaction unavailable stage={} error_type={}", stage, type(exc).__name__)
            await self._safe_send(
                {"type": "insight_error", "stage": stage, "message": "Transcript redaction unavailable"}
            )
            return None

    def _remember(self, segment: dict[str, Any], text: str) -> None:
        """Store only authorized text and scalar source offsets, never raw audio or metadata."""
        self._total_chars += len(text) + int(self._total_segments > 0)
        self._total_segments += 1
        source = {
            "segment_id": int(segment.get("segment_id") or self._total_segments),
            "chunk_start": float(segment.get("chunk_start") or segment.get("segment_start") or 0),
            "chunk_end": float(segment.get("chunk_end") or segment.get("segment_end") or 0),
            "segment_end": float(segment.get("segment_end") or segment.get("chunk_end") or 0),
        }
        if self._first_source is None:
            self._first_source = source
        limit = max(
            self.settings.max_context_chars if self.settings.live_updates else 0,
            self.settings.final_summary_max_chars if self.settings.final_summary else 0,
        )
        window = MAX_SEGMENTS if self.settings.final_summary else self.settings.context_window_segments
        if self._segments:
            self._retained_chars += 1
        self._segments.append({**source, "text": text})
        self._retained_chars += len(text)
        while len(self._segments) > window or self._retained_chars > limit:
            first = self._segments[0]
            excess = self._retained_chars - limit
            if len(self._segments) <= window and excess < len(first["text"]):
                first["text"] = first["text"][excess:]
                self._retained_chars -= excess
                break
            self._retained_chars -= len(self._segments.popleft()["text"]) + 1

    async def on_commit(self, full_transcript: str | None) -> None:
        """Drain the live worker and summarize only the authorized final context."""
        if not self.settings.enabled or self._closed:
            return
        await self._drain_pending()
        if not self.settings.final_summary or self._closed:
            return
        async with self._lock:
            if full_transcript:
                full_transcript = await self._authorized_text(full_transcript, stage="final")
                if full_transcript is None:
                    return
            elif self._missing_history:
                # Only an independently checked full transcript can recover omitted records.
                return
            await self._generate_and_send(
                self._select_segments(stage="final"), stage="final", transcript_override=full_transcript
            )

    async def close(self) -> None:
        """Cancel outstanding insight tasks and mark the generator as closed."""
        self._closed = True
        await self._drain_pending(cancel=True)

    async def reset(self) -> None:
        """Reset accumulated state for a new live session."""
        await self._drain_pending()
        self._segments.clear()
        self._total_segments = self._total_chars = self._retained_chars = 0
        self._first_source = None
        self._missing_history = False
        self._live_requested = False
        self._last_summary_segment_id = 0
        self._last_summary_end = 0.0
        self._insight_id = 0

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #

    def _resolve_provider_and_model(self) -> tuple[str, str]:
        """Resolve provider/model defaults from config when not supplied by client."""
        provider = (self.settings.provider or "").strip().lower()
        model = (self.settings.model or "").strip()
        config = None
        try:
            config = load_comprehensive_config()
        except (OSError, RuntimeError, ValueError, TypeError, configparser.Error) as err:
            logger.debug(f"LiveMeetingInsights: unable to load config for defaults: {err}")

        if not provider:
            candidate = None
            if config is not None:
                try:
                    candidate = config.get("Chat-API", "default_chat_provider", fallback=None)
                except (configparser.Error, AttributeError, TypeError, ValueError):
                    candidate = None
            provider = (candidate or "openai").lower()

        if not model and config is not None:
            section_map = {
                "openai": "openai_api",
                "anthropic": "anthropic_api",
                "groq": "groq_api",
                "cohere": "cohere_api",
                "mistral": "mistral_api",
                "google": "google_api",
                "qwen": "qwen_api",
            }
            section = section_map.get(provider)
            if section and config.has_section(section):
                with contextlib.suppress(configparser.Error, AttributeError, TypeError, ValueError):
                    model = config.get(section, "model", fallback=model)

        if not model:
            default_models = {
                "openai": "gpt-4o-mini",
                "anthropic": "claude-haiku-4.5",
                "groq": "mixtral-8x7b-32768",
                "cohere": "command-r-plus",
                "mistral": "mistral-large-latest",
                "google": "gemini-2.5-flash",
                "qwen": "qwen2-72b-instruct",
            }
            model = default_models.get(provider, "gpt-4o-mini")

        return provider, model

    def _schedule_task(self, coro_func) -> None:
        if self._closed:
            return
        task = self._loop.create_task(coro_func())
        self._pending.add(task)

        def _on_done(done_task: asyncio.Task) -> None:
            self._pending.discard(done_task)
            try:
                exc = done_task.exception()
            except asyncio.CancelledError:
                return
            except (
                asyncio.InvalidStateError,
                RuntimeError,
                ValueError,
                TypeError,
            ) as exc:  # pragma: no cover - defensive
                logger.debug(f"LiveMeetingInsights: task exception check failed: {exc}")
                return
            if exc:
                logger.debug("Live insight task failed error_type={}", type(exc).__name__)

        task.add_done_callback(_on_done)

    async def _emit_live_update(self) -> None:
        async with self._lock:
            while self._live_requested and not self._closed:
                self._live_requested = False
                if not self._segments or not self._should_emit_live(self._segments[-1]):
                    break
                segments = self._select_segments(stage="live")
                if segments:
                    await self._generate_and_send(segments, stage="live")

    def _select_segments(self, stage: str) -> list[dict[str, Any]]:
        """Walk only the suffix that fits, including line separators in its size."""
        live = stage == "live"
        budget = self.settings.max_context_chars if live else self.settings.final_summary_max_chars
        selected: list[dict[str, Any]] = []
        for segment in reversed(self._segments):
            if live and (
                segment["segment_id"] <= self._last_summary_segment_id
                or len(selected) >= self.settings.context_window_segments
            ):
                break
            text = segment["text"][-budget:]
            selected.append({**segment, "text": text})
            budget -= len(text) + 1
            if budget <= 0:
                break
        return list(reversed(selected))

    async def _generate_and_send(
        self,
        segments: list[dict[str, Any]],
        *,
        stage: str,
        transcript_override: str | None = None,
    ) -> None:
        transcript = transcript_override or "\n".join(s["text"] for s in segments)
        total_chars = len(transcript) if transcript_override else self._total_chars
        limit = self.settings.max_context_chars if stage == "live" else self.settings.final_summary_max_chars
        transcript = transcript[-limit:]
        if not transcript.strip():
            return
        omitted = max(0, total_chars - len(transcript))

        try:
            response_payload = await self._call_llm(transcript, stage=stage, partial=bool(omitted))
            message = self._build_insight_message(response_payload, segments, stage)
            if message and isinstance(self.websocket, RedactingWebSocketProxy):
                await self._protect_insight(message)
        except LLMPolicyRefusal as refusal:
            # Moderation refused the transcript or the summary: its own error frame, never a provider failure.
            logger.warning(f"LiveMeetingInsights: LLM request refused by policy ({stage})")
            await self._safe_send(
                {
                    "type": "insight_error",
                    "stage": stage,
                    "message": str(refusal.detail),
                    "code": "llm_policy_refused",
                }
            )
            return
        except (ChatConfigurationError, *LIVE_INSIGHTS_RUNTIME_EXCEPTIONS) as exc:
            logger.error("Live insight failed stage={} error_type={}", stage, type(exc).__name__)
            await self._safe_send(
                {
                    "type": "insight_error",
                    "stage": stage,
                    "message": "Live insights request failed",
                }
            )
            return

        if message:
            if stage == "final":
                source = message["source"]
                if transcript_override and (omitted or self._missing_history):
                    # Full text from the backend has no reliable offset-to-segment mapping.
                    source.clear()
                elif transcript_override and self._first_source and segments:
                    source.update(self._source_metadata([self._first_source, segments[-1]]))
                source.update(
                    coverage="partial" if omitted else "full",
                    included_chars=len(transcript),
                    omitted_chars=omitted,
                    total_segments=self._total_segments,
                )
            await self._safe_send(message)
            if segments:
                last_seg = segments[-1]
                self._last_summary_end = float(last_seg.get("segment_end") or self._last_summary_end)
                self._last_summary_segment_id = int(last_seg.get("segment_id") or self._last_summary_segment_id)

    async def _protect_insight(self, message: dict[str, Any]) -> None:
        """Check all generated text atomically, including nullable owner fields."""
        targets: list[tuple[Any, str | int]] = []
        for key in ("summary", "decisions", "topics"):
            targets.extend((message[key], index) for index in range(len(message[key])))
        for item in message["action_items"]:
            targets.extend((item, key) for key in ("description", "owner") if item[key])
        fields = await self.websocket.redact_final_fields([obj[key] for obj, key in targets])
        for (obj, field), text in zip(targets, fields, strict=True):
            obj[field] = text

    async def _call_llm(self, transcript_text: str, *, stage: str, partial: bool = False) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": LIVE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": self._build_prompt(transcript_text, stage=stage, partial=partial),
            },
        ]
        response_format = {"type": "json_object"} if self.settings.response_format_json else None
        max_tokens = 800 if stage == "final" else 512

        def _invoke():
            return self._chat_call(
                api_endpoint=self.api_endpoint,
                messages_payload=messages,
                model=self.model,
                temp=self.settings.temperature,
                max_tokens=max_tokens,
                response_format=response_format,
                app_config=self._app_config,
            )

        # asyncio.to_thread carries the session's LLM user into the worker thread (run_in_executor does not).
        raw_response = await asyncio.to_thread(_invoke)
        raise_if_content_filtered(raw_response)
        content = extract_response_content(raw_response)
        if content is None:
            if isinstance(raw_response, dict) and "choices" in raw_response:
                content = ""
            else:
                content = json.dumps(raw_response) if isinstance(raw_response, dict) else str(raw_response)
        return {"raw": raw_response, "content": content}

    def _build_prompt(self, transcript_text: str, *, stage: str, partial: bool = False) -> str:
        if stage == "final":
            scope = (
                "Summarize only this final excerpt. Earlier meeting content was omitted."
                if partial
                else "Produce meeting notes for the entire session."
            )
            return FINAL_PROMPT_TEMPLATE.format(scope=scope, transcript=transcript_text)

        action_instruction = (
            "Identify concrete action items and assign the owner if the transcript names someone."
            if self.settings.generate_action_items
            else "If no explicit tasks are present, return an empty array for action_items."
        )
        decision_instruction = (
            "Document any clear decisions, approvals, or conclusions."
            if self.settings.generate_decisions
            else "If no decisions are mentioned, return an empty array for decisions."
        )
        topics_instruction = (
            "Provide short topic labels capturing the themes in the excerpt."
            if self.settings.emit_topics
            else "Return an empty array for topics."
        )
        return LIVE_PROMPT_TEMPLATE.format(
            action_instruction=action_instruction,
            decision_instruction=decision_instruction,
            topics_instruction=topics_instruction,
            transcript=transcript_text,
        )

    def _build_transcript_text(self, segments: Sequence[dict[str, Any]]) -> str:
        parts: list[str] = []
        for seg in segments:
            text = str(seg.get("text") or "").strip()
            if not text:
                continue
            start = seg.get("segment_start")
            end = seg.get("segment_end")
            speaker = seg.get("speaker")
            prefix_parts = []
            if start is not None and end is not None:
                prefix_parts.append(f"[{float(start):0.1f}s-{float(end):0.1f}s]")
            if speaker:
                prefix_parts.append(f"{speaker}:")
            prefix = " ".join(prefix_parts)
            if prefix:
                parts.append(f"{prefix} {text}")
            else:
                parts.append(text)
        return "\n".join(parts)

    def _build_insight_message(
        self,
        response_payload: dict[str, Any],
        segments: Sequence[dict[str, Any]],
        stage: str,
    ) -> dict[str, Any] | None:
        raw_text = response_payload.get("content") or ""
        parsed = self._parse_json_response(raw_text)
        if parsed is None:
            parsed = {
                "summary": [raw_text.strip()] if raw_text.strip() else [],
                "action_items": [],
                "decisions": [],
                "topics": [],
            }

        self._insight_id += 1
        message = {
            "type": "insight",
            "insight_id": self._insight_id,
            "stage": stage,
            "provider": self.provider,
            "model": self.model,
            "summary": self._coerce_string_list(parsed.get("summary")),
            "action_items": self._coerce_action_items(parsed.get("action_items")),
            "decisions": self._coerce_string_list(parsed.get("decisions")),
            "topics": self._coerce_string_list(parsed.get("topics")),
            "source": self._source_metadata(segments),
        }
        return message

    def _parse_json_response(self, text: str) -> dict[str, Any] | None:
        if not text:
            return None
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(text[start : end + 1])
                except (json.JSONDecodeError, TypeError, ValueError):
                    return None
        except (TypeError, ValueError):
            return None
        return None

    def _coerce_string_list(self, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, list):
            result = []
            for item in value:
                if isinstance(item, str):
                    item = item.strip()
                    if item:
                        result.append(item)
                elif item is not None:
                    result.append(str(item))
            return result
        return [str(value)]

    def _coerce_action_items(self, value: Any) -> list[dict[str, Any]]:
        if not value:
            return []
        items: list[dict[str, Any]] = []
        if isinstance(value, dict):
            value = [value]
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    description = str(item.get("description") or item.get("text") or "").strip()
                    owner_raw = item.get("owner") or item.get("assignee")
                    owner = str(owner_raw).strip() if owner_raw else None
                else:
                    description = str(item).strip()
                    owner = None
                if description:
                    items.append({"description": description, "owner": owner})
        return items

    def _source_metadata(self, segments: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not segments:
            return {}
        first = segments[0]
        last = segments[-1]
        return {
            "segment_range": [
                int(first.get("segment_id", 0)),
                int(last.get("segment_id", 0)),
            ],
            "start": float(first.get("chunk_start") or first.get("segment_start") or 0.0),
            "end": float(last.get("chunk_end") or last.get("segment_end") or 0.0),
            "total_segments": self._total_segments,
        }

    async def _safe_send(self, payload: dict[str, Any]) -> None:
        try:
            await self.websocket.send_json(payload)
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
            logger.error(f"LiveMeetingInsights: failed to send payload: {exc}")

    async def _drain_pending(self, cancel: bool = False) -> None:
        tasks = list(self._pending)
        if cancel:
            for task in tasks:
                task.cancel()
        if not tasks:
            return
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for res in results:
            if isinstance(res, Exception) and not isinstance(res, asyncio.CancelledError):
                logger.debug("Live insight task failed error_type={}", type(res).__name__)

    def _should_emit_live(self, latest_segment: dict[str, Any]) -> bool:
        if self.settings.summary_interval_seconds <= 0:
            return True
        end_time = float(latest_segment.get("segment_end") or latest_segment.get("chunk_end") or 0.0)
        if end_time - self._last_summary_end >= self.settings.summary_interval_seconds:
            return True
        current_id = int(latest_segment.get("segment_id", 0))
        return (current_id - self._last_summary_segment_id) >= self.settings.context_window_segments


__all__ = ["LiveInsightSettings", "LiveMeetingInsights"]
