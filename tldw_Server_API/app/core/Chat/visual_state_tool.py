"""Request-local presentation negotiation and OpenAI function deltas (ADR-333)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from tldw_Server_API.app.core.Persona.visuals import VISUAL_STATE_IDS, custom_visual_state_id_error

NAME = "set_visual_state"
HEADER = "X-Tldw-Visual-Offer"
MODE_FIELD = "tldw_visual_mode_v1"
STATE_FIELD = "tldw_visual_state_v1"
# Only these Chat Completions models support terminal function calls in this contract.
_MODELS = re.compile(r"gpt-(?:4o(?:-mini)?|4\.1(?:-mini|-nano)?)(?:-\d{4}-\d{2}-\d{2})?")
_CALL_ID = re.compile(r"[a-zA-Z0-9_-]{1,128}")
_MAX_ARGUMENT_BYTES = 512
_MAX_CALLS = 128
_MAX_EVENTS = 5


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


@dataclass(frozen=True)
class VisualOffer:
    attempt_id: str
    states: tuple[str, ...]


def parse_offer(raw: str | None) -> VisualOffer | None:
    """Reject malformed offers without failing the underlying chat."""
    if not raw or len(raw) > 2048 or not raw.isascii():
        return None
    try:
        obj = json.loads(raw, object_pairs_hook=_unique_object)
        if not isinstance(obj, dict) or obj.keys() != {"version", "surface", "attempt_id", "states"}:
            return None
        attempt, states = obj["attempt_id"], obj["states"]
        if (type(obj["version"]) is not int or obj["version"] != 1 or obj["surface"] != "playground"
                or not isinstance(attempt, str) or str(UUID(attempt)) != attempt
                or not isinstance(states, list) or not 1 <= len(states) <= 16
                or any(custom_visual_state_id_error(s) or s in VISUAL_STATE_IDS for s in states)
                or len(set(states)) != len(states)):
            return None
        return VisualOffer(attempt, tuple(states))
    except (ValueError, RecursionError):
        return None


@dataclass(frozen=True)
class VisualScope:
    owner_id: str
    owner_key: str
    conversation_id: str
    input_id: str
    actor_id: str

    def matches(self, conversation: dict[str, Any] | None) -> bool:
        """Require the same personal character or strict fork, never its source card."""
        return bool(
            conversation and not conversation.get("deleted")
            and conversation.get("id") == self.conversation_id
            and str(conversation.get("client_id")) == self.owner_id
            and (conversation.get("scope_type") or "global") == "global"
            and conversation.get("workspace_id") is None
            and conversation.get("assistant_kind") in (None, "character")
            and str(conversation.get("character_id") or conversation.get("assistant_id")) == self.actor_id
        )


@dataclass(frozen=True)
class VisualTurn:
    offer: VisualOffer
    scope: VisualScope | None

    def mode_frame(self) -> dict[str, Any]:
        return {MODE_FIELD: {"attempt_id": self.offer.attempt_id, "mode": "tool" if self.scope else "text"}}

    def tool(self) -> dict[str, Any] | None:
        if not self.scope:
            return None
        return {"type": "function", "function": {
            "name": NAME,
            "parameters": {
                "type": "object",
                "properties": {"state": {"type": "string", "enum": list(self.offer.states)}},
                "required": ["state"],
                "additionalProperties": False,
            },
        }}


def is_reserved(call: Any) -> bool:
    if not isinstance(call, dict):
        return False
    function = call.get("function", call)
    name = function.get("name") if isinstance(function, dict) else None
    if isinstance(name, str) and name.strip() == NAME:
        return True
    for field in ("function_declarations", "functionDeclarations"):
        declarations = call.get(field)
        if isinstance(declarations, list) and any(
            isinstance(item, dict) and str(item.get("name") or "").strip() == NAME for item in declarations
        ):
            return True
    return False


def _compatible_openai_request(args: dict[str, Any]) -> bool:
    """Use the same credential-bound endpoint and defaults as OpenAIAdapter.stream."""
    from tldw_Server_API.app.core.exceptions import ChatConfigurationError
    from tldw_Server_API.app.core.LLM_Calls.adapter_utils import bind_provider_call_credentials
    from tldw_Server_API.app.core.LLM_Calls.providers.openai_adapter import OpenAIAdapter

    try:
        adapter = OpenAIAdapter()
        bound, _ = bind_provider_call_credentials("openai", args, consume=False)
        effective = adapter._apply_config_defaults(bound)
        return (
            adapter._use_native_http() and not args.get("api_base_url")
            and adapter._resolve_base_url(effective).rstrip("/") == "https://api.openai.com/v1"
            and effective.get("n", 1) == 1 and not effective.get("response_format")
        )
    except (AttributeError, TypeError, ValueError, ChatConfigurationError):
        return False


def tool_prompt(system: str, generated: str, card: dict[str, Any]) -> str:
    """Replace only the generated directive instruction, keeping card and user prose intact."""
    from tldw_Server_API.app.core.Character_Chat.emote_directives import append_character_emote_prompt_instruction

    legacy = append_character_emote_prompt_instruction("", card)
    instruction = (
        "Write the character’s visible answer. To change expression, optionally call set_visual_state "
        "alongside the answer. The call is decorative and receives no result."
    )
    if generated.endswith(legacy) and system.startswith(generated):
        return generated.removesuffix(legacy) + instruction + system[len(generated):]
    return system + "\n\n" + instruction


def has_visible_answer(text: str | None) -> bool:
    from tldw_Server_API.app.core.Character_Chat.emote_directives import resolve_character_emote_completion
    from tldw_Server_API.app.core.Chat.knowledge_save import strip_reasoning_blocks

    return bool(text and resolve_character_emote_completion(strip_reasoning_blocks(text)).clean_text.strip())


def negotiate(
    *, offer: VisualOffer, scope: VisualScope | None, enabled: bool, provider: str, model: str,
    args: dict[str, Any], first_attempt: bool,
) -> VisualTurn:
    """Freeze one mode. Never alter the user's tool catalog or tool choice."""
    tools = args.get("tools") or []
    if not (
        enabled and first_attempt and provider == "openai" and _MODELS.fullmatch(model or "")
        and args.get("streaming") is True and args.get("chat_loop_mode") != "enabled"
        and _compatible_openai_request(args)
        and args.get("tool_choice") in (None, "auto")
        and not any(args.get(key) for key in ("extra_body", "functions", "function_call"))
        and len(tools) < _MAX_CALLS and not any(is_reserved(tool) for tool in tools)
    ):
        scope = None
    return VisualTurn(offer, scope)


@dataclass
class _Call:
    key: str
    arguments: str = ""

    def append(self, entry: dict[str, Any]) -> bool:
        function = entry.get("function")
        if not isinstance(function, dict):
            return False
        part = function.get("arguments", "")
        if (entry.get("id", self.key) != self.key or entry.get("type", "function") != "function"
                or function.get("name", NAME) != NAME or not isinstance(part, str)
                or len(self.arguments) + len(part) > _MAX_ARGUMENT_BYTES or not part.isascii()):
            return False
        self.arguments += part
        return True

    def state(self, offer: VisualOffer) -> str | None:
        try:
            obj = json.loads(self.arguments, object_pairs_hook=_unique_object)
        except (ValueError, RecursionError):
            return None
        value = obj["state"] if isinstance(obj, dict) and obj.keys() == {"state"} else None
        return value if isinstance(value, str) and value in offer.states else None


def stream_tool_index(entry: dict[str, Any], position: int) -> int:
    """Match generic stream assembly for tracking, never for visual authorization."""
    try:
        return int(entry.get("index", position))
    except (ValueError, TypeError, OverflowError):
        return position


class VisualCalls:
    """Strip the reserved channel even when the client did not negotiate it."""

    def __init__(self, turn: VisualTurn | None):
        self.turn = turn
        self.calls: dict[int, _Call | None] = {}
        self.invalid_indices: set[int] = set()
        self.legacy = False
        self.settled = False

    def filter_delta(self, delta: dict[str, Any], *, assistant: bool = True) -> None:
        """Recognize an OpenAI call by its initial name and index. Never truncate JSON."""
        if is_reserved(delta.get("function_call")):
            self.legacy = True
        if self.legacy:
            delta.pop("function_call", None)
        entries = delta.get("tool_calls")
        if not isinstance(entries, list) or not entries:
            if is_reserved(entries):
                delta.pop("tool_calls")
            return
        assistant = assistant and delta.get("role", "assistant") == "assistant" and not delta.get("refusal")
        siblings = []
        for position, entry in enumerate(entries):
            if not isinstance(entry, dict):
                siblings.append(entry)
                continue
            index = stream_tool_index(entry, position)
            # A malformed opener still owns its subsequent argument fragments.
            # Bound the quarantine separately from valid visual slots. At capacity
            # discard ambiguous out-of-range continuations, never ordinary openers.
            if not 0 <= index < _MAX_CALLS:
                if is_reserved(entry):
                    if len(self.invalid_indices) < _MAX_CALLS:
                        self.invalid_indices.add(index)
                elif index not in self.invalid_indices:
                    function = entry.get("function")
                    if len(self.invalid_indices) < _MAX_CALLS or (isinstance(function, dict) and function.get("name")):
                        siblings.append(entry)
                continue
            if type(entry.get("index")) is not int and (is_reserved(entry) or index in self.calls):
                self.calls[index] = None
                continue
            if index not in self.calls:
                if not is_reserved(entry):
                    siblings.append(entry)
                    continue
                key = entry.get("id")
                if (self.turn and self.turn.scope and isinstance(key, str)
                        and _CALL_ID.fullmatch(key) and entry.get("type") == "function"):
                    self.calls[index] = _Call(key)
                else:
                    self.calls[index] = None
            call = self.calls[index]
            if call and (not assistant or not call.append(entry)):
                self.calls[index] = None
        if siblings:
            delta["tool_calls"] = siblings
        else:
            del delta["tool_calls"]

    def events(self) -> list[dict[str, Any]]:
        if not self.turn or not self.turn.scope:
            return []
        offer = self.turn.offer
        result = []
        seen = set()
        for call in self.calls.values():
            if not call or call.key in seen:
                continue
            seen.add(call.key)
            state = call.state(offer)
            if state is not None:
                result.append({STATE_FIELD: {"attempt_id": offer.attempt_id, "call_id": call.key, "state": state}})
                if len(result) == _MAX_EVENTS:
                    break
        return result
