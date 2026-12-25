"""Horizon 3.2 interactive ACP agent controls (A05-A06, A09-A11, A15-A16, B01-B03 child routing).

Provides typed Plan/Todo projection (distinct from model thinking), structured
Ask-User cards with attempt/generation fencing and zero silent preselection,
safe-boundary Steer / interrupting Redirect / emergency Dispatch Hold controls,
pre-creation agent-child chat route validation, cache/child usage aggregation,
and bounded pre/post-tool hooks with ADR-026 SSRF-checked outbound webhooks.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any, ParamSpec, TypeVar

from loguru import logger

from tldw_Server_API.app.core.Utils.egress import evaluate_platform_webhook_url_policy

VALID_PLAN_STATUSES = frozenset({"pending", "in_progress", "completed", "blocked"})
DEFAULT_ASK_USER_TIMEOUT_SECONDS = 300


class AgentChildRouteError(ValueError):
    """Raised when an agent-requested child chat route fails pre-creation validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class PlanTaskItem:
    id: str
    title: str
    status: str = "pending"
    detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status if self.status in VALID_PLAN_STATUSES else "pending",
            "detail": self.detail,
        }


@dataclass
class AskUserOption:
    id: str
    label: str
    description: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": self.id, "label": self.label}
        if self.description:
            payload["description"] = self.description
        return payload


@dataclass
class PendingAskUser:
    request_id: str
    session_id: str
    attempt_id: str | None
    generation: int
    question: str
    options: list[AskUserOption]
    allow_free_text: bool = True
    multi_select: bool = False
    timeout_seconds: int = DEFAULT_ASK_USER_TIMEOUT_SECONDS
    created_at: float = field(default_factory=time.monotonic)
    expires_at: float = field(default_factory=lambda: time.monotonic() + DEFAULT_ASK_USER_TIMEOUT_SECONDS)
    future: asyncio.Future[dict[str, Any]] | None = None

    def to_wire_card(self) -> dict[str, Any]:
        remaining = max(0, int(self.expires_at - time.monotonic()))
        return {
            "type": "ask_user_request",
            "request_id": self.request_id,
            "session_id": self.session_id,
            "attempt_id": self.attempt_id,
            "generation": self.generation,
            "question": self.question,
            "options": [opt.to_dict() for opt in self.options],
            "allow_free_text": self.allow_free_text,
            "multi_select": self.multi_select,
            "timeout_seconds": remaining,
        }


@dataclass
class SteerDirective:
    command_id: str
    session_id: str
    attempt_id: str | None
    generation: int
    mode: str  # "steer" | "redirect"
    content: str
    created_at: float = field(default_factory=time.time)
    consumed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_id": self.command_id,
            "session_id": self.session_id,
            "attempt_id": self.attempt_id,
            "generation": self.generation,
            "mode": self.mode,
            "content": self.content,
            "created_at": self.created_at,
            "consumed": self.consumed,
        }


@dataclass
class HookEvaluationResult:
    allowed: bool
    refusal_reason: str | None = None
    hook_name: str | None = None
    timed_out: bool = False


@dataclass
class WebhookDeliveryReport:
    url: str
    delivered: bool
    blocked_by_ssrf: bool = False
    status_code: int | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "delivered": self.delivered,
            "blocked_by_ssrf": self.blocked_by_ssrf,
            "status_code": self.status_code,
            "error": self.error,
        }


_P = ParamSpec("_P")
_T = TypeVar("_T")


async def _run_bounded_callback(
    timeout_sec: float,
    callback: Callable[_P, Coroutine[Any, Any, _T]],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> _T | Exception:
    """Collect plugin-specific failures as results while propagating cancellation."""
    async def invoke() -> _T:
        return await callback(*args, **kwargs)

    (result,) = await asyncio.gather(asyncio.wait_for(invoke(), timeout_sec), return_exceptions=True)
    if isinstance(result, BaseException) and not isinstance(result, Exception):
        raise result
    return result


class ACPInteractiveControlHub:
    """In-memory coordinator for Horizon 3.2 Plan, Ask-User, Steer/Redirect, Hold, and Hooks."""

    def __init__(self) -> None:
        self._plans: dict[str, dict[str, Any]] = {}
        self._pending_ask_user: dict[str, dict[str, PendingAskUser]] = {}
        self._directives: dict[str, list[SteerDirective]] = {}
        self._directive_ids: dict[str, set[str]] = {}
        self._dispatch_holds: dict[str, dict[str, Any]] = {}
        self._hooks: dict[str, list[tuple[str, str, Callable[[dict[str, Any]], Coroutine[Any, Any, HookEvaluationResult]]]]] = {}

    # ------------------------------------------------------------------
    # Plan / Todo Projection (A05)
    # ------------------------------------------------------------------

    def update_plan(
        self,
        session_id: str,
        *,
        tasks: list[dict[str, Any]],
        attempt_id: str | None = None,
        generation: int = 0,
    ) -> dict[str, Any]:
        normalized: list[dict[str, Any]] = []
        for idx, raw in enumerate(tasks):
            if not isinstance(raw, dict):
                continue
            item = PlanTaskItem(
                id=str(raw.get("id") or f"task_{idx + 1}"),
                title=str(raw.get("title") or "").strip() or f"Step {idx + 1}",
                status=str(raw.get("status") or "pending").strip().lower(),
                detail=str(raw.get("detail")).strip() if raw.get("detail") else None,
            )
            normalized.append(item.to_dict())
        snapshot = {
            "type": "plan_update",
            "session_id": str(session_id),
            "attempt_id": attempt_id,
            "generation": int(generation),
            "tasks": normalized,
            "updated_at": time.time(),
        }
        self._plans[str(session_id)] = snapshot
        return snapshot

    def get_plan(self, session_id: str) -> dict[str, Any] | None:
        snap = self._plans.get(str(session_id))
        return dict(snap) if snap is not None else None

    # ------------------------------------------------------------------
    # Structured Ask-User Cards (A06)
    # ------------------------------------------------------------------

    def create_ask_user(
        self,
        *,
        session_id: str,
        question: str,
        options: list[dict[str, Any]] | None = None,
        allow_free_text: bool = True,
        multi_select: bool = False,
        timeout_seconds: int = DEFAULT_ASK_USER_TIMEOUT_SECONDS,
        attempt_id: str | None = None,
        generation: int = 0,
        request_id: str | None = None,
    ) -> PendingAskUser:
        clean_question = str(question or "").strip()
        if not clean_question:
            raise ValueError("ask_user requires a non-empty question")
        parsed_options: list[AskUserOption] = []
        for idx, opt in enumerate(options or []):
            if not isinstance(opt, dict):
                continue
            label = str(opt.get("label") or "").strip()
            if not label:
                continue
            parsed_options.append(
                AskUserOption(
                    id=str(opt.get("id") or f"opt_{idx + 1}"),
                    label=label,
                    description=str(opt.get("description")).strip() if opt.get("description") else None,
                )
            )
        if not parsed_options and not allow_free_text:
            raise ValueError("ask_user requires at least one option or allow_free_text=True")
        ttl = max(1, min(int(timeout_seconds), 900))
        now_mono = time.monotonic()
        req_id = request_id or f"ask_{uuid.uuid4().hex[:16]}"
        loop = asyncio.get_running_loop()
        pending = PendingAskUser(
            request_id=req_id,
            session_id=str(session_id),
            attempt_id=attempt_id,
            generation=int(generation),
            question=clean_question,
            options=parsed_options,
            allow_free_text=bool(allow_free_text),
            multi_select=bool(multi_select),
            timeout_seconds=ttl,
            created_at=now_mono,
            expires_at=now_mono + ttl,
            future=loop.create_future(),
        )
        self._pending_ask_user.setdefault(str(session_id), {})[req_id] = pending
        return pending

    async def wait_for_ask_user(self, pending: PendingAskUser) -> dict[str, Any]:
        assert pending.future is not None  # nosec B101
        try:
            return await asyncio.wait_for(pending.future, timeout=pending.timeout_seconds)
        except asyncio.TimeoutError:
            return {"outcome": "expired", "selected_option_ids": [], "free_text": None}
        finally:
            sess_map = self._pending_ask_user.get(pending.session_id)
            if sess_map is not None and sess_map.get(pending.request_id) is pending:
                sess_map.pop(pending.request_id, None)

    def answer_ask_user(
        self,
        *,
        session_id: str,
        request_id: str,
        selected_option_ids: list[str] | None = None,
        free_text: str | None = None,
        cancelled: bool = False,
        attempt_id: str | None = None,
        generation: int | None = None,
    ) -> tuple[bool, str | None]:
        """Resolve an ask-user card with explicit attempt/generation fencing and zero silent preselection."""
        sess_map = self._pending_ask_user.get(str(session_id), {})
        pending = sess_map.get(str(request_id))
        if pending is None:
            return False, "ask_user_not_found"
        if time.monotonic() > pending.expires_at:
            sess_map.pop(str(request_id), None)
            if pending.future is not None and not pending.future.done():
                pending.future.set_result({"outcome": "expired", "selected_option_ids": [], "free_text": None})
            return False, "ask_user_expired"
        if pending.attempt_id and attempt_id != pending.attempt_id:
            return False, "attempt_stale"
        if pending.generation > 0 and (generation is None or int(generation) != pending.generation):
            return False, "attempt_stale"

        if cancelled:
            sess_map.pop(str(request_id), None)
            if pending.future is not None and not pending.future.done():
                pending.future.set_result({"outcome": "cancelled", "selected_option_ids": [], "free_text": None})
            return True, None

        chosen = [str(item).strip() for item in (selected_option_ids or []) if str(item).strip()]
        valid_ids = {opt.id for opt in pending.options}
        invalid_ids = [cid for cid in chosen if cid not in valid_ids]
        if invalid_ids:
            return False, "invalid_option_id"
        if not pending.multi_select and len(chosen) > 1:
            return False, "single_select_only"
        cleaned_text = str(free_text).strip() if free_text is not None and str(free_text).strip() else None
        if cleaned_text is not None and not pending.allow_free_text:
            return False, "free_text_not_allowed"
        if not chosen and cleaned_text is None:
            return False, "explicit_answer_required"

        sess_map.pop(str(request_id), None)
        if pending.future is not None and not pending.future.done():
            pending.future.set_result(
                {
                    "outcome": "answered",
                    "selected_option_ids": chosen,
                    "free_text": cleaned_text,
                }
            )
        return True, None

    def cancel_ask_user_for_session(self, session_id: str, *, attempt_id: str | None = None) -> int:
        sess_map = self._pending_ask_user.get(str(session_id))
        if not sess_map:
            return 0
        cancelled_count = 0
        for req_id, pending in list(sess_map.items()):
            if attempt_id is not None and pending.attempt_id and pending.attempt_id != attempt_id:
                continue
            sess_map.pop(req_id, None)
            if pending.future is not None and not pending.future.done():
                pending.future.set_result({"outcome": "cancelled", "selected_option_ids": [], "free_text": None})
            cancelled_count += 1
        return cancelled_count

    def list_pending_ask_user(self, session_id: str) -> list[dict[str, Any]]:
        sess_map = self._pending_ask_user.get(str(session_id))
        if not sess_map:
            return []
        return [p.to_wire_card() for p in sess_map.values()]

    # ------------------------------------------------------------------
    # Steer / Redirect / Dispatch Hold (A09-A10)
    # ------------------------------------------------------------------

    def record_directive(
        self,
        *,
        session_id: str,
        mode: str,
        content: str,
        attempt_id: str | None = None,
        generation: int = 0,
        command_id: str | None = None,
    ) -> SteerDirective:
        if mode not in {"steer", "redirect"}:
            raise ValueError("directive mode must be 'steer' or 'redirect'")
        cleaned = str(content or "").strip()
        if not cleaned:
            raise ValueError(f"{mode} requires non-empty content")
        cmd_id = command_id or f"dir_{uuid.uuid4().hex[:16]}"
        seen = self._directive_ids.setdefault(str(session_id), set())
        if cmd_id in seen:
            for existing in self._directives.get(str(session_id), []):
                if existing.command_id == cmd_id:
                    return existing
        directive = SteerDirective(
            command_id=cmd_id,
            session_id=str(session_id),
            attempt_id=attempt_id,
            generation=int(generation),
            mode=mode,
            content=cleaned,
        )
        seen.add(cmd_id)
        self._directives.setdefault(str(session_id), []).append(directive)
        return directive

    def pop_pending_steers(self, session_id: str, *, attempt_id: str | None = None) -> list[dict[str, Any]]:
        items = self._directives.get(str(session_id), [])
        drained: list[dict[str, Any]] = []
        for item in items:
            if item.consumed or item.mode != "steer":
                continue
            if attempt_id is not None and item.attempt_id and item.attempt_id != attempt_id:
                continue
            item.consumed = True
            drained.append(item.to_dict())
        return drained

    def list_directives(self, session_id: str) -> list[dict[str, Any]]:
        return [d.to_dict() for d in self._directives.get(str(session_id), [])]

    def set_dispatch_hold(self, session_id: str, *, held: bool, reason: str | None = None) -> dict[str, Any]:
        state = {
            "type": "dispatch_hold_changed",
            "session_id": str(session_id),
            "held": bool(held),
            "reason": str(reason).strip() if reason else None,
            "updated_at": time.time(),
        }
        if held:
            self._dispatch_holds[str(session_id)] = state
        else:
            self._dispatch_holds.pop(str(session_id), None)
        return state

    def is_dispatch_held(self, session_id: str) -> dict[str, Any] | None:
        state = self._dispatch_holds.get(str(session_id))
        return dict(state) if state is not None else None

    # ------------------------------------------------------------------
    # Lifecycle Hooks & Outbound Webhooks (A16)
    # ------------------------------------------------------------------

    def register_hook(
        self,
        session_id: str,
        *,
        phase: str,
        name: str,
        callback: Callable[[dict[str, Any]], Coroutine[Any, Any, HookEvaluationResult]],
    ) -> None:
        if phase not in {"pre_tool", "post_tool"}:
            raise ValueError("hook phase must be pre_tool or post_tool")
        self._hooks.setdefault(str(session_id), []).append((phase, name, callback))

    async def evaluate_hooks(
        self,
        session_id: str,
        *,
        phase: str,
        payload: dict[str, Any],
        timeout_sec: float = 5.0,
    ) -> HookEvaluationResult:
        for hook_phase, hook_name, callback in list(self._hooks.get(str(session_id), [])):
            if hook_phase != phase:
                continue
            res = await _run_bounded_callback(timeout_sec, callback, payload)
            if isinstance(res, asyncio.TimeoutError):
                return HookEvaluationResult(
                    allowed=False,
                    refusal_reason=f"Hook '{hook_name}' timed out after {timeout_sec}s",
                    hook_name=hook_name,
                    timed_out=True,
                )
            if isinstance(res, Exception):
                return HookEvaluationResult(
                    allowed=False,
                    refusal_reason=f"Hook '{hook_name}' failed: {res}",
                    hook_name=hook_name,
                )
            if not res.allowed:
                return HookEvaluationResult(
                    allowed=False,
                    refusal_reason=res.refusal_reason or f"Refused by hook '{hook_name}'",
                    hook_name=hook_name,
                )
        return HookEvaluationResult(allowed=True)

    @staticmethod
    async def dispatch_best_effort_webhook(
        url: str,
        payload: dict[str, Any],
        *,
        sender: Callable[[str, dict[str, Any]], Coroutine[Any, Any, int]] | None = None,
        timeout_sec: float = 5.0,
    ) -> WebhookDeliveryReport:
        """Send a bounded, ADR-026 SSRF-checked outbound webhook without falsifying run state."""
        policy_res = evaluate_platform_webhook_url_policy(url)
        if not policy_res.allowed:
            return WebhookDeliveryReport(
                url=url,
                delivered=False,
                blocked_by_ssrf=True,
                error=str(policy_res.reason or "blocked_by_egress_policy"),
            )

        async def send() -> int:
            if sender is not None:
                return int(await sender(url, payload))
            from tldw_Server_API.app.core.http_client import afetch

            resp = await afetch(
                method="POST",
                url=url,
                json=payload,
                timeout=timeout_sec,
                allow_redirects=False,
            )
            return int(getattr(resp, "status_code", 200))

        code = await _run_bounded_callback(timeout_sec, send)
        if isinstance(code, Exception):
            logger.warning("Best-effort ACP outbound webhook failed (run state preserved): {}", type(code).__name__)
            return WebhookDeliveryReport(url=url, delivered=False, error=str(code))
        delivered = 200 <= code < 300
        return WebhookDeliveryReport(
            url=url,
            delivered=delivered,
            status_code=code,
            error=None if delivered else f"HTTP {code}",
        )

    def clear_session(self, session_id: str) -> None:
        sid = str(session_id)
        self._plans.pop(sid, None)
        self.cancel_ask_user_for_session(sid)
        self._pending_ask_user.pop(sid, None)
        self._directives.pop(sid, None)
        self._directive_ids.pop(sid, None)
        self._dispatch_holds.pop(sid, None)
        self._hooks.pop(sid, None)


def resolve_agent_child_chat_route(
    *,
    requested_provider: str | None,
    requested_model: str | None,
    requested_preset_id: str | None = None,
    available_providers: dict[str, list[str]] | None = None,
    presets: dict[str, dict[str, Any]] | None = None,
    default_provider: str | None = None,
    default_model: str | None = None,
) -> dict[str, Any]:
    """Validate and freeze provider/model/preset BEFORE creating an agent child chat (09-23 P1 delta).

    Raises AgentChildRouteError without creating any child if requested route or preset is invalid/disabled.
    Child chats NEVER inherit parent agent remembered tool approval grants.
    """
    preset_params: dict[str, Any] = {}
    resolved_provider = (requested_provider or "").strip() or None
    resolved_model = (requested_model or "").strip() or None

    if requested_preset_id:
        preset = (presets or {}).get(requested_preset_id)
        if preset is None:
            raise AgentChildRouteError("preset_not_found", f"Preset '{requested_preset_id}' does not exist")
        if preset.get("enabled") is False:
            raise AgentChildRouteError("preset_disabled", f"Preset '{requested_preset_id}' is disabled")
        resolved_provider = resolved_provider or (str(preset.get("provider") or "").strip() or None)
        resolved_model = resolved_model or (str(preset.get("model") or "").strip() or None)
        if isinstance(preset.get("parameters"), dict):
            preset_params = dict(preset["parameters"])

    resolved_provider = resolved_provider or (str(default_provider or "").strip() or None)
    resolved_model = resolved_model or (str(default_model or "").strip() or None)
    if not resolved_provider or not resolved_model:
        raise AgentChildRouteError(
            "route_unresolved",
            "Child chat requires a resolvable provider and model before creation",
        )

    if available_providers is not None:
        models_for_provider = available_providers.get(resolved_provider)
        if models_for_provider is None:
            raise AgentChildRouteError(
                "provider_unavailable",
                f"Provider '{resolved_provider}' is not configured or available",
            )
        if models_for_provider and resolved_model not in models_for_provider:
            raise AgentChildRouteError(
                "model_unavailable",
                f"Model '{resolved_model}' is not available under provider '{resolved_provider}'",
            )

    return {
        "provider": resolved_provider,
        "model": resolved_model,
        "preset_id": requested_preset_id,
        "parameters": preset_params,
        "consent_scope": "child_isolated",
        "inherits_parent_grants": False,
    }


def aggregate_session_usage(
    *,
    parent_usage: dict[str, Any] | None,
    child_usages: list[dict[str, Any]] | None = None,
    model_pricing: dict[str, tuple[float, float]] | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Compute cache-aware parent + child usage; unknown model prices MUST return None (never 0.0)."""
    p = parent_usage or {}
    input_tokens = int(p.get("input_tokens") or p.get("prompt_tokens") or 0)
    output_tokens = int(p.get("output_tokens") or p.get("completion_tokens") or 0)
    cache_read_tokens = int(p.get("cache_read_tokens") or 0)
    cache_write_tokens = int(p.get("cache_write_tokens") or 0)

    child_input = 0
    child_output = 0
    child_cache_read = 0
    for cu in child_usages or []:
        if not isinstance(cu, dict):
            continue
        child_input += int(cu.get("input_tokens") or cu.get("prompt_tokens") or 0)
        child_output += int(cu.get("output_tokens") or cu.get("completion_tokens") or 0)
        child_cache_read += int(cu.get("cache_read_tokens") or 0)

    child_tokens = child_input + child_output
    total_tokens = input_tokens + output_tokens + child_tokens

    estimated_cost_usd: float | None = None
    if model_name and model_pricing and model_name in model_pricing:
        in_per_1k, out_per_1k = model_pricing[model_name]
        billable_input = max(0, (input_tokens + child_input) - (cache_read_tokens + child_cache_read))
        cached_discount_input = (cache_read_tokens + child_cache_read) * 0.25
        estimated_cost_usd = round(
            ((billable_input + cached_discount_input) / 1000.0) * in_per_1k
            + ((output_tokens + child_output) / 1000.0) * out_per_1k,
            6,
        )

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_write_tokens": cache_write_tokens,
        "child_tokens": child_tokens,
        "total_tokens": total_tokens,
        "estimated_cost_usd": estimated_cost_usd,
    }


_CONTROL_HUB = ACPInteractiveControlHub()


def get_acp_interactive_control_hub() -> ACPInteractiveControlHub:
    return _CONTROL_HUB
