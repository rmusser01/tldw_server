"""One bounded, allowlisted provider call for standalone HTML generation."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections.abc import Callable, Mapping
from contextlib import aclosing
from dataclasses import dataclass, replace
from typing import Any, NoReturn

import httpx
from anyio import current_time, fail_after

from tldw_Server_API.app.core.Chat.bounded_daemon import (
    SYNC_ADAPTER_CALL_POOL,
    await_bounded_sync_call,
)
from tldw_Server_API.app.core.exceptions import EgressPolicyError, NetworkError
from tldw_Server_API.app.core.http_client import RetryPolicy, astream_bytes, create_async_client
from tldw_Server_API.app.core.LLM_Calls import provider_model_inventory
from tldw_Server_API.app.core.LLM_Calls.anthropic_model_ids import canonical_anthropic_model_id
from tldw_Server_API.app.core.LLM_Calls.capability_registry import ProviderCallPolicy
from tldw_Server_API.app.core.LLM_Calls.provider_readiness import ModelDiscoveryResult
from tldw_Server_API.app.core.Moderation.gateway_hooks import (
    moderate_anthropic_request_async,
    moderate_input_messages_for_surface_async,
    moderate_output_text_for_surface_async,
)
from tldw_Server_API.app.core.Security.egress import ConfiguredEndpointScope
from tldw_Server_API.app.core.Slides.standalone_html_config import (
    CLOSED_ADAPTER_CATALOG,
    MAX_DOCUMENT_BYTES,
    MAX_OUTPUT_TOKENS,
    MAX_PROVIDER_RESPONSE_BYTES,
    PROMPT_MAX_BYTES,
    ResolvedExecutionTarget,
    SlidesStandaloneHtmlConfig,
)
from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_user_id

_PROVIDER_JSON_MAX_DEPTH = 64
_PROVIDER_JSON_MAX_TOKENS = 200_000
_PROVIDER_JSON_MAX_CONTAINERS = 25_000
_PROVIDER_JSON_MAX_MEMBERS_AND_ITEMS = 100_000
_PROVIDER_JSON_MAX_STRING_BYTES = 7 * 1024 * 1024
_MAX_PROVIDER_CREDENTIAL_BYTES = 4_096
_ANTHROPIC_VERSION = "2023-06-01"
_TRANSIENT_EGRESS_REASONS = frozenset({"dns_unresolved", "dns_changed"})
_FENCE = re.compile(
    r"\A```(?P<label>[A-Za-z]*)[ \t]*\r?\n(?P<body>[\s\S]*?)\r?\n```[ \t]*\Z",
    re.IGNORECASE,
)
_CATALOG_BY_ID = {adapter.adapter_id: adapter for adapter in CLOSED_ADAPTER_CATALOG}


class StandaloneHtmlProviderError(RuntimeError):
    """Bounded provider failure that never includes source, response, or secrets."""

    __slots__ = ("code", "status_code")

    def __init__(self, code: str, *, status_code: int | None = None) -> None:
        self.code = code
        self.status_code = status_code
        super().__init__(code)


def _fail(code: str, *, status_code: int | None = None) -> NoReturn:
    raise StandaloneHtmlProviderError(code, status_code=status_code) from None


@dataclass(slots=True)
class _JsonFrame:
    kind: str
    expects_item: bool = True


class _ProviderJsonPreflight:
    """Incrementally enforce allocation budgets before JSON materialization."""

    __slots__ = (
        "_containers",
        "_escaped",
        "_frames",
        "_in_primitive",
        "_in_string",
        "_members_and_items",
        "_root_value_seen",
        "_string_bytes",
        "_tokens",
    )

    def __init__(self) -> None:
        self._containers = 0
        self._escaped = False
        self._frames: list[_JsonFrame] = []
        self._in_primitive = False
        self._in_string = False
        self._members_and_items = 0
        self._root_value_seen = False
        self._string_bytes = 0
        self._tokens = 0

    def _token(self) -> None:
        self._tokens += 1
        if self._tokens > _PROVIDER_JSON_MAX_TOKENS:
            _fail("standalone_html_provider_response_invalid")

    def _member_or_item(self) -> None:
        self._members_and_items += 1
        if self._members_and_items > _PROVIDER_JSON_MAX_MEMBERS_AND_ITEMS:
            _fail("standalone_html_provider_response_invalid")

    def _start_value(self) -> None:
        if self._frames and self._frames[-1].kind == "array":
            frame = self._frames[-1]
            if frame.expects_item:
                self._member_or_item()
                frame.expects_item = False
        elif not self._frames:
            self._root_value_seen = True

    def _open_container(self, kind: str) -> None:
        self._start_value()
        self._token()
        self._containers += 1
        if self._containers > _PROVIDER_JSON_MAX_CONTAINERS:
            _fail("standalone_html_provider_response_invalid")
        self._frames.append(_JsonFrame(kind))
        if len(self._frames) > _PROVIDER_JSON_MAX_DEPTH:
            _fail("standalone_html_provider_response_invalid")

    def feed(self, chunk: bytes) -> None:
        index = 0
        while index < len(chunk):
            byte = chunk[index]
            if self._in_string:
                if self._escaped:
                    self._escaped = False
                    self._string_bytes += 1
                elif byte == 0x5C:  # backslash
                    self._escaped = True
                    self._string_bytes += 1
                elif byte == 0x22:  # quote
                    self._in_string = False
                else:
                    self._string_bytes += 1
                if self._string_bytes > _PROVIDER_JSON_MAX_STRING_BYTES:
                    _fail("standalone_html_provider_response_invalid")
                index += 1
                continue

            if self._in_primitive:
                if byte not in b' \t\r\n{}[],:"':
                    index += 1
                    continue
                self._in_primitive = False
                continue

            if byte in b" \t\r\n":
                index += 1
                continue
            if byte == 0x22:  # quote
                self._start_value()
                self._token()
                self._in_string = True
                self._string_bytes = 0
                index += 1
                continue
            if byte == 0x7B:  # {
                self._open_container("object")
                index += 1
                continue
            if byte == 0x5B:  # [
                self._open_container("array")
                index += 1
                continue
            if byte in (0x7D, 0x5D):  # } or ]
                self._token()
                expected = "object" if byte == 0x7D else "array"
                if not self._frames or self._frames[-1].kind != expected:
                    _fail("standalone_html_provider_response_invalid")
                self._frames.pop()
                index += 1
                continue
            if byte == 0x3A:  # colon
                self._token()
                self._member_or_item()
                index += 1
                continue
            if byte == 0x2C:  # comma
                self._token()
                if self._frames and self._frames[-1].kind == "array":
                    self._frames[-1].expects_item = True
                index += 1
                continue

            self._start_value()
            self._token()
            self._in_primitive = True
            index += 1

    def finish(self) -> None:
        if self._in_string or self._escaped or self._frames or not self._root_value_seen:
            _fail("standalone_html_provider_response_invalid")


def _contains_lone_surrogate(value: str) -> bool:
    return any(0xD800 <= ord(character) <= 0xDFFF for character in value)


def _valid_text(value: object, *, nonblank: bool = False) -> bool:
    if not isinstance(value, str) or _contains_lone_surrogate(value) or "\x00" in value:
        return False
    return not nonblank or bool(value.strip())


def _valid_provider_credential(value: object) -> bool:
    return (
        isinstance(value, str)
        and 1 <= len(value) <= _MAX_PROVIDER_CREDENTIAL_BYTES
        and all(0x21 <= ord(character) <= 0x7E for character in value)
    )


def _strict_json_loads(raw: bytes) -> object:
    def reject_constant(_value: str) -> None:
        _fail("standalone_html_provider_response_invalid")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                _fail("standalone_html_provider_response_invalid")
            result[key] = value
        return result

    decoded: object = None
    decode_failed = False
    try:
        text = raw.decode("utf-8", errors="strict")
        decoded = json.loads(
            text,
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
        )
    except StandaloneHtmlProviderError:
        raise
    except (RecursionError, TypeError, UnicodeDecodeError, ValueError, json.JSONDecodeError):
        decode_failed = True
    if decode_failed:
        _fail("standalone_html_provider_response_invalid")

    pending = [decoded]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            if _contains_lone_surrogate(value):
                _fail("standalone_html_provider_response_invalid")
        elif isinstance(value, float):
            if not math.isfinite(value):
                _fail("standalone_html_provider_response_invalid")
        elif isinstance(value, dict):
            pending.extend(value.keys())
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return decoded


def _raw_header_values(headers: Mapping[str, str], name: bytes) -> list[bytes]:
    # http_client joins repeated fields with ", ", so a duplicate carries a comma and fails below.
    value = headers.get(name.decode("ascii"))
    return [] if value is None else [value.encode("latin-1", "replace")]


def _validate_content_encoding(headers: Mapping[str, str]) -> None:
    values = _raw_header_values(headers, b"content-encoding")
    if not values:
        return
    if len(values) != 1 or b"," in values[0]:
        _fail("standalone_html_provider_response_invalid")
    encoding: str | None = None
    try:
        encoding = values[0].decode("ascii").strip().casefold()
    except UnicodeDecodeError:
        pass
    if encoding != "identity":
        _fail("standalone_html_provider_response_invalid")


def _declared_content_length(headers: Mapping[str, str]) -> int | None:
    values = _raw_header_values(headers, b"content-length")
    if not values:
        return None
    if len(values) != 1 or b"," in values[0]:
        _fail("standalone_html_provider_response_invalid")
    raw = values[0]
    if not raw or not raw.isdigit():
        _fail("standalone_html_provider_response_invalid")
    if _raw_header_values(headers, b"transfer-encoding"):
        _fail("standalone_html_provider_response_invalid")
    significant = raw.lstrip(b"0") or b"0"
    maximum = str(MAX_PROVIDER_RESPONSE_BYTES).encode("ascii")
    if len(significant) > len(maximum) or (len(significant) == len(maximum) and significant > maximum):
        return MAX_PROVIDER_RESPONSE_BYTES + 1
    return int(significant)


def _verify_current_target(
    stored_target: ResolvedExecutionTarget,
    current: object,
) -> SlidesStandaloneHtmlConfig:
    if not isinstance(current, SlidesStandaloneHtmlConfig):
        _fail("standalone_html_endpoint_not_allowed")
    if not current.feature_enabled or not current.egress_enabled:
        _fail("standalone_html_egress_disabled")
    adapter = _CATALOG_BY_ID.get(stored_target.adapter_id)
    if (
        adapter is None
        or adapter.provider != stored_target.provider
        or adapter.endpoint_identity != stored_target.endpoint_identity
    ):
        _fail("standalone_html_endpoint_not_allowed")
    if stored_target in current.allowed_targets:
        return current
    if any(
        candidate.provider == stored_target.provider
        and candidate.adapter_id == stored_target.adapter_id
        and candidate.endpoint_identity == stored_target.endpoint_identity
        for candidate in current.allowed_targets
    ):
        _fail("standalone_html_model_not_allowed")
    _fail("standalone_html_endpoint_not_allowed")


def _verify_admin_override(stored_target: ResolvedExecutionTarget) -> None:
    """Refuse a provider or model the admin provider override disables, on any key (TASK-15581).

    This call is not an adapter call, so the provider base class never sees it. A refusal is terminal; an
    override store that cannot be read is retried, as a provider outage is.
    """
    # Imported here: the override module imports the adapter registry, which this module's importers load.
    from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import enforce_provider_override

    try:
        enforce_provider_override(stored_target.provider, stored_target.model)
    except ByokResolutionError as exc:
        policy_code = getattr(exc, "policy_code", None)
        _fail(f"standalone_html_{policy_code}" if policy_code else "standalone_html_provider_unavailable")


def _load_current_config(
    loader: Callable[[], SlidesStandaloneHtmlConfig],
) -> SlidesStandaloneHtmlConfig:
    current: object = None
    loader_failed = False
    try:
        current = loader()
    except Exception:  # noqa: BLE001 - redact every loader failure at this boundary.
        loader_failed = True
    if loader_failed or not isinstance(current, SlidesStandaloneHtmlConfig):
        _fail("standalone_html_endpoint_not_allowed")
    return current


def _validated_runtime_limits(config: SlidesStandaloneHtmlConfig) -> tuple[int, int]:
    response_limit = config.output_limits.max_provider_response_bytes
    document_limit = config.output_limits.max_document_bytes
    if type(response_limit) is not int or response_limit <= 0 or type(document_limit) is not int or document_limit <= 0:
        _fail("standalone_html_provider_request_invalid")

    limits = config.provider_limits
    if (
        not isinstance(limits.max_output_tokens, int)
        or isinstance(limits.max_output_tokens, bool)
        or not 1 <= limits.max_output_tokens <= MAX_OUTPUT_TOKENS
        or not all(
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0
            for value in (
                limits.connect_timeout_seconds,
                limits.read_timeout_seconds,
                limits.overall_timeout_seconds,
            )
        )
    ):
        _fail("standalone_html_provider_request_invalid")
    return (
        min(response_limit, MAX_PROVIDER_RESPONSE_BYTES),
        min(document_limit, MAX_DOCUMENT_BYTES),
    )


def _provider_timeout(config: SlidesStandaloneHtmlConfig) -> httpx.Timeout:
    limits = config.provider_limits
    return httpx.Timeout(
        connect=limits.connect_timeout_seconds,
        read=limits.read_timeout_seconds,
        write=limits.connect_timeout_seconds,
        pool=limits.connect_timeout_seconds,
    )


def _build_request(
    target: ResolvedExecutionTarget,
    *,
    system_prompt: str,
    user_content: str,
    provider_api_key: str | None,
    max_output_tokens: int,
) -> tuple[dict[str, str], dict[str, Any]]:
    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "identity",
        "Content-Type": "application/json",
    }
    if target.provider == "anthropic":
        if not _valid_provider_credential(provider_api_key):
            _fail("standalone_html_provider_credentials_unavailable")
        headers["x-api-key"] = provider_api_key
        headers["anthropic-version"] = _ANTHROPIC_VERSION
        return headers, {
            "model": canonical_anthropic_model_id(target.model),
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_content}],
            "max_tokens": max_output_tokens,
            "stream": False,
        }
    if target.provider == "openai":
        if not _valid_provider_credential(provider_api_key):
            _fail("standalone_html_provider_credentials_unavailable")
        headers["Authorization"] = f"Bearer {provider_api_key}"
    elif target.provider not in {"llama.cpp", "ollama"}:
        _fail("standalone_html_endpoint_not_allowed")

    token_field = (
        "max_completion_tokens"
        if target.provider == "openai" and target.model.casefold().startswith("gpt-5")
        else "max_tokens"
    )
    return headers, {
        "model": target.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        token_field: max_output_tokens,
        "stream": False,
    }


_SURFACE = "slides.standalone_html"


async def _moderate_request(target: ResolvedExecutionTarget, payload: dict[str, Any]) -> dict[str, Any]:
    """The payload to post: the same dict when nothing changes; a refusal is ``llm_policy_refused`` (R7).

    This call has no gateway, so it moderates the user text itself: the source and options in ``user_content``.
    The application-owned system prompt is not moderated, as for every surface.
    """
    user_id = current_llm_user_id()
    try:
        if target.provider == "anthropic":
            return await moderate_anthropic_request_async(payload, surface=_SURFACE, user_id=user_id)
        messages = await moderate_input_messages_for_surface_async(
            payload["messages"], surface=_SURFACE, user_id=user_id,
        )
    except Exception:  # noqa: BLE001 - a refusal, or a policy that could not be resolved: fail closed, terminal
        _fail("llm_policy_refused")
    return payload if messages is payload["messages"] else {**payload, "messages": messages}


async def _moderate_text(text: str) -> str:
    """The generated document text: redacted, or a refusal. Unchanged and unevaluated when moderation is off."""
    try:
        moderated, action = await moderate_output_text_for_surface_async(
            text, surface=_SURFACE, user_id=current_llm_user_id(),
        )
    except Exception:  # noqa: BLE001 - the policy could not be resolved: fail closed, terminal, not a retried worker error
        _fail("llm_policy_refused")
    if action == "block":
        _fail("llm_policy_refused")
    return moderated


def _extract_text(decoded: object, target: ResolvedExecutionTarget) -> str:
    if not isinstance(decoded, dict):
        _fail("standalone_html_provider_response_invalid")
    if target.provider == "anthropic":
        content = decoded.get("content")
        if not isinstance(content, list) or len(content) != 1:
            _fail("standalone_html_provider_response_invalid")
        block = content[0]
        if (
            not isinstance(block, dict)
            or set(block) != {"type", "text"}
            or block.get("type") != "text"
            or not isinstance(block.get("text"), str)
        ):
            _fail("standalone_html_provider_response_invalid")
        return block["text"]

    choices = decoded.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        _fail("standalone_html_provider_response_invalid")
    choice = choices[0]
    if not isinstance(choice, dict):
        _fail("standalone_html_provider_response_invalid")
    message = choice.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        _fail("standalone_html_provider_response_invalid")
    return message["content"]


def _document_bytes(text: str, *, max_document_bytes: int) -> bytes:
    if _contains_lone_surrogate(text):
        _fail("standalone_html_provider_response_invalid")
    candidate = text.strip()
    if "```" in candidate:
        match = _FENCE.fullmatch(candidate)
        if match is None or match.group("label").casefold() not in {"", "html"}:
            _fail("standalone_html_provider_response_invalid")
        candidate = match.group("body").strip()
        if "```" in candidate:
            _fail("standalone_html_provider_response_invalid")
    lowered = candidate.casefold()
    if not lowered.startswith("<!doctype html>") or not lowered.endswith("</html>"):
        _fail("standalone_html_provider_response_invalid")
    document = candidate.encode("utf-8", errors="strict")
    if len(document) > max_document_bytes:
        _fail("standalone_html_provider_response_too_large")
    return document


async def _verify_model_inventory(
    target: ResolvedExecutionTarget,
    provider_api_key: str | None,
    *,
    deadline: float,
) -> None:
    remaining = deadline - current_time()
    if remaining <= 0:
        _fail("standalone_html_provider_timeout")
    # The closed manifest was checked before this call; do not resolve a
    # different endpoint or credential from global provider configuration.
    suffix = "/messages" if target.provider == "anthropic" else "/chat/completions"
    base_url = target.endpoint_identity.removesuffix(suffix)
    policy = ProviderCallPolicy(
        max_transport_attempts=1,
        maximum_timeout_seconds=remaining,
        required_endpoint_scope=ConfiguredEndpointScope.from_url(target.endpoint_identity),
        privacy_safe_errors=True,
    )

    budget = remaining

    def discover_and_validate() -> ModelDiscoveryResult:
        """Share the worker's remaining deadline across catalog and alias lookup."""
        started = time.monotonic()
        discovered = provider_model_inventory.discover_provider_models(
            target.provider, provider_api_key, base_url=base_url, call_policy=policy,
        )
        left = budget - (time.monotonic() - started)
        if left <= 0:
            return ModelDiscoveryResult("unreachable")
        return provider_model_inventory.resolve_provider_model_selection(
            target.provider, provider_api_key, target.model,
            base_url=base_url, inventory=discovered,
            call_policy=replace(policy, maximum_timeout_seconds=left),
        )

    failed = False
    try:
        result = await await_bounded_sync_call(
            discover_and_validate,
            pool=SYNC_ADAPTER_CALL_POOL,
            exhaustion_message="Standalone HTML model discovery capacity unavailable.",
        )
    except Exception:  # noqa: BLE001 - redact every inventory/worker failure at this boundary.
        failed = True
    if current_time() >= deadline:
        _fail("standalone_html_provider_timeout")
    if not failed and result.status == "not_found":
        _fail("standalone_html_model_not_allowed")
    if failed or result.status != "ready":
        _fail("standalone_html_provider_unavailable")
    if target.model not in result.models:
        _fail("standalone_html_model_not_allowed")


async def _request_once(
    *,
    target: ResolvedExecutionTarget,
    system_prompt: str,
    user_content: str,
    provider_api_key: str | None,
    initial_config: SlidesStandaloneHtmlConfig,
    current_config_loader: Callable[[], SlidesStandaloneHtmlConfig],
) -> bytes:
    async with create_async_client(
        timeout=_provider_timeout(initial_config),
        trust_env=False,
        http2=False,
    ) as client:
        async def final_recheck(_request: httpx.Request) -> None:
            # httpx runs request hooks inside send(), after astream_bytes' egress awaits and with no await
            # before the transport, so the kill switches are read immediately before the provider call.
            _verify_current_target(target, _load_current_config(current_config_loader))

        client.event_hooks["request"] = [*client.event_hooks.get("request", []), final_recheck]
        current = _load_current_config(current_config_loader)
        response_limit, document_limit = _validated_runtime_limits(current)
        limits = current.provider_limits
        attempt_started = current_time()
        provider_finished = False
        try:
            with fail_after(limits.overall_timeout_seconds) as deadline_scope:
                headers, payload = _build_request(
                    target,
                    system_prompt=system_prompt,
                    user_content=user_content,
                    provider_api_key=provider_api_key,
                    max_output_tokens=limits.max_output_tokens,
                )
                current = _verify_current_target(target, current)
                if target.provider in {"openai", "anthropic"}:
                    await _verify_model_inventory(
                        target,
                        provider_api_key,
                        deadline=deadline_scope.deadline,
                    )
                    # Discovery yields: reload permissions and limits, then keep
                    # the fresh authorization check adjacent to the POST.
                    current = _load_current_config(current_config_loader)
                    response_limit, document_limit = _validated_runtime_limits(current)
                    limits = current.provider_limits
                    deadline_scope.deadline = min(
                        deadline_scope.deadline,
                        attempt_started + limits.overall_timeout_seconds,
                    )
                    if current_time() >= deadline_scope.deadline:
                        _fail("standalone_html_provider_timeout")
                    headers, payload = _build_request(
                        target,
                        system_prompt=system_prompt,
                        user_content=user_content,
                        provider_api_key=provider_api_key,
                        max_output_tokens=limits.max_output_tokens,
                    )
                payload = await _moderate_request(target, payload)
                request_timeout = _provider_timeout(current)
                current = _verify_current_target(target, current)
                text = await _consume_response(
                    client,
                    target=target,
                    headers=headers,
                    payload=payload,
                    timeout=request_timeout,
                    response_limit=response_limit,
                )
                provider_finished = True
                return _document_bytes(await _moderate_text(text), max_document_bytes=document_limit)
        except TimeoutError:
            if provider_finished:
                # The provider already answered; do not retry a paid call after a local moderation deadline.
                _fail("llm_policy_refused")
            raise


def _configured_scope(target: ResolvedExecutionTarget) -> ConfiguredEndpointScope | None:
    """Scope the private-network exception to the code-owned loopback catalog entry.

    The official HTTPS adapters keep the default policy (public addresses only).
    """
    adapter = _CATALOG_BY_ID[target.adapter_id]
    if adapter.verified_https:
        return None
    return ConfiguredEndpointScope.from_url(adapter.endpoint_identity)


async def _consume_response(
    client: httpx.AsyncClient,
    *,
    target: ResolvedExecutionTarget,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: httpx.Timeout,
    response_limit: int,
) -> str:
    seen: dict[str, Any] = {}

    def on_response(status_code: int, response_headers: Mapping[str, str]) -> None:
        _validate_content_encoding(response_headers)
        declared = _declared_content_length(response_headers)
        if declared is not None and declared > response_limit:
            _fail("standalone_html_provider_response_too_large")
        seen["status"] = status_code
        seen["declared"] = declared

    body = bytearray()
    preflight = _ProviderJsonPreflight()
    received = 0
    # Egress (DNS/IP checks, pinning) runs inside astream_bytes, one attempt, no redirects followed.
    async with aclosing(
        astream_bytes(
            method="POST",
            url=target.endpoint_identity,
            client=client,
            headers=headers,
            json=payload,
            timeout=timeout,
            retry=RetryPolicy(attempts=1),
            sensitive_observability=True,
            on_response=on_response,
            raise_for_status=False,
            configured_endpoint=_configured_scope(target),
        )
    ) as chunks:
        async for chunk in chunks:
            received += len(chunk)
            if received > response_limit:
                _fail("standalone_html_provider_response_too_large")
            if 200 <= seen["status"] < 300:
                preflight.feed(chunk)
                body.extend(chunk)

    status = seen["status"]
    declared_length = seen["declared"]
    if declared_length is not None and received != declared_length:
        _fail("standalone_html_provider_response_invalid")
    if not 200 <= status < 300:
        _fail("standalone_html_provider_http_error", status_code=status)
    preflight.finish()
    decoded = _strict_json_loads(bytes(body))
    return _extract_text(decoded, target)


async def generate_standalone_html(
    *,
    stored_target: ResolvedExecutionTarget,
    system_prompt: str,
    user_content: str,
    provider_api_key: str | None,
    current_config_loader: Callable[[], SlidesStandaloneHtmlConfig],
) -> bytes:
    """Make exactly one isolated completion call and return bounded HTML bytes."""

    if not isinstance(stored_target, ResolvedExecutionTarget):
        _fail("standalone_html_endpoint_not_allowed")
    if (
        not _valid_text(system_prompt, nonblank=True)
        or len(system_prompt.encode("utf-8")) > PROMPT_MAX_BYTES
        or not _valid_text(user_content, nonblank=True)
        or not callable(current_config_loader)
    ):
        _fail("standalone_html_provider_request_invalid")
    current = _load_current_config(current_config_loader)
    current = _verify_current_target(stored_target, current)
    _verify_admin_override(stored_target)
    _validated_runtime_limits(current)

    try:
        return await _request_once(
            target=stored_target,
            system_prompt=system_prompt,
            user_content=user_content,
            provider_api_key=provider_api_key,
            initial_config=current,
            current_config_loader=current_config_loader,
        )
    except asyncio.CancelledError:
        raise
    except StandaloneHtmlProviderError as exc:
        # on_response runs inside http_client's status handler; drop that frame's exception.
        exc.__context__ = None
        raise
    except EgressPolicyError as exc:
        # A resolver blip is retryable; only a policy refusal is terminal.
        failure_code = (
            "standalone_html_provider_unavailable"
            if exc.reason_code in _TRANSIENT_EGRESS_REASONS
            else "standalone_html_endpoint_not_allowed"
        )
    except NetworkError as exc:
        # http_client reports httpx timeouts as ConnectTimeout/ReadTimeout/... or StreamTimeout:<phase>.
        timed_out = exc.classification == "timeout" or "Timeout" in str(exc)
        failure_code = "standalone_html_provider_timeout" if timed_out else "standalone_html_provider_unavailable"
    except (TimeoutError, httpx.TimeoutException):
        failure_code = "standalone_html_provider_timeout"
    except (httpx.HTTPError, OSError):
        failure_code = "standalone_html_provider_unavailable"
    _fail(failure_code)


__all__ = ["StandaloneHtmlProviderError", "generate_standalone_html"]
