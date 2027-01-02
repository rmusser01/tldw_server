# Summarization_General_Lib.py
#########################################
# General Summarization Library
# This library is used to perform summarization.
#
####
####################
# Function List
#
# 1. extract_text_from_segments(segments: List[Dict]) -> str
# 2. recursive_summarize_chunks(chunks: List[str], summarize_func: Callable[[str], str]) -> str
# 3. analyze(...)
#
#
####################
# Import necessary libraries
import copy
import inspect
import json
import math
import re
import threading
from collections.abc import Generator
from typing import Any, Callable, Optional, Union

#
# Import Local
from tldw_Server_API.app.core.Chunking import improved_chunking_process
from tldw_Server_API.app.core.config import load_and_log_configs
from tldw_Server_API.app.core.Context_Integrity.prompt_loader import load_prompt
from tldw_Server_API.app.core.custom_openai_providers import (
    custom_openai_provider_name,
    custom_openai_provider_number,
)
from tldw_Server_API.app.core.exceptions import (
    ChatAPIError,
    ChatAuthenticationError,
    ChatBadRequestError,
    ChatConfigurationError,
    ChatRateLimitError,
    EgressPolicyError,
    LLMPolicyRefusal,
    NetworkError,
)
from tldw_Server_API.app.core.LLM_Calls.adapter_registry import get_registry
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import (
    bind_provider_call_credentials,
    ensure_app_config,
    normalize_provider,
    resolve_provider_api_key_from_config,
    resolve_provider_model,
    resolve_provider_section,
)
from tldw_Server_API.app.core.LLM_Calls.provider_metadata import provider_requires_api_key
from tldw_Server_API.app.core.LLM_Calls.provider_results import (
    OUTPUT_REFUSAL_TEXT,
    _extract_text_from_upstream_sse,
    content_filter_refusal,
    extract_response_content,
    provider_result_contains_error,
    raise_if_content_filtered,
    sse_line_is_content_filtered,
)
from tldw_Server_API.app.core.LLM_Calls.sse import ProviderStreamDecoder
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
    ProviderCallCredentials,
)
from tldw_Server_API.app.core.Usage.llm_call_context import (
    USER_KEY_SOURCE,
    call_credential_source,
    current_llm_user_id,
    scoped_provider_credentials,
)
from tldw_Server_API.app.core.Utils.Utils import logging

#
#######################################################################################################################
# Function Definitions
#

loaded_config_data = load_and_log_configs()

_ADAPTER_PROVIDER_ALIASES = {
    "custom_openai_api": "custom-openai-api",
    "custom_openai_api_2": "custom-openai-api-2",
    "custom-openai-api": "custom-openai-api",
    "custom-openai-api-2": "custom-openai-api-2",
}

_SUMMARIZATION_PROMPT_KEY = "Summarization System Prompt"
_DEFAULT_SYSTEM_PROMPT = (
    "You are a bulleted notes specialist. ```When creating comprehensive bulleted notes, "
    "you should follow these guidelines: Use multiple headings based on the referenced topics, "
    "not categories like quotes or terms. Headings should be surrounded by bold formatting and not be "
    "listed as bullet points themselves. Leave no space between headings and their corresponding list items "
    "underneath. Important terms within the content should be emphasized by setting them in bold font. "
    "Any text that ends with a colon should also be bolded. Before submitting your response, review the "
    "instructions, and make any corrections necessary to adhered to the specified format. Do not reference "
    "these instructions within the notes.``` \nBased on the content between backticks create comprehensive "
    "bulleted notes.\n"
    "**Bulleted Note Creation Guidelines**\n\n"
    "**Headings**:\n"
    "- Based on referenced topics, not categories like quotes or terms\n"
    "- Surrounded by **bold** formatting\n"
    "- Not listed as bullet points\n"
    "- No space between headings and list items underneath\n\n"
    "**Emphasis**:\n"
    "- **Important terms** set in bold font\n"
    "- **Text ending in a colon**: also bolded\n\n"
    "**Review**:\n"
    "- Ensure adherence to specified format\n"
    "- Do not reference these instructions in your response."
)
_SUMMARIZATION_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AssertionError,
    AttributeError,
    ConnectionError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeError,
    ValueError,
    json.JSONDecodeError,
)
# Not ChatAPIErrors, and some adapters let them through untouched: an endpoint the egress policy
# blocks, and a transport failure such as a local server that is down (it falls through to
# provider_failure). They are caught only to type them for raise_on_error callers; the other
# callers still get the exception itself.
_SUMMARY_PASSTHROUGH_EXCEPTIONS = (EgressPolicyError, NetworkError, LLMPolicyRefusal)
_TRANSIENT_EGRESS_REASONS = frozenset({"dns_unresolved", "dns_changed", "tls_pin_error"})
_SUMMARY_ADAPTER_EXCEPTIONS = (ChatAPIError, *_SUMMARY_PASSTHROUGH_EXCEPTIONS) + _SUMMARIZATION_NONCRITICAL_EXCEPTIONS

DEFAULT_SUMMARY_SURFACE = "media.summarization"

_SUMMARY_ERROR_CODES = frozenset(
    {
        "invalid_provider",
        "adapter_unavailable",
        "missing_model",
        "missing_credentials",
        "authentication",
        "configuration",
        "rate_limit",
        "provider_quota_exhausted",
        "request_rejected",
        "provider_failure",
    }
)


class SummaryProviderError(Exception):
    """Sanitized provider failure raised to runtime-bound summarization callers."""

    def __init__(self, *, code: str, provider: str) -> None:
        self.code = code if code in _SUMMARY_ERROR_CODES else "provider_failure"
        normalized = "".join(char for char in str(provider or "").lower() if char.isalnum() or char in ".-_")[:64]
        self.provider = normalized or "unknown"
        super().__init__(f"Summary provider error: {self.code} ({self.provider})")


def _native_http_disabled(adapter: Any) -> bool:
    """Whether the adapter's LLM_ADAPTERS_NATIVE_HTTP_<PROVIDER> switch is off.

    An adapter with the switch off raises a bare RuntimeError on every call, before any request.
    """
    # ponytail: reads the adapter's own switch instead of retyping its 12 raise sites; a typed
    # error there is the upgrade if other untyped adapter configuration errors need a code.
    switch = getattr(adapter, "_use_native_http", None)
    return callable(switch) and switch() is False


def _summary_error_code(exc: BaseException, adapter: Any = None) -> str:
    """Map chat adapter failures to a bounded, detail-free summary taxonomy."""
    if isinstance(exc, EgressPolicyError):
        # A host that did not resolve, a resolution that changed mid-request and a connect failure
        # during TLS-pin verification can pass on a retry, which re-runs the whole policy check. An
        # endpoint the outbound policy blocks stays blocked until the configuration changes.
        return "provider_failure" if exc.reason_code in _TRANSIENT_EGRESS_REASONS else "configuration"
    if isinstance(exc, ChatAuthenticationError):
        return "authentication"
    if isinstance(exc, ChatConfigurationError):
        # An unreadable provider-override store passes once it loads (TASK-15581); the rest needs a config change.
        return "provider_failure" if exc.error_code == "credential_store_unavailable" else "configuration"
    if isinstance(exc, ChatRateLimitError):
        return "provider_quota_exhausted" if exc.quota_exhausted is True else "rate_limit"
    if isinstance(exc, ChatBadRequestError):
        upstream_status = getattr(exc, "upstream_status_code", None)
        # 408 (OpenRouter timeout) and 498 (Groq flex capacity) are transient 4xx replies.
        if upstream_status in {408, 498}:
            return "provider_failure"
        # The provider refused this request (an unknown model, a prompt over its context);
        # sending it again gets the same answer.
        return "request_rejected"
    if isinstance(exc, ChatAPIError):
        if exc.status_code in {401, 403}:
            return "authentication"
        if exc.status_code == 429:
            return "rate_limit"
    if isinstance(exc, RuntimeError) and _native_http_disabled(adapter):
        return "configuration"
    return "provider_failure"


def _summary_failure(
    *,
    code: str,
    provider: str,
    raise_on_error: bool,
    legacy_message: str,
) -> str:
    if raise_on_error:
        raise SummaryProviderError(code=code, provider=provider)
    return legacy_message


def _resolve_default_system_prompt() -> str:
    prompt = load_prompt("summarization", _SUMMARIZATION_PROMPT_KEY)
    if prompt:
        return prompt
    return _DEFAULT_SYSTEM_PROMPT


def _adapter_provider_name(api_name: str) -> str:
    normalized = normalize_provider(api_name)
    custom_number = custom_openai_provider_number(normalized)
    if custom_number is not None:
        return custom_openai_provider_name(custom_number)
    return _ADAPTER_PROVIDER_ALIASES.get(normalized, normalized)


def _build_summary_prompt(text: str, custom_prompt_arg: Optional[str]) -> str:
    suffix = custom_prompt_arg or ""
    if suffix:
        return f"{text}\n\n\n\n{suffix}"
    return text


def _resolve_adapter_timeout(provider: str, app_config: dict[str, Any]) -> Optional[float]:
    section = resolve_provider_section(provider)
    if section:
        raw = (app_config.get(section) or {}).get("api_timeout")
        if raw is not None:
            try:
                return float(raw)
            except (TypeError, ValueError):
                return None
    return None


def _normalize_positive_timeout(timeout: Any) -> Optional[float]:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        return None
    val = float(timeout)
    if not math.isfinite(val) or val <= 0:
        return None
    return val


def cap_provider_app_config_timeout(
    provider: str,
    app_config: Optional[dict[str, Any]],
    timeout: Optional[float],
) -> tuple[Optional[dict[str, Any]], Optional[float]]:
    """Return ``(effective_app_config, effective_timeout)`` capped by ``timeout`` without mutating inputs."""
    configured_timeout = (
        _normalize_positive_timeout(_resolve_adapter_timeout(provider, app_config))
        if isinstance(app_config, dict)
        else None
    )
    valid_timeout = _normalize_positive_timeout(timeout)
    if valid_timeout is None:
        return app_config, configured_timeout
    effective_timeout = (
        min(configured_timeout, valid_timeout) if configured_timeout is not None else valid_timeout
    )
    effective_app_config = app_config
    section = resolve_provider_section(provider)
    if section and isinstance(effective_app_config, dict):
        section_cfg = effective_app_config.get(section)
        if isinstance(section_cfg, dict):
            effective_app_config = dict(effective_app_config)
            capped_section = dict(section_cfg)
            capped_section["api_timeout"] = effective_timeout
            effective_app_config[section] = capped_section
    return effective_app_config, effective_timeout


def _summarize_via_adapter(
    *,
    api_name: str,
    text_to_summarize: str,
    custom_prompt_arg: Optional[str],
    api_key: Optional[str],
    temp: Optional[float],
    system_message: Optional[str],
    streaming: bool,
    model_override: Optional[str],
    app_config: Optional[dict[str, Any]],
    credentials_resolved: bool,
    raise_on_error: bool,
    provider_credentials: Optional[ProviderCallCredentials] = None,
    max_tokens: Optional[int] = None,
    llm_surface: str = DEFAULT_SUMMARY_SURFACE,
    timeout: Optional[float] = None,
) -> Union[str, Generator[str, None, None], None]:
    provider = _adapter_provider_name(api_name)
    if not provider:
        return _summary_failure(
            code="invalid_provider",
            provider=api_name,
            raise_on_error=raise_on_error,
            legacy_message=f"Error: Invalid API Name '{api_name}'",
        )
    credential_envelope: dict[str, object] = {
        "api_key": api_key,
        "app_config": app_config,
        "credentials_resolved": credentials_resolved,
    }
    if provider_credentials is not None:
        credential_envelope[PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY] = provider_credentials
    try:
        bound_credentials, provider_credentials = bind_provider_call_credentials(
            provider,
            credential_envelope,
            consume=False,
        )
    except ChatConfigurationError:
        return _summary_failure(
            code="configuration",
            provider=provider,
            raise_on_error=raise_on_error,
            legacy_message="Error: Provider credential context is invalid.",
        )

    api_key = bound_credentials.get("api_key")
    app_config = bound_credentials.get("app_config")
    explicit_credentials = provider_credentials is not None
    explicit_app_config = (
        provider_credentials.app_config
        if provider_credentials is not None
        else app_config
    )
    if explicit_credentials:
        effective_app_config = copy.deepcopy(explicit_app_config or {})
        provider_section = resolve_provider_section(provider)
        if provider_section:
            effective_app_config.setdefault(provider_section, {})
    else:
        effective_app_config = ensure_app_config(app_config if app_config is not None else load_and_log_configs())
    registry = get_registry()
    adapter = registry.get_adapter(provider)
    if adapter is None:
        return _summary_failure(
            code="adapter_unavailable",
            provider=provider,
            raise_on_error=raise_on_error,
            legacy_message=f"Error: LLM adapter unavailable for provider '{provider}'",
        )
    if model_override:
        model = model_override
    elif explicit_credentials:
        provider_config = effective_app_config.get(resolve_provider_section(provider)) or {}
        model = provider_config.get("model") or provider_config.get("model_id")
        if provider == "mlx":
            model = model or provider_config.get("model_path") or provider_config.get("mlx_model_path")
        # Same fallback as the server-key path, DEFAULT_MODEL_<PROVIDER> (TASK-15496).
        model = model or resolve_provider_model(provider, effective_app_config)
    else:
        model = resolve_provider_model(provider, effective_app_config)
    # Imported here: a module-level import would add AuthNZ modules to the LLM_Calls load ratchet.
    from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import enforce_provider_override

    try:
        # Refused on every key (TASK-15581); a model off the allowlist only off the user's own key (TASK-15582). The
        # provider base class refuses it too; here it keeps this path's failure codes, and comes before a stream.
        source = call_credential_source({PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY: provider_credentials})
        enforce_provider_override(provider, model, allowlist=source != USER_KEY_SOURCE)
    except ByokResolutionError as exc:
        store_down = exc.code == "credential_store_unavailable"  # retryable: a job tries again once it loads
        return _summary_failure(
            code="provider_failure" if store_down else "configuration",
            provider=provider,
            raise_on_error=raise_on_error,
            legacy_message=(
                "Error: Provider credential storage is temporarily unavailable."
                if store_down
                else "Error: The provider or model is disabled by the administrator."
            ),
        )
    if not model:
        return _summary_failure(
            code="missing_model",
            provider=provider,
            raise_on_error=raise_on_error,
            legacy_message=f"Error: Model is required for provider '{provider}'",
        )
    resolved_api_key = (
        provider_credentials.api_key
        if provider_credentials is not None
        else (
            api_key
            if explicit_credentials
            else api_key or resolve_provider_api_key_from_config(provider, effective_app_config)
        )
    )
    if (
        explicit_credentials
        and provider_requires_api_key(provider)
        and not (isinstance(resolved_api_key, str) and resolved_api_key.strip())
    ):
        return _summary_failure(
            code="missing_credentials",
            provider=provider,
            raise_on_error=raise_on_error,
            legacy_message=f"Error: API key is required for provider '{provider}'",
        )
    prompt = _build_summary_prompt(text_to_summarize, custom_prompt_arg)
    request: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "system_message": system_message,
        "model": model,
        "api_key": resolved_api_key,
        "temperature": temp,
        "stream": streaming,
        "app_config": effective_app_config,
    }
    if max_tokens is not None:
        request["max_tokens"] = max_tokens
    if explicit_credentials:
        request["credentials_resolved"] = True
    if provider_credentials is not None:
        request[PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY] = provider_credentials
    effective_app_config, effective_timeout = cap_provider_app_config_timeout(
        provider, effective_app_config, timeout
    )
    request["app_config"] = effective_app_config
    if (
        effective_timeout is not None
        and provider_credentials is not None
        and isinstance(getattr(provider_credentials, "app_config", None), dict)
        and hasattr(provider_credentials, "with_app_config")
    ):
        capped_cred_cfg, _ = cap_provider_app_config_timeout(
            provider, provider_credentials.app_config, effective_timeout
        )
        request[PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY] = provider_credentials.with_app_config(capped_cred_cfg)
    timeout = effective_timeout
    # Direct by design (R6: the error taxonomy below depends on the raw adapter errors), so it is moderated
    # explicitly through the gateway's public hook runners; this module never imports Moderation (layering).
    from tldw_Server_API.app.core.LLM_Calls import gateway

    call = gateway.GatewayCall(
        surface=llm_surface, provider=provider, request=request, stream=streaming, user_id=current_llm_user_id()
    )
    gateway.run_policy_pre_hooks(call)  # a refusal propagates as itself: no provider call, no wrapped failure
    request = call.request
    if streaming:

        def stream_generator() -> Generator[str, None, None]:
            gen = None
            ours = False  # the output hook's refusal delta was seen (wording by origin)
            try:
                gen = adapter.stream(request, timeout=timeout)
                chunks = gateway.run_policy_post_hooks(call, gen)
                for line, framed in ProviderStreamDecoder().decode(chunks):
                    if not framed:
                        yield line
                        continue
                    if line.lstrip().startswith(("id:", "retry:")):
                        # The decoder already consumed the framing delimiters.
                        continue
                    ours = ours or OUTPUT_REFUSAL_TEXT in line
                    if sse_line_is_content_filtered(line):
                        raise content_filter_refusal(ours=ours)
                    text_chunk, error_payload, done = _extract_text_from_upstream_sse(line)
                    if done:
                        return
                    if error_payload is not None:
                        if raise_on_error:
                            raise SummaryProviderError(code="provider_failure", provider=provider)
                        yield "Error: Provider streaming failed."
                        return
                    if text_chunk:
                        yield text_chunk
            except LLMPolicyRefusal:
                raise  # a moderation refusal is not a provider failure, typed or not
            except _SUMMARY_ADAPTER_EXCEPTIONS as exc:
                if raise_on_error:
                    logging.error(f"Adapter streaming failed for {provider}")
                    raise SummaryProviderError(code=_summary_error_code(exc, adapter), provider=provider) from None
                if isinstance(exc, _SUMMARY_PASSTHROUGH_EXCEPTIONS):
                    raise
                logging.error(f"Adapter streaming failed for {provider}")
                yield f"Error: Provider streaming failed for '{provider}'."
            finally:
                try:
                    if gen is not None and hasattr(gen, "close"):
                        gen.close()
                except _SUMMARIZATION_NONCRITICAL_EXCEPTIONS:
                    pass

        return stream_generator()
    try:
        response = gateway.run_policy_post_hooks(call, adapter.chat(request, timeout=timeout))
        raise_if_content_filtered(response)  # a blocked answer is a refusal, never the summary text
        if isinstance(response, dict):
            choices = response.get("choices")
            first_choice = choices[0] if isinstance(choices, list) and choices else None
            if isinstance(first_choice, dict) and first_choice.get("finish_reason") == "length":
                return _summary_failure(
                    code="provider_failure",
                    provider=provider,
                    raise_on_error=raise_on_error,
                    legacy_message=(
                        "Error: Provider analysis was truncated before completion. "
                        "Try a shorter source or a higher output limit."
                    ),
                )
        # A failed adapter call can still carry a plausible partial answer.
        answer = None if provider_result_contains_error(response) else extract_response_content(response)
        if isinstance(answer, str):
            # Strip only well-formed flat blocks. Remaining delimiters (including
            # nested or unclosed blocks) make the final answer ambiguous.
            reasoning_tag = r"(?:think|reason|reasoning|thought)"
            reasoning_delimiter = rf"<\s*/?\s*{reasoning_tag}\b"
            answer = re.sub(
                rf"<({reasoning_tag})>(?:(?!{reasoning_delimiter}).)*</\1>",
                "",
                answer,
                flags=re.IGNORECASE | re.DOTALL,
            ).strip()
            if re.search(reasoning_delimiter, answer, flags=re.IGNORECASE):
                answer = None
        if not isinstance(answer, str) or not answer:
            return _summary_failure(
                code="provider_failure",
                provider=provider,
                raise_on_error=raise_on_error,
                legacy_message="Error: Provider returned no usable analysis. Try again or choose another model.",
            )
        return answer
    except LLMPolicyRefusal:
        raise  # a moderation refusal is not a provider failure, typed or not
    except _SUMMARY_ADAPTER_EXCEPTIONS as exc:
        if raise_on_error:
            logging.error(f"Adapter summarization failed for {provider}")
            raise SummaryProviderError(code=_summary_error_code(exc, adapter), provider=provider) from None
        if isinstance(exc, _SUMMARY_PASSTHROUGH_EXCEPTIONS):
            raise
        logging.error(f"Adapter summarization failed for {provider}")
        return f"Error: Provider request failed for '{provider}'."

#######################################################################################################################
# Helper Function Definitions
#

def extract_text_from_segments(segments: Any) -> str:
    """Join transcript segments in order, preserving other JSON arrays as data."""
    if not isinstance(segments, list):
        return segments.strip() if isinstance(segments, str) else json.dumps(segments, ensure_ascii=False)

    parts = []
    for segment in segments:
        text = segment.get("Text", segment.get("text")) if isinstance(segment, dict) else None
        if not isinstance(text, str):
            return json.dumps(segments, ensure_ascii=False)
        parts.append(text)
    return " ".join(parts).strip()


def recursive_summarize_chunks(
    chunks: list[str],
    summarize_func: Callable[[str], str] # Function now only needs to accept the text
) -> str:
    """
    Recursively processes chunks by combining the result of the previous step
    with the next chunk and applying the summarize_func.

    This is suitable for tasks like recursive summarization where context
    from the previous summary is needed for the next chunk.

    Args:
        chunks: A list of text chunks to process.
        summarize_func: A function that takes a single string argument (the text
                        to process) and returns a single string result (the summary
                        or analysis). This function should handle its own configuration
                        (like API keys, prompts, temperature) internally or via closure.
                        It should also handle potential errors and return an error string
                        (e.g., starting with "Error:") if processing fails.

    Returns:
        A single string representing the final result after processing all chunks,
        or an error string if any step failed. Returns an empty string if
        the input chunks list is empty.
    """
    if not chunks:
        logging.warning("recursive_summarize_chunks called with empty chunk list.")
        return ""

    logging.info(f"Starting recursive processing of {len(chunks)} chunks.")
    current_summary = ""

    for i, chunk in enumerate(chunks):
        logging.debug(f"Processing chunk {i+1}/{len(chunks)} recursively.")
        text_to_process: str

        if i == 0:
            # Process the first chunk directly
            text_to_process = chunk
            logging.debug(f"Processing first chunk (length {len(text_to_process)}).")
        else:
            # Combine the previous summary with the current chunk
            # Add a separator for clarity for the LLM
            combined_text = f"{current_summary}\n\n---\n\n{chunk}"
            text_to_process = combined_text
            logging.debug(f"Processing combination of previous summary and chunk {i+1} (total length {len(text_to_process)}).")

        # Apply the processing function
        try:
            step_result = summarize_func(text_to_process)

            # Check if the processing function indicated an error
            if isinstance(step_result, str) and step_result.startswith("Error:"):
                logging.error(f"Error during recursive step {i+1}: {step_result}")
                return step_result # Propagate the error immediately

            if not isinstance(step_result, str):
                 # This shouldn't happen if summarize_func adheres to the contract, but good to check
                 logging.error(f"Recursive step {i+1} did not return a string. Got: {type(step_result)}")
                 return f"Error: Processing step {i+1} returned unexpected type {type(step_result)}"

            current_summary = step_result
            logging.debug(f"Chunk {i+1} processed. Current summary length: {len(current_summary)}")

        except _SUMMARIZATION_NONCRITICAL_EXCEPTIONS as e:
            logging.exception(f"Unexpected error calling summarize_func during recursive step {i+1}: {e}", exc_info=True)
            return f"Error: Unexpected failure during recursive step {i+1}: {e}"

    logging.info("Recursive processing completed successfully.")
    return current_summary


# --- Internal API Dispatcher ---
def _dispatch_to_api(
    text_to_summarize: str,
    custom_prompt_arg: Optional[str],
    api_name: str,
    api_key: Optional[str],
    temp: Optional[float],
    system_message: Optional[str],
    streaming: bool,
    model_override: Optional[str] = None,
    *,
    app_config: Optional[dict[str, Any]] = None,
    credentials_resolved: bool = False,
    provider_credentials: Optional[ProviderCallCredentials] = None,
    raise_on_error: bool = False,
    max_tokens: Optional[int] = None,
    llm_surface: str = DEFAULT_SUMMARY_SURFACE,
    timeout: Optional[float] = None,
) -> Union[str, Generator[str, None, None], None]:
    """
    Internal function to call the appropriate API-specific summarization function.
    Handles the mapping from api_name to the actual function call.
    """
    try:
        api_name_lower = api_name.lower()
        logging.debug(f"Dispatching to API: {api_name_lower}")
        if provider_credentials is None and not api_key and app_config is None and not credentials_resolved:
            # A request or job that runs on the user's own key carries its handle (TASK-15426).
            provider_credentials = scoped_provider_credentials(_adapter_provider_name(api_name_lower))

        adapter_result = _summarize_via_adapter(
            api_name=api_name_lower,
            text_to_summarize=text_to_summarize,
            custom_prompt_arg=custom_prompt_arg,
            api_key=api_key,
            temp=temp,
            system_message=system_message,
            streaming=streaming,
            model_override=model_override,
            max_tokens=max_tokens,
            app_config=app_config,
            credentials_resolved=credentials_resolved,
            provider_credentials=provider_credentials,
            raise_on_error=raise_on_error,
            llm_surface=llm_surface,
            timeout=timeout,
        )
        if adapter_result is None:
            error_msg = f"Error: LLM adapter unavailable for provider '{api_name}'"
            logging.error(error_msg)
            return error_msg
        return adapter_result

    except _SUMMARIZATION_NONCRITICAL_EXCEPTIONS:
        if raise_on_error:
            logging.error(f"Summary provider dispatch failed for {_adapter_provider_name(api_name)}")
            raise SummaryProviderError(
                code="provider_failure",
                provider=_adapter_provider_name(api_name),
            ) from None
        provider = _adapter_provider_name(api_name)
        logging.error(f"Summary provider dispatch failed for {provider}")
        return f"Error: Provider request failed for '{provider}'."


# --- Main Summarization Function ---
def analyze(
    api_name: Optional[str],
    input_data: Any,
    custom_prompt_arg: Optional[str],
    api_key: Optional[str] = None,
    system_message: Optional[str] = None,
    temp: Optional[float] = None,
    streaming: bool = False,
    recursive_summarization: bool = False,
    chunked_summarization: bool = False, # Summarize chunks separately & combine
    chunk_options: Optional[dict] = None,
    model_override: Optional[str] = None,
    input_is_literal_text: bool = False,
    *,
    app_config: Optional[dict[str, Any]] = None,
    credentials_resolved: bool = False,
    provider_credentials: Optional[ProviderCallCredentials] = None,
    raise_on_error: bool = False,
    max_tokens: Optional[int] = None,
    llm_surface: str = DEFAULT_SUMMARY_SURFACE,
    cancel_event: Optional[threading.Event] = None,
    timeout: Optional[float] = None,
) -> Union[str, Generator[str, None, None]]:
    """
    Performs analysis(summarization by default) using a specified API, with optional chunking strategies. Provide a system prompt to avoid summarization.

    Args:
        input_data: Literal text, a media record (dict or JSON object string), or a list of transcript segments. File paths are never read.
        custom_prompt_arg: Custom prompt instructions for the LLM.
        api_name: Name of the API service to use (e.g., 'openai', 'anthropic', 'ollama').
        api_key: Optional API key. If None, the specific API function will attempt to load from config.
        temp: Optional temperature setting for the LLM (default varies by API).
        system_message: Optional system message/persona for the LLM. If None, a default is used.
        streaming: If True, attempts to return a generator for streaming output.
                   NOTE: Streaming output is only supported when NO chunking strategy is used.
                   If chunking is enabled, the function will process internally and return a final string.
        max_tokens: Optional limit on output tokens for each provider request.
        recursive_summarization: If True, uses a recursive summarization strategy:
                                 Summarize chunk 1 -> Combine summary 1 + chunk 2 -> Summarize -> ...
        cancel_event: Stop before the next recursive provider call when the caller cancels.
        timeout: Optional per-provider-call timeout ceiling in seconds (caps provider ``api_timeout``).
                 In recursive or chunked modes, this ceiling applies to each individual provider call.
        chunked_summarization: If True, summarizes each chunk individually and concatenates the results.
                               Mutually exclusive with recursive_summarization.
        chunk_options: Dictionary of options for the chunking process (passed to improved_chunking_process).
                       Defaults: {'method': 'words', 'max_size': 1000, 'overlap': 100}.
        input_is_literal_text: Treat string input as literal text instead of interpreting JSON-like content.
        llm_surface: The moderation surface of the caller (a literal at the call site, never from user input);
                     defaults to ``media.summarization``. A moderation refusal raises ``LLMPolicyRefusal``.

    Returns:
        - A string containing the final summary.
        - A generator yielding summary tokens if streaming=True AND no chunking is used.
        - An error string (starting with "Error:") if summarization fails.
    """
    # Load config here if needed for top-level decisions, otherwise let specific funcs handle it
    # loaded_config_data = load_and_log_configs() # Load once if needed globally
    raw_api_name = api_name
    api_name = str(raw_api_name).strip() if raw_api_name is not None else ""
    if not api_name or api_name.lower() == "none":
        error_msg = "Error: Analysis API provider is required."
        logging.bind(
            component="llm_summarization",
            operation="analyze",
            api_name_state="missing" if raw_api_name is None else "blank_or_none",
            input_type=type(input_data).__name__,
        ).warning(error_msg)
        return error_msg

    logging.info(f"Starting summarization process. API: {api_name}, Recursive: {recursive_summarization}, Chunked: {chunked_summarization}, Streaming: {streaming}")

    if recursive_summarization and chunked_summarization:
        error_msg = "Error: Cannot perform both recursive and chunked summarization simultaneously."
        logging.error(error_msg)
        return error_msg

    # Set default system message if not provided
    if system_message is None:
        logging.debug("Using default system message.")
        system_message = _resolve_default_system_prompt()

    try:
        # 1. Extract text content from input_data
        if input_is_literal_text:
            if not isinstance(input_data, str):
                logging.error("Literal text analysis input must be a string.")
                return "Error: Literal text analysis input must be a string."
            text_content = input_data
        else:
            text_content = extract_text_from_input(input_data)
        if not text_content:
            logging.error("Could not extract text content from input data.")
            return "Error: Could not extract text content."
        logging.info(f"Extracted text content length: {len(text_content)} characters.")

        # --- Define helper to consume potential generators ---
        def consume_generator(gen):
            if inspect.isgenerator(gen):
                logging.debug("Consuming generator stream...")
                result_list = []
                try:
                    for chunk in gen:
                        if isinstance(chunk, str):
                             result_list.append(chunk)
                        else:
                             logging.warning(f"Generator yielded non-string chunk: {type(chunk)}")
                    final_string = "".join(result_list)
                    logging.debug("Generator consumed.")
                    return final_string
                except _SUMMARIZATION_NONCRITICAL_EXCEPTIONS as exc:
                     logging.error(
                         "LLM stream consumption failed (error_type={}).",
                         type(exc).__name__,
                     )
                     return "Error: Failed to consume LLM stream."
            return gen # Return as is if not a generator

        # --- Chunking and Summarization Logic ---
        final_result: Union[str, Generator[str, None, None], None] = None
        effective_streaming_for_api_call = False # Default for chunking modes

        # Default chunk options
        default_chunk_opts = {'method': 'sentences', 'max_size': 500, 'overlap': 200}
        current_chunk_options = chunk_options if isinstance(chunk_options, dict) else default_chunk_opts

        if recursive_summarization:
            logging.info("Performing recursive summarization.")
            chunks_data = improved_chunking_process(text_content, current_chunk_options) # Renamed variable for clarity
            if not chunks_data:
                logging.warning("Recursive summarization: Chunking produced no chunks.")
                return "Error: Recursive summarization failed - no chunks generated."

            # Extract just the text from the chunk data
            text_chunks = [chunk['text'] for chunk in chunks_data]
            logging.debug(f"Generated {len(text_chunks)} text chunks for recursive summarization.")

            # Define the summarizer function for recursive_summarize_chunks
            # It must accept ONE argument (the text) and return the summary string.
            # It captures necessary variables (api_name, key, temp, prompts, etc.) from the outer scope (closure).
            # It must handle potential errors from the API call and return an error string if needed.
            def recursive_step_processor(text_to_summarize: str) -> str:
                if cancel_event is not None and cancel_event.is_set():
                    return "Error: Recursive summarization cancelled."
                logging.debug(f"recursive_step_processor called with text length: {len(text_to_summarize)}")
                # Force non-streaming for internal steps and consume immediately
                api_result = _dispatch_to_api(
                    text_to_summarize,
                    custom_prompt_arg,  # Custom prompt is handled by _dispatch_to_api
                    api_name,
                    api_key,
                    temp,
                    system_message,  # System message is handled by _dispatch_to_api
                    streaming=False,  # IMPORTANT: Force non-streaming for internal recursive steps
                    model_override=model_override,
                    max_tokens=max_tokens,
                    app_config=app_config,
                    credentials_resolved=credentials_resolved,
                    provider_credentials=provider_credentials,
                    raise_on_error=raise_on_error,
                    llm_surface=llm_surface,
                    timeout=timeout,
                )
                # consume_generator handles both strings and generators, returning a string
                processed_result = consume_generator(api_result)

                # Ensure the result is a string (consume_generator should do this)
                if not isinstance(processed_result, str):
                    logging.error(f"API dispatch/consumption did not return a string. Got: {type(processed_result)}")
                    # Return an error string that recursive_summarize_chunks can detect
                    return f"Error: Internal summarization step failed to produce string output (got {type(processed_result)})"

                logging.debug(f"recursive_step_processor finished. Result length: {len(processed_result)}")
                # Return the result string (which could be a summary or an error message from consume_generator)
                return processed_result

            # Call the simplified recursive_summarize_chunks utility
            # It now only needs the list of text chunks and the processing function
            final_result = recursive_summarize_chunks(
                chunks=text_chunks,
                summarize_func=recursive_step_processor
            )
            # The result of recursive_summarize_chunks is now the final string summary or an error string

        elif chunked_summarization:
            logging.info("Performing chunked summarization (summarize each, then combine).")
            chunks = improved_chunking_process(text_content, current_chunk_options)
            if not chunks:
                logging.warning("Chunked summarization: Chunking produced no chunks.")
                return "Error: Chunked summarization failed - no chunks generated."
            logging.debug(f"Generated {len(chunks)} chunks for chunked summarization.")

            chunk_summaries = []
            for i, chunk in enumerate(chunks):
                logging.debug(f"Summarizing chunk {i+1}/{len(chunks)}")
                # Summarize each chunk - force non-streaming for API call
                chunk_summary_result = _dispatch_to_api(
                    chunk['text'], custom_prompt_arg, api_name, api_key,
                    temp, system_message, streaming=False, # Force non-streaming
                    model_override=model_override,
                    max_tokens=max_tokens,
                    app_config=app_config,
                    credentials_resolved=credentials_resolved,
                    provider_credentials=provider_credentials,
                    raise_on_error=raise_on_error,
                    llm_surface=llm_surface,
                    timeout=timeout,
                )
                # Consume generator immediately
                processed_chunk_summary = consume_generator(chunk_summary_result)

                if isinstance(processed_chunk_summary, str) and not processed_chunk_summary.startswith("Error:"):
                    chunk_summaries.append(processed_chunk_summary)
                else:
                    error_detail = processed_chunk_summary if isinstance(processed_chunk_summary, str) else "Unknown error"
                    logging.warning(f"Failed to summarize chunk {i+1}: {error_detail}")
                    chunk_summaries.append(f"[Error summarizing chunk {i+1}: {error_detail}]") # Add error placeholder

            # Combine the summaries
            final_result = "\n\n---\n\n".join(chunk_summaries) # Join with a separator

        else:
            # No chunking - direct summarization
            logging.info("Performing direct summarization (no chunking).")
            # Use the user's requested streaming setting for the API call
            effective_streaming_for_api_call = streaming
            final_result = _dispatch_to_api(
                 text_content, custom_prompt_arg, api_name, api_key,
                 temp, system_message, streaming=effective_streaming_for_api_call,
                 model_override=model_override,
                 max_tokens=max_tokens,
                 app_config=app_config,
                 credentials_resolved=credentials_resolved,
                 provider_credentials=provider_credentials,
                 raise_on_error=raise_on_error,
                 llm_surface=llm_surface,
                 timeout=timeout,
            )

        # --- Post-processing and Return ---

        # If streaming was requested AND no chunking was done AND result is a generator, return it directly
        if streaming and not recursive_summarization and not chunked_summarization and inspect.isgenerator(final_result):
            logging.info("Returning generator for streaming output.")
            return final_result
        else:
            # Otherwise, consume any potential generator to get the final string
            logging.debug("Consuming final result (if generator) as streaming=False or chunking was used.")
            final_string_summary = consume_generator(final_result)

            # Final check and return
            if final_string_summary is None:
                logging.error("Summarization resulted in None after processing.")
                return "Error: Summarization failed unexpectedly."
            elif isinstance(final_string_summary, str) and final_string_summary.startswith("Error:"):
                logging.error("Summarization failed.")
                return final_string_summary
            elif isinstance(final_string_summary, str):
                logging.info(f"Summarization completed successfully. Final Length: {len(final_string_summary)}")
                return final_string_summary
            else:
                # This case should ideally not be reached if consume_generator works correctly
                logging.error(f"Unexpected final result type after processing: {type(final_string_summary)}")
                return f"Error: Unexpected result type {type(final_string_summary)}"

    except _SUMMARIZATION_NONCRITICAL_EXCEPTIONS as exc:
        logging.error(
            "Unexpected summarization failure (error_type={}).",
            type(exc).__name__,
        )
        return "Error: An unexpected error occurred during summarization."

#
# End of Analysis Function
###################################################################################



def extract_text_from_input(input_data: Any) -> str:
    """Extract the text ``analyze()`` should send to the provider.

    Native transcript lists join their Text/text segments. A string holding a
    media object uses the same field formatting as a dict. Other document
    strings, including filenames and unrecognized JSON, are sent verbatim.
    """
    if isinstance(input_data, list):
        return extract_text_from_segments(input_data) if input_data else "[]"
    if isinstance(input_data, str):
        if not input_data.lstrip().startswith("{"):
            return input_data
        try:
            data = json.loads(input_data)
        except (ValueError, RecursionError):
            return input_data
    elif isinstance(input_data, dict):
        data = input_data
    else:
        return str(input_data)

    # Extract relevant fields from the JSON object
    text_parts = []
    if 'title' in data:
        text_parts.append(f"Title: {data['title']}")
    if 'description' in data:
        text_parts.append(f"Description: {data['description']}")
    if 'transcription' in data:
        if isinstance(data['transcription'], list):
            transcription_text = extract_text_from_segments(data['transcription'])
        elif isinstance(data['transcription'], str):
            transcription_text = data['transcription']
        else:
            transcription_text = str(data['transcription'])
        text_parts.append(f"Transcription: {transcription_text}")
    elif 'segments' in data:
        segments_text = extract_text_from_segments(data['segments'])
        text_parts.append(f"Segments: {segments_text}")
    elif 'text' in data:
        text_parts.append(str(data['text']).strip())
    elif 'content' in data:
        text_parts.append(str(data['content']).strip())

    if text_parts:
        return "\n\n".join(text_parts)
    return input_data if isinstance(input_data, str) else json.dumps(data, ensure_ascii=False)


#
#
############################################################################################################################################
