"""Provider admission, credential lifetime and saved templates shared by the chunking routes."""

import asyncio
import copy
from types import TracebackType
from typing import Any, NoReturn

from fastapi import HTTPException, Request, status

import tldw_Server_API.app.core.LLM_Calls.bounded_daemon as _bounded_daemon
import tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib as _Summarization_General_Lib
import tldw_Server_API.app.core.Provider_Credentials.byok_helpers as _byok_helpers
import tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides as _llm_provider_overrides
import tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime as _provider_credential_runtime
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import User
from tldw_Server_API.app.api.v1.schemas.chunking_schema import LLMOptionsForChunkerInternalSteps
from tldw_Server_API.app.core.Chat.bounded_daemon import (
    DaemonCapacityError,
    await_bounded_sync_call,
    await_owned_worker,
)
from tldw_Server_API.app.core.Chunking import Chunker, ChunkingError, ProcessingError
from tldw_Server_API.app.core.Chunking.strategies.rolling_summarize import (
    LLM_USAGE_SUCCEEDED_KEY,
    LLM_USAGE_TRACKER_KEY,
)
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import provider_auth_is_resolved
from tldw_Server_API.app.core.LLM_Calls.provider_metadata import provider_requires_api_key
from tldw_Server_API.app.core.LLM_Calls.provider_results import ADMIN_POLICY_CODES
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import (
    ByokResolutionError,
    record_byok_missing_credentials,
)
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    ProviderCallCredentials,
    ProviderCredentialRuntime,
)

CHUNKING_SYNC_CAPACITY_MESSAGE = "Chunking provider adapter capacity is exhausted"


def raise_detached_http_exception(error: HTTPException) -> NoReturn:
    """Raise a bounded HTTP error without retaining a sensitive cause graph."""
    try:
        raise error from None
    except HTTPException as detached:
        detached.__cause__ = None
        detached.__context__ = None
        raise


def raise_provider_capacity_exhausted() -> NoReturn:
    """Raise the stable retryable contract for provider adapter overload."""

    raise_detached_http_exception(
        HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "provider_capacity_exhausted",
                "message": "The chunking provider is temporarily busy.",
            },
        )
    )


def raise_sanitized_chunking_error(
    error: Exception,
    *,
    internal_detail: str,
) -> NoReturn:
    """Map one caught chunking failure to a bounded, detached HTTP error."""
    if isinstance(error, DaemonCapacityError):
        raise_provider_capacity_exhausted()
    if isinstance(error, HTTPException):
        raise_detached_http_exception(error)
    if isinstance(error, (ChunkingError, ValueError, TypeError)):
        raise_detached_http_exception(
            HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Chunking input or options are invalid.",
            )
        )
    raise_detached_http_exception(
        HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=internal_detail,
        )
    )


def chunking_credential_http_exception(exc: ByokResolutionError) -> HTTPException:
    """Map typed credential failures to bounded chunking responses."""
    code = getattr(exc, "policy_code", exc.code)
    if code in ADMIN_POLICY_CODES:
        return HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error_code": code,
                "message": "The selected provider or model is disabled by administrator policy.",
            },
        )
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={
            "error_code": code,
            "message": "Provider credentials are temporarily unavailable.",
        },
    )


async def resolve_chunking_credentials(
    provider: str,
    *,
    model: str,
    app_config_snapshot: dict[str, Any],
    current_user: User,
    request: Request,
) -> tuple[ProviderCredentialRuntime, ProviderCallCredentials]:
    runtime: _provider_credential_runtime.ProviderCredentialRuntime | None = None
    try:
        frozen_config = copy.deepcopy(app_config_snapshot)
        user_id_int, team_ids, org_ids, trusted_base_url_override = (
            _byok_helpers.derive_trusted_credential_scope(request, current_user)
        )
        runtime = _provider_credential_runtime.ProviderCredentialRuntime(
            user_id=user_id_int,
            team_ids=team_ids,
            org_ids=org_ids,
            trusted_base_url_override=trusted_base_url_override,
            server_config_snapshot=frozen_config,
            override_snapshot_resolver=_llm_provider_overrides.capture_provider_override_call_snapshot,
        )
        credentials = await runtime.resolve(provider, model=model)
        return runtime, credentials
    except ByokResolutionError as exc:
        if runtime is not None:
            await await_owned_worker(runtime.close())
        raise_detached_http_exception(chunking_credential_http_exception(exc))
    except BaseException:
        if runtime is not None:
            await await_owned_worker(runtime.close())
        raise


def raise_missing_chunking_key(provider: str) -> None:
    record_byok_missing_credentials(provider, operation="chunking")
    raise_detached_http_exception(
        HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error_code": "missing_provider_credentials",
                "message": f"Provider '{provider}' requires an API key for chunking.",
            },
        )
    )


def chunk_output_budget(options: dict[str, Any], provider_config: dict[str, Any]) -> int:
    requested = options.get("max_tokens_per_step")
    budget = int(requested if requested is not None else provider_config.get("max_tokens_for_summarization_step", 1024))
    if budget <= 0:
        raise ValueError("Chunking output token budget must be positive")
    return budget


def uses_chunking_provider(options: dict[str, Any]) -> bool:
    """Only explicit LLM propositions and rolling summaries require provider admission."""
    method = options.get("method")
    return method == "rolling_summarize" or (
        method == "propositions"
        and str(options.get("engine", options.get("proposition_engine", "heuristic"))).lower() == "llm"
    )


def prepare_saved_template(
    record: dict[str, Any],
    definition: dict[str, Any],
    overrides: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Resolve the effective options once for both provider admission and execution."""
    from tldw_Server_API.app.core.Chunking.templates import ChunkingTemplate, TemplateStage

    operation = definition["chunking"]
    options: dict[str, Any] = {}
    step_options = {}
    for layer in (operation.get("config") or {}, operation.get("params") or {}):
        options.update(layer)
        if "engine" in layer or "proposition_engine" in layer:
            options["proposition_engine"] = layer.get("engine", layer.get("proposition_engine"))
        saved_steps = layer.get("llm_options_for_internal_steps")
        if saved_steps is not None:
            if not isinstance(saved_steps, dict):
                raise HTTPException(status_code=422, detail="Invalid chunking LLM step options.")
            step_options.update(saved_steps)
    for key in ("max_size", "overlap", "language"):
        if key in operation:
            options[key] = operation[key]
    options["method"] = operation["method"]
    options.update(overrides)
    if "engine" in overrides or "proposition_engine" in overrides:
        options["proposition_engine"] = overrides.get("engine", overrides.get("proposition_engine"))
    options.pop("engine", None)
    if "llm_options_for_internal_steps" in overrides:
        # Apply accepts arbitrary strategy options, but only public LLM suggestions.
        requested = overrides["llm_options_for_internal_steps"] or {}
        try:
            suggestions = LLMOptionsForChunkerInternalSteps.model_validate(requested)
        except ValueError:
            raise HTTPException(status_code=422, detail="Invalid chunking LLM step options.") from None
        step_options.update(suggestions.model_dump(exclude_unset=True))
    if "llm_options_for_internal_steps" in options:
        options["llm_options_for_internal_steps"] = step_options
    chunk_stage = {
        **operation,
        **{k: options[k] for k in ("method", "max_size", "overlap") if k in options},
        "params": options,
        "config": options,
    }
    stages = []
    if "preprocessing" in definition:
        stages.append(TemplateStage(name="preprocess", operations=definition["preprocessing"]))
    stages.append(TemplateStage(name="chunk", operations=[chunk_stage]))
    if "postprocessing" in definition:
        stages.append(TemplateStage(name="postprocess", operations=definition["postprocessing"]))
    template = ChunkingTemplate(
        name=record["name"],
        description=record["description"] or "",
        base_method=options["method"],
        stages=stages,
        default_options=options,
        metadata={"tags": record["tags"]},
    )
    return template, options


class _TemplateProviderRun:
    """Own credentials until template work drains, detaching private failures before closing."""

    def __init__(self, runtime: ProviderCredentialRuntime) -> None:
        self.runtime = runtime

    async def __aenter__(self) -> ProviderCredentialRuntime:
        return self.runtime

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if isinstance(error, Exception):
                raise_sanitized_chunking_error(error, internal_detail="An internal error occurred during text chunking")
        finally:
            await await_owned_worker(self.runtime.close())


async def execute_saved_template(
    text: str,
    template: Any,
    options: dict[str, Any],
    request: Request,
    current_user: User,
) -> list[Any]:
    """Run a resolved template using the authenticated provider lifetime shared by both routes."""
    from tldw_Server_API.app.core.Chunking.templates import TemplateProcessor

    if not uses_chunking_provider(options):
        return await asyncio.to_thread(TemplateProcessor().process_template, text=text, template=template, **options)
    server_config = await asyncio.to_thread(_byok_helpers.load_server_config_snapshot)
    if not server_config:
        raise HTTPException(
            status_code=500, detail="Server configuration error, cannot perform LLM-dependent chunking."
        )
    settings = options.get("llm_options_for_internal_steps") or {}
    provider = settings.get("provider") or server_config.get("llm_api_settings", {}).get("default_api", "openai")
    provider_config = server_config.get(f"{provider}_api", {})
    model = provider_config.get("model_for_summarization") or provider_config.get("model")
    if not model:
        raise HTTPException(status_code=500, detail=f"Configuration error: Missing model for {provider}.")
    runtime, credentials = await resolve_chunking_credentials(
        provider, model=model, app_config_snapshot=server_config, current_user=current_user, request=request
    )
    async with _TemplateProviderRun(runtime):
        provider_key = provider.strip().lower()
        if provider_requires_api_key(provider_key) and not provider_auth_is_resolved(
            provider_key,
            api_key=credentials.api_key,
            app_config=credentials.app_config,
            credentials_resolved=credentials.credentials_resolved,
        ):
            raise_missing_chunking_key(provider_key)
        tracker: dict[str, Any] = {}
        config = {
            "api_name": provider,
            "model": model,
            "api_key": credentials.api_key,
            "temp": settings.get("temperature"),
            "system_message": settings.get("system_prompt_for_step") or options.get("summarize_system_prompt"),
            "max_tokens": chunk_output_budget(settings, provider_config),
            "app_config": credentials.app_config,
            "credentials_resolved": credentials.credentials_resolved,
            "provider_credentials": credentials,
            LLM_USAGE_TRACKER_KEY: tracker,
        }
        processor = TemplateProcessor(
            chunker=Chunker(llm_call_func=_Summarization_General_Lib.analyze, llm_config=config)
        )

        async def process_and_mark() -> list[dict[str, Any]]:
            chunks: list[dict[str, Any]] = await await_bounded_sync_call(
                lambda: processor.process_template(text=text, template=template, **options),
                pool=_bounded_daemon.SYNC_ADAPTER_CALL_POOL,
                exhaustion_message=CHUNKING_SYNC_CAPACITY_MESSAGE,
            )
            if not tracker.get(LLM_USAGE_SUCCEEDED_KEY):
                raise ProcessingError(
                    "Chunking did not produce verified provider output.",
                    stage="summarization",
                    operation="provider_response",
                )
            await runtime.mark_used(credentials)
            return chunks

        return await await_owned_worker(process_and_mark())
