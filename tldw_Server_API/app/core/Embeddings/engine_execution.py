"""Run one embeddings batch on the in-process engine (OpenAI, HuggingFace local, ONNX, local API).

The engine adapters in ``core.LLM_Calls`` receive ``run_engine_embeddings`` through the request
(``request["run_engine"]``) so ``core.LLM_Calls`` never imports this package.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from typing import Any

from fastapi import HTTPException
from loguru import logger

from tldw_Server_API.app.core.Embeddings.request_batching import (
    EmbeddingsRateLimitError,
    submit_texts,
)
from tldw_Server_API.app.core.exceptions import NetworkError, RetryExhaustedError
from tldw_Server_API.app.core.Infrastructure.circuit_breaker import (
    CircuitBreakerOpenError as CircuitBreakerError,
)
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
)

try:
    from redis import exceptions as _redis_exceptions

    _REDIS_ERRORS: tuple[type[BaseException], ...] = (_redis_exceptions.RedisError,)
except ImportError:
    _REDIS_ERRORS = ()

# The noncritical exceptions of every embeddings module (provider_runtime and the request modules use this object).
_EMBEDDINGS_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    HTTPException,
    CircuitBreakerError,
    EmbeddingsRateLimitError,
    NetworkError,
    RetryExhaustedError,
    AttributeError,
    ConnectionError,
    IndexError,
    KeyError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    UnicodeDecodeError,
    ValueError,
    json.JSONDecodeError,
    *_REDIS_ERRORS,
)

try:
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import (
        HFModelCfg,
        LocalAPICfg,
        ONNXModelCfg,
        OpenAIModelCfg,
        resolve_model_storage_base_dir,
        run_embeddings_batch,
    )

    EMBEDDINGS_AVAILABLE = True
except ((ImportError,) + _EMBEDDINGS_NONCRITICAL_EXCEPTIONS) as e:
    # A missing package raises ImportError. Do not raise here; allow the API to import and mark the embeddings service as unavailable.
    logger.error(f"Embeddings implementation unavailable: {e}")
    logger.error("Embeddings endpoints will respond 503 until dependencies are installed")
    EMBEDDINGS_AVAILABLE = False

    def resolve_model_storage_base_dir(
        embedding_settings: dict[str, Any] | None = None, default: str | None = None,
    ) -> str:
        return "./models/embedding_models_data/"


async def validate_engine_inputs(
    texts: list[str], provider: str, model_id: str | None, config: dict[str, Any]
) -> None:
    """Reject local tokenizer overflow before dispatch or breaker accounting."""
    if provider != "huggingface" or config.get("api_url"):
        return
    from tldw_Server_API.app.core.Embeddings.Embeddings_Server.Embeddings_Create import validate_hf_embedding_inputs

    model_config = local_hf_model_config(config, model_id)
    await asyncio.to_thread(
        validate_hf_embedding_inputs, texts, f"{provider}:{model_id or model_config.model_name_or_path}",
        model_config, resolve_model_storage_base_dir(),
    )


def local_hf_model_config(config: dict[str, Any], model_id: str | None) -> HFModelCfg:
    """Share local model settings between input budgeting and dispatch."""
    # The config model rejects a missing name with its own validation error.
    model_name: Any = config.get("model_name_or_path", model_id)
    return HFModelCfg(
        provider="huggingface", model_name_or_path=model_name,
        trust_remote_code=config.get("trust_remote_code", False),
        hf_cache_dir_subpath=config.get("hf_cache_dir_subpath", "huggingface_cache"),
        revision=config.get("revision"), max_length=config.get("max_length", 512),
    )


async def run_engine_embeddings(provider: str, request: Mapping[str, Any]) -> list[list[float]]:
    """Embed ``request["input"]`` on the engine for ``provider`` and return the raw vectors."""
    texts = request["input"]
    model_id = request["model_id"]
    dimensions = request["dimensions"]
    metadata = request["metadata"]
    config = request["provider_config"]

    model_cfg: HFModelCfg | OpenAIModelCfg | ONNXModelCfg | LocalAPICfg
    if provider == "huggingface":
        model_cfg = local_hf_model_config(config, model_id)
    elif provider == "openai":
        dim_override = dimensions if dimensions is not None else config.get("dimensions")
        model_cfg = OpenAIModelCfg(
            provider="openai",
            model_name_or_path=config.get("model_name_or_path", model_id),
            api_key=config.get("api_key"),
            dimensions=dim_override,
        )
    elif provider == "onnx":
        model_cfg = ONNXModelCfg(
            provider="onnx",
            model_name_or_path=config.get("model_name_or_path", model_id),
            onnx_storage_dir_subpath=config.get("onnx_storage_dir_subpath", "onnx_models"),
        )
    elif provider == "local_api":
        model_cfg = LocalAPICfg(
            provider="local_api",
            model_name_or_path=config.get("model_name_or_path", model_id),
            api_url=config.get("api_url"),
            api_key=config.get("api_key"),
        )
    else:
        raise ValueError(f"Unknown provider: {provider}")

    # Wrap config in expected structure for embeddings service batch helper
    # Include explicit defaults so batching helper does not fall back to OpenAI
    provider_qualified_id = f"{provider}:{model_id}"
    app_config = {
        "embedding_config": {
            "default_model_id": provider_qualified_id,
            "default_provider": provider,
            "default_model": model_id,
            "model_storage_base_dir": resolve_model_storage_base_dir(),
            "models": {provider_qualified_id: model_cfg},
        }
    }
    if provider == "openai" and (config.get("api_key") or config.get("api_base_url") or config.get("api_url")):
        openai_section: dict[str, Any] = {}
        if config.get("api_key"):
            openai_section["api_key"] = config.get("api_key")
        api_base_url = config.get("api_base_url") or config.get("api_url")
        if api_base_url:
            openai_section["api_base_url"] = str(api_base_url)
        app_config["openai_api"] = openai_section

    if config.get("_runtime_credentials_resolved") is True and provider in {
        "openai",
        "local_api",
    }:
        handle = config.get(PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY)
        if handle is not None:
            # The handle carries key and endpoint; the engine checks it is runtime-issued (fails closed otherwise).
            return await run_embeddings_batch(
                texts,
                app_config,
                model_id_override=provider_qualified_id,
                api_key_override=None,
                base_url_override=None,
                credentials_resolved=True,
                _provider_call_credentials=handle,
                _require_provider_call_credentials=True,
            )
        return await run_embeddings_batch(
            texts,
            app_config,
            model_id_override=provider_qualified_id,
            api_key_override=config.get("api_key"),
            base_url_override=(
                config.get("api_base_url") or config.get("api_url")
            ),
            credentials_resolved=True,
        )

    # Pass provider-qualified override to avoid implicit defaults inside the batcher
    return await submit_texts(
        texts=texts,
        config=app_config,
        model_id_override=provider_qualified_id,
        metadata=metadata,
    )
