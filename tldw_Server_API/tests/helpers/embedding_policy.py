"""Embeddings admin-policy cases and runtime-issued credentials shared across test directories (TASK-13950.221/.222).

``POLICY_CASES`` maps each admin denial to the override fields that cause it and the detail the runtime answers;
``UNREADABLE_STORE`` is the fail-closed store case (503). ``issue`` returns a real runtime-issued handle.
"""

from __future__ import annotations

from typing import Any

import pytest

from tldw_Server_API.app.core.Provider_Credentials.byok_config import build_app_config_overrides
from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import (
    ByokResolutionStatus,
    ResolvedByokCredentials,
)
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import ProviderCredentialRuntime

DENIED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DENIED = {"error_code": "model_denied", "message": "The selected model is disabled by administrator policy."}
POLICY_CASES = {
    "model_denied": ({"denied_models": [DENIED_MODEL]}, DENIED),
    "provider_disabled": (
        {"is_enabled": False},
        {"error_code": "provider_disabled", "message": "The selected provider is disabled by administrator policy."},
    ),
    "model_not_allowed": (
        {"allowed_models": ["org/other-model"]},
        {"error_code": "model_not_allowed", "message": "The selected model is not allowed for this provider."},
    ),
}
# set_provider_override(provider, healthy=False): the store cannot be read, so every call fails closed with 503.
UNREADABLE_STORE = "credential_store_unavailable"

MODEL = "text-embedding-3-small"
USER_URL = "https://user.embedding.example/v1"


def set_provider_override(provider: str, *, healthy: bool = True, **fields: Any) -> None:
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        LLMProviderOverride,
        set_llm_provider_overrides_cache_for_tests,
    )

    overrides = {provider: LLMProviderOverride(provider=provider, **fields)} if fields else {}
    set_llm_provider_overrides_cache_for_tests(overrides, healthy=healthy)


def _set_huggingface_override(*, healthy: bool = True, **fields: Any) -> None:
    set_provider_override("huggingface", healthy=healthy, **fields)


@pytest.fixture
def engine_must_not_run(monkeypatch):
    """Fail if a denied call embeds: the local engine (huggingface) or a provider adapter (openai and the rest)."""
    import tldw_Server_API.app.core.Embeddings.engine_execution as engine_execution
    from tldw_Server_API.app.core.Embeddings import provider_runtime

    async def _engine(*_args, **_kwargs):
        raise AssertionError("denied model ran")

    async def _adapter(*_args, **_kwargs):
        raise AssertionError("denied model reached a provider adapter")

    monkeypatch.setattr(engine_execution, "run_engine_embeddings", _engine)
    monkeypatch.setattr(provider_runtime, "_embed_with_adapter", _adapter)


def credential_runtime(source: str = "user", base_url: str | None = USER_URL, key: str = "key-user") -> ProviderCredentialRuntime:
    """A real runtime whose stub resolver answers one credential, so its handles are runtime-issued."""
    fields = {"base_url": base_url} if base_url else {}

    async def resolver(provider: str, **_kwargs: Any) -> ResolvedByokCredentials:
        return ResolvedByokCredentials(
            provider=provider,
            api_key=key,
            app_config=build_app_config_overrides(provider, fields),
            credential_fields=dict(fields),
            source=source,
            allowlisted=True,
            status=ByokResolutionStatus.RESOLVED,
            auth_source="api_key",
        )

    return ProviderCredentialRuntime(
        user_id=7,
        team_ids=(),
        org_ids=(),
        trusted_base_url_override=True,
        server_config_snapshot={},
        resolver=resolver,
    )


async def issue(provider: str = "openai", **kwargs: Any):
    runtime = credential_runtime(**kwargs)
    return await runtime.resolve(provider, model=MODEL)


# Every denial the runtime answers: the three admin policies and the unreadable store.
DENIAL_CASES = [*POLICY_CASES, UNREADABLE_STORE]
STORE_DETAIL = {
    "error_code": UNREADABLE_STORE,
    "message": "Provider credential storage is temporarily unavailable.",
}


def deny(case: str, provider: str = "huggingface", model: str = DENIED_MODEL) -> tuple[int, dict[str, str]]:
    """Apply one ``DENIAL_CASES`` entry to ``provider``; return the status and detail the runtime answers.

    ``model`` is the one a caller embeds with: ``model_denied`` names it, and ``model_not_allowed`` allows another.
    """
    if case == UNREADABLE_STORE:
        set_provider_override(provider, healthy=False)
        return 503, STORE_DETAIL
    fields, detail = POLICY_CASES[case]
    if case == "model_denied":
        fields = {"denied_models": [model]}
    set_provider_override(provider, **fields)
    return 403, detail


def stub_hf_tokenizer(monkeypatch) -> list[str]:
    """Answer the local input-length check with an in-memory tokenizer; returns the model names looked up."""
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.BPE(vocab={chr(i): i for i in range(128)}, merges=[])),
        model_max_length=512,
    )
    lookups: list[str] = []

    def load(model_name: str, _cache_dir: str, _revision: str | None, _trust_remote_code: bool) -> Any:
        lookups.append(model_name)
        return tokenizer

    monkeypatch.setattr(Embeddings_Create, "_load_hf_input_tokenizer", load)
    return lookups


def provider_503(monkeypatch) -> list[str]:
    """Every adapter answers 503, as a provider outage or an open breaker does (not a refusal); returns the attempts."""
    from fastapi import HTTPException

    from tldw_Server_API.app.core.Embeddings import provider_runtime

    attempts: list[str] = []

    async def unavailable(provider: str, _request: dict[str, Any]) -> Any:
        attempts.append(provider)
        raise HTTPException(503, f"Service temporarily unavailable for provider {provider}. Please try again later.")

    stub_hf_tokenizer(monkeypatch)
    monkeypatch.setattr(provider_runtime, "_embed_with_adapter", unavailable)
    return attempts


def record_runtime_calls(monkeypatch) -> list[dict[str, Any]]:
    """Replace ``provider_runtime.create_embeddings_batch_async`` (the bridge runs whatever it holds).

    Each call is recorded with its keyword arguments and the name of the thread it ran on; it answers ``[1.0, 0.0]``
    per text.
    """
    import threading

    from tldw_Server_API.app.core.Embeddings import provider_runtime

    calls: list[dict[str, Any]] = []

    async def fake(texts, provider, model_id=None, dimensions=None, **kwargs):
        thread = threading.current_thread().name
        calls.append({"texts": list(texts), "provider": provider, "model_id": model_id, "thread": thread, **kwargs})
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(provider_runtime, "create_embeddings_batch_async", fake)
    return calls
