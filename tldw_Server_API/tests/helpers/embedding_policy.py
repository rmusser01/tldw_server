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
    import tldw_Server_API.app.core.Embeddings.engine_execution as engine_execution

    async def _engine(*_args, **_kwargs):
        raise AssertionError("denied model ran")

    monkeypatch.setattr(engine_execution, "run_engine_embeddings", _engine)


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
