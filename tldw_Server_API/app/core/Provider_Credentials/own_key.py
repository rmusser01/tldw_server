"""The user's own stored provider key: whether it serves a call, and a credential handle for it (ADR-083, TASK-15426).

Callers look these up through this module (``own_key.users_own_key_serves(...)``), never by name,
so a test's patch on this module reaches every caller, ``users_own_key_credentials`` included.
"""

from __future__ import annotations

import asyncio
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.Usage.llm_call_context import USER_KEY_SOURCE, billed_credential_source
from tldw_Server_API.app.core.Usage.quota_checks import as_quota_user_id


async def users_own_key_serves(user_id: Any, provider: str) -> bool:
    """True when a call to ``provider`` for this user would use the user's own stored key, billed to that key.

    The same first test credential resolution makes: BYOK on, the provider
    allowlisted, and an active key. A provider whose endpoint the operator runs
    (a custom OpenAI-compatible slot, a local server, a billed provider whose
    base URL is not its vendor's) answers False, as does a failed lookup.
    """
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.LLM_Calls.provider_identity import canonical_provider_name
    from tldw_Server_API.app.core.Provider_Credentials.byok_helpers import (
        is_byok_enabled,
        is_provider_allowlisted,
        load_server_config_snapshot,
    )
    from tldw_Server_API.app.core.Provider_Credentials.repos.user_provider_secrets_repo import (
        AuthnzUserProviderSecretsRepo,
    )

    uid = as_quota_user_id(user_id)
    try:
        name = canonical_provider_name(provider)
        if uid is None or billed_credential_source(name, USER_KEY_SOURCE) != USER_KEY_SOURCE:
            return False
        if not is_byok_enabled() or not is_provider_allowlisted(name):
            return False
        repo = AuthnzUserProviderSecretsRepo(await get_db_pool())
        if await repo.fetch_secret_for_active_user(uid, name) is None:
            return False
        # Last, as the dearest test: the endpoint the server's config gives this provider.
        snapshot = await asyncio.to_thread(load_server_config_snapshot)
        return billed_credential_source(name, USER_KEY_SOURCE, snapshot) == USER_KEY_SOURCE
    except Exception as error:  # noqa: BLE001 - a failed lookup refuses as before
        logger.bind(exception_type=type(error).__name__).warning("Own-key lookup for the LLM quota failed")
        return False


async def users_own_key_credentials(
    user_id: Any, provider: str | None, *, model: str | None = None, policy: bool = True
) -> Any:
    """A runtime-issued credential handle for the user's own stored key for ``provider``, or None (TASK-15426).

    None unless ``users_own_key_serves`` holds, so a user without such a key keeps the server's key and
    the call path it had. So does a resolution that fails or no longer finds the key. The runtime is
    closed once the handle is issued: the handle keeps its key for the caller's calls.

    ``policy=False`` is for the provider listing only (TASK-15583): it skips the admin override check, which the
    listing applies itself to what it lists. Never pass it for a call.
    """
    if not provider or not await users_own_key_serves(user_id, provider):
        return None
    from tldw_Server_API.app.core.Provider_Credentials.byok_runtime import ByokResolutionError
    from tldw_Server_API.app.core.Provider_Credentials.llm_provider_overrides import (
        capture_provider_override_call_snapshot,
    )
    from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import ProviderCredentialRuntime

    # ponytail: resolved once and closed, so the handle is never refreshed (an OAuth key that expires mid-job
    # fails its calls) and never marks the key used; hold the runtime open around the calls if either matters.
    try:
        runtime = ProviderCredentialRuntime(
            user_id=as_quota_user_id(user_id),
            team_ids=None,
            org_ids=None,
            trusted_base_url_override=False,
            override_snapshot_resolver=capture_provider_override_call_snapshot if policy else None,
        )
        try:
            handle = await runtime.resolve(provider, model=model)
        finally:
            await runtime.close()
    except Exception as error:  # noqa: BLE001 - the server's key, as for a user without one
        # A bounded code, never the message: a policy denial's code (TASK-15571), a resolution code, or the type.
        # The request keeps the server's key, where an admin-disabled provider or model is refused too (TASK-15581).
        reason = getattr(error, "policy_code", None) or (
            error.code if isinstance(error, ByokResolutionError) else type(error).__name__
        )
        logger.bind(exception_type=type(error).__name__).warning(
            "Own-key credential resolution for {} failed: {}", provider, reason
        )
        return None
    return handle if handle.credential_source == USER_KEY_SOURCE else None
