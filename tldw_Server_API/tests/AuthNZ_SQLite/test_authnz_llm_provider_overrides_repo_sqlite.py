from __future__ import annotations

import asyncio
import base64
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

pytest_plugins = ("tldw_Server_API.tests._plugins.authnz_full_fixtures",)


def _b64_key(byte_char: bytes) -> str:
    return base64.b64encode(byte_char * 32).decode("ascii")


async def _open_sqlite_override_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool, reset_db_pool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.llm_provider_overrides_repo import (
        AuthnzLLMProviderOverridesRepo,
    )
    from tldw_Server_API.app.core.AuthNZ.settings import reset_settings

    db_path = tmp_path / "users.db"
    monkeypatch.setenv("AUTH_MODE", "multi_user")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")
    monkeypatch.setenv("BYOK_ENCRYPTION_KEY", _b64_key(b"k"))

    reset_settings()
    await reset_db_pool()

    pool = await get_db_pool()
    ensure_authnz_tables(Path(str(db_path)))
    repo = AuthnzLLMProviderOverridesRepo(pool)
    await repo.ensure_tables()
    return repo


async def _insert_raw_override(
    repo: Any,
    *,
    provider: str,
    secret_blob: str | None = None,
    api_key_hint: str | None = None,
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    await repo.db_pool.execute(
        """
        INSERT INTO llm_provider_overrides (
            provider, secret_blob, api_key_hint, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (provider, secret_blob, api_key_hint, now, now),
    )


@pytest.mark.asyncio
async def test_llm_provider_overrides_repo_sqlite(tmp_path, monkeypatch) -> None:
    from tldw_Server_API.app.core.AuthNZ.user_provider_secrets import (
        build_secret_payload,
        encrypt_byok_payload,
        key_hint_for_api_key,
    )

    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)

    payload = build_secret_payload("sk-test", {"base_url": "https://example.com"})
    envelope = encrypt_byok_payload(payload)
    secret_blob = json.dumps(envelope)
    key_hint = key_hint_for_api_key("sk-test")
    now = datetime.now(timezone.utc)

    await repo.upsert_override(
        provider="OpenAI",
        is_enabled=True,
        allowed_models=json.dumps(["gpt-4o"]),
        config_json=json.dumps({"default_model": "gpt-4o"}),
        secret_blob=secret_blob,
        api_key_hint=key_hint,
        updated_at=now,
    )

    row = await repo.fetch_override("openai")
    assert row is not None
    assert row["provider"] == "openai"
    assert row["allowed_models"] is not None
    assert row["config_json"] is not None
    assert row["secret_blob"] == secret_blob
    assert row["api_key_hint"] == key_hint

    items = await repo.list_overrides()
    assert len(items) == 1
    assert items[0]["provider"] == "openai"

    deleted = await repo.delete_override("openai")
    assert deleted
    missing = await repo.fetch_override("openai")
    assert missing is None


@pytest.mark.asyncio
async def test_sqlite_patch_override_preserves_concurrent_unsupplied_columns(
    tmp_path,
    monkeypatch,
) -> None:
    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)
    now = datetime.now(timezone.utc)
    await repo.upsert_override(
        provider="openai",
        is_enabled=True,
        allowed_models=None,
        config_json=None,
        secret_blob="old-secret",
        api_key_hint="old-hint",
        updated_at=now,
    )

    ready = 0
    both_ready = asyncio.Event()

    async def patch(fields: dict[str, Any]) -> dict[str, Any]:
        nonlocal ready
        ready += 1
        if ready == 2:
            both_ready.set()
        await both_ready.wait()
        return await repo.patch_override(
            provider="openai",
            fields=fields,
            updated_at=datetime.now(timezone.utc),
        )

    await asyncio.gather(
        patch({"secret_blob": None, "api_key_hint": None}),
        patch({"is_enabled": False}),
    )

    row = await repo.fetch_override("openai")
    assert row is not None
    assert row["is_enabled"] == 0
    assert row["secret_blob"] is None
    assert row["api_key_hint"] is None


@pytest.mark.asyncio
async def test_sqlite_patch_override_rejects_stale_secret_compare_and_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)
    now = datetime.now(timezone.utc)
    await repo.upsert_override(
        provider="openai",
        is_enabled=True,
        allowed_models=None,
        config_json=None,
        secret_blob="old-secret",
        api_key_hint="old-hint",
        updated_at=now,
    )

    conflict = await repo.patch_override(
        provider="openai",
        fields={"secret_blob": "new-secret", "api_key_hint": "new-hint"},
        updated_at=datetime.now(timezone.utc),
        compare_secret_blob=True,
        expected_secret_blob="stale-secret",
    )
    assert conflict is None

    updated = await repo.patch_override(
        provider="openai",
        fields={"secret_blob": "new-secret", "api_key_hint": "new-hint"},
        updated_at=datetime.now(timezone.utc),
        compare_secret_blob=True,
        expected_secret_blob="old-secret",
    )
    assert updated is not None
    assert updated["secret_blob"] == "new-secret"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("input_time", "expected_time"),
    [
        (
            datetime(2026, 7, 14, 9, 30),
            datetime(2026, 7, 14, 9, 30, tzinfo=timezone.utc),
        ),
        (
            datetime(
                2026,
                7,
                14,
                9,
                30,
                tzinfo=timezone(timedelta(hours=-7)),
            ),
            datetime(2026, 7, 14, 16, 30, tzinfo=timezone.utc),
        ),
    ],
    ids=("naive-is-utc", "aware-offset-converts-to-utc"),
)
async def test_sqlite_override_timestamps_use_utc_storage_semantics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_time: datetime,
    expected_time: datetime,
) -> None:
    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)

    created = await repo.upsert_override(
        provider="openai",
        is_enabled=True,
        allowed_models=None,
        config_json=None,
        secret_blob=None,
        api_key_hint=None,
        updated_at=input_time,
    )
    patched = await repo.patch_override(
        provider="openai",
        fields={"is_enabled": False},
        updated_at=input_time,
    )

    assert created["created_at"] == expected_time.isoformat()
    assert created["updated_at"] == expected_time.isoformat()
    assert patched is not None
    assert patched["updated_at"] == expected_time.isoformat()


@pytest.mark.asyncio
async def test_sqlite_list_folds_one_legacy_alias_to_canonical_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)
    await _insert_raw_override(
        repo,
        provider="oai",
        secret_blob="legacy-secret",
        api_key_hint="hint",
    )

    rows = await repo.list_overrides()

    assert len(rows) == 1
    assert rows[0]["provider"] == "openai"
    assert rows[0]["secret_blob"] == "legacy-secret"


@pytest.mark.asyncio
async def test_sqlite_patch_migrates_legacy_alias_without_losing_unsupplied_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)
    await _insert_raw_override(
        repo,
        provider="oai",
        secret_blob="legacy-secret",
        api_key_hint="legacy-hint",
    )

    patched = await repo.patch_override(
        provider="openai",
        fields={"is_enabled": False},
        updated_at=datetime.now(timezone.utc),
    )

    assert patched is not None
    assert patched["provider"] == "openai"
    assert patched["secret_blob"] == "legacy-secret"
    raw_rows = await repo.db_pool.fetchall(
        "SELECT provider, secret_blob FROM llm_provider_overrides ORDER BY provider"
    )
    assert [dict(row) for row in raw_rows] == [
        {"provider": "openai", "secret_blob": "legacy-secret"}
    ]


@pytest.mark.asyncio
async def test_sqlite_legacy_upsert_replaces_alias_with_one_canonical_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)
    await _insert_raw_override(
        repo,
        provider="oai",
        secret_blob="legacy-secret",
        api_key_hint="legacy-hint",
    )

    stored = await repo.upsert_override(
        provider="OAI",
        is_enabled=False,
        allowed_models=None,
        config_json=None,
        secret_blob="replacement-secret",
        api_key_hint="replacement-hint",
        updated_at=datetime.now(timezone.utc),
    )

    assert stored["provider"] == "openai"
    assert stored["secret_blob"] == "replacement-secret"
    raw_rows = await repo.db_pool.fetchall(
        "SELECT provider, secret_blob FROM llm_provider_overrides ORDER BY provider"
    )
    assert [dict(row) for row in raw_rows] == [
        {"provider": "openai", "secret_blob": "replacement-secret"}
    ]


@pytest.mark.asyncio
async def test_sqlite_legacy_alias_secret_cas_migrates_and_updates_canonical_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)
    await _insert_raw_override(
        repo,
        provider="oai",
        secret_blob="legacy-secret",
        api_key_hint="legacy-hint",
    )

    patched = await repo.patch_override(
        provider="openai",
        fields={"secret_blob": "new-secret", "api_key_hint": "new-hint"},
        updated_at=datetime.now(timezone.utc),
        compare_secret_blob=True,
        expected_secret_blob="legacy-secret",
    )

    assert patched is not None
    assert patched["provider"] == "openai"
    assert patched["secret_blob"] == "new-secret"
    raw_rows = await repo.db_pool.fetchall(
        "SELECT provider, secret_blob FROM llm_provider_overrides ORDER BY provider"
    )
    assert [dict(row) for row in raw_rows] == [
        {"provider": "openai", "secret_blob": "new-secret"}
    ]


@pytest.mark.asyncio
async def test_sqlite_concurrent_legacy_alias_patches_preserve_both_mutations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)
    await _insert_raw_override(
        repo,
        provider="oai",
        secret_blob="legacy-secret",
        api_key_hint="legacy-hint",
    )
    ready = 0
    both_ready = asyncio.Event()

    async def patch(
        fields: dict[str, Any],
        *,
        compare_secret_blob: bool = False,
    ) -> dict[str, Any] | None:
        nonlocal ready
        ready += 1
        if ready == 2:
            both_ready.set()
        await both_ready.wait()
        return await repo.patch_override(
            provider="openai",
            fields=fields,
            updated_at=datetime.now(timezone.utc),
            compare_secret_blob=compare_secret_blob,
            expected_secret_blob="legacy-secret" if compare_secret_blob else None,
        )

    metadata_result, secret_result = await asyncio.gather(
        patch({"is_enabled": False}),
        patch(
            {"secret_blob": "new-secret", "api_key_hint": "new-hint"},
            compare_secret_blob=True,
        ),
    )

    assert metadata_result is not None
    assert secret_result is not None
    row = await repo.fetch_override("openai")
    assert row is not None
    assert row["is_enabled"] == 0
    assert row["secret_blob"] == "new-secret"
    raw_providers = await repo.db_pool.fetchall(
        "SELECT provider FROM llm_provider_overrides ORDER BY provider"
    )
    assert [dict(row) for row in raw_providers] == [{"provider": "openai"}]


@pytest.mark.asyncio
async def test_sqlite_list_prefers_canonical_row_over_legacy_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)
    await _insert_raw_override(
        repo,
        provider="oai",
        secret_blob="legacy-secret",
        api_key_hint="legacy",
    )
    await _insert_raw_override(
        repo,
        provider="openai",
        secret_blob="canonical-secret",
        api_key_hint="canonical",
    )

    rows = await repo.list_overrides()

    assert len(rows) == 1
    assert rows[0]["provider"] == "openai"
    assert rows[0]["secret_blob"] == "canonical-secret"


@pytest.mark.asyncio
async def test_sqlite_delete_alias_removes_canonical_and_legacy_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)
    await _insert_raw_override(repo, provider="oai", secret_blob="legacy-secret")
    await _insert_raw_override(repo, provider="openai", secret_blob="canonical-secret")

    deleted = await repo.delete_override("OAI")

    assert deleted is True
    assert await repo.list_overrides() == []


@pytest.mark.asyncio
async def test_sqlite_list_rejects_ambiguous_legacy_alias_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.core.AuthNZ.user_provider_secrets import (
        ProviderCredentialAliasConflictError,
    )

    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)
    await _insert_raw_override(repo, provider="aws-bedrock", secret_blob="first")
    await _insert_raw_override(repo, provider="amazon-bedrock", secret_blob="second")

    with pytest.raises(ProviderCredentialAliasConflictError):
        await repo.list_overrides()


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["voyage", "elevenlabs", "unknown-provider"])
async def test_sqlite_list_rejects_unsupported_stored_provider_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)
    await _insert_raw_override(repo, provider=provider, secret_blob="must-not-load")

    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        await repo.list_overrides()


@pytest.mark.asyncio
async def test_admin_alias_put_is_visible_to_canonical_credential_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tldw_Server_API.app.api.v1.endpoints.admin import admin_llm_providers
    from tldw_Server_API.app.api.v1.schemas.admin_schemas import (
        LLMProviderOverrideRequest,
    )
    from tldw_Server_API.app.core.AuthNZ.llm_provider_overrides import (
        capture_provider_override_call_snapshot,
    )
    from tldw_Server_API.app.core.AuthNZ.provider_credential_runtime import (
        ProviderCredentialRuntime,
    )
    from tldw_Server_API.app.services import admin_llm_providers_service

    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)

    async def ready() -> None:
        return None

    monkeypatch.setattr(
        admin_llm_providers,
        "_get_ensure_sqlite_authnz_ready_if_test_mode",
        lambda: ready,
    )
    response = await admin_llm_providers.admin_upsert_llm_provider_override(
        "OAI",
        LLMProviderOverrideRequest(api_key="alias-admin-key"),
        admin_llm_providers_service=admin_llm_providers_service,
    )

    stored = await repo.list_overrides()
    assert response.provider == "openai"
    assert [row["provider"] for row in stored] == ["openai"]

    runtime = ProviderCredentialRuntime(
        user_id=None,
        team_ids=None,
        org_ids=None,
        trusted_base_url_override=False,
        server_config_snapshot={},
        override_snapshot_resolver=capture_provider_override_call_snapshot,
    )
    try:
        credentials = await runtime.resolve("oai")
        assert credentials.provider == "openai"
        assert credentials.api_key == "alias-admin-key"
    finally:
        await runtime.close()


def test_migration_107_adds_denied_models_once(tmp_path) -> None:
    """TASK-15582: an AuthNZ database from before the denylist gains the column, its rows keep their values, and a
    second run changes nothing."""
    import sqlite3

    from tldw_Server_API.app.core.AuthNZ import migrations

    with sqlite3.connect(tmp_path / "users.db") as conn:
        migrations.migration_041_add_llm_provider_overrides(conn)
        conn.execute("INSERT INTO llm_provider_overrides (provider, allowed_models) VALUES ('openai', '[\"gpt-4o\"]')")
        migrations.migration_107_add_override_denied_models(conn)
        migrations.migration_107_add_override_denied_models(conn)
        columns = [row[1] for row in conn.execute("PRAGMA table_info(llm_provider_overrides)")]
        row = conn.execute("SELECT allowed_models, denied_models FROM llm_provider_overrides").fetchone()
    assert (columns.count("denied_models"), row) == (1, ('["gpt-4o"]', None))


@pytest.mark.asyncio
async def test_the_denylist_round_trips_through_the_repo_sqlite(tmp_path, monkeypatch) -> None:
    repo = await _open_sqlite_override_repo(tmp_path, monkeypatch)

    stored = await repo.patch_override(
        provider="openai", fields={"denied_models": json.dumps(["gpt-4o"])}, updated_at=datetime.now(timezone.utc)
    )
    listed = await repo.list_overrides("openai")

    assert (stored["denied_models"], listed[0]["denied_models"]) == ('["gpt-4o"]', '["gpt-4o"]')


@pytest.mark.asyncio
async def test_an_admin_sets_and_clears_denied_models_through_the_real_repo_sqlite(tmp_path, monkeypatch) -> None:
    """TASK-15616 (#3544's final review, M3): the admin API's service writes denied_models to the real repo, and each
    response, and a later read, comes back through the store's refresh and _parse_override_row, with nothing stubbed.
    Padding and blanks are dropped; an empty list clears the column (Review Focus 5)."""
    from tldw_Server_API.app.api.v1.schemas.admin_schemas import LLMProviderOverrideRequest
    from tldw_Server_API.app.services import admin_llm_providers_service as service

    await _open_sqlite_override_repo(tmp_path, monkeypatch)

    written = await service.upsert_override("openai", LLMProviderOverrideRequest(denied_models=[" gpt-4o ", "", "o1"]))
    read_back = await service.get_override("openai")
    cleared = await service.upsert_override("openai", LLMProviderOverrideRequest(denied_models=[]))

    assert (written.denied_models, read_back.denied_models, cleared.denied_models) == (
        ["gpt-4o", "o1"],
        ["gpt-4o", "o1"],
        None,
    )


@pytest.mark.asyncio
async def test_peer_worker_picks_up_disable_and_delete_after_refresh_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two independent caches share one store. Only the writer receives admin requests."""
    import importlib.util
    import sys
    from types import SimpleNamespace

    from tldw_Server_API.app.api.v1.schemas.admin_schemas import LLMProviderOverrideRequest
    from tldw_Server_API.app.core.Provider_Credentials import llm_provider_overrides as writer
    from tldw_Server_API.app.services import admin_llm_providers_service as admin

    await _open_sqlite_override_repo(tmp_path, monkeypatch)
    spec = importlib.util.spec_from_file_location("peer_overrides", writer.__file__)
    peer = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, peer)
    spec.loader.exec_module(peer)
    clock = 100.0
    monkeypatch.setattr(peer, "time", SimpleNamespace(monotonic=lambda: clock))
    await admin.upsert_override("openai", LLMProviderOverrideRequest(is_enabled=True))
    await peer.refresh_llm_provider_overrides()
    assert peer.get_llm_provider_override("openai").is_enabled is True

    await admin.upsert_override("openai", LLMProviderOverrideRequest(is_enabled=False))
    assert writer.get_llm_provider_override("openai").is_enabled is False
    clock += peer._OVERRIDE_REFRESH_INTERVAL_SECONDS
    assert peer.get_llm_provider_override("openai").is_enabled is True
    await asyncio.wait_for(peer._OVERRIDE_RECOVERY_TASK, timeout=5)
    assert peer.get_llm_provider_override("openai").is_enabled is False

    await admin.delete_override("openai")
    assert writer.get_llm_provider_override("openai") is None
    clock += peer._OVERRIDE_REFRESH_INTERVAL_SECONDS
    assert peer.get_llm_provider_override("openai").is_enabled is False
    await asyncio.wait_for(peer._OVERRIDE_RECOVERY_TASK, timeout=5)
    assert peer.get_llm_provider_override("openai") is None


@pytest.mark.asyncio
async def test_admin_patch_replaces_config_and_preserves_omitted_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit config replaces the object, while omitted model and key fields survive."""
    from tldw_Server_API.app.api.v1.schemas.admin_schemas import LLMProviderOverrideRequest
    from tldw_Server_API.app.services import admin_llm_providers_service as admin

    await _open_sqlite_override_repo(tmp_path, monkeypatch)
    await admin.upsert_override(
        "openai",
        LLMProviderOverrideRequest(
            is_enabled=False,
            allowed_models=[" model-a ", "", "model-b"],
            api_key="fixture-only",
            config={"default_model": "model-a", "temperature": 1},
        ),
    )
    changed = await admin.upsert_override("openai", LLMProviderOverrideRequest(config={"default_model": "model-b"}))
    assert changed.config == {"default_model": "model-b"}
    assert changed.allowed_models == ["model-a", "model-b"]
    assert changed.is_enabled is False
    assert changed.has_api_key

    cleared = await admin.upsert_override("openai", LLMProviderOverrideRequest(allowed_models=[], clear_api_key=True))
    assert cleared.allowed_models is None
    assert not cleared.has_api_key
    assert cleared.api_key_hint is None
    assert cleared.config == changed.config
    assert cleared.is_enabled is False
