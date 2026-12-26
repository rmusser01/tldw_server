"""Global VN profiles are shared by the policy and script APIs on each AuthNZ database."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from urllib.parse import parse_qsl, urlencode, urlsplit

import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import get_chacha_db_for_user
from tldw_Server_API.app.api.v1.endpoints import vn_capabilities, vn_policy, vn_scripts
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool, get_db_pool
from tldw_Server_API.app.core.AuthNZ.exceptions import TransactionError
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User, get_request_user
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.VNPolicy_DB import (
    LOCAL_DEFAULT_POLICY_DEFINITION,
    STORY_DEFAULT_GENERATION_DEFINITION,
    VN_PROFILE_DEFINITION_SCHEMA_POSTGRES_STATEMENTS,
    VNPolicyProfileStore,
)
from tldw_Server_API.app.services import admin_data_ops_service

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def pool_settings(request, tmp_path):
    if request.param == "postgres":
        _, name = request.getfixturevalue("isolated_test_environment")
        return DatabasePool(), name
    return DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'auth.db'}")), None


@pytest.fixture
async def pool(pool_settings):
    pool, name = pool_settings
    await pool.initialize()
    if name:
        assert await pool.fetchval("SELECT current_database()") == name
    try:
        yield pool
    finally:
        await pool.close()


@asynccontextmanager
async def api_client(tmp_path, pool):
    per_user = CharactersRAGDB(str(tmp_path / "chacha.db"), client_id="vn-profile-test")
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(vn_policy.router)
    app.include_router(vn_scripts.router)
    user = User(id=42, username="profile-reader", role="user")
    app.dependency_overrides[get_request_user] = lambda: user
    app.dependency_overrides[get_chacha_db_for_user] = lambda: per_user
    app.dependency_overrides[get_db_pool] = lambda: pool
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://vn") as client:
            yield client, user
    finally:
        per_user.close_connection()


@asynccontextmanager
async def public_client(pool):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(vn_capabilities.router, prefix="/api/v1/vn")
    app.dependency_overrides[get_db_pool] = lambda: pool
    app.dependency_overrides[get_request_user] = lambda: pytest.fail("Discovery required a user")
    app.dependency_overrides[get_chacha_db_for_user] = lambda: pytest.fail("Discovery opened a user database")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://vn") as client:
        yield client


@pytest.mark.parametrize(
    ("route", "field", "definition", "defaults"),
    [
        (
            "profiles",
            "visible_policy_profiles",
            {"definition": LOCAL_DEFAULT_POLICY_DEFINITION},
            [
                {"id": "local_default", "name": "Local Default", "visible": True},
                {"id": "strict_hosted", "name": "Strict Hosted", "visible": True},
            ],
        ),
        (
            "generation-profiles",
            "visible_generation_profiles",
            STORY_DEFAULT_GENERATION_DEFINITION,
            [{"id": "story_default", "name": "Story Default", "visible": True}],
        ),
    ],
)
async def test_public_discovery_tracks_profile_visibility(pool, tmp_path, route, field, definition, defaults):
    path = f"/vn-policy/{route}"
    payload = {"profile_id": "custom", "display_name": "New", "description": "Private details", **definition}
    async with public_client(pool) as public, api_client(tmp_path, pool) as (api, user):

        async def summaries():
            response = await public.get("/api/v1/vn/vn-capabilities")
            return response.raise_for_status().json()[field]

        assert await summaries() == defaults
        assert (await api.post(path, json=payload)).status_code == 403
        user.is_admin = True
        assert (await api.post(path, json=payload)).status_code == 201
        assert await summaries() == [*defaults, {"id": "custom", "name": "New", "visible": True}]

        (await api.patch(f"{path}/custom", json={"display_name": "Renamed"})).raise_for_status()
        items = (await api.get(path)).raise_for_status().json()["items"]
        assert await summaries() == [
            {"id": item["profile_id"], "name": item["display_name"], "visible": True} for item in items
        ]
        assert (await api.delete(f"{path}/custom")).status_code == 204
        assert await summaries() == defaults


async def test_public_discovery_includes_profiles_beyond_default_page(pool):
    store = await VNPolicyProfileStore.for_pool(pool)
    for i in range(50):
        await store.create_policy_profile(
            profile_id=f"custom_{i:02}", display_name=f"Custom {i}", definition=LOCAL_DEFAULT_POLICY_DEFINITION
        )

    async with public_client(pool) as public:
        response = await public.get("/api/v1/vn/vn-capabilities")
    profiles = response.raise_for_status().json()["visible_policy_profiles"]
    assert [p["id"] for p in profiles] == ["local_default", "strict_hosted", *(f"custom_{i:02}" for i in range(50))]


async def test_profile_crud_and_script_resolution(pool, tmp_path):
    async with api_client(tmp_path, pool) as (api, user):
        for route, builtin, custom, definition in [
            ("profiles", "local_default", "custom_policy", {"definition": LOCAL_DEFAULT_POLICY_DEFINITION}),
            ("generation-profiles", "story_default", "custom_generation", STORY_DEFAULT_GENERATION_DEFINITION),
        ]:
            path = f"/vn-policy/{route}"
            assert builtin in {p["profile_id"] for p in (await api.get(path)).raise_for_status().json()["items"]}
            assert (await api.get(f"{path}/{builtin}")).raise_for_status().json()["builtin"]
            payload = {"profile_id": custom, "display_name": custom, **definition}
            assert (await api.post(path, json=payload)).status_code == 403
            user.is_admin = True
            assert (await api.delete(f"{path}/{builtin}")).status_code == 400
            assert (await api.post(path, json=payload)).status_code == 201
            assert (await api.patch(f"{path}/{custom}", json={"display_name": "edited"})).json()["version"] == 2
            user.is_admin = False

        script = {
            "title": "Story",
            "primary_asset_pack_id": 1,
            "policy_profile_id": "custom_policy",
            "generation_profile_id": "custom_generation",
        }
        assert (await api.post("/vn-scripts/scripts", json=script)).status_code == 201
        user.is_admin = True
        store = VNPolicyProfileStore(pool)
        for route, custom, find, list_profiles, history in [
            (
                "profiles",
                "custom_policy",
                store.get_policy_profile,
                store.list_policy_profiles,
                store.list_policy_profile_versions,
            ),
            (
                "generation-profiles",
                "custom_generation",
                store.get_generation_profile,
                store.list_generation_profiles,
                store.list_generation_profile_versions,
            ),
        ]:
            path = f"/vn-policy/{route}"
            assert (await api.delete(f"{path}/{custom}")).status_code == 204
            assert (await api.get(f"{path}/{custom}")).status_code == 404
            assert custom not in {p["profile_id"] for p in (await api.get(path)).raise_for_status().json()["items"]}
            assert (await find(custom, include_disabled=True))["disabled"]
            profiles, _ = await list_profiles(include_disabled=True)
            assert custom in {profile["profile_id"] for profile in profiles}
            assert [v["version"] for v in await history(custom)] == [1, 2]
        for disabled in [{"policy_profile_id": "local_default"}, {"generation_profile_id": "story_default"}]:
            assert (await api.post("/vn-scripts/scripts", json=script | disabled)).status_code == 400


async def test_warm_policy_and_script_requests_skip_schema_and_builtin_probes(pool, tmp_path, monkeypatch):
    async with api_client(tmp_path, pool) as (api, _):
        await VNPolicyProfileStore(pool).initialize()
        (await api.get("/vn-policy/profiles")).raise_for_status()
        statements = []
        transaction = pool.transaction
        fetchone = pool.fetchone

        @asynccontextmanager
        async def watch_transaction(*args, **kwargs):
            statements.append("initialization transaction")
            async with transaction(*args, **kwargs) as conn:
                yield conn

        async def watch_fetchone(sql, *args):
            if "WHERE profile_id = ?" in sql and "disabled" not in sql:
                statements.append(sql)
            return await fetchone(sql, *args)

        monkeypatch.setattr(pool, "transaction", watch_transaction)
        monkeypatch.setattr(pool, "fetchone", watch_fetchone)
        profiles_response = await api.get("/vn-policy/generation-profiles")
        profiles_response.raise_for_status()
        profile_items = profiles_response.json().get("items") or profiles_response.json().get("profiles") or []
        assert "story_default" in {item["profile_id"] for item in profile_items}
        script_response = await api.post(
            "/vn-scripts/scripts", json={"title": "Fresh", "primary_asset_pack_id": 1}
        )
        script_response.raise_for_status()
        assert script_response.json()["title"] == "Fresh"
        assert statements == []


async def test_concurrent_cold_initialization_has_one_history_per_builtin(pool, monkeypatch, tmp_path):
    second_pool = DatabasePool(pool.settings)
    await second_pool.initialize()
    barrier = asyncio.Barrier(2)
    original = VNPolicyProfileStore.get_policy_profile

    async def overlap_absent_seed(store, profile_id, **kwargs):
        result = await original(store, profile_id, **kwargs)
        if result is None and profile_id == "local_default" and kwargs.get("include_disabled"):
            await asyncio.wait_for(barrier.wait(), timeout=5)
        return result

    monkeypatch.setattr(VNPolicyProfileStore, "get_policy_profile", overlap_absent_seed)
    try:
        async with api_client(tmp_path, pool) as (one, _), api_client(tmp_path, second_pool) as (two, _):
            responses = await asyncio.gather(
                one.get("/vn-policy/profiles"),
                two.post("/vn-scripts/scripts", json={"title": "Cold", "primary_asset_pack_id": 1}),
            )
            assert [r.status_code for r in responses] == [200, 201]
        store = VNPolicyProfileStore(pool)
        for kind in ["local_default", "strict_hosted"]:
            assert [v["version"] for v in await store.list_policy_profile_versions(kind)] == [1]
        assert [v["version"] for v in await store.list_generation_profile_versions("story_default")] == [1]
    finally:
        await second_pool.close()


@pytest.mark.postgres
async def test_waiting_postgres_initializers_see_committed_builtins_under_repeatable_read(
    isolated_test_environment, tmp_path,
):
    _, name = isolated_test_environment
    url = urlsplit(DatabasePool().settings.DATABASE_URL)
    options = dict(parse_qsl(url.query), default_transaction_isolation="repeatable read")
    settings = Settings(AUTH_MODE="multi_user", DATABASE_URL=url._replace(query=urlencode(options)).geturl())
    first, second = DatabasePool(settings), DatabasePool(settings)
    try:
        for pool in (first, second):
            assert await pool.fetchval("SELECT current_database()") == name
        async with api_client(tmp_path, first) as (policy, _), api_client(tmp_path, second) as (scripts, _):
            async with first.transaction() as holder:
                await holder.execute("SELECT pg_advisory_xact_lock(hashtextextended('vn_profile_definitions', 0))")
                requests = asyncio.gather(
                    policy.get("/vn-policy/profiles/local_default"),
                    scripts.post("/vn-scripts/scripts", json={"title": "Cold", "primary_asset_pack_id": 1}),
                    return_exceptions=True,
                )
                # Both transactions must have started before either can seed the catalog.
                for _ in range(500):
                    waiting = await holder.fetchval(
                        "SELECT COUNT(*) FROM pg_locks WHERE locktype='advisory' AND NOT granted "
                        "AND database=(SELECT oid FROM pg_database WHERE datname=current_database())"
                    )
                    if waiting == 2:
                        break
                    await asyncio.sleep(0.01)
            responses = await requests
            assert waiting == 2
            assert [r.status_code if isinstance(r, httpx.Response) else r for r in responses] == [200, 201]
        assert await first.fetchval("SELECT COUNT(*) FROM vn_policy_profile_versions") == 2
        assert await second.fetchval("SELECT COUNT(*) FROM vn_generation_profile_versions") == 1
        assert await first.fetchval("SELECT current_setting('transaction_isolation')") == "repeatable read"
    finally:
        await first.close()
        await second.close()


async def test_failed_seed_retries_same_store_without_overwriting_legacy_history(pool, monkeypatch):
    prior = VNPolicyProfileStore(pool)
    await prior.initialize()
    await prior.create_policy_profile(
        profile_id="legacy", display_name="v1", definition=LOCAL_DEFAULT_POLICY_DEFINITION, created_by_user_id=42
    )
    await prior.update_policy_profile("legacy", display_name="v2", updated_by_user_id=42)
    await prior.disable_policy_profile("legacy", updated_by_user_id=42)
    await pool.execute("DELETE FROM vn_policy_profile_versions WHERE profile_id='local_default'")
    await pool.execute("DELETE FROM vn_policy_profiles WHERE profile_id='local_default'")
    await pool.execute("DELETE FROM vn_generation_profile_versions WHERE profile_id='story_default'")
    await pool.execute("DELETE FROM vn_generation_profiles WHERE profile_id='story_default'")
    fresh = VNPolicyProfileStore(pool)

    insert_history = fresh._insert_version_row

    async def fail_history(*args, **kwargs):
        if kwargs["profile_id"] == "story_default":
            raise OSError("seed history write failed")
        await insert_history(*args, **kwargs)

    with monkeypatch.context() as failure:
        failure.setattr(fresh, "_insert_version_row", fail_history)
        with pytest.raises(TransactionError):
            await fresh.initialize()
    assert await pool.fetchval("SELECT COUNT(*) FROM vn_policy_profiles WHERE profile_id='local_default'") == 0
    assert await pool.fetchval("SELECT COUNT(*) FROM vn_policy_profile_versions WHERE profile_id='local_default'") == 0
    await fresh.initialize()
    assert await fresh.get_generation_profile("story_default", include_disabled=True)
    assert [v["version"] for v in await fresh.list_generation_profile_versions("story_default")] == [1]
    assert (await fresh.get_policy_profile("legacy", include_disabled=True))["disabled"]
    assert [v["display_name"] for v in await fresh.list_policy_profile_versions("legacy")] == ["v1", "v2"]


@pytest.mark.parametrize("close_pool", [False, True], ids=["active-pool", "closed-pool"])
async def test_reused_store_initializes_replaced_sqlite_file(tmp_path, close_pool, monkeypatch):
    path = tmp_path / "pool.db"
    pool = DatabasePool(Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{path}"))
    try:
        async with api_client(tmp_path, pool) as (api, _):
            (await api.get("/vn-policy/profiles")).raise_for_status()
            if close_pool:
                await pool.close()
            path.rename(tmp_path / "retired.db")
            transactions = 0
            transaction = pool.transaction

            @asynccontextmanager
            async def counted_transaction(*args, **kwargs):
                nonlocal transactions
                transactions += 1
                async with transaction(*args, **kwargs) as conn:
                    yield conn

            monkeypatch.setattr(pool, "transaction", counted_transaction)
            (await api.get("/vn-policy/profiles/local_default")).raise_for_status()
            assert await pool.fetchval("SELECT COUNT(*) FROM vn_policy_profile_versions") == 2
            (await api.get("/vn-policy/profiles")).raise_for_status()
            assert transactions == 1
    finally:
        await pool.close()


@pytest.mark.parametrize("missing", ["tables", "builtins"])
@pytest.mark.parametrize("first_reader", ["policy", "scripts"])
async def test_warm_workers_reinitialize_profiles_after_in_place_sqlite_restore(
    tmp_path, monkeypatch, missing, first_reader,
):
    target = tmp_path / "live.db"
    settings = Settings(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{target}")
    monkeypatch.setattr(admin_data_ops_service, "get_settings", lambda: settings)
    monkeypatch.setenv("TLDW_DB_BACKUP_PATH", str(tmp_path / "backups"))
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    first, second = DatabasePool(settings), DatabasePool(settings)
    try:
        await first.initialize()
        if missing == "builtins":
            store = VNPolicyProfileStore(first)
            await store.create_policy_profile(
                profile_id="legacy", display_name="Old policy", definition=LOCAL_DEFAULT_POLICY_DEFINITION,
                created_by_user_id=42,
            )
            await first.execute("DELETE FROM vn_policy_profile_versions WHERE profile_id='local_default'")
            await first.execute("DELETE FROM vn_policy_profiles WHERE profile_id='local_default'")
            await first.execute("DELETE FROM vn_generation_profile_versions WHERE profile_id='story_default'")
            await first.execute("DELETE FROM vn_generation_profiles WHERE profile_id='story_default'")
        snapshot = admin_data_ops_service.create_backup_snapshot(
            dataset="authnz", user_id=None, backup_type="full", max_backups=None,
        )

        async with api_client(tmp_path, first) as (policy, _), api_client(tmp_path, second) as (scripts, _):
            script = {"title": "Restored profiles", "primary_asset_pack_id": 1}
            (await policy.get("/vn-policy/profiles/local_default")).raise_for_status()
            (await scripts.post("/vn-scripts/scripts", json=script)).raise_for_status()
            inode = target.stat().st_ino
            admin_data_ops_service.restore_backup_snapshot(dataset="authnz", user_id=None, backup_id=snapshot.filename)
            assert target.stat().st_ino == inode
            if first_reader == "policy":
                assert (await policy.get("/vn-policy/profiles/local_default")).status_code == 200
            else:
                assert (await scripts.post("/vn-scripts/scripts", json=script)).status_code == 201
            assert await first.fetchval("SELECT COUNT(*) FROM vn_generation_profile_versions") == 1
            assert await first.fetchval(
                "SELECT COUNT(*) FROM vn_policy_profile_versions WHERE profile_id='local_default'"
            ) == 1
            if missing == "builtins":
                assert await first.fetchval(
                    "SELECT display_name FROM vn_policy_profile_versions WHERE profile_id='legacy'"
                ) == "Old policy"
    finally:
        await first.close()
        await second.close()


@pytest.mark.postgres
@pytest.mark.parametrize("first_reader", ["policy", "scripts"])
async def test_warm_postgres_workers_reseed_recreated_profile_relations(
    isolated_test_environment, tmp_path, first_reader,
):
    import psycopg

    _, name = isolated_test_environment
    first, second = DatabasePool(), DatabasePool()
    try:
        for pool in (first, second):
            assert await pool.fetchval("SELECT current_database()") == name
        async with api_client(tmp_path, first) as (policy, _), api_client(tmp_path, second) as (scripts, _):
            url = "/vn-policy/generation-profiles/story_default"
            script = {"title": "Restored story", "primary_asset_pack_id": 1}
            (await policy.get(url)).raise_for_status()
            (await scripts.post("/vn-scripts/scripts", json=script)).raise_for_status()

            # pg_restore --clean recreates the tables present in its archive. This older
            # set of generation profiles contains no story_default definition or version.
            async with await psycopg.AsyncConnection.connect(first.settings.DATABASE_URL) as conn:
                identity = await conn.execute("SELECT current_database()")
                assert await identity.fetchone() == (name,)
                await conn.execute("DROP TABLE vn_generation_profile_versions, vn_generation_profiles")
                for statement in VN_PROFILE_DEFINITION_SCHEMA_POSTGRES_STATEMENTS:
                    await conn.execute(statement)
            if first_reader == "policy":
                assert (await policy.get(url)).status_code == 200
            else:
                assert (await scripts.post("/vn-scripts/scripts", json=script)).status_code == 201
            assert await first.fetchval("SELECT COUNT(*) FROM vn_generation_profile_versions") == 1
            assert await first.fetchval("SELECT COUNT(*) FROM vn_policy_profile_versions") == 2
    finally:
        await first.close()
        await second.close()


@pytest.mark.postgres
async def test_held_store_reinitializes_after_postgres_pool_reopens(isolated_test_environment, tmp_path):
    _, name = isolated_test_environment
    pool = DatabasePool()
    try:
        assert await pool.fetchval("SELECT current_database()") == name
        async with api_client(tmp_path, pool) as (api, _):
            (await api.get("/vn-policy/profiles")).raise_for_status()
            # Simulate opening a restored database missing a seed at the same URL.
            await pool.execute("DELETE FROM vn_generation_profile_versions WHERE profile_id='story_default'")
            await pool.execute("DELETE FROM vn_generation_profiles WHERE profile_id='story_default'")
            await pool.close()
            (await api.get("/vn-policy/generation-profiles/story_default")).raise_for_status()
            assert await pool.fetchval("SELECT COUNT(*) FROM vn_generation_profile_versions") == 1
    finally:
        await pool.close()
