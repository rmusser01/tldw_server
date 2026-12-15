"""Connector JSON documents keep the same API and repository shapes on both supported databases."""

from __future__ import annotations

import base64
import json
from datetime import datetime
from secrets import token_bytes, token_urlsafe
from types import SimpleNamespace

import aiosqlite
import httpx
import pytest
from fastapi import FastAPI

from tldw_Server_API.app.api.v1.endpoints import connectors as api
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.External_Sources import connectors_service as svc

pytest_plugins = ["tldw_Server_API.tests._plugins.authnz_isolated_fixtures"]
pytestmark = [pytest.mark.asyncio, pytest.mark.integration]

OWNER = 42
DOCUMENT = {"details": [None, {}, ["text", "null", '{"nested":false}', 0, True]], "unicode": "Zürich"}


async def account(db, **metadata):
    return await svc.create_account(
        db,
        user_id=OWNER,
        provider="notion",
        display_name="Synthetic workspace",
        email=None,
        tokens={"access_token": token_urlsafe(18), **metadata},
    )


async def legacy_source(db):
    account_id = (await account(db))["id"]
    sql = "INSERT INTO external_sources (account_id, provider, remote_id, type) VALUES ($1, 'notion', 'root', 'page') RETURNING id"
    if isinstance(db, aiosqlite.Connection):
        return (await (await db.execute(sql.replace("$1", "?"), (account_id,))).fetchone())[0]
    return await db.fetchval(sql, account_id)


async def source_api(db):
    acct = await account(db)
    policy = {"enabled_providers": ["notion"], "quotas_per_role": {"admin": {"max_jobs_per_day": 7}}}
    assert (await svc.upsert_policy(db, OWNER, policy))["quotas_per_role"] == policy["quotas_per_role"]
    assert (await svc.get_policy(db, OWNER))["quotas_per_role"] == policy["quotas_per_role"]

    app = FastAPI()
    app.include_router(api.router)
    app.dependency_overrides[api.get_db_transaction] = lambda: db
    app.dependency_overrides[api.get_login_db_connection] = lambda: db
    app.dependency_overrides[api.get_auth_principal] = lambda: SimpleNamespace(user_id=OWNER)
    app.dependency_overrides[api.get_org_policy_from_principal] = lambda: policy
    options = {"recursive": False, "include_types": ["note", "text"], "export_format_overrides": {"note": "md"}}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/connectors/sources",
            json={
                "account_id": acct["id"],
                "provider": "notion",
                "type": "page",
                "remote_id": "test",
                "options": options,
            },
        )
        assert response.status_code == 200, response.text
        created = response.json()
        assert created["options"]["include_types"] == options["include_types"]
        sid = created["id"]
        assert (await svc.get_source_by_id(db, OWNER, sid))["options"] == options
        assert (await client.get("/connectors/sources")).json()[0]["options"] == created["options"]
        patched = await client.patch(f"/connectors/sources/{sid}", json={"options": {"include_types": []}})
        assert patched.status_code == 200 and patched.json()["options"]["include_types"] == []
        await svc.update_source(db, OWNER, sid, options={})
        assert (await svc.list_sources(db, OWNER))[0]["options"] == {}
        assert await svc.get_source_by_id(db, OWNER + 1, sid) is None
        assert not await svc.list_sources(db, OWNER + 1)


async def account_documents(db):
    acct = await account(db, workspace=DOCUMENT)
    aid = acct["id"]
    assert (await svc.get_account_for_user(db, OWNER, aid))["provider_metadata"] == {"workspace": DOCUMENT}
    assert (await svc.get_account_tokens(db, OWNER, aid))["workspace"] == DOCUMENT
    assert await svc.update_account_tokens(db, OWNER, aid, {"access_token": token_urlsafe(18), "selection": {}})
    refreshed = await svc.get_account_for_user(db, OWNER, aid)
    assert refreshed["provider_metadata"] == {"workspace": DOCUMENT, "selection": {}}
    assert await svc.get_account_for_user(db, OWNER + 1, aid) is None


async def oauth_registration(db):
    state = token_urlsafe(15)
    await svc.create_oauth_state(db, OWNER, "notion", state, {"context": DOCUMENT})
    sql = "SELECT metadata FROM external_oauth_state WHERE state = $1"
    if isinstance(db, aiosqlite.Connection):
        raw = (await (await db.execute(sql.replace("$1", "?"), (state,))).fetchone())[0]
    else:
        raw = await db.fetchval(sql, state)
    envelope = json.loads(raw)
    assert envelope["_enc"] == "aesgcm:v1" and "context" not in envelope
    assert svc._unprotect_oauth_state_metadata(raw) == {"context": DOCUMENT}
    if isinstance(db, aiosqlite.Connection):
        assert (await svc.consume_oauth_state(db, user_id=OWNER, provider="notion", state=state))["metadata"] == {
            "context": DOCUMENT
        }


async def webhook_documents(db):
    sid = await legacy_source(db)
    state = await svc.upsert_source_sync_state(
        db, source_id=sid, webhook_subscription_id="subscription", webhook_metadata=DOCUMENT
    )
    assert state["webhook_metadata"] == DOCUMENT
    hooked = await svc.get_source_by_webhook_subscription(db, provider="notion", subscription_id="subscription")
    assert hooked["webhook_metadata"] == DOCUMENT and hooked["options"] == {}
    assert (await svc.list_sources_for_scheduler(db))[0]["webhook_metadata"] == DOCUMENT
    assert (await svc.upsert_source_sync_state(db, source_id=sid, webhook_metadata={}))["webhook_metadata"] == {}


async def reference_documents(db):
    sid = await legacy_source(db)
    fields = {
        "source_id": sid,
        "provider": "zotero",
        "provider_item_key": "ref",
        "provider_library_id": None,
        "collection_key": None,
        "collection_name": None,
        "provider_version": None,
        "provider_updated_at": None,
        "media_id": None,
        "dedupe_match_reason": None,
    }
    document = {**DOCUMENT, "collection_name": "Archive"}
    result = await svc.upsert_reference_item_binding(db, **fields, raw_reference_metadata=document)
    assert result["raw_reference_metadata"] == document and result["collection_name"] == "Archive"
    if isinstance(db, aiosqlite.Connection):
        stored_type = await (
            await db.execute("SELECT json_type(raw_reference_metadata) FROM external_reference_items")
        ).fetchone()
        assert stored_type[0] == "object"
    else:
        assert (
            await db.fetchval("SELECT jsonb_typeof(raw_reference_metadata) FROM external_reference_items") == "object"
        )
    assert (await svc.list_reference_items_for_source(db, source_id=sid))[0]["raw_reference_metadata"] == document
    result = await svc.upsert_reference_item_binding(db, **fields, raw_reference_metadata=None)
    assert result["raw_reference_metadata"] == document


async def item_and_event_documents(db):
    sid = await legacy_source(db)
    # PostgreSQL TIMESTAMP and SQLite TEXT use their native values independently of JSON.
    seen = "2026-01-02 00:00:00" if isinstance(db, aiosqlite.Connection) else datetime(2026, 1, 2)
    fields = {"source_id": sid, "provider": "notion", "external_id": "page", "last_seen_at": seen}
    item = await svc.upsert_external_item_binding(db, **fields, provider_metadata=DOCUMENT)
    assert item["provider_metadata"] == DOCUMENT
    assert (await svc.upsert_external_item_binding(db, **fields, provider_metadata=None))[
        "provider_metadata"
    ] == DOCUMENT
    event = await svc.record_item_event(db, external_item_id=item["id"], event_type="observed", payload=DOCUMENT)
    assert event["payload_json"] == DOCUMENT
    empty = await svc.record_item_event(db, external_item_id=item["id"], event_type="observed")
    assert empty["payload_json"] == {}


async def legacy_null_documents(db):
    sid = await legacy_source(db)
    source = await svc.get_source_by_id(db, OWNER, sid)
    assert source["options"] == {}
    await db.execute("UPDATE external_sources SET options='null'")
    await db.execute("UPDATE external_accounts SET provider_metadata='null'")
    assert (await svc.get_source_by_id(db, OWNER, sid))["options"] == {}
    assert (await svc.list_sources(db, OWNER))[0]["options"] == {}
    assert (await svc.list_sources_for_scheduler(db))[0]["options"] == {}
    assert (await svc.get_account_for_user(db, OWNER, source["account_id"]))["provider_metadata"] == {}


async def partial_updates_keep_native_documents(db):
    sid = await legacy_source(db)
    aid = (await svc.get_source_by_id(db, OWNER, sid))["account_id"]
    await svc.upsert_source_sync_state(db, source_id=sid, webhook_metadata={"existing": True})

    async def query(sql, *args):
        if isinstance(db, aiosqlite.Connection):
            return await (await db.execute(sql.replace("$", "?"), args)).fetchone()
        return await db.fetchrow(sql, *args)

    seen = "2026-01-02 00:00:00" if isinstance(db, aiosqlite.Connection) else datetime(2026, 1, 2)
    item = {"source_id": sid, "provider": "notion", "external_id": "legacy", "last_seen_at": seen}
    reference = {
        "source_id": sid,
        "provider": "zotero",
        "provider_item_key": "legacy",
        "provider_library_id": None,
        "collection_key": None,
        "collection_name": None,
        "provider_version": "2",
        "provider_updated_at": None,
        "media_id": None,
        "dedupe_match_reason": None,
        "raw_reference_metadata": None,
    }
    await svc.upsert_external_item_binding(db, **item)
    await svc.upsert_reference_item_binding(db, **reference)
    for raw in (None, "null", '"legacy text"', '["first", null, {}]', "[]", "false", "0"):
        await query("UPDATE external_source_sync_state SET webhook_metadata=$1 WHERE source_id=$2", raw, sid)
        await query("UPDATE external_sources SET options=$1 WHERE id=$2", raw, sid)
        await query("UPDATE external_accounts SET provider_metadata=$1 WHERE id=$2", raw, aid)
        await query("UPDATE external_items SET provider_metadata=$1 WHERE source_id=$2", raw, sid)
        await query("UPDATE external_reference_items SET raw_reference_metadata=$1 WHERE source_id=$2", raw, sid)
        state = await svc.upsert_source_sync_state(db, source_id=sid, cursor="advance")
        assert state["webhook_metadata"] == {} and state["cursor"] == "advance"
        assert (await svc.update_source(db, OWNER, sid, enabled=False))["options"] == {}
        assert await svc.update_account_tokens(db, OWNER, aid, {"access_token": token_urlsafe(18)})
        await svc.upsert_external_item_binding(db, **item, name="renamed")
        await svc.upsert_reference_item_binding(db, **reference)
        row = await query(
            """SELECT st.webhook_metadata, s.options, a.provider_metadata, i.provider_metadata, r.raw_reference_metadata
               FROM external_source_sync_state st
               JOIN external_sources s ON s.id=st.source_id JOIN external_accounts a ON a.id=s.account_id
               JOIN external_items i ON i.source_id=s.id JOIN external_reference_items r ON r.source_id=s.id
               WHERE st.source_id=$1""",
            sid,
        )
        for stored in row:
            assert (stored is None) == (raw is None)
            if raw is not None:
                assert json.loads(stored) == json.loads(raw)


CASES = [
    source_api,
    account_documents,
    oauth_registration,
    webhook_documents,
    reference_documents,
    item_and_event_documents,
    legacy_null_documents,
    partial_updates_keep_native_documents,
]


@pytest.fixture(autouse=True)
def envelope_key(monkeypatch):
    monkeypatch.setenv("WORKFLOWS_ARTIFACT_ENC_KEY", base64.b64encode(token_bytes(32)).decode("ascii"))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
async def test_sqlite_connector_json(case, tmp_path):
    async with aiosqlite.connect(tmp_path / "connectors.db") as db:
        db.row_factory = aiosqlite.Row
        await case(db)


async def test_scheduler_normalizes_mapping_rows_like_positional_rows(tmp_path):
    async with aiosqlite.connect(tmp_path / "scheduler.db") as db:
        db.row_factory = aiosqlite.Row
        sid = await legacy_source(db)
        await svc.upsert_source_sync_state(db, source_id=sid, webhook_metadata=DOCUMENT)
        positional = await svc.list_sources_for_scheduler(db)
        db.row_factory = lambda cursor, values: dict(zip((col[0] for col in cursor.description), values, strict=True))
        mapping = await svc.list_sources_for_scheduler(db)
        assert mapping[0]["webhook_metadata"] == positional[0]["webhook_metadata"] == DOCUMENT
        assert mapping[0]["options"] == positional[0]["options"] == {}


@pytest.mark.postgres
@pytest.mark.parametrize("case", CASES, ids=lambda case: case.__name__)
async def test_postgres_connector_json(case, isolated_test_environment):
    _client, db_name = isolated_test_environment
    pool = DatabasePool()
    try:
        async with pool.acquire() as db:
            assert await db.fetchval("SELECT current_database()") == db_name
            await case(db)
    finally:
        await pool.close()
