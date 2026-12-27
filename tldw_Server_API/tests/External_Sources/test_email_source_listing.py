"""Exercise the Gmail overview across the two stores used by a request."""

from __future__ import annotations

import asyncio
from threading import Event
from types import SimpleNamespace

import aiosqlite
import pytest

from tldw_Server_API.app.api.v1.endpoints import email
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Connectors_DB import ensure_connectors_tables
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.runtime.session import MediaDbSession
from tldw_Server_API.app.core.External_Sources import connectors_service

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
async def stores(request, tmp_path, monkeypatch):
    monkeypatch.setitem(email.settings, "EMAIL_GMAIL_CONNECTOR_ENABLED", True)
    postgres = request.param == "postgres"
    if postgres:
        import asyncpg

        config = request.getfixturevalue("pg_database_config")
        auth = await asyncpg.connect(request.getfixturevalue("pg_temp_db")["dsn"])
        backend = DatabaseBackendFactory.create_backend(config)
    else:
        auth = await aiosqlite.connect(tmp_path / "connectors.db")
        backend = None
    path = ":memory:" if postgres else str(tmp_path / "media.db")
    media = MediaDatabase(path, client_id="42", backend=backend)
    try:
        await ensure_connectors_tables(auth, is_postgres=postgres)
        await auth.execute(
            "INSERT INTO external_accounts (id, user_id, provider) VALUES (1, 42, 'gmail'), (2, 43, 'gmail'), (3, 42, 'drive')"
        )
        query = "INSERT INTO external_sources (id, account_id, provider, remote_id, type) VALUES "
        query += "($1, $2, $3, $4, 'label')" if postgres else "(?, ?, ?, ?, 'label')"
        await auth.executemany(
            query,
            [(i, 1, "\tGMail \n" if i == 1 else "gmail", str(i)) for i in range(1, 101)]
            + [(101, 2, "gmail", "other"), (102, 3, "drive", "folder")],
        )
        if not postgres:
            await auth.commit()
        yield auth, MediaDbSession(path, "42", media)
    finally:
        await auth.close()
        media.close_connection()
        if backend is not None:
            backend.get_pool().close_all()


async def test_sources_filter_before_hydration_and_batch_states(stores, monkeypatch) -> None:
    auth, session = stores
    media = session.database
    for owner, provider, key, cursor in [
        ("42", "gmail", "1", "first"),
        ("42", "gmail", "100", "last"),
        ("43", "gmail", "2", "other owner"),
        ("42", "drive", "3", "other provider"),
    ]:
        media.mark_email_sync_run_succeeded(tenant_id=owner, provider=provider, source_key=key, cursor=cursor)

    queries = []
    hydrated = []
    execute = media._execute_with_connection
    decode = connectors_service._source_row

    def record_query(conn, query, params=None):
        if "email_sources" in query or "email_sync_state" in query:
            queries.append(query)
        return execute(conn, query, params)

    def record_source(row):
        source = decode(row)
        hydrated.append(source["id"])
        return source

    monkeypatch.setattr(media, "_execute_with_connection", record_query)
    monkeypatch.setattr(connectors_service, "_source_row", record_source)
    result = await email.list_email_sources(db=auth, principal=SimpleNamespace(user_id=42), media_db=session)
    rows = result["items"]
    assert result["total"] == 100  # nosec B101
    assert [row["id"] for row in rows] == list(range(100, 0, -1))  # nosec B101
    assert rows[0]["sync"]["cursor"] == "last"  # nosec B101
    assert rows[-1]["sync"]["cursor"] == "first"  # nosec B101
    assert all(row["sync"]["state"] == "never_synced" for row in rows[1:-1])  # nosec B101
    assert len(queries) == 1  # nosec B101
    assert hydrated == list(range(100, 0, -1))  # nosec B101


async def test_delayed_state_read_allows_other_requests_to_progress(stores, monkeypatch) -> None:
    auth, session = stores
    media = session.database
    media.mark_email_sync_run_succeeded(tenant_id="42", provider="gmail", source_key="100", cursor="synced-100")
    execute = media._execute_with_connection
    loop = asyncio.get_running_loop()
    resumed = Event()
    observed = []

    def delayed(conn, query, params=None):
        if not observed and "email_sources" in query:
            loop.call_soon_threadsafe(resumed.set)
            observed.append(resumed.wait(timeout=2))
        return execute(conn, query, params)

    monkeypatch.setattr(media, "_execute_with_connection", delayed)
    result = await email.list_email_sources(db=auth, principal=SimpleNamespace(user_id=42), media_db=session)
    assert observed == [True]  # nosec B101
    assert result["total"] == 100  # nosec B101
    assert result["items"][0]["sync"]["cursor"] == "synced-100"  # nosec B101


async def test_non_offloadable_media_session_reads_inline_on_owning_connection(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(email.settings, "EMAIL_GMAIL_CONNECTOR_ENABLED", True)
    auth = await aiosqlite.connect(tmp_path / "connectors_inline.db")
    media = MediaDatabase(":memory:", client_id="42")
    session = MediaDbSession(":memory:", "42", media)
    try:
        assert not session.can_offload_read()  # nosec B101
        await ensure_connectors_tables(auth, is_postgres=False)
        await auth.execute("INSERT INTO external_accounts (id, user_id, provider) VALUES (1, 42, 'gmail')")
        await auth.execute(
            "INSERT INTO external_sources (id, account_id, provider, remote_id, type) VALUES (10, 1, 'gmail', 'lbl-10', 'label')"
        )
        await auth.commit()
        media.mark_email_sync_run_succeeded(tenant_id="42", provider="gmail", source_key="10", cursor="inline-cursor")

        result = await email.list_email_sources(db=auth, principal=SimpleNamespace(user_id=42), media_db=session)
        assert result["total"] == 1  # nosec B101
        assert result["items"][0]["sync"]["cursor"] == "inline-cursor"  # nosec B101
    finally:
        await auth.close()
        media.close_connection()


async def test_bulk_read_chunks_keys_and_does_not_return_unrequested_states(stores, monkeypatch) -> None:
    _, session = stores
    media = session.database
    for key in ("500", "501", "1001", "1002"):
        media.mark_email_sync_run_succeeded(tenant_id="42", provider="gmail", source_key=key, cursor=key)

    batch_sizes = []
    fetch = media._fetchall_with_connection

    def record_batch(conn, query, params):
        batch_sizes.append(len(params) - 2)
        return fetch(conn, query, params)

    monkeypatch.setattr(media, "_fetchall_with_connection", record_batch)
    assert not media.get_email_sync_states(provider="gmail", tenant_id="42", source_keys=[])  # nosec B101
    states = media.get_email_sync_states(
        provider="gmail", tenant_id="42", source_keys=[str(i) for i in range(1, 1002)] + ["501"]
    )
    assert {key: state["cursor"] for key, state in states.items()} == {  # nosec B101
        "500": "500",
        "501": "501",
        "1001": "1001",
    }
    assert batch_sizes == [500, 500, 1]  # nosec B101
