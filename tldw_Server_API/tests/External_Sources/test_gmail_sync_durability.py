"""End-to-end Gmail checkpoint and replay with local transports and three SQLite stores."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import asynccontextmanager
from secrets import token_urlsafe
from types import SimpleNamespace

import aiosqlite
import httpx
import pytest

from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.External_Sources import connectors_service as sources
from tldw_Server_API.app.core.Jobs.manager import JobManager

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture
async def gmail_sync(tmp_path, monkeypatch):
    from tldw_Server_API.app.core import External_Sources, config
    from tldw_Server_API.app.core.AuthNZ import database, orgs_teams
    from tldw_Server_API.app.core.External_Sources import gmail
    from tldw_Server_API.app.services import connectors_worker as worker

    async with aiosqlite.connect(tmp_path / "sources.db") as db:
        db.row_factory = aiosqlite.Row
        db._is_sqlite = True

        @asynccontextmanager
        async def transaction():
            try:
                yield db
            except Exception:
                await db.rollback()
                raise
            else:
                if fixture.fail_next_commit:
                    fixture.fail_next_commit = False
                    await db.rollback()
                    raise sqlite3.OperationalError("private source commit diagnostic")
                await db.commit()

        account = await sources.create_account(
            db,
            user_id=42,
            provider="gmail",
            display_name="Synthetic",
            email="user@example.test",
            tokens={"access_token": token_urlsafe(20)},
        )
        source = await sources.create_source(
            db,
            account_id=account["id"],
            provider="gmail",
            remote_id="root",
            type_="label",
            path="/",
            options={},
        )
        media_path = tmp_path / "media.db"
        media = MediaDatabase(db_path=str(media_path), client_id="42")
        scope = {"provider": "gmail", "source_key": str(source["id"]), "tenant_id": "42"}
        fixture = SimpleNamespace(
            pages=[],
            ids=["m1", "m2"],
            message_fetches=[],
            start_cursors=[],
            replay_queries=[],
            history_failure=None,
            fault=None,
            fail_next_commit=False,
            mailbox_revision="20",
            body_revision="10",
            body_labels=["INBOX"],
            media=media,
            source=source["id"],
            scope=scope,
            db=db,
        )

        async def pool():
            return SimpleNamespace(transaction=transaction)

        async def memberships(*_a):
            return []

        async def transport(*, method, url, params=None, **_kwargs):
            if url.endswith("/history"):
                fixture.start_cursors.append(params["startHistoryId"])
                if fixture.history_failure is not None:
                    request = httpx.Request(method, url, params=params)
                    if fixture.history_failure == "offline":
                        raise httpx.ConnectError("offline fixture", request=request)
                    return httpx.Response(fixture.history_failure, request=request)
                page = int(params.get("pageToken", 0))
                history = fixture.pages[page] if fixture.pages else []
                result = {"history": history, "historyId": fixture.mailbox_revision}
                if page + 1 < len(fixture.pages):
                    result["nextPageToken"] = str(page + 1)
            elif url.endswith("/messages"):
                fixture.replay_queries.append((params or {}).get("q"))
                result = {"messages": [{"id": mid} for mid in fixture.ids]}
            else:
                mid = url.rsplit("/", 1)[1]
                fixture.message_fetches.append(mid)
                if mid not in fixture.ids:
                    return httpx.Response(404, request=httpx.Request(method, url))
                result = {
                    "id": mid,
                    "historyId": fixture.body_revision,
                    "snippet": f"body {mid}",
                    "labelIds": fixture.body_labels,
                }
            return httpx.Response(200, json=result, request=httpx.Request(method, url))

        def new_media(_user):
            opened = MediaDatabase(db_path=str(media_path), client_id="42")
            original_graph = opened.upsert_email_message_graph
            original_checkpoint = opened.mark_email_sync_run_succeeded
            original_reconcile = opened.reconcile_email_message_state

            def reconcile(**kwargs):
                if fixture.fault == "delete":
                    return {"applied": False, "reason": "delete_failed"}
                return original_reconcile(**kwargs)

            def graph(**kwargs):
                if fixture.fault == "graph" and kwargs["source_message_id"] == "m1":
                    raise DatabaseError("private graph driver diagnostic")
                return original_graph(**kwargs)

            def checkpoint(**kwargs):
                if fixture.fault == "checkpoint":
                    raise sqlite3.OperationalError("private checkpoint diagnostic")
                return original_checkpoint(**kwargs)

            opened.upsert_email_message_graph = graph
            opened.mark_email_sync_run_succeeded = checkpoint
            opened.reconcile_email_message_state = reconcile
            return opened

        monkeypatch.setattr(database, "get_db_pool", pool)
        monkeypatch.setattr(orgs_teams, "list_memberships_for_user", memberships)
        monkeypatch.setattr(External_Sources, "get_connector_by_name", lambda _: gmail.GmailConnector())
        monkeypatch.setattr(gmail, "afetch", transport)
        record_marker = sources.record_ingested_item

        async def marker(db, **kwargs):
            if fixture.fault == "marker" and kwargs["external_id"] == "m1":
                raise sqlite3.OperationalError("private revision marker diagnostic")
            await record_marker(db, **kwargs)
            if fixture.fault == "reservation":
                await sources.upsert_source_sync_state(db, source_id=fixture.source, active_job_id="successor")

        finish_source = sources.finish_source_sync_job

        async def finish(db, **kwargs):
            if fixture.fault == "source_finalize" and kwargs["outcome"] in {"success", "skipped"}:
                raise sqlite3.OperationalError("private source checkpoint diagnostic")
            state = await finish_source(db, **kwargs)
            if fixture.fault == "source_commit" and kwargs["outcome"] == "success":
                fixture.fail_next_commit = True
            return state

        monkeypatch.setattr(sources, "record_ingested_item", marker)
        monkeypatch.setattr(sources, "finish_source_sync_job", finish)
        monkeypatch.setattr(worker, "_create_connector_media_db", new_media)
        monkeypatch.setitem(config.settings, "EMAIL_NATIVE_PERSIST_ENABLED", True)
        monkeypatch.setenv("EMAIL_GMAIL_CONNECTOR_ENABLED", "true")
        monkeypatch.setenv("CONNECTORS_POLL_INTERVAL_SECONDS", "0.001")
        monkeypatch.setenv("JOBS_BACKEND", "sqlite")
        manager = JobManager(tmp_path / "jobs.db")
        fixture.manager = manager

        async def run():
            stop = asyncio.Event()
            job = manager.create_job(
                domain="connectors",
                queue="default",
                job_type="import",
                owner_user_id="42",
                payload={"source_id": source["id"], "user_id": 42},
            )
            acquire = manager.acquire_next_job

            def acquire_one(**kwargs):
                found = acquire(**kwargs)
                if found is None:
                    stop.set()
                return found

            with monkeypatch.context() as patch:
                patch.setattr(manager, "acquire_next_job", acquire_one)
                patch.setattr(worker, "JobManager", lambda: manager)
                await asyncio.wait_for(worker.run_connectors_worker(stop), timeout=10)
            return manager.get_job(int(job["id"]))

        fixture.run = run
        try:
            yield fixture
        finally:
            media.close_connection()


def history(record_id, message_id, kind, labels=()):
    message = {"id": message_id, "threadId": "thread"}
    return {"id": str(record_id), "messages": [message], kind: [{"message": message, "labelIds": list(labels)}]}


async def test_real_httpx_history_404_recovers_the_gmail_cursor(gmail_sync):
    g = gmail_sync
    assert (await g.run())["status"] == "completed"
    prior_cursor = g.media.get_email_sync_state(**g.scope)["cursor"]
    g.history_failure = 404
    g.body_revision = "30"
    result = await g.run()
    assert result["status"] == "completed"
    assert result["result"]["cursor_recovery"] == "bounded_replay"
    assert g.start_cursors == [prior_cursor]
    assert g.replay_queries[-1].startswith("newer_than:")
    assert g.media.get_email_sync_state(**g.scope)["cursor"] == "30"
    state = await sources.get_source_sync_state(g.db, source_id=g.source)
    assert state["active_job_id"] is None and not state["last_error"]


@pytest.mark.parametrize("failure", [429, "offline"], ids=["rate-limit", "connect"])
async def test_real_gmail_provider_failure_retries_via_durable_mailbox_backoff(gmail_sync, failure):
    g = gmail_sync
    assert (await g.run())["status"] == "completed"
    prior_cursor = g.media.get_email_sync_state(**g.scope)["cursor"]
    g.history_failure = failure
    failed_job = await g.run()
    assert failed_job["status"] == "failed"
    assert failed_job["error_code"] == "gmail_sync_failed"
    details = failed_job["error_stack"]
    assert (json.loads(details) if isinstance(details, str) else details)["reason"] == "run_exception"
    failed_mailbox = g.media.get_email_sync_state(**g.scope)
    assert failed_mailbox["cursor"] == prior_cursor and failed_mailbox["retry_backoff_count"] == 1
    state = await sources.get_source_sync_state(g.db, source_id=g.source)
    assert state["active_job_id"] is None and state["last_error"] == "run_exception"

    g.history_failure = None
    assert (await g.run())["result"]["skipped"] == "backoff_active"
    with g.media.transaction() as conn:
        conn.execute("UPDATE email_sync_state SET last_run_at='2000-01-01T00:00:00+00:00'")
    assert (await g.run())["status"] == "completed"
    mailbox = g.media.get_email_sync_state(**g.scope)
    assert mailbox["cursor"] == g.mailbox_revision and mailbox["retry_backoff_count"] == 0


@pytest.mark.parametrize("split", [False, True], ids=["one-page", "two-pages"])
@pytest.mark.parametrize("last_adds", [False, True], ids=["last-removes", "last-adds"])
async def test_mailbox_history_is_ordered_and_idempotent(gmail_sync, split, last_adds):
    g = gmail_sync
    assert (await g.run())["status"] == "completed"
    g.message_fetches.clear()
    add, remove = "labelsAdded", "labelsRemoved"
    events = [
        history(11, "m1", add, ["STARRED"]),
        history(12, "m1", add, ["WORK"]),
        history(13, "m1", remove if last_adds else add, ["INBOX"]),
        history(14, "m1", add if last_adds else remove, ["INBOX"]),
        history(15, "m2", "messagesAdded"),
        history(16, "m2", "messagesDeleted"),
    ]
    g.ids.remove("m2")
    g.pages = [events[:3], events[2:]] if split else [[*events[:3], *events[2:]]]
    g.pages[-1].append(events[-1])
    for _ in range(2):
        g.media.mark_email_sync_run_succeeded(**g.scope, cursor="10")
        assert (await g.run())["status"] == "completed"
        assert g.media.get_email_sync_state(**g.scope)["cursor"] == "20"
        rows, total = g.media.search_email_messages(tenant_id="42")
        assert total == 1
        detail = g.media.get_email_message_detail(email_message_id=rows[0]["email_message_id"], tenant_id="42")
        assert {label["label_name"] for label in detail["labels"]} == (
            {"STARRED", "WORK"} | ({"INBOX"} if last_adds else set())
        )
    assert g.message_fetches == []


async def test_mixed_history_row_fetches_only_real_and_summary_only_additions(gmail_sync):
    g = gmail_sync
    assert (await g.run())["status"] == "completed"
    g.message_fetches.clear()
    g.ids = ["m1", "added", "legacy"]
    g.body_revision = "20"
    g.pages = [
        [
            {
                "id": "20",
                "messages": [{"id": mid} for mid in ["m1", "m2", "added", "legacy"]],
                "labelsAdded": [{"message": {"id": "m1"}, "labelIds": ["STARRED"]}],
                "messagesDeleted": [{"message": {"id": "m2"}}],
                "messagesAdded": [{"message": {"id": "added"}}],
            }
        ]
    ]

    assert (await g.run())["status"] == "completed"
    assert sorted(g.message_fetches) == ["added", "legacy"]
    rows, count = g.media.search_email_messages(tenant_id="42")
    assert count == 3
    by_id = {row["source_message_id"]: row for row in rows}
    assert by_id.keys() == {"m1", "added", "legacy"}
    detail = g.media.get_email_message_detail(email_message_id=by_id["m1"]["email_message_id"], tenant_id="42")
    assert {label["label_name"] for label in detail["labels"]} == {"INBOX", "STARRED"}


@pytest.mark.parametrize("fault", ["graph", "marker", "checkpoint", "source_finalize"])
async def test_failed_materialization_or_checkpoint_retries_same_revision(gmail_sync, fault):
    g = gmail_sync
    await sources.upsert_source_sync_state(g.db, source_id=g.source, needs_full_rescan=True)
    g.fault = fault
    job = await g.run()
    assert job["status"] == "failed"
    counts = job["error_stack"]
    if isinstance(counts, str):
        counts = json.loads(counts)
    all_materialized = fault in {"checkpoint", "source_finalize"}
    assert (counts["processed"], counts["failed"], counts["total"]) == ((2, 0, 2) if all_materialized else (1, 1, 2))
    assert "private" not in job["last_error"]
    failed_state = g.media.get_email_sync_state(**g.scope)
    assert failed_state["cursor"] is None and failed_state["error_state"]
    source = await sources.get_source_sync_state(g.db, source_id=g.source)
    assert source["last_error"] and source["last_sync_failed_at"] and not source["last_sync_succeeded_at"]
    markers = await sources.list_external_items_for_source(g.db, source_id=g.source)
    assert {item["external_id"] for item in markers} == ({"m1", "m2"} if all_materialized else {"m2"})

    g.fault = None
    skipped = await g.run()
    assert skipped["result"]["skipped"] == "backoff_active"
    deferred = await sources.get_source_sync_state(g.db, source_id=g.source)
    assert deferred["last_error"] == source["last_error"] == failed_state["error_state"]
    assert deferred["retry_backoff_count"] == source["retry_backoff_count"]
    assert source["needs_full_rescan"] and deferred["needs_full_rescan"]
    assert not deferred["last_sync_succeeded_at"] and deferred["active_job_id"] is None
    with g.media.transaction() as conn:
        conn.execute("UPDATE email_sync_state SET last_run_at='2000-01-01T00:00:00+00:00'")
    retry = await g.run()
    assert retry["status"] == "completed"
    assert g.media.get_email_sync_state(**g.scope)["cursor"] == "10"
    assert g.media.search_email_messages(tenant_id="42")[1] == 2
    recovered = await sources.get_source_sync_state(g.db, source_id=g.source)
    assert recovered["last_sync_succeeded_at"] and not recovered["last_error"]


async def test_disabled_native_import_reports_success_without_graph(gmail_sync, monkeypatch):
    from tldw_Server_API.app.core import config

    g = gmail_sync
    monkeypatch.setitem(config.settings, "EMAIL_NATIVE_PERSIST_ENABLED", False)
    g.fault = "graph"
    job = await g.run()
    assert job["status"] == "completed" and job["result"]["processed"] == 2
    assert g.media.search_email_messages(tenant_id="42")[1] == 0
    assert g.media.get_email_sync_state(**g.scope)["cursor"] == "10"


async def test_preexisting_marker_does_not_hide_a_missing_native_row(gmail_sync, monkeypatch):
    from tldw_Server_API.app.core import config

    g = gmail_sync
    g.ids = ["m1"]
    monkeypatch.setitem(config.settings, "EMAIL_NATIVE_PERSIST_ENABLED", False)
    await g.run()
    monkeypatch.setitem(config.settings, "EMAIL_NATIVE_PERSIST_ENABLED", True)
    g.pages = [[history(11, "m1", "labelsAdded", ["INBOX"])]]
    result = await g.run()
    assert result["status"] == "completed" and result["result"]["processed"] == 1
    assert g.media.search_email_messages(tenant_id="42")[1] == 1


async def test_connector_job_endpoint_reports_partial_counts(gmail_sync, monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import connectors
    from tldw_Server_API.app.core.Jobs import manager

    g = gmail_sync
    g.fault = "graph"
    failed = await g.run()
    monkeypatch.setattr(manager, "JobManager", lambda: g.manager)
    response = await connectors.get_job_status(failed["id"], principal=SimpleNamespace(user_id=42))
    assert response["status"] == "failed"
    assert response["result"]["processed"] == response["result"]["failed"] == 1
    assert response["result"]["total"] == 2


async def test_message_fetch_cannot_advance_beyond_enumerated_mailbox_history(gmail_sync):
    g = gmail_sync
    await g.run()
    g.ids.append("m3")
    g.pages = [[history(18, "m3", "messagesAdded")]]
    g.body_revision = "25"
    assert (await g.run())["status"] == "completed"
    assert g.media.get_email_sync_state(**g.scope)["cursor"] == "20"


async def test_new_native_revision_with_unchanged_body_retries_after_graph_failure(gmail_sync):
    g = gmail_sync
    g.ids = ["m1"]
    assert (await g.run())["status"] == "completed"
    g.pages = [[history(15, "m1", "messagesAdded")]]
    g.body_revision = "15"
    g.body_labels = ["STARRED"]
    g.fault = "graph"
    assert (await g.run())["status"] == "failed"
    assert g.media.get_email_sync_state(**g.scope)["cursor"] == "10"
    assert (await sources.list_external_items_for_source(g.db, source_id=g.source))[0]["version"] == "10"
    g.fault = None
    with g.media.transaction() as conn:
        conn.execute("UPDATE email_sync_state SET last_run_at='2000-01-01T00:00:00+00:00'")
    assert (await g.run())["status"] == "completed"
    rows, total = g.media.search_email_messages(tenant_id="42")
    assert total == 1
    detail = g.media.get_email_message_detail(email_message_id=rows[0]["email_message_id"], tenant_id="42")
    assert {label["label_name"] for label in detail["labels"]} == {"STARRED"}
    assert (await sources.list_external_items_for_source(g.db, source_id=g.source))[0]["version"] == "15"


async def test_delete_failure_receipt_retains_cursor_for_idempotent_replay(gmail_sync):
    g = gmail_sync
    assert (await g.run())["status"] == "completed"
    g.pages = [[history(15, "m1", "messagesDeleted")]]
    g.fault = "delete"
    g.message_fetches.clear()
    assert (await g.run())["status"] == "failed"
    assert g.media.get_email_sync_state(**g.scope)["cursor"] == "10"
    assert g.media.search_email_messages(tenant_id="42")[1] == 2
    g.fault = None
    with g.media.transaction() as conn:
        conn.execute("UPDATE email_sync_state SET last_run_at='2000-01-01T00:00:00+00:00'")
    assert (await g.run())["status"] == "completed"
    assert g.media.search_email_messages(tenant_id="42")[1] == 1
    assert g.message_fetches == []


async def test_source_reservation_loss_fences_mailbox_and_job_completion(gmail_sync):
    g = gmail_sync
    g.fault = "reservation"
    job = await g.run()
    assert job["status"] == "failed" and json.loads(job["error_stack"])["reason"] == "source_reservation_lost"
    assert g.media.get_email_sync_state(**g.scope)["cursor"] is None
    state = await sources.get_source_sync_state(g.db, source_id=g.source)
    assert state["active_job_id"] == "successor" and not state["last_sync_succeeded_at"]


async def test_failed_source_ack_during_backoff_preserves_mailbox_failure(gmail_sync):
    g = gmail_sync
    g.fault = "graph"
    assert (await g.run())["status"] == "failed"
    original = g.media.get_email_sync_state(**g.scope)
    g.fault = "source_finalize"
    job = await g.run()
    assert job["status"] == "failed" and json.loads(job["error_stack"])["reason"] == "source_finalize_failed"
    assert g.media.get_email_sync_state(**g.scope) == original
    state = await sources.get_source_sync_state(g.db, source_id=g.source)
    assert state["last_error"] == "source_finalize_failed" and state["active_job_id"] is None


async def test_postgres_source_settlement_obeys_reservation_and_outer_rollback(pg_temp_db):
    import asyncpg

    from tldw_Server_API.app.core.DB_Management.Connectors_DB import ensure_connectors_tables

    db = await asyncpg.connect(pg_temp_db["dsn"])
    try:
        await ensure_connectors_tables(db, is_postgres=True)
        await db.execute("SET TIME ZONE 'America/Los_Angeles'")
        owner = await db.fetchval("INSERT INTO external_accounts (user_id, provider) VALUES (42, 'gmail') RETURNING id")
        source = await db.fetchval(
            "INSERT INTO external_sources (account_id, provider, remote_id, type) VALUES ($1, 'gmail', 'root', 'label') RETURNING id",
            owner,
        )
        await db.execute(
            "INSERT INTO external_source_sync_state (source_id, active_job_id) VALUES ($1, 'current')", source
        )
        with pytest.raises(DatabaseError):
            async with db.transaction():
                await sources.finish_source_sync_job(
                    db, source_id=source, job_id="current", outcome="success", reserved_transaction=True
                )
                raise DatabaseError("mailbox checkpoint failed")
        state = await sources.get_source_sync_state(db, source_id=source)
        assert state["active_job_id"] == "current" and not state["last_sync_succeeded_at"]
        with pytest.raises(sources.SourceSyncReservationLost):
            async with db.transaction():
                await sources.finish_source_sync_job(
                    db, source_id=source, job_id="stale", outcome="skipped", reserved_transaction=True
                )
        async with db.transaction():
            provisional = await sources.finish_source_sync_job(
                db, source_id=source, job_id="current", outcome="success", reserved_transaction=True,
                keep_reservation=True,
            )
        assert provisional["active_job_id"] == "current"
        utc_now = await db.fetchval("SELECT CURRENT_TIMESTAMP AT TIME ZONE 'UTC'")
        assert abs((provisional["last_sync_succeeded_at"] - utc_now).total_seconds()) < 10
        with pytest.raises(sources.SourceSyncReservationLost):
            async with db.transaction():
                await sources.release_source_sync_reservation(db, source_id=source, job_id="stale", previous=state)
        async with db.transaction():
            await sources.release_source_sync_reservation(db, source_id=source, job_id="current", previous=state)
        released = await sources.get_source_sync_state(db, source_id=source)
        assert released["active_job_id"] is None and released["last_sync_succeeded_at"] is None
        await sources.reserve_source_sync_job(db, source_id=source, job_id="current")
        async with db.transaction():
            state = await sources.finish_source_sync_job(
                db, source_id=source, job_id="current", outcome="skipped", error="backoff", reserved_transaction=True
            )
        assert state["active_job_id"] is None and state["last_error"] == "backoff"
    finally:
        await db.close()


async def test_source_commit_failure_can_acknowledge_already_applied_mailbox_items(gmail_sync):
    g = gmail_sync
    g.fault = "source_commit"
    job = await g.run()
    assert job["status"] == "failed" and json.loads(job["error_stack"])["reason"] == "source_finalize_failed"
    state = await sources.get_source_sync_state(g.db, source_id=g.source)
    assert state["last_error"] == "source_finalize_failed" and not state["last_sync_succeeded_at"]
    checkpoint = g.media.get_email_sync_state(**g.scope)
    assert checkpoint["error_state"] == "source_finalize_failed" and checkpoint["cursor"] == "10"
    assert g.media.search_email_messages(tenant_id="42")[1] == 2
    g.fault = None
    g.mailbox_revision = "10"
    g.message_fetches.clear()
    with g.media.transaction() as conn:
        conn.execute("UPDATE email_sync_state SET last_run_at='2000-01-01T00:00:00+00:00'")
    assert (await g.run())["status"] == "completed"
    assert not g.message_fetches and g.media.get_email_sync_state(**g.scope)["cursor"] == "10"
    assert (await sources.get_source_sync_state(g.db, source_id=g.source))["last_sync_succeeded_at"]


@pytest.mark.parametrize("backoff", [False, True])
@pytest.mark.parametrize("terminal", ["cancelled", "completed"])
async def test_terminal_gmail_job_cannot_acknowledge_source_or_checkpoint(gmail_sync, monkeypatch, backoff, terminal):
    g = gmail_sync
    if backoff:
        g.fault = "graph"
        assert (await g.run())["status"] == "failed"
        g.fault = None
    previous = g.media.get_email_sync_state(**g.scope) or {}
    finish = sources.finish_source_sync_job

    async def cancel_before_ack(db, **kwargs):
        if kwargs["outcome"] in {"success", "skipped"}:
            jid = int(kwargs["job_id"])
            if terminal == "cancelled":
                assert g.manager.cancel_job(jid, expected_domain="connectors")
            else:
                current = g.manager.get_job(jid)
                assert g.manager.complete_job(jid, result={"prior": True}, worker_id=current["worker_id"],
                                              lease_id=current["lease_id"], completion_token=current["lease_id"], enforce=True)
        return await finish(db, **kwargs)

    monkeypatch.setattr(sources, "finish_source_sync_job", cancel_before_ack)
    job = await g.run()
    state = await sources.get_source_sync_state(g.db, source_id=g.source)
    mailbox = g.media.get_email_sync_state(**g.scope) or {}
    assert job["status"] == terminal
    if terminal == "completed":
        assert job["result"] == {"prior": True}
    assert state["active_job_id"] is None and not state["last_sync_succeeded_at"]
    assert (mailbox.get("cursor"), mailbox.get("last_success_at"), mailbox.get("error_state")) == (
        previous.get("cursor"), previous.get("last_success_at"), previous.get("error_state")
    )


async def test_failed_attempt_cannot_mark_successors_mailbox(gmail_sync, monkeypatch):
    g = gmail_sync
    g.fault = "graph"
    marker = sources.record_ingested_item

    async def grant_successor(db, **kwargs):
        await marker(db, **kwargs)
        await sources.upsert_source_sync_state(db, source_id=g.source, active_job_id="successor")
        g.media.mark_email_sync_run_succeeded(**g.scope, cursor="30")

    monkeypatch.setattr(sources, "record_ingested_item", grant_successor)
    job = await g.run()
    state = await sources.get_source_sync_state(g.db, source_id=g.source)
    mailbox = g.media.get_email_sync_state(**g.scope)
    assert job["status"] == "failed" and state["active_job_id"] == "successor"
    assert (mailbox["cursor"], mailbox["error_state"], mailbox["retry_backoff_count"]) == ("30", None, 0)


async def test_legacy_marker_for_new_revision_does_not_hide_an_older_graph(gmail_sync):
    g = gmail_sync
    g.ids = ["m1"]
    assert (await g.run())["status"] == "completed"
    # A pre-fix worker could commit the later external marker after a graph write failed.
    await sources.record_ingested_item(
        g.db, source_id=g.source, provider="gmail", external_id="m1", name="m1",
        mime="message/rfc822", size=0, version="15", modified_at=None, content_hash=None,
    )
    g.pages = [[history(15, "m1", "messagesAdded")]]
    g.body_revision = "15"
    g.body_labels = ["STARRED"]
    g.message_fetches.clear()
    assert (await g.run())["status"] == "completed"
    assert g.message_fetches == ["m1"]
    rows, total = g.media.search_email_messages(tenant_id="42")
    detail = g.media.get_email_message_detail(email_message_id=rows[0]["email_message_id"], tenant_id="42")
    assert total == 1 and {label["label_name"] for label in detail["labels"]} == {"STARRED"}


@pytest.mark.parametrize("terminal", ["cancelled", "completed", "failed", "token_replay"])
@pytest.mark.parametrize("backoff", [False, True])
async def test_rejected_jobs_ack_preserves_existing_outcome_and_rolls_back_own_settlement(
    gmail_sync, monkeypatch, backoff, terminal,
):
    from tldw_Server_API.app.services import connectors_worker as worker

    g = gmail_sync
    if backoff:
        g.fault = "graph"
        assert (await g.run())["status"] == "failed"
        g.fault = None
    previous = g.media.get_email_sync_state(**g.scope) or {}
    complete = g.manager.complete_job
    metrics = []
    monkeypatch.setattr(worker, "_email_sync_metrics_increment", lambda name, *, labels: metrics.append((name, labels)))

    def reject(jid, **kwargs):
        if terminal == "cancelled":
            assert g.manager.cancel_job(jid)
        elif terminal == "failed":
            assert g.manager.fail_job(jid, error="earlier outcome", retryable=False,
                                      worker_id=kwargs["worker_id"], lease_id=kwargs["lease_id"], enforce=True)
        else:
            assert complete(jid, **{**kwargs, "result": {"original": True}})
            if terminal == "token_replay":
                return complete(jid, **kwargs)
        return False

    monkeypatch.setattr(g.manager, "complete_job", reject)
    job = await g.run()
    assert job["status"] == ("completed" if terminal == "token_replay" else terminal)
    if job["status"] == "completed":
        assert job["result"] == {"original": True}
    if terminal == "failed":
        assert job["error_message"] == "earlier outcome"
    source = await sources.get_source_sync_state(g.db, source_id=g.source)
    assert not source["last_sync_succeeded_at"] and source["active_job_id"] is None
    mailbox = g.media.get_email_sync_state(**g.scope) or {}
    assert (mailbox.get("cursor"), mailbox.get("last_success_at"), mailbox.get("error_state")) == (
        previous.get("cursor"), previous.get("last_success_at"), previous.get("error_state")
    )
    assert not any(name == "email_sync_runs_total" and labels.get("status") in {"success", "skipped"}
                   for name, labels in metrics)


async def test_expired_jobs_lease_cannot_publish_gmail_state(gmail_sync, monkeypatch):
    g = gmail_sync
    acquire = g.manager.acquire_next_job
    finish = sources.finish_source_sync_job
    attempts = []

    def acquire_once(**kwargs):
        if attempts:
            return None
        job = acquire(**kwargs)
        attempts.append(job["id"])
        return job

    async def expire(db, **kwargs):
        with g.manager._connect() as jobs:
            jobs.execute("UPDATE jobs SET leased_until='2000-01-01T00:00:00+00:00' WHERE id=?", (kwargs["job_id"],))
        return await finish(db, **kwargs)

    monkeypatch.setattr(g.manager, "acquire_next_job", acquire_once)
    monkeypatch.setattr(sources, "finish_source_sync_job", expire)
    job = await g.run()
    source = await sources.get_source_sync_state(g.db, source_id=g.source)
    mailbox = g.media.get_email_sync_state(**g.scope)
    assert job["status"] == "processing" and not job.get("error_code")
    assert not source["last_sync_succeeded_at"] and not source["last_error"]
    assert mailbox["cursor"] is None and not mailbox["error_state"]


@pytest.mark.parametrize("successor_fails", [False, True])
async def test_rejected_ack_leaves_a_reacquired_jobs_lease_and_its_mailbox_alone(
    gmail_sync, monkeypatch, tmp_path, successor_fails,
):
    g = gmail_sync
    acquire = g.manager.acquire_next_job
    successor = {}

    def reject(jid, **kwargs):
        assert g.manager.release_job(jid, worker_id=kwargs["worker_id"], lease_id=kwargs["lease_id"], enforce=True)
        successor.update(acquire(domain="connectors", queue="default", worker_id="successor", lease_seconds=120))
        with sqlite3.connect(tmp_path / "sources.db") as db:
            db.execute("UPDATE external_source_sync_state SET last_error='successor' WHERE source_id=?", (g.source,))
        g.media.mark_email_sync_run_succeeded(**g.scope, cursor="30")
        if successor_fails:
            assert g.manager.fail_job(jid, error="successor failed", retryable=False, worker_id="successor",
                                      lease_id=successor["lease_id"], completion_token=successor["lease_id"], enforce=True)
        return False

    monkeypatch.setattr(g.manager, "complete_job", reject)
    job = await g.run()
    assert job["id"] == successor["id"]
    if successor_fails:
        assert job["status"] == "failed" and job["completion_token"] == successor["lease_id"]
    else:
        assert job["status"] == "processing" and job["lease_id"] == successor["lease_id"]
    source = await sources.get_source_sync_state(g.db, source_id=g.source)
    assert source["active_job_id"] == str(job["id"]) and source["last_error"] == "successor"
    assert g.media.get_email_sync_state(**g.scope)["cursor"] == "30"


async def test_lost_completion_response_is_recovered_from_the_durable_jobs_row(gmail_sync, monkeypatch):
    g = gmail_sync
    complete = g.manager.complete_job

    def lose_response(jid, **kwargs):
        assert complete(jid, **kwargs)
        raise sqlite3.OperationalError("lost acknowledgement response")

    monkeypatch.setattr(g.manager, "complete_job", lose_response)
    job = await g.run()
    assert job["status"] == "completed" and job["result"]["processed"] == 2
    source = await sources.get_source_sync_state(g.db, source_id=g.source)
    assert source["active_job_id"] is None and source["last_sync_succeeded_at"]
    assert g.media.get_email_sync_state(**g.scope)["cursor"] == "10"


async def test_pg_driver_error_on_lost_completion_response_recovers_from_durable_jobs_row(gmail_sync, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import _PG_ERRORS

    assert _PG_ERRORS, "psycopg driver error policy must be active in test environment"
    pg_error = _PG_ERRORS[0]
    g = gmail_sync
    complete = g.manager.complete_job

    def lose_pg_response(jid, **kwargs):
        assert complete(jid, **kwargs)
        raise pg_error("lost postgres acknowledgement response")

    monkeypatch.setattr(g.manager, "complete_job", lose_pg_response)
    job = await g.run()
    assert job["status"] == "completed" and job["result"]["processed"] == 2
    source = await sources.get_source_sync_state(g.db, source_id=g.source)
    assert source["active_job_id"] is None and source["last_sync_succeeded_at"]
    assert g.media.get_email_sync_state(**g.scope)["cursor"] == "10"


async def test_pg_driver_error_during_failure_ack_and_poll_does_not_crash_worker_loop(gmail_sync, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.jobs_exception_policy import _PG_ERRORS
    from tldw_Server_API.app.services import connectors_worker as worker

    assert _PG_ERRORS, "psycopg driver error policy must be active in test environment"
    pg_error = _PG_ERRORS[0]
    g = gmail_sync
    g.fault = "graph"
    stop = asyncio.Event()
    job = g.manager.create_job(
        domain="connectors",
        queue="default",
        job_type="import",
        owner_user_id="42",
        payload={"source_id": g.source, "user_id": 42},
    )
    acquire = g.manager.acquire_next_job
    poll_count = 0

    def acquire_with_transient_pg_error(**kwargs):
        nonlocal poll_count
        poll_count += 1
        if poll_count == 1:
            return acquire(**kwargs)
        if poll_count == 2:
            raise pg_error("transient postgres poll disconnect")
        stop.set()
        return None

    def fail_with_pg_error(*_args, **_kwargs):
        raise pg_error("transient postgres fail_job disconnect")

    monkeypatch.setattr(g.manager, "acquire_next_job", acquire_with_transient_pg_error)
    monkeypatch.setattr(g.manager, "fail_job", fail_with_pg_error)
    monkeypatch.setattr(worker, "JobManager", lambda: g.manager)

    await asyncio.wait_for(worker.run_connectors_worker(stop), timeout=10)
    assert poll_count == 3
    current = g.manager.get_job(int(job["id"]))
    assert current["status"] == "processing"


async def test_media_db_error_during_failure_settlement_does_not_rollback_source_release(gmail_sync, monkeypatch):
    from tldw_Server_API.app.services import connectors_worker as worker

    g = gmail_sync
    g.fault = "graph"
    original_new_media = worker._create_connector_media_db

    def locked_media_on_fail(user_id):
        opened = original_new_media(user_id)

        def fail_locked(**_kwargs):
            raise sqlite3.OperationalError("database is locked")

        opened.mark_email_sync_run_failed = fail_locked
        return opened

    monkeypatch.setattr(worker, "_create_connector_media_db", locked_media_on_fail)
    job = await g.run()
    assert job["status"] == "failed"
    source = await sources.get_source_sync_state(g.db, source_id=g.source)
    assert source["active_job_id"] is None
    assert source["last_sync_failed_at"] is not None
    assert source["last_error"] == "partial_failure:native_graph"


async def test_cancelled_attempts_item_error_is_not_a_failed_gmail_operation(gmail_sync, monkeypatch):
    from tldw_Server_API.app.services import connectors_worker as worker

    g = gmail_sync
    g.fault = "graph"
    metrics = []
    monkeypatch.setattr(worker, "_email_sync_metrics_increment", lambda name, *, labels: metrics.append((name, labels)))
    record = sources.record_ingested_item

    publication = worker.publication
    marker_written = False

    async def track_item(db, **kwargs):
        nonlocal marker_written
        await record(db, **kwargs)
        marker_written = True

    @asynccontextmanager
    async def cancel_after_item():
        async with publication():
            yield
        # Jobs serializes cancellation after the marker commit. A synchronous
        # cancel from inside the writer lock would wait on this same task.
        if marker_written:
            state = await sources.get_source_sync_state(g.db, source_id=g.source)
            assert g.manager.cancel_job(int(state["active_job_id"]))

    monkeypatch.setattr(sources, "record_ingested_item", track_item)
    monkeypatch.setattr(worker, "publication", cancel_after_item)
    job = await g.run()
    assert job["status"] == "cancelled"
    source = await sources.get_source_sync_state(g.db, source_id=g.source)
    assert source["active_job_id"] is None
    assert not any(name == "email_sync_failures_total" or labels.get("status") == "failed" for name, labels in metrics)
    assert not g.media.get_email_sync_state(**g.scope)["error_state"]


async def test_postgres_unacknowledged_checkpoint_preserves_a_newer_mailbox_write(pg_database_config):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.email_state_ops import (
        restore_unacknowledged_email_checkpoint,
    )

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = MediaDatabase(":memory:", client_id="42", backend=backend)
    scope = {"provider": "gmail", "source_key": "restricted", "tenant_id": "42"}
    try:
        previous = db.mark_email_sync_run_succeeded(**scope, cursor="10")
        written = db.mark_email_sync_run_succeeded(**scope, cursor="20")
        restore_unacknowledged_email_checkpoint(db, previous=previous, written=written)
        assert db.get_email_sync_state(**scope)["cursor"] == "10"
        db.mark_email_sync_run_succeeded(**scope, cursor="30")
        restore_unacknowledged_email_checkpoint(db, previous=previous, written=written)
        assert db.get_email_sync_state(**scope)["cursor"] == "30"
    finally:
        db.close_connection()
        backend.get_pool().close_all()


async def test_postgres_native_graph_receipt_matches_only_its_written_gmail_revision(pg_database_config):
    from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.email_persisted_content import (
        has_persisted_email_graph,
    )
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    db = MediaDatabase(":memory:", client_id="42", backend=backend)
    scope = {"provider": "gmail", "source_key": "receipt", "tenant_id": "42"}
    try:
        with scoped_context(user_id=42):
            media_id, _, _ = db.add_media_with_keywords(
                url="email://receipt", title="Receipt", media_type="email", content="Synthetic body", keywords=[],
            )
            for metadata, matches in (({}, False), ({"gmail_history_id": "10"}, False), ({"gmail_history_id": "15"}, True)):
                db.upsert_email_message_graph(
                    **scope, media_id=media_id, source_message_id="m1", body_text="Synthetic body",
                    metadata={**metadata, "email": {"message_id": "<receipt@example.test>"}},
                )
                assert has_persisted_email_graph(db, **scope, message_id="m1", revision="15") is matches
    finally:
        db.close_connection()
        backend.get_pool().close_all()
