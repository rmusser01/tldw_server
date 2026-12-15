"""Mocked Gmail delivery with real SQLite Media and normalized email storage."""

import base64
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import aiosqlite
import pytest

from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase


@pytest.fixture
async def connectors_db():
    async with aiosqlite.connect(":memory:") as db:
        db.row_factory = aiosqlite.Row
        yield db


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("original_body", ["Original synthetic mail", "", "[empty content for gmail:m1]"])
async def test_gmail_reimport_preserves_saved_content_but_refreshes_labels(
    tmp_path, monkeypatch, original_body, connectors_db
):
    from tldw_Server_API.app.core import External_Sources
    from tldw_Server_API.app.core.AuthNZ import database, orgs_teams
    from tldw_Server_API.app.core.External_Sources import connectors_service
    from tldw_Server_API.app.services import connectors_worker as worker

    state = {"body": original_body, "subject": "Original subject", "labels": ["INBOX"], "history": "7"}

    class Provider:
        name = "gmail"

        async def list_messages(self, *args, **kwargs):
            return [{"id": "m1"}], None

        async def get_message(self, *args, **kwargs):
            return {
                "id": "m1",
                "historyId": state["history"],
                "internalDate": "1736509200000",
                "labelIds": state["labels"],
                "payload": {
                    "mimeType": "text/plain",
                    "headers": [
                        {"name": "Subject", "value": state["subject"]},
                        {"name": "From", "value": "sender@example.test"},
                        {"name": "Message-ID", "value": "<m1@example.test>"},
                    ],
                    "body": {"data": base64.urlsafe_b64encode(state["body"].encode()).decode()},
                },
            }

    @asynccontextmanager
    async def transaction():
        yield connectors_db

    async def pool():
        return SimpleNamespace(transaction=transaction)

    account = await connectors_service.create_account(
        connectors_db, user_id=42, provider="gmail", display_name="Gmail", email=None, tokens={}
    )
    source = await connectors_service.create_source(
        connectors_db,
        account_id=account["id"],
        provider="gmail",
        remote_id="INBOX",
        type_="label",
        path=None,
        options={},
    )

    async def no_op(*args, **kwargs):
        return []

    monkeypatch.setattr(External_Sources, "get_connector_by_name", lambda name: Provider())
    monkeypatch.setattr(database, "get_db_pool", pool)
    monkeypatch.setattr(orgs_teams, "list_memberships_for_user", no_op)
    monkeypatch.setenv("EMAIL_NATIVE_PERSIST_ENABLED", "true")
    monkeypatch.setenv("EMAIL_GMAIL_CONNECTOR_ENABLED", "true")
    db_path = str(tmp_path / "gmail.db")
    monkeypatch.setattr(
        worker,
        "create_media_database",
        lambda client_id, db_path=None: MediaDatabase(
            db_path=str(tmp_path / "gmail.db"),
            client_id="42",
        ),
    )
    manager = Mock()
    job = {"lease_id": "L", "worker_id": "W", "source_id": source["id"], "user_id": 42}
    await worker._process_import_job(manager, jid=1, **job)
    # An empty message has no comparable body hash, so its changed history ID drives the second delivery.
    state.update(
        body="Incoming replacement",
        subject="Incoming subject",
        labels=["STARRED"],
        history="7" if original_body else "8",
    )
    await worker._process_import_job(manager, jid=2, **job)
    await worker._process_import_job(manager, jid=3, **job)
    assert [call.kwargs["result"]["processed"] for call in manager.complete_job.call_args_list] == [1, 1, 0]
    db = MediaDatabase(db_path=db_path, client_id="42")
    try:
        rows, total = db.search_email_messages(tenant_id="42")
        assert total == 1
        detail = db.get_email_message_detail(email_message_id=rows[0]["email_message_id"], tenant_id="42")
        assert detail["body_text"] == original_body
        assert db.get_media_by_id(rows[0]["media_id"])["content"] == (original_body or "[empty content for gmail:m1]")
        assert detail["subject"] == "Original subject"
        assert [label["label_name"] for label in detail["labels"]] == ["STARRED"]
    finally:
        db.close_connection()
