"""File-backed HTTP and storage checks for atomic prompt keyword changes."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

import httpx
import pytest
from fastapi import FastAPI
from hypothesis import given, settings
from hypothesis import strategies as st

from tldw_Server_API.app.api.v1.endpoints import prompts
from tldw_Server_API.app.core.DB_Management.Prompts_DB import DatabaseError, PromptsDatabase
from tldw_Server_API.app.core.Utils.keyword_identity import normalize_keyword_identity

pytestmark = pytest.mark.integration


@pytest.fixture
def stores(tmp_path):
    path = tmp_path / "Prompts.db"
    writer = PromptsDatabase(path, client_id="writer")
    reader = PromptsDatabase(path, client_id="reader")
    try:
        yield writer, reader, path
    finally:
        writer.close()
        reader.close()


def add_prompt(db, name, keywords):
    prompt_id, _, _ = db.add_prompt(name=name, author="author", details="details", keywords=keywords)
    return prompt_id


async def update(db, ids, add=(), remove=()):
    app = FastAPI()
    app.include_router(prompts.router, prefix="/prompts")
    app.dependency_overrides[prompts.verify_prompts_user] = lambda: True
    app.dependency_overrides[prompts.get_prompts_db_for_user] = lambda: db
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        return await client.post(
            "/prompts/bulk/keywords",
            json={"prompt_ids": ids, "add_keywords": list(add), "remove_keywords": list(remove)},
        )


@pytest.mark.asyncio
async def test_acknowledged_keywords_persist_for_independent_readers(stores):
    writer, reader, path = stores
    prompt_id = add_prompt(writer, "example", ["Straße", "to remove"])
    missing = prompt_id + 500
    response = await update(writer, [missing, prompt_id], ["STRASSE", " New  value "], ["TO  REMOVE"])
    assert response.status_code == 200
    assert response.json() == {"updated": 1, "failed": 1, "failed_ids": [missing]}
    assert reader.fetch_keywords_for_prompt(prompt_id) == ["New value", "Straße"]
    assert not writer.get_connection().in_transaction
    writer.close()
    reader.close()
    reopened = PromptsDatabase(path, client_id="reopened")
    try:
        assert reopened.fetch_keywords_for_prompt(prompt_id) == ["New value", "Straße"]
    finally:
        reopened.close()


def test_standalone_replacement_commits_and_nested_changes_follow_their_owner(stores):
    writer, reader, _ = stores
    prompt_id = add_prompt(writer, "example", ["initial"])
    writer.update_keywords_for_prompt(prompt_id, ["committed"])
    assert reader.fetch_keywords_for_prompt(prompt_id) == ["committed"]
    with pytest.raises(RuntimeError, match="caller rollback"), writer.transaction():
        writer.update_keywords_for_prompt(prompt_id, [])
        assert reader.fetch_keywords_for_prompt(prompt_id) == ["committed"]
        raise RuntimeError("caller rollback")
    assert writer.fetch_keywords_for_prompt(prompt_id) == ["committed"]
    assert not writer.get_connection().in_transaction


@pytest.mark.asyncio
@pytest.mark.parametrize(("entity", "operation"), [
    ("PromptKeywordsTable", "create"),
    ("PromptKeywordLinks", "unlink"),
    ("PromptKeywordLinks", "link"),
])
async def test_late_storage_error_rolls_back_keyword_link_and_sync(stores, monkeypatch, entity, operation):
    writer, reader, _ = stores
    prompt_id = add_prompt(writer, "rejected", ["original"])
    before = reader.get_sync_log_entries()
    original_log = writer._log_sync_event

    def fail_after_log(conn, event_entity, event_uuid, event_operation, version, payload=None):
        change = original_log(conn, event_entity, event_uuid, event_operation, version, payload)
        if (event_entity, event_operation) == (entity, operation):
            raise DatabaseError("fixture storage failure")
        return change

    monkeypatch.setattr(writer, "_log_sync_event", fail_after_log)
    response = await update(writer, [prompt_id], ["uncommitted"], ["original"])
    assert response.json() == {"updated": 0, "failed": 1, "failed_ids": [prompt_id]}
    assert not writer.get_connection().in_transaction
    assert reader.fetch_keywords_for_prompt(prompt_id) == ["original"]
    assert reader.get_active_keyword_by_text("uncommitted") is None
    assert reader.get_sync_log_entries() == before


@pytest.mark.asyncio
async def test_one_failed_prompt_does_not_commit_its_edits_with_the_next_prompt(stores):
    writer, reader, _ = stores
    rejected = add_prompt(writer, "rejected", ["old"])
    accepted = add_prompt(writer, "accepted", ["old"])
    writer.get_connection().execute("""
        CREATE TRIGGER reject_one_link BEFORE INSERT ON sync_log
        WHEN NEW.entity = 'PromptKeywordLinks' AND NEW.operation = 'link'
        AND json_extract(NEW.payload, '$.prompt_uuid') = (SELECT uuid FROM Prompts WHERE name = 'rejected')
        BEGIN SELECT RAISE(ABORT, 'fixture link refusal'); END
    """)
    response = await update(writer, [rejected, accepted], ["new"], ["old"])
    assert response.json() == {"updated": 1, "failed": 1, "failed_ids": [rejected]}
    assert reader.fetch_keywords_for_prompt(rejected) == ["old"]
    assert reader.fetch_keywords_for_prompt(accepted) == ["new"]
    assert not writer.get_connection().in_transaction


def test_waiting_bulk_edit_applies_intent_to_latest_committed_membership(stores):
    owner, reader, path = stores
    prompt_id = add_prompt(owner, "shared", ["base", "old"])
    worker_ready, begin, attempting_write = Event(), Event(), Event()

    def edit_from_another_worker():
        writer = PromptsDatabase(path, client_id="other-worker")
        try:
            original = writer.get_connection

            def signal_write(statement):
                if statement.startswith("BEGIN IMMEDIATE"):
                    attempting_write.set()

            def traced_connection():
                conn = original()
                conn.set_trace_callback(signal_write)
                return conn

            writer.get_connection = traced_connection
            worker_ready.set()
            assert begin.wait(5)
            return asyncio.run(update(writer, [prompt_id], ["worker"], ["old"]))
        finally:
            writer.close()

    with ThreadPoolExecutor(max_workers=1) as workers:
        job = workers.submit(edit_from_another_worker)
        assert worker_ready.wait(5)
        with owner.transaction():
            owner.update_keywords_for_prompt(prompt_id, ["base", "old", "owner"])
            begin.set()
            assert attempting_write.wait(5)
        response = job.result(timeout=5)
    assert response.json() == {"updated": 1, "failed": 0, "failed_ids": []}
    assert reader.fetch_keywords_for_prompt(prompt_id) == ["base", "owner", "worker"]


@pytest.mark.asyncio
async def test_remove_then_add_and_retries_keep_first_seen_spelling_without_new_events(stores):
    writer, reader, _ = stores
    prompt_id = add_prompt(writer, "example", ["Straße"])
    args = (writer, [prompt_id], ["STRASSE", " Café ", "Cafe\u0301"], ["strasse"])
    first = await update(*args)
    assert first.json() == {"updated": 1, "failed": 0, "failed_ids": []}
    assert reader.fetch_keywords_for_prompt(prompt_id) == ["Café", "Straße"]
    events = reader.get_sync_log_entries()
    second = await update(*args)
    assert second.json() == first.json()
    assert reader.get_sync_log_entries() == events


@pytest.mark.asyncio
async def test_reactivating_an_older_still_linked_keyword_preserves_its_identity(stores):
    writer, reader, _ = stores
    prompt_id = add_prompt(writer, "example", ["Dormant"])
    keyword_id = writer.get_active_keyword_by_text("Dormant")["id"]
    # Synced or older databases can retain a link to a soft-deleted keyword.
    assert writer.soft_delete_keyword("Dormant")
    with writer.transaction() as conn:
        conn.execute("INSERT INTO PromptKeywordLinks (prompt_id, keyword_id) VALUES (?, ?)", (prompt_id, keyword_id))
    response = await update(writer, [prompt_id], ["dormant"])
    assert response.json() == {"updated": 1, "failed": 0, "failed_ids": []}
    assert reader.fetch_keywords_for_prompt(prompt_id) == ["Dormant"]
    assert reader.get_active_keyword_by_text("Dormant")["id"] == keyword_id


@pytest.mark.asyncio
async def test_missing_or_deleted_prompts_do_not_create_keywords(stores):
    writer, reader, _ = stores
    prompt_id = add_prompt(writer, "deleted", ["old"])
    assert writer.soft_delete_prompt(prompt_id)
    response = await update(writer, [prompt_id, prompt_id + 1], ["unwritten"])
    assert response.json() == {"updated": 0, "failed": 2, "failed_ids": [prompt_id, prompt_id + 1]}
    assert reader.get_active_keyword_by_text("unwritten") is None


@given(st.lists(st.tuples(
    st.lists(st.sampled_from(["alpha", "Straße", "STRASSE", " Café ", "Cafe\u0301"]), max_size=3),
    st.lists(st.sampled_from(["ALPHA", "strasse", "café"]), max_size=2),
), min_size=1, max_size=6))
@settings(max_examples=18, deadline=None)
def test_repeated_edits_preserve_the_committed_identity_set(operations):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "prompts.db"
        writer = PromptsDatabase(path, client_id="writer")
        reader = PromptsDatabase(path, client_id="reader")
        try:
            prompt_id = add_prompt(writer, "example", [])
            expected = set()
            for added, removed in operations:
                response = asyncio.run(update(writer, [prompt_id], added, removed))
                if added or removed:
                    expected.difference_update(normalize_keyword_identity(word) for word in removed)
                    expected.update(normalize_keyword_identity(word) for word in added)
                    assert response.json() == {"updated": 1, "failed": 0, "failed_ids": []}
                else:
                    assert response.status_code == 400
                stored = reader.fetch_keywords_for_prompt(prompt_id)
                assert len(stored) == len(expected)
                assert {normalize_keyword_identity(word) for word in stored} == expected
        finally:
            writer.close()
            reader.close()
