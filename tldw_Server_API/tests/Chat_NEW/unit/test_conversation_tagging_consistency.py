"""Exercise durable keyword replacement, bounded text reads and background admission."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from tldw_Server_API.app.core.Chat import conversation_enrichment as enrichment
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.tests.Chat.unit.test_chat_conversations_api import _build_app


@pytest.fixture
def chat(tmp_path):
    db = CharactersRAGDB(tmp_path / "chats.db", client_id="user-1")
    cid = db.add_conversation({"title": "Invoices", "assistant_kind": "persona", "assistant_id": "p"})
    try:
        yield db, cid
    finally:
        db.close_all_connections()


def keywords(db, cid):
    return sorted(row["keyword"] for row in db.get_keywords_for_conversation(cid))


@pytest.mark.parametrize("route", ["/api/v1/chat/conversations", "/api/v1/chats/conversations"])
@pytest.mark.parametrize("operation", ["INSERT", "DELETE"])
def test_failed_keyword_change_keeps_patch_atomic(chat, route, operation):
    db, cid = chat
    db.link_conversation_to_keyword(cid, db.add_keyword("old"))
    before = db.get_conversation_by_id(cid)
    with db.transaction() as conn:
        conn.execute(
            f"CREATE TRIGGER fail_link BEFORE {operation} ON conversation_keywords BEGIN SELECT RAISE(ABORT,'failed link'); END"
        )
    with _build_app(db) as client:
        response = client.patch(
            f"{route}/{cid}", json={"state": "resolved", "version": before["version"], "keywords": ["new"]}
        )
        assert response.status_code == 500, response.text
        assert db.get_conversation_by_id(cid) == before
        assert keywords(db, cid) == ["old"]
        with db.transaction() as conn:
            conn.execute("DROP TRIGGER fail_link")
        response = client.patch(
            f"{route}/{cid}", json={"state": "resolved", "version": before["version"], "keywords": ["NEW", "new"]}
        )
        assert response.status_code == 200, response.text
        assert response.json()["keywords"] == ["NEW"]


def test_concurrent_replacements_observe_complete_versioned_sets(chat):
    db, cid = chat
    initial = db.get_conversation_by_id(cid)["version"]
    gate = threading.Barrier(2)

    def edit(pair):
        with _build_app(db) as client:
            gate.wait(timeout=10)
            return client.patch(f"/api/v1/chat/conversations/{cid}", json={"version": initial, "keywords": pair})

    with ThreadPoolExecutor(2) as pool:
        responses = list(pool.map(edit, [["first", "one"], ["second", "two"]]))
    assert sorted(r.status_code for r in responses) == [200, 409]
    (accepted,) = (r.json() for r in responses if r.status_code == 200)
    assert keywords(db, cid) == accepted["keywords"]
    with _build_app(db) as client:
        for value in (None, []):
            result = client.patch(
                f"/api/v1/chat/conversations/{cid}", json={"version": accepted["version"], "keywords": value}
            )
            assert result.status_code == 200, result.text
            accepted = result.json()
            assert accepted["keywords"] == []


def test_auto_tag_failure_keeps_watermark_retryable(chat):
    db, cid = chat
    for _ in range(3):
        db.add_message({"conversation_id": cid, "sender": "user", "content": "invoice billing"})
    before = db.get_conversation_by_id(cid)
    db.link_conversation_to_keyword(cid, db.add_keyword("old"))
    with db.transaction() as conn:
        conn.execute(
            "CREATE TRIGGER fail_link BEFORE INSERT ON conversation_keywords BEGIN SELECT RAISE(ABORT,'failed link'); END"
        )
    with pytest.raises(CharactersRAGDBError):
        enrichment.auto_tag_conversation(db, cid, owner_user_id="user-1", trigger_clustering=False)
    assert db.get_conversation_by_id(cid) == before
    assert keywords(db, cid) == ["old"]
    with db.transaction() as conn:
        conn.execute("DROP TRIGGER fail_link")
    assert enrichment.auto_tag_conversation(db, cid, owner_user_id="user-1", trigger_clustering=False).updated
    assert keywords(db, cid) == ["billing", "invoice"]
    row = db.get_conversation_by_id(cid)
    assert row["version"] == before["version"] + 1
    assert not enrichment.auto_tag_conversation(db, cid, owner_user_id="user-1", trigger_clustering=False).updated


def test_recent_text_window_avoids_attachments_offsets_and_counts(chat, monkeypatch):
    db, cid = chat
    for text in ("oldest", "left", "right"):
        db.add_message(
            {
                "conversation_id": cid,
                "sender": "user",
                "content": text,
                "image_data": b"z" * 400_000,
                "image_mime_type": "image/png",
            }
        )
    monkeypatch.setattr(enrichment, "AUTO_TAG_MESSAGE_WINDOW", 2)
    reads = []
    db.get_connection().set_trace_callback(reads.append)
    try:
        result = enrichment.auto_tag_conversation(db, cid, owner_user_id="user-1", trigger_clustering=False)
    finally:
        db.get_connection().set_trace_callback(None)
    assert result.keywords == ["left", "right"]
    message_reads = [sql.lower() for sql in reads if "from messages" in sql.lower()]
    assert message_reads
    assert all(
        token not in sql
        for sql in message_reads
        for token in ("count(", "offset", "image_data", "image_mime", "select *")
    )


def test_burst_coalesces_schedules_and_processes_last_turn(chat, monkeypatch):
    db, cid = chat
    monkeypatch.setattr(enrichment, "_should_run_inline", lambda: False)
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    runs = []
    original = enrichment.auto_tag_conversation

    def observe(*args, **kwargs):
        runs.append(1)
        if len(runs) == 1:
            started.set()
            assert release.wait(10)
        value = original(*args, **kwargs, trigger_clustering=False)
        if len(runs) >= 2:
            finished.set()
        return value

    monkeypatch.setattr(enrichment, "auto_tag_conversation", observe)
    try:
        enrichment.schedule_auto_tagging(db, cid, owner_user_id="user-1")
        assert started.wait(10)
        for _ in range(30):
            enrichment.schedule_auto_tagging(db, cid, owner_user_id="user-1")
        last = db.add_message({"conversation_id": cid, "sender": "user", "content": "final turn"})
        enrichment.schedule_auto_tagging(db, cid, owner_user_id="user-1", force=True)
        enrichment.schedule_auto_tagging(db, cid, owner_user_id="user-1")
        assert len(runs) == 1
    finally:
        release.set()
    assert finished.wait(10)
    assert len(runs) == 2
    assert db.get_conversation_by_id(cid)["topic_last_tagged_message_id"] == last


def test_busy_owners_share_a_bounded_worker_count(monkeypatch):
    from types import SimpleNamespace

    from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import NativeAdmission

    monkeypatch.setattr(enrichment, "_should_run_inline", lambda: False)
    monkeypatch.setattr(enrichment, "_MAX_ENRICHMENT_WORKERS", 2)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    lock = threading.Lock()
    active = 0
    seen = []

    def observe(db, **kwargs):
        nonlocal active
        with lock:
            active += 1
            assert active <= 2
            seen.append(db.client_id)
            if active == 2:
                entered.set()
        assert release.wait(10)
        with lock:
            active -= 1
            if len(seen) == 8 and not active:
                finished.set()

    monkeypatch.setattr(enrichment, "cluster_conversations_for_user", observe)
    try:
        for n in range(8):
            db = SimpleNamespace(client_id=str(n), db_path_str=str(n), is_memory_db=False)
            enrichment.schedule_conversation_clustering(db, admission=NativeAdmission(str(n), 0, "0" * 32))
        assert entered.wait(10)
        assert len(seen) == 2
    finally:
        release.set()
    assert finished.wait(10)
    assert sorted(seen) == list("01234567")


def test_intervening_manual_topic_edit_wins_over_automatic_derivation(chat, monkeypatch):
    db, cid = chat
    for _ in range(3):
        db.add_message({"conversation_id": cid, "sender": "user", "content": "billing"})
    original = db.get_recent_tagging_messages

    def edit_after_snapshot(conversation_id, limit):
        rows = original(conversation_id, limit)
        version = db.get_conversation_by_id(cid)["version"]
        db.update_conversation(cid, {"topic_label": "Manual", "topic_label_source": "manual"}, version)
        return rows

    monkeypatch.setattr(db, "get_recent_tagging_messages", edit_after_snapshot)
    assert not enrichment.auto_tag_conversation(db, cid, owner_user_id="user-1", trigger_clustering=False).updated
    assert db.get_conversation_by_id(cid)["topic_label"] == "Manual"
    assert keywords(db, cid) == []


@pytest.mark.parametrize("active", [False, True])
@pytest.mark.parametrize("desired", [[], ["STRASSE"]])
def test_replace_keyword_set_handles_existing_casefold_duplicates(tmp_path, chat, monkeypatch, active, desired):
    if active:
        from tldw_Server_API.tests.Notes.test_notes_organization_sync_surfaces import (
            _conversation,
            _patch_active_service,
        )
        from tldw_Server_API.tests.Sync.notes_organization_test_support import build_ready_notes_sync_stack

        db, _, service = build_ready_notes_sync_stack(tmp_path)
        _patch_active_service(monkeypatch, service)
        cid = _conversation(db, service)
    else:
        db, cid = chat

    with _build_app(db) as client:
        def patch(values):
            version = db.get_conversation_by_id(cid)["version"]
            response = client.patch(f"/api/v1/chat/conversations/{cid}", json={"version": version, "keywords": values})
            assert response.status_code == 200, response.text
            return response.json()["keywords"]

        patch(["Straße", "another"])
        # Existing databases can contain equivalent Unicode names after a keyword rename.
        other = db.get_keyword_by_text("another")
        db.rename_keyword(other["id"], "STRASSE", other["version"])
        assert len(keywords(db, cid)) == 2
        assert [name.casefold() for name in patch(desired)] == [name.casefold() for name in desired]


def test_last_scheduled_tag_recomputes_after_an_unrelated_conversation_edit(chat, monkeypatch):
    db, cid = chat
    for _ in range(3):
        last = db.add_message({"conversation_id": cid, "sender": "user", "content": "billing"})
    original = db.get_recent_tagging_messages

    def edit_after_first_snapshot(conversation_id, limit):
        rows = original(conversation_id, limit)
        monkeypatch.setattr(db, "get_recent_tagging_messages", original)
        version = db.get_conversation_by_id(cid)["version"]
        db.update_conversation(cid, {"title": "Revised title"}, version)
        return rows

    monkeypatch.setattr(db, "get_recent_tagging_messages", edit_after_first_snapshot)
    enrichment.schedule_auto_tagging(db, cid, owner_user_id="user-1")
    stored = db.get_conversation_by_id(cid)
    assert stored["topic_last_tagged_message_id"] == last
    assert stored["topic_label"] == "Revised title"


def test_failed_worker_start_keeps_pending_work_for_next_worker(chat, monkeypatch):
    db, cid = chat
    finished = threading.Event()
    calls = []
    start = threading.Thread.start

    def fail_first_start(thread):
        monkeypatch.setattr(threading.Thread, "start", start)
        raise RuntimeError("thread start failed")

    def observe(_db, conversation_id, **kwargs):
        calls.append((conversation_id, kwargs["force"]))
        if len(calls) == 2:
            finished.set()

    monkeypatch.setattr(enrichment, "_should_run_inline", lambda: False)
    monkeypatch.setattr(enrichment, "auto_tag_conversation", observe)
    monkeypatch.setattr(threading.Thread, "start", fail_first_start)
    with pytest.raises(RuntimeError, match="thread start failed"):
        enrichment.schedule_auto_tagging(db, cid, owner_user_id="user-1", force=True)
    enrichment.schedule_auto_tagging(db, "another", owner_user_id="user-1")
    assert finished.wait(5)
    assert calls == [(cid, True), ("another", False)]


@pytest.mark.parametrize("producer", ["character", "manual_topic"])
@pytest.mark.parametrize("replace_chat", [False, True])
def test_committed_producer_cannot_schedule_against_reopened_owner(chat, monkeypatch, producer, replace_chat):
    from tldw_Server_API.app.core.Character_Chat.modules.character_chat import post_message_to_conversation

    db, cid = chat
    original = db.capture_chat_write_admission()
    fn = "schedule_auto_tagging" if producer == "character" else "schedule_conversation_clustering"
    schedule = getattr(enrichment, fn)
    for _ in range(2):
        db.add_message({"conversation_id": cid, "sender": "user", "content": "existing invoices"})
    called = []

    def reopen_before_schedule(*args, **kwargs):
        called.append(True)
        if replace_chat:
            assert db.hard_delete_conversation(cid)
            assert db.add_conversation({"id": cid, "title": "Replacement", "assistant_kind": "persona", "assistant_id": "p"})
            for _ in range(3):
                db.add_message({"conversation_id": cid, "sender": "user", "content": "fresh conversation"})
        else:
            with db.transaction() as conn:
                closed = db.native_owners.close_admission(db.client_id, expected_epoch=original.epoch, conn=conn)
                db.native_owners.reopen_admission(db.client_id, closed_epoch=closed, conn=conn)
        schedule(*args, **kwargs)

    monkeypatch.setattr(enrichment, fn, reopen_before_schedule)
    if producer == "character":
        assert post_message_to_conversation(
            db, cid, "Character", "invoice receipt", False, owner_user_id=db.client_id,
        )
    else:
        version = db.get_conversation_by_id(cid)["version"]
        with _build_app(db) as client:
            response = client.patch(f"/api/v1/chat/conversations/{cid}", json={"version": version, "topic_label": "Topic"})
        assert response.status_code == 200, response.text
    assert called
    row = db.get_conversation_by_id(cid)
    assert row["cluster_id"] is None
    assert db.get_keywords_for_conversation(cid) == []


@pytest.mark.parametrize("replace_chat", [False, True])
def test_history_replacement_fences_before_character_lookup(chat, monkeypatch, replace_chat):
    from tldw_Server_API.app.core.Chat.chat_history import save_chat_history_to_db_wrapper

    db, _ = chat
    character_id = db.add_character_card({"name": "History", "description": "Fixture"})
    cid = db.add_conversation({"character_id": character_id, "title": "History"})
    mid = db.add_message({"conversation_id": cid, "sender": "user", "content": "keep this message"})
    original = db.capture_chat_write_admission()
    lookup = db.get_character_card_by_name

    def reopen(name):
        nonlocal mid
        if replace_chat:
            assert db.hard_delete_conversation(cid)
            assert db.add_conversation({"id": cid, "character_id": character_id, "title": "Replacement"})
            mid = db.add_message({"conversation_id": cid, "sender": "user", "content": "replacement history"})
        else:
            with db.transaction() as conn:
                closed = db.native_owners.close_admission(db.client_id, expected_epoch=original.epoch, conn=conn)
                db.native_owners.reopen_admission(db.client_id, closed_epoch=closed, conn=conn)
        return lookup(name)

    monkeypatch.setattr(db, "get_character_card_by_name", reopen)
    _, status = save_chat_history_to_db_wrapper(
        db, [{"role": "user", "content": "stale replacement"}], cid, None,
        character_name_for_chat="History", owner_user_id=db.client_id,
    )
    assert ("native_source_incarnation_stale" if replace_chat else "native_owner_epoch_stale") in status
    assert [row["id"] for row in db.get_messages_for_conversation(cid)] == [mid]


def test_legacy_history_cannot_overwrite_active_sync_history(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Chat.chat_history import save_chat_history_to_db_wrapper
    from tldw_Server_API.tests.Notes.test_notes_organization_sync_surfaces import _patch_active_service
    from tldw_Server_API.tests.Sync.notes_organization_test_support import build_ready_notes_sync_stack

    db, _, service = build_ready_notes_sync_stack(tmp_path)
    _patch_active_service(monkeypatch, service)
    character = db.add_character_card({"name": "History"})
    cid = db.add_conversation({"character_id": character, "title": "Existing"})
    mid = db.add_message({"conversation_id": cid, "sender": "user", "content": "original"})
    _, status = save_chat_history_to_db_wrapper(
        db, [{"role": "user", "content": "replacement"}], cid, None,
        character_name_for_chat="History", owner_user_id=db.client_id,
    )
    assert "Sync" in status
    assert [row["id"] for row in db.get_messages_for_conversation(cid)] == [mid]


def test_tagging_refuses_foreign_keyword_owner(chat):
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    db, cid = chat
    db.add_message({"conversation_id": cid, "sender": "user", "content": "billing invoice"})
    with pytest.raises(ConflictError, match="native_owner_mismatch"):
        enrichment.auto_tag_conversation(db, cid, owner_user_id="other", force=True)
    assert keywords(db, cid) == []



def test_history_with_original_admission_requires_idle_caller(chat):
    from tldw_Server_API.app.core.Chat.chat_history import save_chat_history_to_db_wrapper

    db, cid = chat
    db.add_character_card({"name": "History"})
    token = db.capture_chat_write_admission()
    with db.transaction():
        _, status = save_chat_history_to_db_wrapper(
            db, [{"role": "user", "content": "Uncommitted history"}], cid, None,
            character_name_for_chat="History", admission=token,
        )
        assert "native_owner_admission_required" in status
        assert db.get_messages_for_conversation(cid) == []
