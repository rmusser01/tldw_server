"""Research completion effects across separate research, chat and notification stores."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.chacha.message_store import MessageStore
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
from tldw_Server_API.app.core.Research.artifact_store import ResearchArtifactStore
from tldw_Server_API.app.core.Research.chat_handoff import deliver_research_chat_handoff
from tldw_Server_API.app.core.Research.jobs import handle_research_phase_job
from tldw_Server_API.tests.Research.test_research_jobs_worker import (
    _restore_user_db_base,
    _seed_chat_thread,
    _seed_packaging_artifacts,
    _set_user_db_base,
)

# B101 exemptions below apply only to pytest assertions about persisted effects.
pytestmark = pytest.mark.integration


@pytest.fixture
def run(tmp_path, monkeypatch, request):
    """Create an isolated research run with a linked chat in the owner's store."""
    previous = _set_user_db_base(monkeypatch, tmp_path / "users")
    try:
        owner = "1"
        chat_state = getattr(request, "param", "owned")
        chat_id, launch_id = _seed_chat_thread(
            owner_user_id="2" if chat_state == "foreign" else owner,
            chat_db_path=DatabasePaths.get_chacha_db_path(1),
        )
        db = ResearchSessionsDB(tmp_path / "research.db")
        session = db.create_session(
            owner_user_id=owner,
            query="Delivery probe",
            source_policy="balanced",
            autonomy_mode="autonomous",
            limits_json={},
            phase="packaging",
            status="queued",
        )
        db.create_chat_handoff(
            session_id=session.id,
            owner_user_id=owner,
            chat_id="missing" if chat_state == "missing" else chat_id,
            launch_message_id=launch_id,
        )
        yield db, session, chat_id
    finally:
        _restore_user_db_base(previous)


def _deliver(db, session, **kwargs):
    return deliver_research_chat_handoff(
        db=db,
        session_id=session.id,
        **kwargs,
        artifact_store=ResearchArtifactStore(base_dir=db.db_path.parent / "outputs", db=db),
    )


def _effects(chat_id):
    chat = CharactersRAGDB(str(DatabasePaths.get_chacha_db_path(1)), client_id="1")
    try:
        messages = [m for m in chat.get_messages_for_conversation(chat_id) if m["sender"] == "assistant"]
        metadata = [chat.get_message_metadata(m["id"]) for m in messages]
    finally:
        chat.close_connection()
    with CollectionsDatabase.for_user(user_id=1) as notices:
        return messages, metadata, notices.list_user_notifications()


@pytest.mark.parametrize("failure", ["metadata_error", "metadata_false", "status"])
def test_retry_after_interrupted_delivery(run, monkeypatch, failure):
    db, session, chat_id = run

    def interrupt(*args, **kwargs):
        if failure == "metadata_false":
            return False
        raise RuntimeError("interrupted delivery")

    with monkeypatch.context() as patch:
        if failure == "status":
            patch.setattr(db, "mark_chat_handoff_chat_inserted", interrupt)
        else:
            patch.setattr(MessageStore, "set_message_metadata_extra", interrupt)
        with pytest.raises((RuntimeError, CharactersRAGDBError)):
            _deliver(db, session)

    messages, _, notices = _effects(chat_id)
    assert not notices  # nosec B101
    assert len(messages) == int(failure == "status")  # nosec B101
    result = _deliver(ResearchSessionsDB(db.db_path), session)
    messages, metadata, notices = _effects(chat_id)
    assert len(messages) == 1 and not notices  # nosec B101
    assert result["message_id"] == messages[0]["id"] == db.get_chat_handoff(session.id).delivered_chat_message_id  # nosec B101
    assert metadata[0]["extra"]["deep_research_completion"]["run_id"] == session.id  # nosec B101


@pytest.mark.parametrize(
    ("run", "expected"),
    [("owned", "chat_inserted"), ("missing", "notification_only"), ("foreign", "notification_only")],
    indirect=["run"],
)
def test_concurrent_deliveries_and_terminal_replay(run, expected):
    db, session, chat_id = run
    both_pending = Barrier(2, timeout=15)

    def worker():
        connection = ResearchSessionsDB(db.db_path)
        read = connection.get_chat_handoff

        def read_pending(session_id):
            row = read(session_id)
            connection.get_chat_handoff = read
            both_pending.wait()
            return row

        connection.get_chat_handoff = read_pending
        return _deliver(connection, session)

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(worker) for _ in range(2)]
        for job in jobs:
            job.result(timeout=30)
    assert _deliver(db, session) is None  # nosec B101
    messages, metadata, notices = _effects(chat_id)
    receipt = db.get_chat_handoff(session.id)
    assert receipt.handoff_status == expected  # nosec B101
    if expected == "chat_inserted":
        assert len(messages) == 1 and not notices  # nosec B101
        assert receipt.delivered_chat_message_id == messages[0]["id"]  # nosec B101
        assert metadata[0]["extra"]["deep_research_completion"]["run_id"] == session.id  # nosec B101
    else:
        assert not messages and len(notices) == 1  # nosec B101
        assert notices[0].user_id == session.owner_user_id  # nosec B101
        assert receipt.delivered_notification_id == notices[0].id  # nosec B101


@pytest.mark.asyncio
async def test_worker_recovers_lost_chat_acknowledgement(run, monkeypatch):
    db, session, chat_id = run
    store = ResearchArtifactStore(base_dir=db.db_path.parent / "outputs", db=db)
    _seed_packaging_artifacts(store=store, session=session)
    original = ResearchSessionsDB.mark_chat_handoff_chat_inserted

    def fail_once(*args, **kwargs):
        monkeypatch.setattr(ResearchSessionsDB, "mark_chat_handoff_chat_inserted", original)
        raise RuntimeError("receipt unavailable")

    monkeypatch.setattr(ResearchSessionsDB, "mark_chat_handoff_chat_inserted", fail_once)
    await handle_research_phase_job(
        {"id": 123, "payload": {"session_id": session.id, "phase": "packaging"}},
        research_db_path=db.db_path,
        outputs_dir=db.db_path.parent / "outputs",
    )
    messages, _, notices = _effects(chat_id)
    assert len(messages) == 1 and not notices  # nosec B101
    assert db.get_chat_handoff(session.id).handoff_status == "chat_inserted"  # nosec B101


def test_lost_fallback_receipt_stays_on_notification_after_restore(run, monkeypatch):
    db, session, chat_id = run
    chat = CharactersRAGDB(str(DatabasePaths.get_chacha_db_path(1)), client_id="1")
    try:
        version = chat.get_conversation_by_id(chat_id)["version"]
        chat.soft_delete_conversation(chat_id, expected_version=version)

        def interrupt(*args, **kwargs):
            raise RuntimeError("notification receipt unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(db, "mark_chat_handoff_notification_only", interrupt)
            with pytest.raises(RuntimeError, match="receipt unavailable"):
                _deliver(db, session)
        version = chat.get_conversation_by_id(chat_id, include_deleted=True)["version"]
        chat.restore_conversation(chat_id, expected_version=version)
    finally:
        chat.close_connection()

    result = _deliver(ResearchSessionsDB(db.db_path), session)
    messages, _, notices = _effects(chat_id)
    assert not messages and len(notices) == 1  # nosec B101
    assert result["notification_id"] == notices[0].id  # nosec B101


def test_lost_chat_receipt_does_not_overwrite_a_later_edit(run, monkeypatch):
    db, session, chat_id = run

    def interrupt(*args, **kwargs):
        raise RuntimeError("receipt unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(db, "mark_chat_handoff_chat_inserted", interrupt)
        with pytest.raises(RuntimeError, match="receipt unavailable"):
            _deliver(db, session)
    messages, _, _ = _effects(chat_id)
    original = messages[0]
    chat = CharactersRAGDB(str(DatabasePaths.get_chacha_db_path(1)), client_id="1")
    try:
        chat.update_message(original["id"], {"content": "Edited completion"}, expected_version=original["version"])
    finally:
        chat.close_connection()

    with pytest.raises(CharactersRAGDBError, match="identity mismatch"):
        _deliver(ResearchSessionsDB(db.db_path), session)
    messages, _, notices = _effects(chat_id)
    assert [m["content"] for m in messages] == ["Edited completion"] and not notices  # nosec B101


@pytest.mark.postgres
def test_postgres_chat_recovers_lost_receipt(run, pg_restricted_backend, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context

    db, session, chat_id = run

    def open_chat(owner):
        return CharactersRAGDB(":memory:", client_id=owner, backend=pg_restricted_backend)

    def interrupt(*args, **kwargs):
        raise RuntimeError("receipt unavailable")

    with scoped_context(user_id=1, is_admin=False):
        chat = open_chat(session.owner_user_id)
        try:
            character = chat.add_character_card({"name": "Research"})
            chat.add_conversation({"id": chat_id, "character_id": character, "title": "Delivery"})
            with monkeypatch.context() as patch:
                patch.setattr(db, "mark_chat_handoff_chat_inserted", interrupt)
                with pytest.raises(RuntimeError, match="receipt unavailable"):
                    _deliver(db, session, chat_db_factory=open_chat)
            result = _deliver(ResearchSessionsDB(db.db_path), session, chat_db_factory=open_chat)
            messages = chat.get_messages_for_conversation(chat_id)
            assert [m["id"] for m in messages] == [result["message_id"]]  # nosec B101
            extra = chat.get_message_metadata(messages[0]["id"])["extra"]
            assert extra["deep_research_completion"]["run_id"] == session.id  # nosec B101
        finally:
            chat.close_connection()
