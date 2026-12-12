"""Deliver Research completions through real Chat and Research transactions."""

from __future__ import annotations

import sqlite3
from contextlib import closing, suppress
from types import SimpleNamespace
from uuid import uuid4

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseConfig, DatabaseError
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.backends.sqlite_backend import SQLiteBackend
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import encode_native_admission
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, CharactersRAGDBError
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
from tldw_Server_API.app.core.Research.artifact_store import ResearchArtifactStore
from tldw_Server_API.app.core.Research.chat_handoff import _deliver_verified_research_chat
from tldw_Server_API.app.core.Research.handoff_authority import OriginalResearchChat, ResearchHandoffRejected
from tldw_Server_API.app.core.Research.phase_dispatch import new_phase_dispatch

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", "postgres"])
def delivery(request, tmp_path):
    owner = "3"
    chat_backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    notifications_backend = SQLiteBackend(
        DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(tmp_path / "notifications.db"))
    )
    chat = CharactersRAGDB(str(tmp_path / "chat.db"), client_id=owner, backend=chat_backend)
    notifications = CollectionsDatabase.from_backend(owner, notifications_backend)
    try:
        chat_id = chat.add_conversation({"character_id": 1, "title": "Origin"})
        admission = chat.capture_chat_write_admission()
        original = OriginalResearchChat(
            chat_id,
            admission,
            FrozenChatSubject(3, "pool", owner, admission.owner_namespace_id),
            chat.get_conversation_by_id(chat_id)["source_incarnation_id"],
        )
        db = ResearchSessionsDB(tmp_path / "research.db")
        session = db.create_session(
            owner_user_id=owner,
            query="Bounded delivery",
            source_policy="balanced",
            autonomy_mode="checkpointed",
            limits_json={},
            phase="packaging",
            handoff_chat_id=chat_id,
            handoff_chat_admission_json=encode_native_admission(admission),
            handoff_chat_subject_json=original.encode_subject(),
        )
        artifact_store = ResearchArtifactStore(base_dir=tmp_path / "outputs", db=db)
        job_id = "11"
        artifact_store.write_json(
            owner_user_id=owner,
            session_id=session.id,
            artifact_name="bundle.json",
            payload={},
            phase="packaging",
            job_id=job_id,
        )
        dispatch = new_phase_dispatch("packaging")
        dispatch["job_uuid"] = str(uuid4())
        bound = db.compare_and_set_phase(
            session,
            phase="packaging",
            status="queued",
            control_state="running",
            active_job_id=job_id,
            phase_dispatch_json=dispatch,
        )

        def require_lease():
            return None

        db.bind_phase_writer(bound, require_lease)
        session = db.compare_and_set_phase(
            bound,
            phase="completed",
            status="completed",
            control_state="running",
            active_job_id=None,
            phase_dispatch_json={},
        )
        db.bind_phase_writer(session, require_lease)

        def publish():
            handoff = db.get_chat_handoff(session.id)
            if handoff.handoff_status not in {"pending", "pending_notification"}:
                return None
            return _deliver_verified_research_chat(
                db=db,
                artifact_store=artifact_store,
                session=session,
                handoff=handoff,
                job_id=job_id,
                require_lease=require_lease,
                chat_db=chat,
                original=original,
                notifications_db_factory=lambda _: notifications,
            )

        yield SimpleNamespace(
            db=db, session=session, chat=chat, chat_id=chat_id, notifications=notifications, publish=publish
        )
    finally:
        chat.close_all_connections()
        notifications.close()
        notifications_backend.get_pool().close_all()
        if chat_backend is not None:
            chat_backend.get_pool().close_all()


def _notifications(delivery):
    return delivery.notifications.list_user_notifications(limit=10, offset=0)


def test_metadata_write_rejection_rolls_back_the_completion_message(delivery):
    chat = delivery.chat
    chat.ensure_message_metadata_table()
    with chat.transaction() as conn:
        if chat.backend_type == BackendType.POSTGRESQL:
            conn.execute(
                "ALTER TABLE message_metadata ADD CONSTRAINT reject_completion_extra CHECK (extra_json IS NULL)"
            )
        else:
            conn.execute("""
                CREATE TRIGGER reject_completion_extra
                BEFORE INSERT ON message_metadata
                WHEN NEW.extra_json IS NOT NULL
                BEGIN SELECT RAISE(ABORT, 'injected completion metadata failure'); END
                """)

    with suppress(CharactersRAGDBError, DatabaseError, sqlite3.DatabaseError):
        delivery.publish()

    assert chat.get_messages_for_conversation(delivery.chat_id) == []
    assert delivery.db.get_chat_handoff(delivery.session.id).handoff_status == "pending"
    assert _notifications(delivery) == []


def _lose_chat_ack(*args, **kwargs):
    raise RuntimeError("injected Research acknowledgement failure")


def test_lost_chat_ack_never_falls_back_and_replay_acks_exactly_once(delivery, monkeypatch):
    failure = None
    with monkeypatch.context() as retry:
        retry.setattr(delivery.db, "transition_terminal_chat_handoff", _lose_chat_ack)
        try:
            delivery.publish()
        except RuntimeError as exc:
            failure = exc

    assert _notifications(delivery) == []
    assert str(failure) == "injected Research acknowledgement failure"
    pending = delivery.db.get_chat_handoff(delivery.session.id)
    assert pending.handoff_status == "pending"
    (message,) = delivery.chat.get_messages_for_conversation(delivery.chat_id)
    metadata = delivery.chat.get_message_metadata(message["id"], strict=True)
    assert metadata["extra"]["deep_research_completion"]["run_id"] == delivery.session.id
    history_before = delivery.chat.get_conversation_by_id(delivery.chat_id)["history_version"]

    assert delivery.publish() == {"delivery": "chat_inserted", "message_id": message["id"]}
    assert delivery.publish() is None
    assert _notifications(delivery) == []
    assert [entry["id"] for entry in delivery.chat.get_messages_for_conversation(delivery.chat_id)] == [message["id"]]
    assert delivery.chat.get_conversation_by_id(delivery.chat_id)["history_version"] == history_before
    assert delivery.db.get_chat_handoff(delivery.session.id).delivered_chat_message_id == message["id"]


@pytest.mark.parametrize("change", ["content", "metadata", "tombstone", "deleted_chat"])
def test_changed_completion_collision_cannot_ack_or_fall_back(delivery, monkeypatch, change):
    with monkeypatch.context() as retry:
        retry.setattr(delivery.db, "transition_terminal_chat_handoff", _lose_chat_ack)
        with pytest.raises(RuntimeError, match="injected Research acknowledgement failure"):
            delivery.publish()
    (message,) = delivery.chat.get_messages_for_conversation(delivery.chat_id)

    if change == "content":
        delivery.chat.update_message(message["id"], {"content": "edited"}, expected_version=message["version"])
    elif change == "metadata":
        delivery.chat.set_message_metadata_extra(message["id"], {"deep_research_completion": {"run_id": "other"}})
    elif change == "deleted_chat":
        current = delivery.chat.get_conversation_by_id(delivery.chat_id)
        delivery.chat.soft_delete_conversation(delivery.chat_id, expected_version=current["version"])
    else:
        delivery.chat.soft_delete_message(message["id"], expected_version=message["version"])

    with pytest.raises(ResearchHandoffRejected, match="research_chat_completion_replay_mismatch"):
        delivery.publish()
    assert delivery.db.get_chat_handoff(delivery.session.id).handoff_status == "pending"
    assert _notifications(delivery) == []


def test_genuinely_unavailable_chat_still_gets_one_notification(delivery):
    current = delivery.chat.get_conversation_by_id(delivery.chat_id)
    assert delivery.chat.soft_delete_conversation(delivery.chat_id, expected_version=current["version"])
    result = delivery.publish()
    assert result["delivery"] == "notification_only"
    assert delivery.publish() is None
    assert [notice.id for notice in _notifications(delivery)] == [result["notification_id"]]


@pytest.mark.parametrize("delivery", ["sqlite"], indirect=True)
@pytest.mark.parametrize("deleted", [False, True], ids=["live-receipt", "tombstoned-receipt"])
def test_orphaned_completion_receipt_never_selects_notification(delivery, monkeypatch, deleted):
    with monkeypatch.context() as retry:
        retry.setattr(delivery.db, "transition_terminal_chat_handoff", _lose_chat_ack)
        with pytest.raises(RuntimeError, match="injected Research acknowledgement failure"):
            delivery.publish()
    (message,) = delivery.chat.get_messages_for_conversation(delivery.chat_id)
    if deleted:
        delivery.chat.soft_delete_message(message["id"], expected_version=message["version"])
        assert delivery.chat.get_message_conversation_id(message["id"]) is None
    else:
        assert delivery.chat.get_message_conversation_id(message["id"]) == delivery.chat_id

    # Model a damaged SQLite file where a parent was removed outside FK enforcement.
    with closing(sqlite3.connect(delivery.chat.db_path_str)) as conn, conn:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("DELETE FROM conversations WHERE id = ?", (delivery.chat_id,))
        assert conn.execute("SELECT deleted FROM messages WHERE id = ?", (message["id"],)).fetchone() == (int(deleted),)
    assert delivery.chat.get_message_by_id(message["id"], include_deleted=True) is None

    failure = None
    try:
        delivery.publish()
    except ResearchHandoffRejected as exc:
        failure = exc
    assert _notifications(delivery) == []
    assert str(failure) == "research_chat_completion_replay_mismatch"
    assert delivery.db.get_chat_handoff(delivery.session.id).handoff_status == "pending"
