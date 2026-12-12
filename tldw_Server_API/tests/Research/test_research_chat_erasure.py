"""Qualify the Research copy owned by an exact closed chat epoch."""

import sqlite3

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import (
    NativeAdmission,
    encode_native_admission,
)
from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchSessionsDB
from tldw_Server_API.app.core.Research.handoff_authority import OriginalResearchChat


def _session(db, owner, *, original=None):
    options = {} if original is None else {
        "handoff_chat_id": original.chat_id,
        "handoff_launch_message_id": "original-message",
        "handoff_chat_admission_json": encode_native_admission(original.admission),
        "handoff_chat_subject_json": original.encode_subject(),
    }
    return db.create_session(
        owner_user_id=owner, query="retained independent research question", source_policy="public_web_only",
        autonomy_mode="balanced", limits_json={}, **options,
    )


def test_removes_only_original_chat_handoff(tmp_path):
    db = ResearchSessionsDB(tmp_path / "research.db")
    subject = FrozenChatSubject(1, "original-pool", "1", "a" * 32)
    target = _session(db, "1", original=OriginalResearchChat(
        "original-chat", NativeAdmission("1", 0, subject.owner_namespace_id), subject, "a" * 32,
    ))
    other_subject = FrozenChatSubject(2, "other-pool", "2", "b" * 32)
    other = _session(db, "2", original=OriginalResearchChat(
        "other-chat", NativeAdmission("2", 0, other_subject.owner_namespace_id), other_subject, "b" * 32,
    ))
    db.mark_chat_handoff_failed(target.id, last_error="copied chat output")

    assert db.redact_owner_chat_payloads(subject, closed_epoch=1, limit=1) == 1
    db.verify_owner_chat_payloads_erased(subject)
    assert db.get_chat_handoff(target.id) is None
    assert db.get_session(target.id).query == target.query
    assert db.get_chat_handoff(other.id).chat_id == "other-chat"


def test_unknown_legacy_handoff_blocks_redaction(tmp_path):
    db = ResearchSessionsDB(tmp_path / "research.db")
    subject = FrozenChatSubject(1, "original-pool", "1", "a" * 32)
    session = _session(db, "1")
    original = db.create_chat_handoff(session_id=session.id, owner_user_id="1", chat_id="legacy")

    with pytest.raises(ValueError, match="native_erasure_research_copy_unqualified"):
        db.redact_owner_chat_payloads(subject, closed_epoch=1, limit=8)
    assert db.get_chat_handoff(session.id) == original


def test_uninitialized_replacement_research_store_cannot_prove_absence(tmp_path):
    target = tmp_path / "research.db"
    db = ResearchSessionsDB(target)
    subject = FrozenChatSubject(1, "original-pool", "1", "a" * 32)
    displaced = tmp_path / "displaced.db"
    target.rename(displaced)
    sqlite3.connect(target).close()

    with pytest.raises(ValueError, match="native_erasure_research_copy_unqualified"):
        db.verify_owner_chat_payloads_erased(subject)
    assert target.stat().st_size == 0
