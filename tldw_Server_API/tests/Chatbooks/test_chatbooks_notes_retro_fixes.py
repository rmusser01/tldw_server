"""Regression tests for Chatbooks, Notes, and ChaChaNotes retro Important findings (TASK-17907)."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from tldw_Server_API.app.api.v1.endpoints import notes as notes_ep
from tldw_Server_API.app.core.Chatbooks.chatbook_format_v1_1 import (
    build_preview_report,
    validate_v1_1_before_import,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management import chatbook_export_cleanup
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    ConflictError,
)
from tldw_Server_API.app.core.Writing import note_title

pytestmark = pytest.mark.unit


# --- #5265: chatbook_export_cleanup wraps expire_export & finish_cleanup inside db.transaction() ---


def test_chatbook_export_cleanup_uses_transaction_for_writes() -> None:
    events: list[str] = []

    class _FakeDB:
        @contextlib.contextmanager
        def transaction(self) -> Any:
            events.append("tx.enter")
            try:
                yield self
                events.append("tx.commit")
            except BaseException:
                events.append("tx.rollback")
                raise

        def execute_query(self, sql: str, params: tuple[Any, ...], **kwargs: Any) -> Any:
            assert kwargs.get("commit") is False
            events.append("exec:" + sql.split()[0])
            if "boom" in params:
                raise BackendDatabaseError("simulated PG write failure")
            return SimpleNamespace(rowcount=1)

    db = cast(Any, _FakeDB())
    assert chatbook_export_cleanup.expire_export(db, "u1", "2026-01-01", "job-1", "/tmp/a.zip") is True
    chatbook_export_cleanup.finish_cleanup(db, "u1", "job-1", "/tmp/a.zip")
    with pytest.raises(BackendDatabaseError):
        chatbook_export_cleanup.expire_export(db, "u1", "2026-01-01", "boom", "/tmp/b.zip")
    with pytest.raises(BackendDatabaseError):
        chatbook_export_cleanup.finish_cleanup(db, "u1", "boom", "/tmp/b.zip")

    assert events == [
        "tx.enter",
        "exec:UPDATE",
        "tx.commit",
        "tx.enter",
        "exec:UPDATE",
        "tx.commit",
        "tx.enter",
        "exec:UPDATE",
        "tx.rollback",
        "tx.enter",
        "exec:UPDATE",
        "tx.rollback",
    ]


# --- #5212: _finish_export_archive unlinks output_path on non-cancellation BaseException ---


@pytest.mark.asyncio
async def test_finish_export_archive_unlinks_zip_on_non_cancellation_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    svc = ChatbookService.__new__(ChatbookService)
    svc.db = cast(Any, SimpleNamespace())
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    output_path = tmp_path / "export.zip"

    def _write_zip(_w: Path, out: Path, _m: Any) -> None:
        out.write_bytes(b"PK\x03\x04dummy")

    monkeypatch.setattr(svc, "_create_zip_archive", _write_zip)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.DB_Management.notes_purge_exports.finish_export",
        lambda *_a, **_kw: (_ for _ in ()).throw(BackendDatabaseError("receipt write failed")),
    )

    with pytest.raises(BackendDatabaseError, match="receipt write failed"):
        await svc._finish_export_archive(work_dir, output_path, cast(Any, SimpleNamespace()), "epoch-1")
    assert not output_path.exists()


# --- #5203: chatbook_format_v1_1 path normalization, duplicate invalid_integrity, OSError, reject_import ---


def test_v1_1_validation_rejects_path_aliases_duplicate_invalid_integrity_and_sets_incompatible(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    conv_rel = "content/conversations/conversation_1.json"
    conv_file = tmp_path / conv_rel
    conv_file.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {"messages": [{"attachments": [{"type": "image", "file_path": "media/img.png"}]}]}
    ).encode("utf-8")
    conv_file.write_bytes(payload)
    good_digest = "sha256:" + hashlib.sha256(payload).hexdigest()

    # Same-tree symlink alias to conv_file: entry 1 verifies conv_rel, then alias fails invalid_integrity,
    # proving invalid_resolved removes conv_file from verified_files AND skips json.loads on conv_rel.
    alias_rel = "content/conversations/conversation_alias.json"
    (tmp_path / alias_rel).symlink_to(conv_file)
    long_rel = "a/" + ("b" * 4000)

    manifest = SimpleNamespace(
        version="1.1.0",
        features_used=["future_feature_x"],
        compatibility={"unsupported_feature_behavior": "reject_import"},
        file_inventory=[
            {"path": conv_rel, "integrity": {"value": good_digest}},
            {"path": alias_rel, "integrity": {"value": "not-a-sha256"}},
            {"path": f"./{conv_rel}", "integrity": {"value": good_digest}},
            {"path": "content/../content/conversations/conversation_1.json", "integrity": {"value": good_digest}},
            {"path": long_rel, "integrity": {"value": good_digest}},
        ],
        content_items=[{"id": "1", "type": "conversation", "file_path": conv_rel}],
    )
    report = build_preview_report(manifest, tmp_path)
    assert report["compatibility"]["status"] == "incompatible"
    assert report["integrity"]["verified_files"] == 0
    failed_by_path = {f["path"]: f["reason"] for f in report["integrity"]["failed_files"]}
    assert failed_by_path[alias_rel] == "invalid_integrity"
    assert failed_by_path[f"./{conv_rel}"] == "unsafe_path"
    assert failed_by_path["content/../content/conversations/conversation_1.json"] == "unsafe_path"
    assert failed_by_path[long_rel] == "unsafe_path"
    # Invalidated conversation file must NOT be parsed into json.loads to emit media/img.png missing error.
    assert not any("media/img.png" in err for err in report["errors"])
    ok, _warnings, errors = validate_v1_1_before_import(manifest, tmp_path)
    assert ok is False
    assert any("rejected before import" in err for err in errors)

    # sha256_file raising OSError yields unreadable_file rather than unhandled 500.
    from tldw_Server_API.app.core.Chatbooks import chatbook_format_v1_1

    monkeypatch.setattr(
        chatbook_format_v1_1,
        "sha256_file",
        lambda _p: (_ for _ in ()).throw(OSError("permission denied")),
    )
    unreadable_manifest = SimpleNamespace(
        version="1.1.0",
        features_used=[],
        compatibility={},
        file_inventory=[{"path": conv_rel, "integrity": {"value": good_digest}}],
        content_items=[],
    )
    unreadable_report = build_preview_report(unreadable_manifest, tmp_path)
    assert unreadable_report["integrity"]["verified_files"] == 0
    assert unreadable_report["integrity"]["failed_files"] == [
        {"path": conv_rel, "reason": "unreadable_file"}
    ]


# --- #5195: note_title punctuation/quoted-whitespace/negative max_len & notes._build_title_opts ---


def test_note_title_handles_punctuation_prefix_quoted_whitespace_and_negative_max_len(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert note_title._truncate_title("Hello world", -5) == ""
    assert note_title._truncate_title("Hello world", 0) == ""

    # Punctuation-prefixed title truncated at short max_len must never return empty string.
    short = note_title.generate_note_title_heuristic("--- Hello world", max_len=3)
    assert short and len(short) <= 3

    # Quoted whitespace AND punctuation-only titles from LLM must fall back to heuristic instead of passing through.
    monkeypatch.setitem(note_title.core_settings, "NOTES_TITLE_LLM_ENABLED", True)
    prompt = SimpleNamespace(parts={"system": "sys", "title_instruction": "Make a title"})
    for bad_llm_output in ('"   "', "---", "..."):
        monkeypatch.setattr(
            note_title,
            "perform_chat_api_call",
            lambda _out=bad_llm_output, **_kw: {"choices": [{"message": {"content": _out}}]},
        )
        generated = note_title.generate_note_title(
            "Meaningful note content here",
            options=note_title.TitleGenOptions(strategy="llm", max_len=20),
            service_prompt=cast(Any, prompt),
        )
        assert generated.strip() == "Meaningful note"

    # notes._build_title_opts honors title_max_len in 1..9 instead of raising to 10.
    opts = notes_ep._build_title_opts(SimpleNamespace(title_max_len=5, title_strategy="heuristic", language=None))
    assert opts.max_len == 5


# --- #5164: delete_note & purge_deleted_note use savepoint_transaction() to prevent nested rollback leaks ---


def test_delete_and_purge_note_rollback_cleanly_inside_outer_transaction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db = CharactersRAGDB(db_path=str(tmp_path / "chacha.db"), client_id="u1")
    try:
        nid = db.add_note(title="Keep me", content="body")
        note_row = db.get_note_by_id(nid)
        assert note_row is not None
        ver = int(note_row["version"])
        # Seed a studio document row for this note.
        digest = "sha256:" + ("a" * 64)
        with db.transaction() as conn:
            conn.execute(
                "INSERT INTO note_studio_documents(owner_user_id,dataset_id,note_id,payload_json,template_type,"
                "handwriting_mode,note_hash,accepted_provenance_json,created_at,last_modified,canonical_hash) "
                "VALUES(?,?,?,'{}','lined','off',?,'{}',CURRENT_TIMESTAMP,CURRENT_TIMESTAMP,?)",
                ("u1", "default", nid, digest, digest),
            )

        # Call delete_note(hard_delete=True) inside an outer transaction where _delete_note_row fails
        # with ConflictError; savepoint rollback must keep the studio document intact!
        with db.transaction():
            with monkeypatch.context() as mp:
                mp.setattr(
                    db.note_store,
                    "_delete_note_row",
                    lambda *_a, **_kw: (_ for _ in ()).throw(
                        ConflictError("simulated race", entity="notes", identifier=nid)
                    ),
                )
                with pytest.raises(ConflictError):
                    db.delete_note(nid, expected_version=ver, hard_delete=True)

            # Outer transaction still sees the intact note AND studio row.
            row = db.execute_query(
                "SELECT count(*) AS cnt FROM note_studio_documents WHERE note_id = ?", (nid,)
            ).fetchone()
            assert int(row["cnt"]) == 1

        # Same savepoint guarantee for purge_deleted_note after soft delete.
        assert db.delete_note(nid, expected_version=ver, hard_delete=False) is True
        soft_ver = int(db.get_note_by_id(nid, include_deleted=True)["version"])
        with db.transaction():
            with monkeypatch.context() as mp:
                mp.setattr(
                    db.note_store,
                    "_delete_note_row",
                    lambda *_a, **_kw: (_ for _ in ()).throw(
                        ConflictError("simulated purge race", entity="notes", identifier=nid)
                    ),
                )
                with pytest.raises(ConflictError):
                    db.note_store.purge_deleted_note(nid, expected_version=soft_ver)

            row2 = db.execute_query(
                "SELECT count(*) AS cnt FROM note_studio_documents WHERE note_id = ?", (nid,)
            ).fetchone()
            assert int(row2["cnt"]) == 1
    finally:
        db.close_connection()


# --- #5207: delete_question(hard_delete=True) checks expected_version & catches BackendDatabaseError ---


def test_delete_question_hard_delete_enforces_expected_version_and_wraps_backend_db_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db = CharactersRAGDB(db_path=str(tmp_path / "quiz.db"), client_id="u1")
    try:
        quiz_id = int(db.create_quiz(name="Q1", description="desc"))
        qid = int(
            db.create_question(
                quiz_id=quiz_id,
                question_type="multiple_choice",
                question_text="2+2?",
                options=["3", "4"],
                correct_answer="4",
            )
        )
        q_row = db.get_question(qid)
        assert q_row is not None
        qver = int(q_row["version"])

        with pytest.raises(ConflictError, match="Version mismatch"):
            db.delete_question(qid, expected_version=qver + 99, hard_delete=True, quiz_id=quiz_id)

        # Question still exists because hard_delete respected expected_version.
        assert db.get_question(qid) is not None

        # BackendDatabaseError from PG backend is wrapped in CharactersRAGDBError for update & delete.
        monkeypatch.setattr(
            db,
            "_get_question_row_for_mutation",
            lambda *_a, **_kw: (_ for _ in ()).throw(BackendDatabaseError("pg lost")),
        )
        with pytest.raises(CharactersRAGDBError, match="Failed to update question"):
            db.update_question(qid, {"question_text": "3+3?"}, quiz_id=quiz_id)
        # No-op update branch (empty updates with quiz_id) also wraps BackendDatabaseError.
        with pytest.raises(CharactersRAGDBError, match="Failed to update question"):
            db.update_question(qid, {}, quiz_id=quiz_id)
        with pytest.raises(CharactersRAGDBError, match="Failed to delete question"):
            db.delete_question(qid, hard_delete=False, quiz_id=quiz_id)
    finally:
        db.close_connection()
