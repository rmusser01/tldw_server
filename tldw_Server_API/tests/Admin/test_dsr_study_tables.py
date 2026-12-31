"""DSR export and erasure cover every ChaCha study table on SQLite and PostgreSQL."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType, DatabaseBackend
from tldw_Server_API.app.core.DB_Management.chacha.study_dsr import (
    STUDY_DSR_TABLES_DELETE_ORDER,
    _STUDY_SYNC_LOG_ENTITIES,
    count_study_data,
    erase_study_data,
    export_study_data,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.services import admin_data_subject_requests_service as service

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


def _make_mock_dsr_repo() -> MagicMock:
    repo = MagicMock()

    @asynccontextmanager
    async def _guard(_request_id: int):
        yield None

    repo.erasure_guard.side_effect = _guard
    repo.update_request_status = AsyncMock(return_value={})
    return repo


def _count_study_sync_log(db: CharactersRAGDB) -> int:
    placeholders = ", ".join("?" for _ in _STUDY_SYNC_LOG_ENTITIES)
    with db.transaction() as conn:
        if db.backend_type == BackendType.POSTGRESQL:
            row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM sync_log WHERE entity IN ({placeholders}) AND client_id = ?",  # nosec B608 -- fixed placeholders
                (*_STUDY_SYNC_LOG_ENTITIES, str(db.client_id)),
            ).fetchone()
        else:
            row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM sync_log WHERE entity IN ({placeholders})",  # nosec B608 -- fixed placeholders
                _STUDY_SYNC_LOG_ENTITIES,
            ).fetchone()
    if row is None:
        return 0
    return int(row["cnt"] if isinstance(row, dict) else row[0])


def _seed_all_study_tables(db: CharactersRAGDB, label: str) -> None:
    """Seed at least one owned row in every table of STUDY_DSR_TABLES_DELETE_ORDER."""
    deck = db.flashcard_store.add_deck(f"{label} private deck")
    card_uuid = db.flashcard_store.add_flashcard(
        {
            "deck_id": deck,
            "front": f"{label} secret question",
            "back": f"{label} secret answer",
            "tags": [f"{label.lower()}-study-tag"],
        }
    )
    db.flashcard_store.review_flashcard(card_uuid, 3)
    db.flashcard_store.add_flashcard_asset(
        image_bytes=f"{label}-binary-png".encode(),
        mime_type="image/png",
    )
    db.flashcard_store.add_flashcard_template(
        name=f"{label} template",
        model_type="basic",
        front_template=f"{label} front",
        back_template=f"{label} back",
    )
    db.flashcard_store.upsert_deck_share(deck, user_id=4, shared_by=int(db.client_id))
    pack = db.flashcard_store.create_study_pack(
        title=f"{label} study pack",
        workspace_id=None,
        deck_id=deck,
        source_bundle_json={"items": [{"source_type": "note", "source_id": f"{label}-note"}]},
        generation_options_json={"deck_mode": "new"},
    )
    db.flashcard_store.publish_study_pack_job(
        db.client_id,
        f"uuid:{label.lower()}-job",
        lambda: {"pack_id": pack},
    )
    db.flashcard_store.add_study_pack_cards(pack, [card_uuid])
    db.flashcard_store.add_flashcard_citations(
        card_uuid,
        [{"source_type": "note", "source_id": f"{label}-note", "citation_text": f"{label} citation"}],
    )
    db.workspace_store.create_source_review_plan(
        title=f"{label} review plan",
        starts_on="2026-12-22",
        timezone_name="UTC",
        source_bundle_json={"items": [{"source_type": "note", "source_id": f"{label}-note"}]},
        schedule=[
            {
                "offset_value": 1,
                "offset_unit": "day",
                "activity_type": "flashcards",
                "due_at": "2026-12-25T00:00:00Z",
            }
        ],
    )
    snapshot_id = db.flashcard_store.create_suggestion_snapshot(
        service="flashcards",
        activity_type="flashcard_review_session",
        anchor_type="flashcard_review_session",
        anchor_id=101,
        suggestion_type="study_suggestions",
        payload_json={"topics": [{"display_label": f"{label} topic"}]},
    )
    db.flashcard_store.create_suggestion_generation_link(
        snapshot_id=snapshot_id,
        target_service="flashcards",
        target_type="deck",
        target_id=f"deck:{deck}",
        selection_fingerprint=f"{label.lower()}-fp",
    )

    # Seed quizzes, quiz_questions, quiz_attempts, quiz_remediation_conversions,
    # study_assistant_threads/messages (both flashcard + quiz contexts), and research_study_outputs.
    quiz, questions = db.quiz_store.create_quiz_with_questions(
        {"name": f"{label} private quiz", "description": f"{label} quiz desc", "client_id": db.client_id},
        [
            {
                "question_type": "true_false",
                "question_text": f"{label} quiz question?",
                "correct_answer": "true",
                "client_id": db.client_id,
            }
        ],
    )
    quiz_id = int(quiz["id"])
    question_id = int(questions[0]["id"])
    is_pg = db.backend_type == BackendType.POSTGRESQL
    now_iso = "2026-12-22T00:00:00Z"
    workspace_id = f"ws-{label.lower()}-{db.client_id}"
    with db.transaction() as conn:
        if is_pg:
            attempt_row = conn.execute(
                "INSERT INTO quiz_attempts(quiz_id, total_possible, client_id) VALUES (?, ?, ?) RETURNING id",
                (quiz_id, 1, db.client_id),
            ).fetchone()
            attempt_id = int(attempt_row["id"])
        else:
            attempt_id = int(
                conn.execute(
                    "INSERT INTO quiz_attempts(quiz_id, total_possible, client_id) VALUES (?, ?, ?)",
                    (quiz_id, 1, db.client_id),
                ).lastrowid
            )
        conn.execute(
            """
            INSERT INTO quiz_remediation_conversions(
                attempt_id, quiz_id, question_id, status, target_deck_id,
                target_deck_name_snapshot, flashcard_count, flashcard_uuids_json, client_id
            ) VALUES (?, ?, ?, 'active', ?, ?, 1, ?, ?)
            """,
            (attempt_id, quiz_id, question_id, deck, f"{label} private deck", json.dumps([card_uuid]), db.client_id),
        )
        if is_pg:
            fc_thread_id = int(
                conn.execute(
                    "INSERT INTO study_assistant_threads(context_type, flashcard_uuid, client_id) "
                    "VALUES ('flashcard', ?, ?) RETURNING id",
                    (card_uuid, db.client_id),
                ).fetchone()["id"]
            )
            qz_thread_id = int(
                conn.execute(
                    "INSERT INTO study_assistant_threads(context_type, quiz_attempt_id, question_id, client_id) "
                    "VALUES ('quiz_attempt_question', ?, ?, ?) RETURNING id",
                    (attempt_id, question_id, db.client_id),
                ).fetchone()["id"]
            )
        else:
            fc_thread_id = int(
                conn.execute(
                    "INSERT INTO study_assistant_threads(context_type, flashcard_uuid, client_id) "
                    "VALUES ('flashcard', ?, ?)",
                    (card_uuid, db.client_id),
                ).lastrowid
            )
            qz_thread_id = int(
                conn.execute(
                    "INSERT INTO study_assistant_threads(context_type, quiz_attempt_id, question_id, client_id) "
                    "VALUES ('quiz_attempt_question', ?, ?, ?)",
                    (attempt_id, question_id, db.client_id),
                ).lastrowid
            )
        for thread_id, prompt_text in (
            (fc_thread_id, f"{label} flashcard mnemonic"),
            (qz_thread_id, f"{label} quiz explanation"),
        ):
            conn.execute(
                """
                INSERT INTO study_assistant_messages(
                    thread_id, role, action_type, input_modality, content, client_id
                ) VALUES (?, 'user', 'explain', 'text', ?, ?)
                """,
                (thread_id, prompt_text, db.client_id),
            )
        conn.execute(
            "INSERT INTO workspaces(id, name, client_id) VALUES (?, ?, ?)",
            (workspace_id, f"{label} Workspace", db.client_id),
        )
        conn.execute(
            """
            INSERT INTO research_study_outputs(
                owner_user_id, workspace_id, operation_id, request_fingerprint,
                output_kind, owner_id, generation_json, created_at
            ) VALUES (?, ?, ?, ?, 'flashcards', ?, ?, ?)
            """,
            (
                str(db.client_id),
                workspace_id,
                f"op-{label.lower()}",
                "a" * 64,
                deck,
                json.dumps({"deck": f"{label} private deck"}),
                now_iso,
            ),
        )


async def test_sqlite_dsr_export_and_erasure_cover_every_study_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SQLite DSR preview, export, and erasure cover all 23 study tables, purge sync_log, and preserve other users."""
    monkeypatch.setenv("TLDW_DB_ALLOWED_BASE_DIRS", str(tmp_path))
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(service, "_notes_content_backend_is_postgres", lambda: False)

    alice_path = service.DatabasePaths.get_chacha_db_path(701)
    bob_path = service.DatabasePaths.get_chacha_db_path(702)
    alice_path.parent.mkdir(parents=True, exist_ok=True)
    bob_path.parent.mkdir(parents=True, exist_ok=True)
    alice_db = CharactersRAGDB(alice_path, client_id="701")
    bob_db = CharactersRAGDB(bob_path, client_id="702")

    try:
        _seed_all_study_tables(alice_db, "Alice")
        _seed_all_study_tables(bob_db, "Bob")

        # Preview fails closed when a user's SQLite ChaChaNotes.db is missing.
        with pytest.raises(service.DataSubjectRequestCoverageUnavailableError):
            await service._count_study_data(999999)

        alice_count = await service._count_study_data(701)
        bob_count_before = await service._count_study_data(702)
        assert alice_count >= len(STUDY_DSR_TABLES_DELETE_ORDER)
        assert bob_count_before >= len(STUDY_DSR_TABLES_DELETE_ORDER)
        assert _count_study_sync_log(alice_db) > 0
        assert _count_study_sync_log(bob_db) > 0

        # Export via execute_dsr_export covers every study table as JSON-serializable data.
        export_repo = _make_mock_dsr_repo()
        export_result = await service.execute_dsr_export(
            request_id=10,
            user_id=701,
            selected_categories=["study_data"],
            dsr_repo=export_repo,
        )
        assert export_result["status"] == "completed"
        assert export_result["errors"] == {}
        exported_study = export_result["categories"]["study_data"]
        assert set(exported_study.keys()) == set(STUDY_DSR_TABLES_DELETE_ORDER)
        for table in STUDY_DSR_TABLES_DELETE_ORDER:
            assert len(exported_study[table]) >= 1, f"SQLite DSR export missed table {table}"

        # Payload must serialize cleanly to JSON (including binary flashcard_assets.image_data).
        serialized = json.dumps(exported_study)
        assert "Alice private deck" in serialized
        assert "Alice secret question" in serialized
        assert "Alice private quiz" in serialized
        assert "Alice quiz explanation" in serialized
        assert "Bob private deck" not in serialized

        # Erasure via execute_dsr_erasure removes every study table row and sync_log entry for Alice only.
        erasure_repo = _make_mock_dsr_repo()
        erasure_result = await service.execute_dsr_erasure(
            request_id=11,
            user_id=701,
            selected_categories=["study_data"],
            dsr_repo=erasure_repo,
        )
        assert erasure_result["status"] == "completed"
        assert erasure_result["errors"] == {}
        assert erasure_result["categories"]["study_data"]["deleted_count"] == alice_count

        assert await service._count_study_data(701) == 0
        assert _count_study_sync_log(alice_db) == 0
        post_export = await service._export_study_data(701)
        assert all(rows == [] for rows in post_export.values())

        # Bob's study data and sync_log are completely untouched.
        assert await service._count_study_data(702) == bob_count_before
        assert _count_study_sync_log(bob_db) > 0
        bob_export = await service._export_study_data(702)
        assert all(len(bob_export[table]) >= 1 for table in STUDY_DSR_TABLES_DELETE_ORDER)
    finally:
        alice_db.close_all_connections()
        bob_db.close_all_connections()


@pytest.mark.postgres
@pytest.mark.owner_isolation
async def test_postgres_dsr_export_and_erasure_cover_every_study_table_and_preserve_other_tenant(
    pg_restricted_backend: DatabaseBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PostgreSQL DSR export and erasure cover all 23 study tables under a restricted role without touching other tenants."""
    alice_db = CharactersRAGDB(db_path=":memory:", client_id="940001", backend=pg_restricted_backend)
    bob_db = CharactersRAGDB(db_path=":memory:", client_id="940002", backend=pg_restricted_backend)
    try:
        _seed_all_study_tables(alice_db, "AlicePG")
        _seed_all_study_tables(bob_db, "BobPG")

        # Exercise production _open_study_chacha_db / _close_study_chacha_db Postgres path directly.
        monkeypatch.setattr(service, "_notes_content_backend_is_postgres", lambda: True)
        monkeypatch.setattr(service, "_get_study_postgres_backend", lambda: pg_restricted_backend)

        alice_count = await service._count_study_data(940001)
        bob_count_before = await service._count_study_data(940002)
        assert alice_count >= len(STUDY_DSR_TABLES_DELETE_ORDER)
        assert bob_count_before >= len(STUDY_DSR_TABLES_DELETE_ORDER)
        assert _count_study_sync_log(alice_db) > 0
        assert _count_study_sync_log(bob_db) > 0

        # Non-Postgres export categories fail closed on PostgreSQL rather than silently returning [].
        pg_unsupported = await service.execute_dsr_export(
            request_id=19,
            user_id=940001,
            selected_categories=["notes", "chat_messages", "media_records"],
            dsr_repo=_make_mock_dsr_repo(),
        )
        assert pg_unsupported["status"] == "failed"
        assert set(pg_unsupported["errors"].keys()) == {"notes", "chat_messages", "media_records"}

        # Export Alice on shared PostgreSQL: every study table present, zero Bob rows.
        export_result = await service.execute_dsr_export(
            request_id=20,
            user_id=940001,
            selected_categories=["study_data"],
            dsr_repo=_make_mock_dsr_repo(),
        )
        assert export_result["status"] == "completed"
        exported_study = export_result["categories"]["study_data"]
        assert set(exported_study.keys()) == set(STUDY_DSR_TABLES_DELETE_ORDER)
        for table in STUDY_DSR_TABLES_DELETE_ORDER:
            assert len(exported_study[table]) >= 1, f"PostgreSQL DSR export missed table {table}"

        serialized = json.dumps(exported_study)
        assert "AlicePG private deck" in serialized
        assert "AlicePG private quiz" in serialized
        assert "AlicePG quiz explanation" in serialized
        assert "BobPG private deck" not in serialized

        # Erase Alice on shared PostgreSQL: zero Alice study rows or sync_log left, Bob intact.
        erasure_result = await service.execute_dsr_erasure(
            request_id=21,
            user_id=940001,
            selected_categories=["study_data"],
            dsr_repo=_make_mock_dsr_repo(),
        )
        assert erasure_result["status"] == "completed"
        assert erasure_result["categories"]["study_data"]["deleted_count"] == alice_count

        assert count_study_data(alice_db) == 0
        assert _count_study_sync_log(alice_db) == 0
        assert all(rows == [] for rows in export_study_data(alice_db).values())
        assert count_study_data(bob_db) == bob_count_before
        assert _count_study_sync_log(bob_db) > 0
        bob_exported = export_study_data(bob_db)
        assert all(len(bob_exported[table]) >= 1 for table in STUDY_DSR_TABLES_DELETE_ORDER)
        assert erase_study_data(alice_db) == dict.fromkeys(STUDY_DSR_TABLES_DELETE_ORDER, 0)
    finally:
        alice_db.close_connection()
        bob_db.close_connection()


async def test_dsr_export_retry_succeeds_after_partial_failure_and_live_count_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrying a failed export succeeds even when live counts change or a prior category fails."""
    from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    from tldw_Server_API.app.core.AuthNZ.migrations import ensure_authnz_tables
    from tldw_Server_API.app.core.AuthNZ.repos.data_subject_requests_repo import AuthnzDataSubjectRequestsRepo
    from tldw_Server_API.app.core.AuthNZ.settings import Settings
    from tldw_Server_API.tests.helpers.authnz_seed import ensure_test_user

    db_path = tmp_path / "dsr-export-retry.db"
    ensure_authnz_tables(db_path)
    pool = DatabasePool(Settings(DATABASE_URL=f"sqlite:///{db_path}"))
    await pool.initialize()
    try:
        uid = await ensure_test_user(pool, "export_subject", "export_subject@example.test")
        repo = AuthnzDataSubjectRequestsRepo(pool)
        await repo.ensure_schema()
        categories = ["notes", "study_data"]
        record = await repo.create_or_get_request(
            client_request_id="export-retry-1",
            requester_identifier="export_subject@example.test",
            resolved_user_id=uid,
            request_type="export",
            status="recorded",
            selected_categories=categories,
            preview_summary=[],
            coverage_metadata={"selected_categories": categories},
            requested_by_user_id=None,
            notes="export retry test",
        )

        notes_rows = [{"id": 1}]
        study_should_fail = True
        notes_should_fail = False

        async def _fake_notes(_user_id: int) -> list[dict[str, int]]:
            if notes_should_fail:
                raise RuntimeError("transient notes outage")
            return list(notes_rows)

        async def _fake_study(_user_id: int) -> dict[str, list[dict[str, int]]]:
            if study_should_fail:
                raise RuntimeError("transient study outage")
            return {"decks": [{"id": 10}]}

        monkeypatch.setitem(service._EXPORT_HANDLERS, "notes", _fake_notes)
        monkeypatch.setitem(service._EXPORT_HANDLERS, "study_data", _fake_study)

        # Attempt 1: notes succeeds (1 row), study_data fails -> status="failed".
        first = await service.execute_dsr_export(
            request_id=record["id"], user_id=uid, selected_categories=categories, dsr_repo=repo,
        )
        assert first["status"] == "failed"
        assert set(first["errors"]) == {"study_data"}

        # Attempt 2: previously passing notes now fails -> must record "failed", never 409 or wedge in "executing".
        notes_should_fail = True
        study_should_fail = False
        second = await service.execute_dsr_export(
            request_id=record["id"], user_id=uid, selected_categories=categories, dsr_repo=repo,
        )
        assert second["status"] == "failed"
        assert set(second["errors"]) == {"notes"}
        saved_after_second = await repo.get_request_by_id(record["id"])
        assert saved_after_second is not None and saved_after_second["status"] == "failed"

        # Attempt 3: live notes count increased (1 -> 2) and both succeed -> status="completed".
        notes_should_fail = False
        notes_rows.append({"id": 2})
        third = await service.execute_dsr_export(
            request_id=record["id"], user_id=uid, selected_categories=categories, dsr_repo=repo,
        )
        assert third["status"] == "completed"
        assert third["errors"] == {}
        assert len(third["categories"]["notes"]) == 2
        assert third["categories"]["study_data"] == {"decks": [{"id": 10}]}
    finally:
        await pool.close()


async def test_dsr_study_data_missing_sqlite_file_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recorded study_data export/erasure must fail closed if the SQLite ChaCha DB disappeared."""
    missing = tmp_path / "missing-chacha.db"
    monkeypatch.setattr(service, "_notes_content_backend_is_postgres", lambda: False)
    monkeypatch.setattr(service.DatabasePaths, "get_chacha_db_path", lambda _uid: missing)

    export_res = await service.execute_dsr_export(
        request_id=31, user_id=777, selected_categories=["study_data"], dsr_repo=_make_mock_dsr_repo(),
    )
    assert export_res["status"] == "failed"
    assert "study_data" in export_res["errors"]

    erasure_res = await service.execute_dsr_erasure(
        request_id=32, user_id=777, selected_categories=["study_data"], dsr_repo=_make_mock_dsr_repo(),
    )
    assert erasure_res["status"] == "failed"
    assert "study_data" in erasure_res["errors"]
    assert not missing.exists()
