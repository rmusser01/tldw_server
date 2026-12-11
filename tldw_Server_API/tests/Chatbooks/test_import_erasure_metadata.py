"""Erase managed import diagnostics while preserving the user's import source."""

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import execution_json
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.app.core.DB_Management.chacha.native_import_residuals import (
    redact_import_chat_payloads,
    verify_import_chat_payloads_erased,
)
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import encode_native_admission
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import (
    persisted_receipt,
)
from tldw_Server_API.tests.DB_Management.test_native_erasure_epochs import (
    sqlite_receipt_setup as sqlite_receipt_setup,
)


@pytest.mark.parametrize("qualified", [True, False])
async def test_import_copy_requires_original_and_preserves_source(sqlite_receipt_setup, qualified, monkeypatch, tmp_path):
    db = sqlite_receipt_setup["db"]
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "chatbook-jobs.db"))
    ChatbookService(db.client_id, db, user_id_int=sqlite_receipt_setup["user_id"])
    original = db.capture_chat_write_admission()
    receipt = await persisted_receipt(sqlite_receipt_setup, db, "import-residual")
    source = str(tmp_path / "user-owned.chatbook")
    metadata = {"conversation_snapshot": "managed historical content"}
    if qualified:
        metadata["chat_write_admission"] = encode_native_admission(original)
    args = ("import-one", db.client_id, "failed", source, "copied error", '["copied conflict"]', '["copied warning"]', execution_json(metadata))
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO import_jobs(job_id,user_id,status,chatbook_path,error_message,conflicts,warnings,metadata) "
            "VALUES(?,?,?,?,?,?,?,?)", args,
        )

    with db.transaction() as conn:
        if qualified:
            assert redact_import_chat_payloads(db, receipt.subject, closed_epoch=original.epoch + 1, limit=4, conn=conn) == 1
            verify_import_chat_payloads_erased(db, receipt.subject, conn=conn)
        else:
            with pytest.raises(ValueError, match="native_erasure_import_copy_unqualified"):
                redact_import_chat_payloads(db, receipt.subject, closed_epoch=original.epoch + 1, limit=4, conn=conn)
        row = conn.execute("SELECT * FROM import_jobs WHERE job_id=?", ("import-one",)).fetchone()
    assert row["chatbook_path"] == source
    if qualified:
        assert row["error_message"] is None and row["warnings"] == row["conflicts"] == "[]"
        assert "managed historical content" not in row["metadata"]
    else:
        assert row["metadata"] == execution_json(metadata)


@pytest.mark.parametrize("status", ["pending", "in_progress"])
async def test_active_local_import_retires_with_its_original_owner(sqlite_receipt_setup, status, monkeypatch, tmp_path):
    db = sqlite_receipt_setup["db"]
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "chatbook-jobs.db"))
    ChatbookService(db.client_id, db, user_id_int=sqlite_receipt_setup["user_id"])
    original = db.capture_chat_write_admission()
    receipt = await persisted_receipt(sqlite_receipt_setup, db, "active-import-residual")
    source = str(tmp_path / "user-owned.json")
    metadata = {
        "acceptance_kind": "import",
        "chat_write_admission": encode_native_admission(original),
        "import_parameters": {"source_format": "openwebui_json", "file_token": source, "import_media": False},
    }
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO import_jobs(job_id,user_id,status,chatbook_path,metadata) VALUES(?,?,?,?,?)",
            ("active-import", db.client_id, status, source, execution_json(metadata)),
        )
        closed = db.native_owners.close_admission(db.client_id, expected_epoch=original.epoch, conn=conn)
        assert redact_import_chat_payloads(db, receipt.subject, closed_epoch=closed, limit=4, conn=conn) == 1
        verify_import_chat_payloads_erased(db, receipt.subject, conn=conn)
        row = conn.execute("SELECT status,chatbook_path FROM import_jobs WHERE job_id=?", ("active-import",)).fetchone()
    assert (row["status"], row["chatbook_path"]) == ("cancelled", source)


@pytest.mark.parametrize("managed_upload", [False, True])
async def test_unqualified_external_import_files_block_verification(
    sqlite_receipt_setup, managed_upload, monkeypatch, tmp_path,
):
    db = sqlite_receipt_setup["db"]
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "chatbook-jobs.db"))
    ChatbookService(db.client_id, db, user_id_int=sqlite_receipt_setup["user_id"])
    original = db.capture_chat_write_admission()
    receipt = await persisted_receipt(sqlite_receipt_setup, db, "hydration-residual")
    metadata = {
        "acceptance_kind": "openwebui_attachment_hydration",
        "chat_write_admission": encode_native_admission(original),
        "hydration_parameters": {"openwebui_data_root": str(tmp_path), "process_supported_files": False},
    }
    source = ""
    if managed_upload:
        source = "temp/original.chatbook"
        metadata = {"chat_erasure_terminal": receipt.subject.owner_namespace_id}
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO import_jobs(job_id,user_id,status,chatbook_path,metadata) VALUES(?,?,?,?,?)",
            ("finished-import", db.client_id, "completed", source, execution_json(metadata)),
        )
        closed = db.native_owners.close_admission(db.client_id, expected_epoch=original.epoch, conn=conn)
        with pytest.raises(ValueError, match="native_erasure_import_external_copy_unqualified"):
            redact_import_chat_payloads(db, receipt.subject, closed_epoch=closed, limit=4, conn=conn)
    with db.transaction() as conn:
        with pytest.raises(ValueError, match="native_erasure_import_copy_incomplete"):
            verify_import_chat_payloads_erased(db, receipt.subject, conn=conn)


@pytest.mark.parametrize("bulk", [False, True])
@pytest.mark.parametrize("qualified", [True, False])
async def test_history_removal_preserves_import_erasure_evidence(
    sqlite_receipt_setup, bulk, qualified, monkeypatch, tmp_path,
):
    db = sqlite_receipt_setup["db"]
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "chatbook-jobs.db"))
    service = ChatbookService(db.client_id, db, user_id_int=sqlite_receipt_setup["user_id"])
    original = db.capture_chat_write_admission()
    receipt = await persisted_receipt(sqlite_receipt_setup, db, "hidden-hydration")
    metadata = {
        "acceptance_kind": "openwebui_attachment_hydration",
        "chat_write_admission": encode_native_admission(original),
        "hydration_parameters": {
            "openwebui_data_root": str(tmp_path), "process_supported_files": False, "scope": {},
        },
    }
    if not qualified:
        metadata = {"source_format": "openwebui_db"}
    job_id = "hidden-hydration"
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO import_jobs(job_id,user_id,status,chatbook_path,metadata) VALUES(?,?,?,?,?)",
            (job_id, db.client_id, "completed", "", execution_json(metadata)),
        )
    if bulk:
        assert service.delete_finished_jobs()["import_jobs_removed"] == 1
    else:
        assert service.delete_import_job(job_id)
    assert service.get_import_job(job_id) is None
    assert service.count_import_jobs() == 0
    assert service.list_import_jobs() == []
    retained = service._get_import_job(job_id)
    assert retained is not None
    assert retained.metadata == metadata

    with db.transaction() as conn:
        closed = db.native_owners.close_admission(db.client_id, expected_epoch=original.epoch, conn=conn)
        blocker = (
            "native_erasure_import_external_copy_unqualified" if qualified else "native_erasure_import_copy_unqualified"
        )
        with pytest.raises(ValueError, match=blocker):
            redact_import_chat_payloads(db, receipt.subject, closed_epoch=closed, limit=4, conn=conn)
