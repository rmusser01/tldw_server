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
