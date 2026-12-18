"""Verify mailbox cardinality before any per-message ingestion work."""
from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.Email import Email_Processing_Lib as email_lib


def mailbox_bytes(count: int) -> bytes:
    return b"".join(
        f"From sender@example.org Sat Jan 01 00:00:00 2022\nFrom: Sender <sender@example.org>\n"
        f"Subject: Message {n}\n\nBody {n}\n\n".encode()
        for n in range(1, count + 1)
    )


def test_over_limit_mbox_rejected_before_processing_any_message(tmp_path, monkeypatch):
    monkeypatch.setattr(email_lib.tempfile, "tempdir", str(tmp_path))
    process_message = Mock(return_value={})
    monkeypatch.setattr(email_lib, "process_email_task", process_message)

    result = email_lib.process_mbox_bytes(
        file_bytes=mailbox_bytes(101), mbox_name="inbox.mbox", perform_chunking=True, perform_analysis=True,
    )
    assert result == [{
        "status": "Error", "input_ref": "inbox.mbox", "media_type": "email",
        "processing_source": "mbox:inbox.mbox", "error": "MBOX contains too many messages (>100)",
    }]
    process_message.assert_not_called()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("count", [0, 2, 100])
def test_mbox_retains_allowed_messages_in_order(count, tmp_path, monkeypatch):
    monkeypatch.setattr(email_lib.tempfile, "tempdir", str(tmp_path))
    results = email_lib.process_mbox_bytes(file_bytes=mailbox_bytes(count), mbox_name="inbox.mbox", perform_chunking=False)
    assert [(row["status"], row["input_ref"], row["processing_source"], row["metadata"]["email"]["subject"])
            for row in results] == [
        ("Success", f"inbox.mbox::message_{n}", f"mbox:inbox.mbox::message_{n}", f"Message {n}")
        for n in range(1, count + 1)
    ]
    assert list(tmp_path.iterdir()) == []


def test_mbox_without_a_from_separator_has_no_messages(tmp_path, monkeypatch):
    monkeypatch.setattr(email_lib.tempfile, "tempdir", str(tmp_path))
    assert email_lib.process_mbox_bytes(file_bytes=b"not an mbox\n", mbox_name="invalid.mbox") == []
    assert list(tmp_path.iterdir()) == []


def test_mbox_cleans_up_after_partial_write(tmp_path, monkeypatch):
    path = tmp_path / "partial.mbox"

    @contextmanager
    def failed_write(*, delete):
        with path.open("wb") as stream:
            stream.write(b"partial")
            writer = Mock(wraps=stream)
            writer.name = stream.name
            writer.write.side_effect = OSError("write failed")
            yield writer

    monkeypatch.setattr(email_lib.tempfile, "NamedTemporaryFile", failed_write)
    result = email_lib.process_mbox_bytes(file_bytes=mailbox_bytes(1), mbox_name="inbox.mbox")
    assert result[0]["status"] == "Error"
    assert not path.exists()
