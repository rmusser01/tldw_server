"""Archive snapshots bind every extracted document to its original member."""

import hashlib
import io
import zipfile

import pytest

from tldw_Server_API.app.core.Ingestion_Sources import archive_snapshot


@pytest.mark.parametrize("wrapper", ["", "export/"])
@pytest.mark.parametrize("reverse", [False, True])
def test_snapshot_keeps_distinct_members_with_the_same_basename(wrapper, reverse, monkeypatch):
    documents = {
        "notes.md": "Top level",
        "group/notes.md": "Nested",
        "other/group/notes.md": "More deeply nested",
    }
    members = [*documents.items(), ("unreadable.txt", "Text for the failed conversion")]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in reversed(members) if reverse else members:
            archive.writestr(wrapper + name, text)

    def convert_document(path):
        if path.suffix == ".txt":
            raise ValueError("Text conversion unavailable")
        return path.read_text(encoding="utf-8"), "markdown", {}

    monkeypatch.setattr(archive_snapshot, "convert_document_to_text", convert_document)
    items, failures = archive_snapshot.build_archive_snapshot_from_bytes_with_failures(
        archive_bytes=buffer.getvalue(),
        filename="notes.zip",
        sink_type="notes",
    )

    assert set(failures) == {"unreadable.txt"}
    assert {path: (item["relative_path"], item["text"], item["content_hash"]) for path, item in items.items()} == {
        path: (path, text, hashlib.sha256(text.encode()).hexdigest()) for path, text in documents.items()
    }
