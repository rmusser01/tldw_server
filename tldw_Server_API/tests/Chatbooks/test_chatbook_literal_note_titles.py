"""Chatbook note headers and Markdown must survive a public archive round trip."""

from contextlib import ExitStack
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Chatbooks.chatbook_models import (
    ChatbookManifest,
    ChatbookVersion,
    ConflictResolution,
    ContentType,
    ImportJob,
    ImportStatus,
)
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService, _read_note_markdown
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB

pytestmark = pytest.mark.integration


async def test_note_titles_and_markdown_survive_archive_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    titles = [
        "Yes",
        "00123",
        "2026-01-02",
        "left---right",
        'a "quote" and a backslash \\',
        "line one\nline two",
        "line one\x85line two",
        "line one line two",
        "一🌱",
    ]
    body = "\n\n    indented code\r\n---\nlast line  \n\n"
    with ExitStack() as stack:
        source_db = CharactersRAGDB(tmp_path / "source.db", client_id="1")
        destination_path = tmp_path / "destination.db"
        destination_db = CharactersRAGDB(destination_path, client_id="2")
        stack.callback(source_db.close_all_connections)
        stack.callback(destination_db.close_all_connections)
        ids = {title: source_db.add_note(title, body) for title in titles}
        selections = {ContentType.NOTE: list(ids.values())}
        exporter = ChatbookService(user_id="1", user_id_int=1, db=source_db)
        success, message, archive_path = await exporter.create_chatbook(
            name="Literal notes",
            description="Markdown",
            content_selections=selections,
            format_version=ChatbookVersion.V1_1,
            async_mode=False,
        )
        assert success, message
        importer = ChatbookService(user_id="2", user_id_int=2, db=destination_db)
        target = importer.import_dir / "notes.chatbook"
        target.write_bytes(Path(archive_path).read_bytes())
        success, message, _ = await importer.import_chatbook(
            str(target),
            content_selections=selections,
            conflict_resolution=ConflictResolution.SKIP,
            prefix_imported=False,
            async_mode=False,
        )
        assert success, message

    reopened = CharactersRAGDB(destination_path, client_id="2")
    try:
        assert {row["title"]: row["content"] for row in reopened.list_notes()} == dict.fromkeys(titles, body)
    finally:
        reopened.close_all_connections()

    with ZipFile(target) as archive:
        for title, note_id in ids.items():
            markdown = archive.read(f"content/notes/note_{note_id}.md").decode("utf-8")
            header = markdown.split("\n---\n", 1)[0].removeprefix("---\n")
            assert yaml.safe_load(header)["title"] == title


@pytest.mark.parametrize(
    "document, expected_title, expected_body",
    [
        ("---\r\ntitle: 00017\r\n---\r\n\r\n\r\n    first  \r\n", "00017", "\r\n    first  \r\n"),
        ("---\ntitle: Yes\n---\nbody", "Yes", "body"),
        ("---\ntitle: 2026-02-30\n---\nbody", "2026-02-30", "body"),
        ("---\ntitle: 00017  # original spelling\n---\nbody", "00017", "body"),
        ("---\ntitle: \n---\nbody", "Imported Note old", "body"),
        ("---\ntitle: ''\n---\nbody", "Imported Note old", "body"),
        ("---\ntitle: null\n---\nbody", "null", "body"),
        ("---\ntitle: a---b\n---\n\nbody", "a---b", "body"),
        ("--- heading ---\nMark --- down", "Imported Note old", "--- heading ---\nMark --- down"),
    ],
)
def test_historical_note_header(document, expected_title, expected_body, tmp_path, monkeypatch):
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "users"))
    db = CharactersRAGDB(tmp_path / "legacy.db", client_id="1")
    try:
        path = tmp_path / "content" / "notes" / "note_old.md"
        path.parent.mkdir(parents=True)
        path.write_bytes(document.encode("utf-8"))
        service = ChatbookService(user_id="1", user_id_int=1, db=db)
        job = ImportJob(job_id="legacy-note", user_id="1", status=ImportStatus.IN_PROGRESS, chatbook_path="test")
        service._import_notes(
            tmp_path,
            ChatbookManifest(version=ChatbookVersion.V1, name="Legacy", description=""),
            ["old"],
            ConflictResolution.SKIP,
            False,
            job,
        )
        (note,) = db.list_notes()
        assert (note["title"], note["content"]) == (expected_title, expected_body)
    finally:
        db.close_all_connections()


@given(body=st.text(), newline=st.sampled_from(["\n", "\r\n", "\r"]))
def test_note_reader_removes_only_the_structural_blank_line(body, newline):
    header = f"title: Label --- with dashes{newline}"
    document = f"---{newline}{header}---{newline}{newline}{body}"
    with StringIO(document, newline="") as stream:
        assert _read_note_markdown(stream) == (header, body)
