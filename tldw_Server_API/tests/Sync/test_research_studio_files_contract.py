"""Compatibility and integrity checks for original Studio files."""

from uuid import uuid4

import pytest


def test_files_require_their_own_record_version_and_enrollment():
    from tldw_Server_API.app.core.Sync_Contracts import research_studio as studio
    from tldw_Server_API.app.core.Sync_Contracts import research_studio_files as files

    data = b"RIFF" + (36).to_bytes(4, "little") + b"WAVEfmt " + bytes(28)
    descriptor = files.describe_file("audio_overview", "Lecture.wav", data)
    artifact = {
        "artifact_type": "audio_overview",
        "title": "Class",
        "content": "",
        "content_type": "audio/wav",
        "preview_text": None,
        "summary": None,
        "source_ids": [],
        "metadata": {},
        "data": {},
        "file": descriptor,
    }
    record = {"v": 2, "workspace_id": str(uuid4()), "deleted": False, "artifact": artifact}
    assert studio.validate_record(record, files=True) == record
    assert studio.translate(artifact, {}, to_wire=True) == artifact
    with pytest.raises(ValueError):
        studio.validate_record(record)
    with pytest.raises(ValueError):
        studio.validate_record(dict(record, v=1), files=True)
    with pytest.raises(ValueError):
        studio.validate_record(dict(record, artifact=dict(artifact, artifact_type="summary")), files=True)
    removed = dict(record, deleted=True, artifact=None)
    studio.validate_record(removed, files=True)
    with pytest.raises(ValueError):
        studio.validate_record(removed)
    files.verify_file("audio_overview", descriptor, data)
    with pytest.raises(ValueError):
        files.verify_file("audio_overview", descriptor, data[:-1] + b"!")
    for change in [
        {"storage_id": "xyz"},
        {"size_bytes": True},
        {"size_bytes": files.MAX_FILE_BYTES + 1},
        {"display_name": "../x.wav"},
        {"display_name": "c:\\x.wav"},
        {"display_name": "bad\n.wav"},
        {"mime_type": "audio/mpeg"},
        {"sha256": "0" * 63},
        {"display_name": "x.wav.exe"},
    ]:
        with pytest.raises(ValueError):
            files.validate_file("audio_overview", dict(descriptor, **change))


@pytest.mark.parametrize(
    ("kind", "filename", "data"),
    [
        ("slides", "foo.pptx", b"PK\x03\x04fake"),
        ("slides", "foo.pptm", b"PK\x03\x04fake"),
        ("infographic", "logo.png", b"<svg/>"),
        ("video_overview", "clip.mp4", b"not a movie"),
        ("audio_overview", "x.wav", b""),
        ("audio_overview", "x.mp3", b"#!/bin/sh"),
        ("summary", "file.pdf", b"%PDF-1.4"),
    ],
)
def test_rejects_unsafe_or_mismatched_files(kind, filename, data):
    from tldw_Server_API.app.core.Sync_Contracts.research_studio_files import describe_file

    with pytest.raises(ValueError):
        describe_file(kind, filename, data)


def test_only_macro_free_presentation_packages_and_native_decks():
    import io
    import zipfile

    from tldw_Server_API.app.core.Sync_Contracts.research_studio_files import describe_file

    def pptx(extra):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as deck:
            for name in ("[Content_Types].xml", "ppt/presentation.xml", "ppt/slides/slide1.xml", extra):
                deck.writestr(name, b"<xml/>")
        return buffer.getvalue()

    assert describe_file("slides", "deck.pptx", pptx("ppt/slides/slide2.xml"))["mime_type"].endswith("presentation")
    for name, data in [
        ("deck.pptx", pptx("ppt/vbaProject.bin")),
        ("deck.json", b'{"title":"Survey","slides":[{"content":"result","storageId":"x"}]}'),
        ("deck.json", b'{"title":"Survey","slides":[]}'),
        ("deck.json", b'{"title":"Survey","slides":[{"content":"result"}],"path":"private"}'),
        ("NUL.pdf", b"%PDF-1.6"),
    ]:
        with pytest.raises(ValueError):
            describe_file("slides", name, data)
