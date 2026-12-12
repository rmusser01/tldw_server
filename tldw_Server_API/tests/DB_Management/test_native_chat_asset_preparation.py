"""Real validated uploads cannot become prepared native assets by filename alone."""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
import tempfile
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image
from starlette.datastructures import UploadFile

from tldw_Server_API.app.core.Ingestion_Media_Processing import Upload_Sink as sink
from tldw_Server_API.tests.DB_Management.test_native_chat_asset_io import (
    _expire,
    _io,
    _reserve,
    owner,
)

pytest_plugins = ("tldw_Server_API.tests.DB_Management.test_native_chat_asset_io",)
pytestmark = pytest.mark.integration


def png() -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (2, 2), "red").save(stream, format="PNG")
    return stream.getvalue()


def pdf() -> bytes:
    import fitz

    with fitz.open() as document:
        document.new_page().insert_text((20, 20), "Original document")
        return document.tobytes()


def case(db, tmp_path, monkeypatch, payload, mime, representation, *, require_storage=True):
    generation = _reserve(db, payload=payload, mime_type=mime, representation=representation)
    root = tmp_path / "user"
    root.mkdir()
    return _io(db, root, monkeypatch, require_storage=require_storage), generation, root


@pytest.mark.parametrize("require_storage", [True, False])
def test_case_preserves_storage_requirement(tmp_path, monkeypatch, require_storage):
    sentinel = object()
    requirements = []
    monkeypatch.setitem(globals(), "_reserve", lambda *args, **kwargs: 1)

    def adapter(*args, **kwargs):
        requirements.append(kwargs["require_storage"])
        return sentinel

    monkeypatch.setitem(globals(), "_io", adapter)
    result = case(object(), tmp_path, monkeypatch, b"text", "text/plain", "document_text_v1", require_storage=require_storage)
    assert result == (sentinel, 1, tmp_path / "user")
    assert requirements == [require_storage]


def row(db):
    with db.transaction() as conn:
        return dict(db.native_assets._candidate_row("1", "candidate-one", conn=conn))


async def prepare(adapter, generation, payload, filename):
    with io.BytesIO(payload) as stream:
        return await adapter.prepare_upload(
            owner(),
            "native_fork_v1",
            "fork-one",
            "sha256:one",
            generation,
            "candidate-one",
            upload=UploadFile(file=stream, filename=filename),
        )


def test_filename_fallback_is_not_content_detection(tmp_path, monkeypatch):
    monkeypatch.setattr(sink, "puremagic", None)
    monkeypatch.setattr(sink, "_get_python_magic_module", lambda: None)
    path = tmp_path / "source.pdf"
    path.write_bytes(b"extracted words only")
    result = sink.FileValidator().validate_file(path, media_type_key="pdf")
    assert result.mime_detection_source == "fallback"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload,mime,representation,filename",
    [
        (png(), "image/png", "embedded_image_v1", "source.png"),
        (png(), "image/png", "generated_image_revision_v1", "chosen.png"),
        ("Résumé 😀".encode(), "text/plain", "document_text_v1", "processed.txt"),
        (b"Original text", "text/plain", "document_original_v1", "source.txt"),
    ],
    ids=["embedded", "generated", "unicode-text", "original-text"],
)
async def test_prepares_exact_actual_uploaded_bytes(
    native_fork_db, tmp_path, monkeypatch, payload, mime, representation, filename
):
    adapter, generation, root = case(native_fork_db, tmp_path, monkeypatch, payload, mime, representation)
    result = await prepare(adapter, generation, payload, filename)
    candidate = row(native_fork_db)
    assert result.state == candidate["state"] == "prepared"
    assert (root / "chat_assets" / candidate["storage_key"]).read_bytes() == payload
    assert candidate["expected_hash"] == hashlib.sha256(payload).hexdigest()


@pytest.mark.asyncio
async def test_prepares_actual_pdf_original(native_fork_db, tmp_path, monkeypatch):
    payload = pdf()
    adapter, generation, root = case(
        native_fork_db, tmp_path, monkeypatch, payload, "application/pdf", "document_original_v1"
    )
    assert (await prepare(adapter, generation, payload, "source.pdf")).state == "prepared"
    assert (root / "chat_assets" / row(native_fork_db)["storage_key"]).read_bytes() == payload


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "representation_mime", ["application/json", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"],
    ids=["spaced-json", "docx"],
)
async def test_document_original_preserves_detected_mime_with_a_generic_filename(
    native_fork_db, tmp_path, monkeypatch, representation_mime,
):
    if representation_mime == "application/json":
        payload = b' \n {"sample": true}'
    else:
        sample = Path(__file__).parents[1] / "Media_Ingestion_Modification/test_media/sample.docx"
        payload = sample.read_bytes()
    adapter, generation, root = case(
        native_fork_db, tmp_path, monkeypatch, payload, representation_mime, "document_original_v1",
    )
    assert (await prepare(adapter, generation, payload, "source.txt")).state == "prepared"
    assert (root / "chat_assets" / row(native_fork_db)["storage_key"]).read_bytes() == payload


@pytest.mark.asyncio
async def test_generic_zip_is_not_a_word_document(native_fork_db, tmp_path, monkeypatch):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("payload.txt", b"synthetic text")
    payload = stream.getvalue()
    adapter, generation, root = case(
        native_fork_db, tmp_path, monkeypatch, payload,
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "document_original_v1",
    )
    with pytest.raises(ValueError, match="native_asset_mime_mismatch|native_upload_validation_failed"):
        await prepare(adapter, generation, payload, "source.docx")
    assert row(native_fork_db)["state"] == "reserved"
    assert not list(root.glob("chat_assets/blobs/**/*.blob"))


@pytest.mark.asyncio
async def test_office_package_with_epub_marker_remains_an_office_document(native_fork_db, tmp_path, monkeypatch):
    source = Path(__file__).parents[1] / "Media_Ingestion_Modification/test_media/sample.docx"
    stream = io.BytesIO(source.read_bytes())
    with zipfile.ZipFile(stream, "a") as archive:
        archive.writestr("mimetype", b"application/epub+zip")
    payload = stream.getvalue()
    adapter, generation, root = case(
        native_fork_db, tmp_path, monkeypatch, payload, "application/epub+zip", "document_original_v1",
    )
    with pytest.raises(ValueError, match="native_upload_validation_failed"):
        await prepare(adapter, generation, payload, "source.epub")
    assert row(native_fork_db)["state"] == "reserved"
    assert not list(root.glob("chat_assets/blobs/**/*.blob"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expanded_entry,uses_default",
    [("[Content_Types].xml", False), ("_rels/.rels", True), ("_rels/.rels", False)],
    ids=["manifest", "required-relationships", "unused-relationships"],
)
async def test_native_zip_metadata_is_bounded_before_open(
    native_fork_db, tmp_path, monkeypatch, expanded_entry, uses_default,
):
    from tldw_Server_API.app.core import config

    limit = 2048
    mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    declaration = 'Default Extension="xml"' if uses_default else 'Override PartName="/word/document.xml"'
    entries = {
        "[Content_Types].xml": (
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            f'<{declaration} ContentType="{mime}.main+xml"/></Types>'
        ).encode(),
        "_rels/.rels": (
            b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            b'<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"'
            b' Target="word/document.xml"/></Relationships>'
        ),
        "word/document.xml": b"<document/>",
    }
    entries[expanded_entry] = b"<!--" + b" " * (limit * 2) + b"-->" + entries[expanded_entry]
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    payload = stream.getvalue()
    assert len(payload) < limit < len(entries[expanded_entry])
    adapter, generation, root = case(
        native_fork_db, tmp_path, monkeypatch, payload, mime, "document_original_v1",
    )
    get_config_value = config.get_config_value
    open_entry = zipfile.ZipFile.open
    opened = []

    def configured_limit(section, key, *args, **kwargs):
        if (section, key) == ("Media-Processing", "max_document_file_size_mb"):
            return str(limit / (1024 * 1024))
        return get_config_value(section, key, *args, **kwargs)

    def observed_open(archive, member, *args, **kwargs):
        if getattr(member, "filename", member) == expanded_entry:
            opened.append(expanded_entry)
        return open_entry(archive, member, *args, **kwargs)

    monkeypatch.setattr(config, "get_config_value", configured_limit)
    monkeypatch.setattr(zipfile.ZipFile, "open", observed_open)
    if expanded_entry == "_rels/.rels" and not uses_default:
        assert (await prepare(adapter, generation, payload, "reviewed.docx")).state == "prepared"
    else:
        with pytest.raises(ValueError, match="native_asset_mime_mismatch"):
            await prepare(adapter, generation, payload, "reviewed.docx")
        assert row(native_fork_db)["state"] == "reserved"
        assert not list(root.glob("chat_assets/blobs/**/*.blob"))
    assert not opened


@pytest.mark.parametrize("compression", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
@pytest.mark.parametrize("member", ["[Content_Types].xml", "mimetype"])
def test_native_zip_detection_opens_only_bounded_metadata_compression(monkeypatch, compression, member):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=compression) as archive:
        archive.writestr(member, b"application/epub+zip" if member == "mimetype" else b"<Types/>")
    opened = []
    open_entry = zipfile.ZipFile.open

    def observed_open(archive, entry, *args, **kwargs):
        opened.append(getattr(entry, "filename", entry))
        return open_entry(archive, entry, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", observed_open)
    assert sink._zip_buffer_mime(stream.getvalue(), 2048) == "application/zip"
    assert member not in opened


@pytest.mark.asyncio
async def test_compound_excel_stream_distinguishes_its_mime_from_word(native_fork_db, tmp_path, monkeypatch):
    header = bytearray(512)
    header[:8] = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
    header[24:32] = b"\x3e\x00\x03\x00\xfe\xff\x09\x00"
    directory = bytearray(512)
    for index, stream_name in enumerate(("Root Entry", "Workbook")):
        offset = index * 128
        name = (stream_name + "\0").encode("utf-16-le")
        directory[offset:offset + len(name)] = name
        directory[offset + 64:offset + 66] = len(name).to_bytes(2, "little")
        directory[offset + 66] = 5 if index == 0 else 2
    payload = bytes(header + directory)
    adapter, generation, root = case(
        native_fork_db, tmp_path, monkeypatch, payload, "application/vnd.ms-excel", "document_original_v1",
    )
    assert (await prepare(adapter, generation, payload, "reviewed.txt")).state == "prepared"
    assert (root / "chat_assets" / row(native_fork_db)["storage_key"]).read_bytes() == payload


@pytest.mark.asyncio
async def test_native_upload_passes_content_to_configured_yara_before_writes(native_fork_db, tmp_path, monkeypatch):
    payload = b"synthetic content"
    scanned = []

    class Rules:
        def match(self, *, data):
            scanned.append(data)
            return [SimpleNamespace(rule="test_match", namespace="test", tags=(), meta={})]

    validator = sink.FileValidator()
    monkeypatch.setattr(validator, "yara_available", True)
    monkeypatch.setattr(validator, "compiled_yara_rules", Rules())
    monkeypatch.setattr(sink, "_default_file_validator", validator)
    adapter, generation, root = case(
        native_fork_db, tmp_path, monkeypatch, payload, "text/plain", "document_text_v1",
    )
    with pytest.raises(ValueError, match="native_upload_validation_failed"):
        await prepare(adapter, generation, payload, "processed.txt")
    assert scanned == [payload]
    assert not (root / "chat_assets" / "_uploads").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload,mime,representation,filename,require_storage",
    [
        (b"extracted words only", "application/pdf", "document_original_v1", "source.pdf", False),
        (png(), "image/jpeg", "embedded_image_v1", "source.jpg", True),
        (b"\x89PNG\r\n\x1a\ntruncated", "image/png", "embedded_image_v1", "source.png", True),
        (b"\xff\xfeinvalid utf8", "text/plain", "document_text_v1", "processed.txt", True),
        (b"words", "application/pdf", "document_text_v1", "processed.pdf", False),
        (b"words", "text/plain", "file_v1", "processed.txt", False),
        (b"words", "text/plain", "unavailable_v1", "processed.txt", False),
    ],
    ids=[
        "text-as-pdf",
        "wrong-image-mime",
        "truncated-image",
        "invalid-utf8",
        "false-text-mime",
        "unknown",
        "unavailable",
    ],
)
async def test_refuses_spoofed_or_unsupported_representation(
    native_fork_db, tmp_path, monkeypatch, payload, mime, representation, filename, require_storage
):
    adapter, generation, root = case(
        native_fork_db, tmp_path, monkeypatch, payload, mime, representation, require_storage=require_storage
    )
    with pytest.raises(ValueError, match="native_asset_|native_upload_"):
        await prepare(adapter, generation, payload, filename)
    assert row(native_fork_db)["state"] == "reserved"
    assert not list(root.glob("chat_assets/blobs/**/*.blob"))


@pytest.mark.asyncio
async def test_binary_original_refuses_detector_fallback(native_fork_db, tmp_path, monkeypatch):
    payload = pdf()
    monkeypatch.setattr(sink, "puremagic", None)
    monkeypatch.setattr(sink, "_get_python_magic_module", lambda: None)
    monkeypatch.setattr(sink, "_default_file_validator", sink.FileValidator())
    adapter, generation, root = case(
        native_fork_db, tmp_path, monkeypatch, payload, "application/pdf", "document_original_v1"
    )
    with pytest.raises(ValueError, match="native_asset_mime_unverified"):
        await prepare(adapter, generation, payload, "source.pdf")
    assert row(native_fork_db)["state"] == "reserved"


@pytest.mark.asyncio
async def test_actual_image_uses_destination_cap_not_flashcard_cap(native_fork_db, tmp_path, monkeypatch):
    payload = png() + b"x" * (3 * 1024 * 1024)
    adapter, generation, root = case(native_fork_db, tmp_path, monkeypatch, payload, "image/png", "embedded_image_v1")
    assert (await prepare(adapter, generation, payload, "source.png")).state == "prepared"
    assert (root / "chat_assets" / row(native_fork_db)["storage_key"]).read_bytes() == payload


@pytest.mark.asyncio
async def test_actual_upload_does_not_replace_reserved_identity(native_fork_db, tmp_path, monkeypatch):
    adapter, generation, root = case(native_fork_db, tmp_path, monkeypatch, b"first", "text/plain", "document_text_v1")
    with pytest.raises(ValueError, match="native_asset_content_mismatch"):
        await prepare(adapter, generation, b"other", "processed.txt")
    assert row(native_fork_db)["state"] == "reserved"
    assert not list(root.glob("chat_assets/blobs/**/*.blob"))


@pytest.mark.asyncio
async def test_held_upload_rechecks_original_generation(native_fork_db, tmp_path, monkeypatch):
    payload = b"first"
    adapter, generation, root = case(native_fork_db, tmp_path, monkeypatch, payload, "text/plain", "document_text_v1")

    class HeldUpload:
        filename = "processed.txt"
        sent = False

        async def read(self, size):
            if self.sent:
                return b""
            self.sent = True
            _expire(native_fork_db)
            return payload

    with pytest.raises(ValueError, match="stale_attempt"):
        await adapter.prepare_upload(
            owner(), "native_fork_v1", "fork-one", "sha256:one", generation, "candidate-one", upload=HeldUpload()
        )
    assert row(native_fork_db)["state"] == "reserved"


@pytest.mark.asyncio
async def test_limit_change_after_publication_cannot_prepare(native_fork_db, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.config import settings
    from tldw_Server_API.app.core.Sync.v2.blob_store import LocalSyncBlobStore

    payload = png()
    adapter, generation, root = case(native_fork_db, tmp_path, monkeypatch, payload, "image/png", "embedded_image_v1")
    publish = LocalSyncBlobStore._commit_native_upload

    def changed_limit(**kwargs):
        result = publish(**kwargs)
        monkeypatch.setitem(settings, "MAX_MESSAGE_IMAGE_BYTES", len(payload) - 1)
        return result

    monkeypatch.setattr(LocalSyncBlobStore, "_commit_native_upload", staticmethod(changed_limit))
    with pytest.raises(ValueError, match="native_asset_size_limit"):
        await prepare(adapter, generation, payload, "source.png")
    assert row(native_fork_db)["state"] == "reserved"
    assert list(root.glob("chat_assets/blobs/**/*.blob"))
    with native_fork_db.transaction() as conn:
        quota = conn.execute(
            "SELECT state FROM native_chat_quota_intents WHERE candidate_id = ?", ("candidate-one",)
        ).fetchone()
    assert quota["state"] == "confirmed"


@pytest.mark.asyncio
async def test_publication_failure_retries_same_candidate(native_fork_db, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2.blob_store import LocalSyncBlobStore

    payload = b"exact text"
    adapter, generation, root = case(native_fork_db, tmp_path, monkeypatch, payload, "text/plain", "document_text_v1")
    publish = LocalSyncBlobStore._commit_native_upload

    def fail(**kwargs):
        raise OSError("synthetic native publication failure")

    monkeypatch.setattr(LocalSyncBlobStore, "_commit_native_upload", staticmethod(fail))
    with pytest.raises(OSError, match="synthetic native"):
        await prepare(adapter, generation, payload, "processed.txt")
    assert row(native_fork_db)["state"] == "reserved"
    monkeypatch.setattr(LocalSyncBlobStore, "_commit_native_upload", staticmethod(publish))
    assert (await prepare(adapter, generation, payload, "processed.txt")).state == "prepared"
    assert len(list(root.glob("chat_assets/blobs/**/*.blob"))) == 1
    with native_fork_db.transaction() as conn:
        count = conn.execute(
            "SELECT COUNT(*) AS n FROM native_chat_quota_intents WHERE candidate_id = ?", ("candidate-one",)
        ).fetchone()["n"]
    assert count == 1


@pytest.mark.asyncio
async def test_cancelled_request_waits_until_worker_drains(native_fork_db, tmp_path, monkeypatch):
    payload = b"exact text"
    adapter, generation, root = case(
        native_fork_db, tmp_path, monkeypatch, payload, "text/plain", "document_text_v1", require_storage=False
    )
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = adapter._prepare_upload

    def held(*args):
        started.set()
        assert release.wait(15)
        try:
            return original(*args)
        finally:
            finished.set()

    monkeypatch.setattr(adapter, "_prepare_upload", held)
    work = asyncio.create_task(prepare(adapter, generation, payload, "processed.txt"))
    try:
        assert await asyncio.to_thread(started.wait, 10)
        work.cancel()
        await asyncio.sleep(0)
        work.cancel()
        await asyncio.sleep(0)
        waiting_for_worker = not work.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await work
        assert await asyncio.to_thread(finished.wait, 10)
    assert waiting_for_worker
    assert row(native_fork_db)["state"] == "reserved"
    assert not list(root.glob("chat_assets/blobs/**/*.blob"))


def test_shared_parser_refuses_header_valid_truncated_jpeg():
    from tldw_Server_API.app.core.Utils.image_validation import validate_uploaded_image_bytes

    stream = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(stream, format="JPEG")
    payload = stream.getvalue()
    sos = payload.index(b"\xff\xda")
    end_of_header = sos + 2 + int.from_bytes(payload[sos + 2 : sos + 4], "big")
    truncated = payload[: end_of_header + 1]
    with Image.open(io.BytesIO(truncated)) as opened:
        assert opened.format == "JPEG"
    assert not validate_uploaded_image_bytes(truncated, "image/jpeg", max_bytes=5 * 1024 * 1024)[0]


@pytest.mark.asyncio
async def test_reloaded_document_limit_prevents_prepared_cas(native_fork_db, tmp_path, monkeypatch):
    from tldw_Server_API.app.core import config
    from tldw_Server_API.app.core.Sync.v2.blob_store import LocalSyncBlobStore

    private_config = tmp_path / "private-config.txt"
    private_config.write_text("[Media-Processing]\nmax_pdf_file_size_mb=50\n")
    monkeypatch.setenv("TLDW_CONFIG_FILE", str(private_config))
    monkeypatch.setattr(config, "_CONFIG_PARSER_CACHE", None)
    payload = pdf()
    adapter, generation, root = case(
        native_fork_db, tmp_path, monkeypatch, payload, "application/pdf", "document_original_v1"
    )
    publish = LocalSyncBlobStore._commit_native_upload

    def lowered_limit(**kwargs):
        result = publish(**kwargs)
        private_config.write_text("[Media-Processing]\nmax_pdf_file_size_mb=0\n")
        config.refresh_config_cache()
        return result

    monkeypatch.setattr(LocalSyncBlobStore, "_commit_native_upload", staticmethod(lowered_limit))
    try:
        with pytest.raises(ValueError, match="native_asset_size_limit"):
            await prepare(adapter, generation, payload, "source.pdf")
        assert row(native_fork_db)["state"] == "reserved"
        assert list(root.glob("chat_assets/blobs/**/*.blob"))
    finally:
        config.refresh_config_cache()


@pytest.mark.asyncio
async def test_actual_sink_reads_are_bounded_by_reserved_native_bytes(native_fork_db, tmp_path, monkeypatch):
    payload = b"first"
    adapter, generation, root = case(
        native_fork_db, tmp_path, monkeypatch, payload, "text/plain", "document_text_v1", require_storage=False
    )
    requests = []

    class OversizedUpload:
        filename = "processed.txt"
        sent = False

        async def read(self, size):
            requests.append(size)
            if self.sent:
                return b""
            self.sent = True
            return b"x" * size

    with pytest.raises(ValueError, match="native_upload_|native_asset_"):
        await adapter.prepare_upload(
            owner(), "native_fork_v1", "fork-one", "sha256:one", generation, "candidate-one", upload=OversizedUpload()
        )
    assert max(requests) <= len(payload) + 1
    assert row(native_fork_db)["state"] == "reserved"
    assert not list(root.glob("chat_assets/blobs/**/*.blob"))


@pytest.mark.asyncio
async def test_structured_text_original_cannot_use_filename_fallback(native_fork_db, tmp_path, monkeypatch):
    payload = b"extracted words only"
    monkeypatch.setattr(sink, "puremagic", None)
    monkeypatch.setattr(sink, "_get_python_magic_module", lambda: None)
    monkeypatch.setattr(sink, "_default_file_validator", sink.FileValidator())
    adapter, generation, root = case(native_fork_db, tmp_path, monkeypatch, payload, "text/rtf", "document_original_v1")
    with pytest.raises(ValueError, match="native_asset_mime_unverified"):
        await prepare(adapter, generation, payload, "original.rtf")
    assert row(native_fork_db)["state"] == "reserved"
    assert not list(root.glob("chat_assets/blobs/**/*.blob"))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["image", "document"])
async def test_final_locked_admission_rechecks_current_limit(native_fork_db, tmp_path, monkeypatch, kind):
    from tldw_Server_API.app.core import config

    if kind == "image":
        payload, mime, representation, filename = png(), "image/png", "embedded_image_v1", "source.png"
    else:
        payload, mime, representation, filename = pdf(), "application/pdf", "document_original_v1", "source.pdf"
        private_config = tmp_path / "private-config.txt"
        private_config.write_text("[Media-Processing]\nmax_pdf_file_size_mb=50\n")
        monkeypatch.setenv("TLDW_CONFIG_FILE", str(private_config))
        monkeypatch.setattr(config, "_CONFIG_PARSER_CACHE", None)
    adapter, generation, root = case(native_fork_db, tmp_path, monkeypatch, payload, mime, representation)
    read = native_fork_db.native_assets.read_candidate_for_write
    lowered = False

    def changed_after_locks(*args, **kwargs):
        nonlocal lowered
        current = read(*args, **kwargs)
        if not lowered and list(root.glob("chat_assets/blobs/**/*.blob")):
            lowered = True
            if kind == "image":
                monkeypatch.setitem(config.settings, "MAX_MESSAGE_IMAGE_BYTES", len(payload) - 1)
            else:
                private_config.write_text("[Media-Processing]\nmax_pdf_file_size_mb=0\n")
                config.refresh_config_cache()
        return current

    monkeypatch.setattr(native_fork_db.native_assets, "read_candidate_for_write", changed_after_locks)
    try:
        with pytest.raises(ValueError, match="native_asset_size_limit"):
            await prepare(adapter, generation, payload, filename)
        assert lowered
        assert row(native_fork_db)["state"] == "reserved"
        assert list(root.glob("chat_assets/blobs/**/*.blob"))
    finally:
        if kind == "document":
            config.refresh_config_cache()


@pytest.mark.asyncio
async def test_cancellation_after_last_chunk_refuses_final_publication(native_fork_db, tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Sync.v2.blob_store import LocalSyncBlobStore

    payload = b"exact text"
    adapter, generation, root = case(native_fork_db, tmp_path, monkeypatch, payload, "text/plain", "document_text_v1")
    started, release = threading.Event(), threading.Event()
    write = LocalSyncBlobStore._write_native_chunk

    def held(**kwargs):
        result = write(**kwargs)
        started.set()
        assert release.wait(15)
        return result

    monkeypatch.setattr(LocalSyncBlobStore, "_write_native_chunk", staticmethod(held))
    work = asyncio.create_task(prepare(adapter, generation, payload, "processed.txt"))
    try:
        assert await asyncio.to_thread(started.wait, 10)
        work.cancel()
        await asyncio.sleep(0)
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await work
    assert row(native_fork_db)["state"] == "reserved"
    assert not list(root.glob("chat_assets/blobs/**/*.blob"))
    assert list(root.glob("chat_assets/_uploads/**/*.part"))


@pytest.mark.asyncio
@pytest.mark.parametrize("marker", [True, False], ids=["epub-marker", "missing-marker"])
async def test_real_epub_container_preserves_house_marker_validation(native_fork_db, tmp_path, monkeypatch, marker):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        if marker:
            archive.writestr("mimetype", "application/epub+zip")
        archive.writestr("META-INF/container.xml", '<container version="1.0"/>')
        archive.writestr("chapter.xhtml", '<html xmlns="http://www.w3.org/1999/xhtml"><body>Original</body></html>')
    payload = stream.getvalue()
    adapter, generation, root = case(
        native_fork_db, tmp_path, monkeypatch, payload, "application/epub+zip", "document_original_v1", require_storage=marker
    )
    if marker:
        assert (await prepare(adapter, generation, payload, "source.epub")).state == "prepared"
        assert (root / "chat_assets" / row(native_fork_db)["storage_key"]).read_bytes() == payload
    else:
        with pytest.raises(ValueError, match="native_upload_|native_asset_"):
            await prepare(adapter, generation, payload, "source.epub")
        assert row(native_fork_db)["state"] == "reserved"
        assert not list(root.glob("chat_assets/blobs/**/*.blob"))


@pytest.mark.asyncio
@pytest.mark.parametrize("fence", ["expired", "reclaiming"])
async def test_durable_fence_during_chunk_stops_later_byte_calls(native_fork_db, tmp_path, monkeypatch, fence):
    from datetime import datetime, timezone

    from tldw_Server_API.app.core.Sync.v2.blob_store import STREAM_CHUNK_SIZE, LocalSyncBlobStore

    payload = b"a" * (STREAM_CHUNK_SIZE * 2 + 3)
    adapter, generation, root = case(native_fork_db, tmp_path, monkeypatch, payload, "text/plain", "document_text_v1")
    write = LocalSyncBlobStore._write_native_chunk
    publish = LocalSyncBlobStore._commit_native_upload
    indexes, publications = [], []

    def fenced_chunk(**kwargs):
        result = write(**kwargs)
        indexes.append(kwargs["chunk_index"])
        if kwargs["chunk_index"] == 0:
            _expire(native_fork_db)
            if fence == "reclaiming":
                with native_fork_db.transaction() as conn:
                    native_fork_db.native_assets.claim_reclamation(
                        owner(),
                        "native_fork_v1",
                        "fork-one",
                        "sha256:one",
                        "candidate-one",
                        now=datetime.now(timezone.utc),
                        conn=conn,
                    )
        return result

    def observed_publish(**kwargs):
        publications.append(kwargs["upload_id"])
        return publish(**kwargs)

    monkeypatch.setattr(LocalSyncBlobStore, "_write_native_chunk", staticmethod(fenced_chunk))
    monkeypatch.setattr(LocalSyncBlobStore, "_commit_native_upload", staticmethod(observed_publish))
    with pytest.raises(ValueError, match="stale_attempt|candidate_state_conflict"):
        await prepare(adapter, generation, payload, "processed.txt")
    assert indexes == [0]
    assert not publications
    assert not list(root.glob("chat_assets/blobs/**/*.blob"))
    assert row(native_fork_db)["state"] == ("reserved" if fence == "expired" else "reclaiming")


def test_oversized_compressed_epub_marker_is_refused_before_open(tmp_path, monkeypatch):
    import zipfile

    path = tmp_path / "oversized-marker.epub"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("mimetype", b"x" * (4 * 1024 * 1024))
    assert path.stat().st_size < 20 * 1024 * 1024
    original = zipfile.ZipFile.open
    opened = []

    def observed_open(self, name, *args, **kwargs):
        opened.append(name)
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", observed_open)
    assert not sink._is_epub_archive(path)
    assert not opened


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["chunk", "final"])
async def test_cancellation_during_admission_refuses_next_byte_call(native_fork_db, tmp_path, monkeypatch, phase):
    from tldw_Server_API.app.core.Sync.v2.blob_store import LocalSyncBlobStore

    payload = b"exact text"
    adapter, generation, root = case(native_fork_db, tmp_path, monkeypatch, payload, "text/plain", "document_text_v1")
    started, release, validated = threading.Event(), threading.Event(), threading.Event()
    policy, descriptor = adapter._upload_policy, adapter._descriptor
    write = LocalSyncBlobStore._write_native_chunk
    written = []

    def checked_policy(*args):
        result = policy(*args)
        if threading.current_thread() is not threading.main_thread():
            validated.set()
        return result

    def held_admission(*args):
        result = descriptor(*args)
        if validated.is_set() and not started.is_set() and (phase == "chunk" or written):
            started.set()
            assert release.wait(15)
        return result

    def observed_write(**kwargs):
        result = write(**kwargs)
        written.append(kwargs["chunk_index"])
        return result

    monkeypatch.setattr(adapter, "_upload_policy", checked_policy)
    monkeypatch.setattr(adapter, "_descriptor", held_admission)
    monkeypatch.setattr(LocalSyncBlobStore, "_write_native_chunk", staticmethod(observed_write))
    work = asyncio.create_task(prepare(adapter, generation, payload, "processed.txt"))
    try:
        assert await asyncio.to_thread(started.wait, 10)
        work.cancel()
        await asyncio.sleep(0)
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await work
    assert row(native_fork_db)["state"] == "reserved"
    assert not list(root.glob("chat_assets/blobs/**/*.blob"))
    assert written == ([] if phase == "chunk" else [0])


@pytest.fixture
def native_upload_scratch(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return scratch


@pytest.mark.asyncio
async def test_interrupted_native_upload_stages_no_content_in_system_scratch(
    native_fork_db, tmp_path, monkeypatch, native_upload_scratch,
):
    first_block = b"p" * (32 * 1024)
    adapter, generation, root = case(
        native_fork_db, tmp_path, monkeypatch, first_block + b"tail", "text/plain", "document_text_v1",
    )
    waiting_for_tail = asyncio.Event()
    never_complete = asyncio.Event()

    class InterruptedUpload:
        filename = "processed.txt"
        sent = False
        closed = False

        async def read(self, count):
            if not self.sent:
                assert count >= len(first_block)
                self.sent = True
                return first_block
            waiting_for_tail.set()
            await never_complete.wait()
            return b"tail"

        async def close(self):
            self.closed = True

    upload = InterruptedUpload()
    work = asyncio.create_task(adapter.prepare_upload(
        owner(), "native_fork_v1", "fork-one", "sha256:one", generation, "candidate-one", upload=upload,
    ))
    try:
        await asyncio.wait_for(waiting_for_tail.wait(), timeout=10)
        staged_in_scratch = [
            file.relative_to(native_upload_scratch)
            for file in native_upload_scratch.rglob("*") if file.is_file() and file.stat().st_size
        ]
    finally:
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work

    assert upload.closed
    assert row(native_fork_db)["state"] == "reserved"
    assert not list(root.glob("chat_assets/blobs/**/*.blob"))
    assert not staged_in_scratch


@pytest.mark.asyncio
async def test_terminal_native_upload_refusal_stages_no_content_in_system_scratch(
    native_fork_db, tmp_path, monkeypatch, native_upload_scratch,
):
    from tldw_Server_API.app.core.Sync.v2.blob_store import SyncBlobStoreError
    from tldw_Server_API.tests.Chat.test_native_asset_erasure_metadata import _identity

    payload = b"p" * (32 * 1024)
    adapter, generation, user = case(native_fork_db, tmp_path, monkeypatch, payload, "text/plain", "document_text_v1")
    identity = _identity(native_fork_db, generation)
    with adapter._guard(owner(), identity.candidate_id, durable=True) as (root, check):
        root_stat = os.fstat(root)
        root_identity = (root_stat.st_dev, root_stat.st_ino)
        guard_identity = check()
    adapter._seal_erased_asset_anchor(
        owner(), identity, expected_root=root_identity, expected_guard=guard_identity,
    )
    anchor = user / "chat_assets" / ".native" / "erased" / (identity.namespace_id + ".json")
    original_anchor = anchor.read_bytes()
    staged_in_scratch = []

    class ObservedUpload(UploadFile):
        async def read(self, size=-1):
            staged_in_scratch.extend(
                file.relative_to(native_upload_scratch)
                for file in native_upload_scratch.rglob("*") if file.is_file() and file.stat().st_size
            )
            return await super().read(size)

    upload = ObservedUpload(file=io.BytesIO(payload), filename="processed.txt")
    try:
        with pytest.raises(SyncBlobStoreError, match="native_asset_erased"):
            await adapter.prepare_upload(
                owner(), "native_fork_v1", "fork-one", "sha256:one", generation, identity.candidate_id, upload=upload,
            )
    finally:
        await upload.close()

    assert anchor.read_bytes() == original_anchor
    assert not (user / "chat_assets" / "_uploads" / identity.upload_id).exists()
    assert not staged_in_scratch
