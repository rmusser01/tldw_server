"""Regression checks for the public Chatbook staging and extraction paths."""

import asyncio
import io
import threading
import zipfile
import zlib
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from tldw_Server_API.app.api.v1.endpoints import chatbooks
from tldw_Server_API.app.core.Chatbooks.chatbook_models import ChatbookManifest
from tldw_Server_API.app.core.Chatbooks.chatbook_validators import ChatbookValidator
from tldw_Server_API.tests.Chatbooks.test_chatbook_service import mock_db, service  # noqa: F401 -- pytest fixtures
from tldw_Server_API.tests.Chatbooks.test_chatbooks_api_error_and_preview_mapping import _make_app, _make_chatbook_bytes
from tldw_Server_API.tests.Chatbooks.test_chatbooks_import_validation import _write_v1_1_note_chatbook


@pytest.fixture
def staged_app(request, monkeypatch):
    """Stage requests in the service's isolated upload directory."""
    svc = request.getfixturevalue("service")
    monkeypatch.setattr(chatbooks, "_setup_secure_temp_directory", lambda user: svc.import_dir)
    monkeypatch.setattr(svc, "_resolve_job_limits", AsyncMock())
    monkeypatch.setattr(svc, "_check_chatbook_job_admission_with_lock", lambda *args: None)
    return _make_app(svc), svc


async def _request(app, route, content, *, source="chatbook", queued=False):
    extension = {"openwebui_db": "db", "openwebui_json": "json", "chatbook": "chatbook"}[source]
    data = {"async_mode": str(queued).lower(), "source_format": source}
    if source == "openwebui_db":
        data["selected_openwebui_user_id"] = "example"
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post(
            f"/api/v1/chatbooks/{route}",
            files={"file": (f"test.{extension}", content, "application/octet-stream")},
            data=data,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["preview", "import", "standalone"])
async def test_inflate_each_member_once(staged_app, tmp_path, monkeypatch, route):
    app, svc = staged_app
    archive = _write_v1_1_note_chatbook(tmp_path / "one.chatbook")
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
    readers = []
    original = zipfile.ZipFile.open

    def count(self, name, *args, **kwargs):
        readers.append((getattr(name, "filename", name), threading.get_ident()))
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", count)
    if route == "standalone":
        assert ChatbookValidator.validate_zip_file(str(archive)) == (True, None)  # nosec B101
    else:
        response = await _request(app, route, archive.read_bytes())
        assert response.status_code == 200, response.text  # nosec B101
        assert not list(svc.import_dir.iterdir())  # nosec B101
        assert not list(svc.temp_dir.iterdir())  # nosec B101
    assert sorted(name for name, _ in readers) == sorted(names)  # nosec B101
    if route != "standalone":
        assert all(thread != threading.get_ident() for _, thread in readers)  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "phase"),
    [
        ("preview", "copy"),
        ("import", "copy"),
        ("preview", "process"),
        ("import", "process"),
        ("preview", "openwebui_json"),
        ("import", "openwebui_json"),
        ("preview", "openwebui_db"),
        ("import", "openwebui_db"),
        ("preview", "legacy"),
        ("import", "queue"),
    ],
)
async def test_cancellation_drains_started_worker_before_upload_cleanup(staged_app, monkeypatch, route, phase):
    app, svc = staged_app
    source = phase if phase.startswith("openwebui") else "chatbook"
    if phase == "copy":
        target, name = chatbooks.shutil, "copyfileobj"
    elif phase == "queue":
        target, name = zipfile.ZipFile, "testzip"
    elif phase == "legacy":
        monkeypatch.setattr(svc, "preview_chatbook_with_report", None)
        target, name = svc, "preview_chatbook"
    elif source != "chatbook":
        target, name = svc, f"{route}_{source}"
    else:
        target, name = svc, "preview_chatbook_with_report" if route == "preview" else "_import_chatbook_sync"
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    started = asyncio.Event()
    release = threading.Event()
    observations = []

    def block(*args, **kwargs):
        if phase == "copy":
            upload = Path(args[1].name)
        elif phase == "queue":
            upload = Path(args[0].filename)
        else:
            upload = Path(args[0])
        loop.call_soon_threadsafe(started.set)
        if threading.get_ident() != loop_thread:
            release.wait(timeout=5)
        observations.append((threading.get_ident(), upload.exists()))
        raise OSError("interrupted operation")

    monkeypatch.setattr(target, name, block)
    request = asyncio.create_task(_request(app, route, _make_chatbook_bytes(), source=source, queued=phase == "queue"))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert not observations  # nosec B101
        for _ in range(2):
            request.cancel()
            await asyncio.sleep(0)
        assert not request.done()  # nosec B101
        assert len(list(svc.import_dir.iterdir())) == 1  # nosec B101
    finally:
        release.set()
        await asyncio.gather(request, return_exceptions=True)
    assert request.cancelled()  # nosec B101
    assert len(observations) == 1 and observations[0][1]  # nosec B101
    assert not list(svc.import_dir.iterdir())  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["preview", "import"])
@pytest.mark.parametrize("failure", ["crc", "missing_extension", "io"])
async def test_broken_staging_aborts_before_processing(staged_app, tmp_path, monkeypatch, route, failure):
    app, svc = staged_app
    path = tmp_path / "broken.chatbook"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        with zipfile.ZipFile(io.BytesIO(_make_chatbook_bytes())) as original:
            archive.writestr("manifest.json", original.read("manifest.json"))
        archive.writestr("notes" if failure == "missing_extension" else "notes.txt", b"payload")
    if failure == "crc":
        path.write_bytes(path.read_bytes().replace(b"payload", b"changed", 1))
        assert not ChatbookValidator.validate_zip_file(str(path))[0]  # nosec B101
    if failure == "io":
        original_open = zipfile.ZipFile.open

        def fail(self, name, *args, **kwargs):
            if getattr(name, "filename", name) == "notes.txt":
                raise OSError("disk failure")
            return original_open(self, name, *args, **kwargs)

        monkeypatch.setattr(zipfile.ZipFile, "open", fail)
    parse = Mock(side_effect=AssertionError("manifest parsing must wait for completed staging"))
    monkeypatch.setattr(ChatbookManifest, "from_dict", parse)
    response = await _request(app, route, path.read_bytes())
    parse.assert_not_called()
    assert response.status_code == (500 if failure == "io" and route == "preview" else 400), response.text  # nosec B101
    assert not list(svc.import_dir.iterdir())  # nosec B101
    assert not list(svc.temp_dir.iterdir())  # nosec B101
    svc.db.add_note.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["preview", "import", "queued", "standalone"])
@pytest.mark.parametrize("failure", [zlib.error, EOFError])
async def test_member_decode_failure_rejects_archive_before_processing(
    staged_app, tmp_path, monkeypatch, route, failure
):
    """A compressed stream can fail before zipfile reaches its CRC check."""
    app, svc = staged_app
    archive = _write_v1_1_note_chatbook(tmp_path / "broken.chatbook")
    original_read = zipfile.ZipExtFile.read

    def fail_payload(stream: zipfile.ZipExtFile, *args, **kwargs) -> bytes:
        if stream.name != "manifest.json":
            raise failure("incomplete compressed member")
        return original_read(stream, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipExtFile, "read", fail_payload)
    parse = Mock(side_effect=AssertionError("staging must finish before manifest parsing"))
    monkeypatch.setattr(ChatbookManifest, "from_dict", parse)
    if route == "standalone":
        valid, error = ChatbookValidator.validate_zip_file(str(archive))
        assert not valid and error == "Invalid or corrupted ZIP file"  # nosec B101 -- Standalone result contract.
    else:
        queued = route == "queued"
        response = await _request(app, "import" if queued else route, archive.read_bytes(), queued=queued)
        assert response.status_code == 400, response.text  # nosec B101 -- Upload rejects corrupt content.
        assert "Invalid or corrupted ZIP file" in response.json()["detail"]  # nosec B101 -- No decoder details in the response.
    parse.assert_not_called()
    svc.db.add_note.assert_not_called()
    assert not list(svc.import_dir.iterdir())  # nosec B101 -- Upload cleanup.
    assert not list(svc.temp_dir.iterdir())  # nosec B101 -- Extraction cleanup.


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["preview", "import"])
async def test_tier_cap_rejects_before_copy(staged_app, monkeypatch, route):
    app, svc = staged_app
    payload = _make_chatbook_bytes()
    quota = AsyncMock(return_value=(False, "Over tier limit"))
    monkeypatch.setattr(chatbooks.QuotaManager, "check_file_size", quota)
    copy = Mock(side_effect=AssertionError("over-limit uploads must not be copied"))
    monkeypatch.setattr(chatbooks.shutil, "copyfileobj", copy)
    response = await _request(app, route, payload)
    assert response.status_code == 413  # nosec B101
    quota.assert_awaited_once_with(len(payload))
    copy.assert_not_called()
    assert not list(svc.import_dir.iterdir())  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["legacy", "chatbook", "openwebui_json", "openwebui_db"])
async def test_direct_import_worker_holds_input_until_the_thread_stops(staged_app, monkeypatch, source):
    from tldw_Server_API.app.core.Chatbooks.chatbook_models import ConflictResolution
    from tldw_Server_API.app.core.Chatbooks.services.jobs_worker import _handle_import

    _, svc = staged_app
    suffix = {"openwebui_json": ".json", "openwebui_db": ".db"}.get(source, ".chatbook")
    path = svc.import_dir / ("original" + suffix)
    path.write_bytes(_make_chatbook_bytes())
    started, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def block(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        release.wait(timeout=5)
        return False, "interrupted", None

    operation = f"import_{source}" if source.startswith("openwebui") else "_import_chatbook_sync"
    monkeypatch.setattr(svc, operation, block)
    if source == "legacy":
        monkeypatch.setattr(svc, "_get_import_job", Mock(return_value=Mock()))
        monkeypatch.setattr(svc, "_save_import_job", Mock())
        call = svc._import_chatbook_async("job", str(path), None, ConflictResolution.SKIP, False, False, False)
    else:
        monkeypatch.setattr(svc, "_claim_import_job", Mock(return_value=True))
        payload = {"file_path": str(path), "source_format": source, "selected_openwebui_user_id": "example"}
        call = _handle_import(svc, payload, "job")
    task = asyncio.create_task(call)
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        await asyncio.sleep(0)
        assert path.exists() and not task.done()  # nosec B101
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    assert task.cancelled() and not path.exists()  # nosec B101
