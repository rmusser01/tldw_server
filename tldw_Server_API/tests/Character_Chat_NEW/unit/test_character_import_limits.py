"""Bounded source reads and request ownership for character imports."""

import asyncio
import io
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image

from tldw_Server_API.app.api.v1.endpoints import characters_endpoint as endpoint
from tldw_Server_API.app.core.Character_Chat.modules import character_io

pytestmark = pytest.mark.unit
LIMIT = 1024 * 1024


class RecordingFile(io.BytesIO):
    """Count actual upload bytes, including when the source returns short chunks."""

    consumed = 0

    def read(self, size: int = -1) -> bytes:
        data = super().read(min(size, 8192) if size >= 0 else size)
        self.consumed += len(data)
        return data


@pytest.fixture
def database(monkeypatch):
    """Use the production decoder with a one MiB limit and no persistent writes."""
    limits = SimpleNamespace(max_import_size_mb=1)
    monkeypatch.setattr(endpoint._character_limits, "get_character_limits", lambda: limits)
    monkeypatch.setattr(character_io, "get_character_limits", lambda: limits)
    limiter = Mock(check_rate_limit=AsyncMock(), check_character_limit=AsyncMock())
    monkeypatch.setattr(endpoint._character_rate_limiter, "get_character_rate_limiter", lambda: limiter)
    return Mock(list_character_cards=Mock(return_value=[]))


@pytest.mark.parametrize("declared", [None, 10])
async def test_oversized_upload_stops_after_first_excess_byte(database, monkeypatch, declared):
    source = RecordingFile(b"\x89PNG\r\n\x1a\n" + b"x" * (2 * LIMIT))
    upload = UploadFile(source, filename="card.png", size=declared)
    parser = Mock()
    monkeypatch.setattr(character_io, "extract_json_from_image_file", parser)
    with pytest.raises(HTTPException) as error:
        await endpoint.import_character_endpoint(upload, False, database, SimpleNamespace(id=1))
    assert error.value.status_code == 413
    assert source.consumed == LIMIT + 1
    assert source.closed
    parser.assert_not_called()


async def test_exact_limit_upload_reaches_import_intact(database, monkeypatch):
    content = b'{"name":"card"}'.ljust(LIMIT)
    source = RecordingFile(content)
    upload = UploadFile(source, filename="card.json")
    importer = Mock(return_value=(True, "OK", 14))
    monkeypatch.setattr(endpoint._Character_Chat_Lib_facade, "import_and_save_character_from_file", importer)
    database.get_character_card_by_id.return_value = {"id": 14, "name": "card", "version": 1}
    result = await endpoint.import_character_endpoint(upload, False, database, SimpleNamespace(id=1))
    assert result.id == 14 and result.character.name == "card"
    assert importer.call_args.kwargs["file_content"] == content
    assert source.closed


@pytest.fixture
def png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2)).save(buffer, "PNG")
    return buffer.getvalue()


def test_image_path_uses_one_source_for_metadata_and_avatar(database, monkeypatch, tmp_path, png):
    path = tmp_path / "card.png"
    path.write_bytes(png)
    opened = Mock(wraps=open)
    monkeypatch.setattr(character_io, "open", opened, raising=False)
    save = Mock(return_value=14)
    monkeypatch.setattr(character_io, "create_new_character_from_data", save)
    ok, message, _ = character_io.import_and_save_character_from_file(database, str(path), allow_image_only=True)
    assert ok, message
    assert save.call_args.args[1]["image"] == png
    opened.assert_called_once_with(str(path), "rb")


def test_oversized_image_path_stops_before_parsing(database, monkeypatch, tmp_path):
    path = tmp_path / "card.png"
    path.write_bytes(b"x" * (LIMIT + 1))
    decoder = Mock(return_value=None)
    monkeypatch.setattr(character_io, "extract_json_from_image_file", decoder)
    ok, _, _ = character_io.import_and_save_character_from_file(database, str(path))
    assert not ok
    decoder.assert_not_called()


@pytest.mark.parametrize("cancel", [False, True])
async def test_decoder_allows_other_requests_and_drains_before_database_cleanup(database, monkeypatch, png, cancel):
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()

    def decode(*args, **kwargs):
        entered.set()
        if threading.get_ident() != loop_thread:
            release.wait(5)
        return None

    def session():
        try:
            yield database
        finally:
            closed.set()

    monkeypatch.setattr(character_io, "extract_json_from_image_file", decode)
    app = FastAPI()
    app.include_router(endpoint.router)
    app.dependency_overrides[endpoint.get_chacha_db_for_user] = session
    app.dependency_overrides[endpoint.get_request_user] = lambda: SimpleNamespace(id=1)

    @app.get("/healthz")
    async def health():
        return {"import_pending": not closed.is_set()}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        task = loop.create_task(
            client.post(
                app.url_path_for("import_character_endpoint"), files={"character_file": ("card.png", png, "image/png")}
            )
        )
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            if cancel:
                task.cancel()
                await asyncio.sleep(0)
            response = await client.get("/healthz")
            assert response.json() == {"import_pending": True}
            assert not task.done()
        finally:
            release.set()
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                assert (await task).status_code == 422
        assert closed.is_set()


@pytest.mark.parametrize("declared, error", [(0, 400), (LIMIT + 1, 413)])
async def test_invalid_size_closes_without_consuming_bytes(database, declared, error):
    source = RecordingFile(b"" if declared == 0 else b"x")
    upload = UploadFile(source, filename="card.png", size=declared)
    with pytest.raises(HTTPException) as raised:
        await endpoint.import_character_endpoint(upload, False, database, SimpleNamespace(id=1))
    assert raised.value.status_code == error
    assert source.closed and source.consumed == 0


@pytest.mark.parametrize("memory", [True, False])
async def test_connection_bound_import_steps_keep_the_owning_thread(database, monkeypatch, memory):
    database.is_memory_db = memory
    operation = SimpleNamespace(tx_depth=0 if memory else 1)
    monkeypatch.setattr(endpoint, "current_connection_state", lambda _: operation)
    assert await endpoint._run_import_step(database, threading.get_ident) == threading.get_ident()
