"""Enforce Reading import limits while reading, including on job replay."""

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from tldw_Server_API.app.api.v1.endpoints import reading
from tldw_Server_API.app.core.Collections import reading_import_jobs as jobs

_LIMIT = 17


class ShortUpload:
    """Supply short reads and reject requests larger than the remaining budget."""

    filename = "reading.csv"

    def __init__(self, data: bytes) -> None:
        self.stream = BytesIO(data)

    async def read(self, size: int = -1) -> bytes:
        assert 0 < size <= _LIMIT + 1 - self.stream.tell()
        return self.stream.read(min(5, size))


@pytest.mark.parametrize("size", [0, _LIMIT - 1, _LIMIT, _LIMIT + 1, 10_000])
async def test_upload_stages_only_accepted_bytes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, size: int) -> None:
    """No import file or job may be created for empty or oversized data."""
    monkeypatch.setattr(reading, "MAX_READING_IMPORT_BYTES", _LIMIT)
    monkeypatch.setattr(jobs.DatabasePaths, "get_user_reading_imports_dir", lambda user_id: tmp_path)
    raw = bytes(i % 256 for i in range(size))
    upload = ShortUpload(raw)
    manager = Mock()
    manager.create_job.return_value = {"id": 7, "uuid": str(uuid4()), "status": "queued"}
    pending = reading.import_reading_items(
        file=upload, source="auto", merge_tags=True, current_user=SimpleNamespace(id=7), jm=manager
    )
    if 0 < size <= _LIMIT:
        response = await pending
        assert response.job_id == 7
        manager.create_job.assert_called_once()
        token = manager.create_job.call_args.kwargs["payload"]["file_token"]
        assert (tmp_path / token).read_bytes() == raw
    else:
        with pytest.raises(HTTPException) as exc:
            await pending
        assert exc.value.status_code == (413 if size else 400)
        assert exc.value.detail == ("reading_import_too_large" if size else "reading_import_empty")
        manager.create_job.assert_not_called()
        assert not list(tmp_path.iterdir())
    assert upload.stream.tell() == min(size, _LIMIT + 1)


async def test_worker_rechecks_grown_staged_file_before_parsing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The worker reads only a bounded prefix even if staging originally succeeded."""
    monkeypatch.setattr(jobs, "MAX_READING_IMPORT_BYTES", _LIMIT)
    monkeypatch.setattr(jobs.DatabasePaths, "get_user_reading_imports_dir", lambda user_id: tmp_path)
    key = uuid4()
    path = jobs.stage_reading_import_file(user_id=7, filename="reading.csv", raw_bytes=b"x" * _LIMIT, job_uuid=key)
    with path.open("ab") as output:
        output.write(b"y" * 10_000)
    parser = Mock(side_effect=AssertionError("oversized import reached the parser"))
    monkeypatch.setattr(jobs, "parse_reading_import", parser)
    original_open = Path.open
    sizes = []

    def checked_open(target: Path, *args, **kwargs):
        stream = original_open(target, *args, **kwargs)
        if target == path:
            read = stream.read

            def checked_read(size: int = -1) -> bytes:
                assert 0 < size <= _LIMIT + 1 - stream.tell()
                chunk = read(size)
                sizes.append(len(chunk))
                return chunk

            stream.read = checked_read
        return stream

    monkeypatch.setattr(Path, "open", checked_open)
    job = {"uuid": str(key), "owner_user_id": "7", "payload": {"file_token": path.name, "source": "pocket"}}
    with pytest.raises(jobs.ReadingImportJobError, match="reading_import_too_large"):
        await jobs.handle_reading_import_job(job)
    parser.assert_not_called()
    assert sum(sizes) == _LIMIT + 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_http_multipart_route_rejects_oversized_body_before_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ReadingImportRoute rejects oversized Content-Length and chunked uploads with 413 before spooling (#5186 C1)."""
    import httpx
    from fastapi import FastAPI

    monkeypatch.setattr(reading, "MAX_READING_IMPORT_BYTES", 32)
    monkeypatch.setattr(reading, "_READING_IMPORT_MULTIPART_OVERHEAD_BYTES", 64)

    app = FastAPI()
    app.include_router(reading.router)

    # Oversized body with Content-Length -> rejected immediately with 413 before dependencies/auth/handler.
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/reading/import",
            files={"file": ("big.csv", b"a" * 512, "text/csv")},
        )
        assert resp.status_code == 413
        assert resp.json()["detail"] == "reading_import_too_large"

        # Oversized chunked/streaming upload without Content-Length -> rejected with 413 early during receive.
        chunks_yielded = 0

        async def _stream_body():
            nonlocal chunks_yielded
            chunks_yielded += 1
            yield b"--bound\r\nContent-Disposition: form-data; name=\"file\"; filename=\"big.csv\"\r\n\r\n"
            for _ in range(10):
                chunks_yielded += 1
                yield b"z" * 200
            chunks_yielded += 1
            yield b"\r\n--bound--\r\n"

        chunked_resp = await client.post(
            "/reading/import",
            headers={"content-type": "multipart/form-data; boundary=bound"},
            content=_stream_body(),
        )
        assert chunked_resp.status_code == 413
        assert chunked_resp.json()["detail"] == "reading_import_too_large"
        assert chunks_yielded < 12


@pytest.mark.unit
def test_read_staged_import_chunks_reads_and_atomic_staging_cleans_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """_read_staged_import reads in bounded chunks and atomic staging never leaves orphan files (#5186 I1/I2)."""
    tiny = tmp_path / "tiny.csv"
    tiny.write_bytes(b"hello world")
    read_requests: list[int] = []
    orig_open = Path.open

    def _spy_open(target: Path, *args, **kwargs):
        stream = orig_open(target, *args, **kwargs)
        if target == tiny:
            orig_read = stream.read

            def _spy_read(size: int = -1) -> bytes:
                read_requests.append(size)
                return orig_read(size)

            stream.read = _spy_read
        return stream

    monkeypatch.setattr(Path, "open", _spy_open)
    assert jobs._read_staged_import(tiny) == b"hello world"
    assert read_requests
    assert all(req <= jobs._READ_CHUNK_BYTES for req in read_requests)

    # Atomic staging failure must not leave partial target or temp files behind.
    monkeypatch.setattr(jobs.DatabasePaths, "get_user_reading_imports_dir", lambda _uid: tmp_path)
    monkeypatch.setattr(jobs.os, "replace", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        jobs.stage_reading_import_file(user_id=7, filename="x.csv", raw_bytes=b"abc", job_uuid=uuid4())
    assert [p.name for p in tmp_path.iterdir()] == ["tiny.csv"]

    # Non-regular file (directory) is rejected by resolve_reading_import_file.
    subdir = tmp_path / "reading_job_dir"
    subdir.mkdir()
    with pytest.raises(jobs.ReadingImportJobError, match="reading_import_invalid_file_token"):
        jobs.resolve_reading_import_file(7, subdir.name)
