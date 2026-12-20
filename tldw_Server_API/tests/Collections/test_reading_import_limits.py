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
    """Supply short reads and record the offset and size of each request."""

    filename = "reading.csv"

    def __init__(self, data: bytes) -> None:
        self.stream = BytesIO(data)
        self.requests: list[tuple[int, int]] = []

    async def read(self, size: int = -1) -> bytes:
        self.requests.append((self.stream.tell(), size))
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
    assert upload.requests
    for offset, requested in upload.requests:
        assert 0 < requested <= _LIMIT + 1 - offset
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
