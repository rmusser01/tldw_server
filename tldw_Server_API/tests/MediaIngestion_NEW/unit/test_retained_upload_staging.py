"""Retention staging maintains byte identity and request ownership on failures."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import BackgroundTasks, HTTPException, UploadFile

from tldw_Server_API.app.core.Ingestion_Media_Processing import input_sourcing, persistence
from tldw_Server_API.app.core.Ingestion_Media_Processing.Upload_Sink import FileValidator
from tldw_Server_API.app.services import storage_quota_service

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

SOURCE = b"<!doctype html><html><body><!-- omitted --><p>Cedar.</p></body></html>"


def _upload(content=SOURCE):
    return UploadFile(filename="source.html", file=io.BytesIO(content))


async def test_colliding_filenames_keep_distinct_originals_and_derivatives(tmp_path):
    bodies = [SOURCE, SOURCE.replace(b"Cedar", b"Oak")]
    saved, errors = await input_sourcing.save_uploaded_files(
        [_upload(body) for body in bodies], tmp_path, FileValidator(), preserve_original=True
    )
    assert not errors
    assert [item["original_path"].read_bytes() for item in saved] == bodies
    assert [item["path"].read_text().strip() for item in saved] == ["<p>Cedar.</p>", "<p>Oak.</p>"]
    assert all(item["path"].name == item["original_path"].name for item in saved)


async def test_failed_derivative_write_rejects_upload_without_leaving_partial_files(tmp_path, monkeypatch):
    original_open = Path.open

    def fail_write(path, mode="r", *args, **kwargs):
        if path.parent.parent == tmp_path and "x" in mode:
            with original_open(path, mode, *args, **kwargs) as writer:
                writer.write("partial")
            raise OSError("not enough space")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_write)
    saved, errors = await input_sourcing.save_uploaded_files(
        [_upload()], tmp_path, FileValidator(), preserve_original=True
    )
    assert not saved
    assert len(errors) == 1
    assert "Could not prepare sanitized document" in errors[0]["error"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("cancel", [True, False])
async def test_rejected_or_cancelled_quota_check_removes_both_files(monkeypatch, cancel):
    entered = asyncio.Event()
    directories = []
    checks = []

    class Directory(input_sourcing.TempDirManager):
        def __enter__(self):
            directory = super().__enter__()
            directories.append(directory)
            return directory

    class Quota:
        async def check_quota(self, user_id, new_bytes, raise_on_exceed=False):
            directory = directories[0]
            checks.append((new_bytes, [path.read_bytes() for path in directory.rglob("*") if path.is_file()]))
            entered.set()
            if cancel:
                await asyncio.Event().wait()
            return False, {"current_usage_mb": 1, "new_size_mb": 1, "quota_mb": 1, "available_mb": 0}

    monkeypatch.setattr(storage_quota_service, "get_storage_quota_service", Quota)
    task = asyncio.create_task(
        persistence.add_media_orchestrate(
            background_tasks=BackgroundTasks(),
            form_data=SimpleNamespace(
                media_type="document",
                urls=[],
                keep_original_file=True,
                perform_chunking=False,
                perform_analysis=False,
                generate_embeddings=False,
            ),
            files=[_upload()],
            db=SimpleNamespace(db_path_str=":memory:", client_id="test"),
            current_user=SimpleNamespace(id=1),
            usage_log=SimpleNamespace(log_event=lambda *_args, **_kwargs: None),
            temp_dir_manager_cls=Directory,
        )
    )
    if cancel:
        await asyncio.wait_for(entered.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
    else:
        with pytest.raises(HTTPException) as error:
            await task
        assert error.value.status_code == 413
    [(size, staged)] = checks
    assert size == len(SOURCE)
    assert len(staged) == 2
    assert SOURCE in staged
    assert any(b"Cedar" in data and b"omitted" not in data for data in staged)
    assert not directories[0].exists()
