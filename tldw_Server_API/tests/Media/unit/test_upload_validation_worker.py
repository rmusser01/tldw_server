"""Upload validation must release the loop and keep the temp directory alive."""

import asyncio
import threading
from io import BytesIO
from pathlib import Path

import pytest
from starlette.datastructures import UploadFile

from tldw_Server_API.app.api.v1.API_Deps.validations_deps import file_validator_instance
from tldw_Server_API.app.core.Ingestion_Media_Processing import input_sourcing as uploads
from tldw_Server_API.app.core.Ingestion_Media_Processing.Upload_Sink import ValidationResult

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.mark.parametrize("cancel", [False, True])
async def test_validation_yields_and_drains_before_cleanup(monkeypatch, tmp_path, cancel):
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    observed = []
    caller = threading.get_ident()

    def validate(path, *args, **kwargs):
        entered_on_worker = threading.get_ident() != caller
        loop.call_soon_threadsafe(entered.set)
        if entered_on_worker and not release.wait(15):
            raise AssertionError("worker was never released")
        observed.append((entered_on_worker, Path(path).read_bytes()))
        return ValidationResult(True)

    monkeypatch.setattr(uploads, "process_and_validate_file", validate)
    files = [UploadFile(BytesIO(name.encode()), filename=name) for name in ("a.txt", "b.txt")]

    async def save():
        try:
            return await uploads.save_uploaded_files(
                files, tmp_path, file_validator_instance, allowed_extensions=[".txt"]
            )
        finally:
            for path in tmp_path.iterdir():
                path.unlink()

    task = asyncio.create_task(save())
    try:
        await asyncio.wait_for(entered.wait(), timeout=10)
        assert not observed
        if cancel:
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert any(tmp_path.iterdir())
    finally:
        release.set()
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await task
        assert observed == [(True, b"a.txt")]
    else:
        saved, errors = await task
        assert not errors
        assert [item["original_filename"] for item in saved] == ["a.txt", "b.txt"]
        assert observed == [(True, b"a.txt"), (True, b"b.txt")]
    assert all(f.file.closed for f in files)
    assert not any(tmp_path.iterdir())


async def test_special_validation_paths_and_order(monkeypatch, tmp_path):
    calls = []

    def validate(path, *, original_filename, media_type_key, **kwargs):
        calls.append(
            (original_filename, media_type_key, kwargs.get("allowed_mimetypes_override"), threading.get_ident())
        )
        return ValidationResult(original_filename != "bad.zip", ["invalid archive"])

    monkeypatch.setattr(file_validator_instance, "validate_file", validate)
    files = [UploadFile(BytesIO(b"sample"), filename=name) for name in ("mail.pst", "bad.zip", "mail.ost", "good.zip")]
    saved, errors = await uploads.save_uploaded_files(
        files,
        tmp_path,
        file_validator_instance,
        allowed_extensions=[".pst", ".ost", ".zip"],
        skip_archive_scanning=True,
    )
    assert [item["original_filename"] for item in saved] == ["mail.pst", "mail.ost", "good.zip"]
    assert [item["error"] for item in errors] == ["Validation failed: invalid archive"]
    assert [row[1:3] for row in calls] == [("email", set()), ("archive", None)] * 2
    assert all(row[-1] != threading.get_ident() for row in calls)
    assert all(f.file.closed for f in files)


async def test_cancel_scope_closes_disk_spooled_uploads(monkeypatch, tmp_path):
    import tempfile

    import anyio

    entered = threading.Event()
    release = threading.Event()

    def slow_validate(*_args, **_kwargs):
        entered.set()
        release.wait(5)
        return ValidationResult(True, [])

    monkeypatch.setattr(file_validator_instance, "validate_file", slow_validate)
    spooled_files = []
    for name in ("disk_a.txt", "disk_b.txt"):
        spool = tempfile.SpooledTemporaryFile(max_size=1)
        spool.write(b"disk-backed-payload")
        spool.seek(0)
        spooled_files.append(UploadFile(spool, filename=name))

    with anyio.CancelScope() as scope:
        async def _cancel_once_validating():
            await anyio.to_thread.run_sync(entered.wait, 5)
            scope.cancel()
            release.set()

        async with anyio.create_task_group() as tg:
            tg.start_soon(_cancel_once_validating)
            await uploads.save_uploaded_files(
                spooled_files,
                tmp_path,
                file_validator_instance,
                allowed_extensions=[".txt"],
            )

    assert all(f.file.closed for f in spooled_files)
