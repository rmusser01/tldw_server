"""Installed llamafile artifacts remain readable throughout refresh and cancellation."""

import asyncio
import hashlib
import os
import shutil
import stat
import threading
import zipfile
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path

import anyio
import httpx
import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Local_LLM import Llamafile_Handler as handler_module
from tldw_Server_API.app.core.Local_LLM import http_utils
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ModelDownloadError
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Manager import LLMInferenceManager
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Schemas import LlamafileConfig, LLMManagerConfig

OLD = b"previous installed contents"
NEW = b"complete replacement contents"
DIGEST = hashlib.sha256(NEW).hexdigest()
URL = "https://fixture.invalid/asset"


@pytest.fixture
def manager(tmp_path, monkeypatch):
    config = LlamafileConfig(
        models_dir=tmp_path / "models",
        llamafile_dir=tmp_path / "bin",
        allowed_paths=[tmp_path / "approved"],
        allow_executable_auto_download=True,
        executable_sha256=DIGEST,
    )
    # These file-only tests own no server process or process-wide exit hook.
    monkeypatch.setattr(handler_module.LlamafileHandler, "_setup_signal_handlers", lambda self: None)
    monkeypatch.setattr(handler_module, "create_async_client", lambda **_: nullcontext())
    return LLMInferenceManager(LLMManagerConfig(llamafile=config, ollama=None, huggingface=None))


def _installed(manager, kind, contents=OLD):
    if kind == "model":
        target = manager.llamafile.config.allowed_paths[0] / "nested" / "example.gguf"
    else:
        target = manager.llamafile.llamafile_exe_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(contents)
    target.chmod(0o700)
    return target


def _release(monkeypatch, kind, *, fail=False):
    async def metadata(*_args, **_kwargs):
        if fail:
            raise OSError("release metadata unavailable")
        name = "llamafile.zip" if kind == "zip" else "llamafile"
        return {"tag_name": "v1", "assets": [{"name": name, "browser_download_url": URL}]}

    monkeypatch.setattr(http_utils, "request_json", metadata)


def _write_asset(dest, kind, payload):
    if kind == "zip":
        with zipfile.ZipFile(dest, "w") as archive:
            archive.writestr("release/llamafile", payload)
    else:
        Path(dest).write_bytes(payload)


async def _acquire(manager, kind, target, *, force=True, digest=DIGEST):
    if kind == "model":
        return Path(
            await manager.download_model(
                "llamafile",
                "Example",
                model_url=URL,
                model_filename=str(target),
                expected_hash=digest,
                force_download=force,
            )
        )
    return await manager.llamafile.download_latest_llamafile_executable(force_download=force)


@pytest.mark.parametrize(
    "kind,failure",
    [
        ("raw", "metadata"),
        ("zip", "transfer"),
        ("raw", "transfer"),
        ("model", "transfer"),
        ("raw", "digest"),
        ("zip", "digest"),
        ("model", "digest"),
        ("zip", "extract"),
        ("raw", "chmod"),
        ("zip", "chmod"),
        ("raw", "publish"),
        ("model", "publish"),
    ],
)
async def test_refresh_failure_preserves_installed_file_and_other_downloads(manager, monkeypatch, kind, failure):
    target = _installed(manager, kind)
    initial_mode = stat.S_IMODE(target.stat().st_mode)
    unrelated = target.with_suffix(".zip")
    unrelated.write_bytes(b"separately installed archive")
    _release(monkeypatch, kind, fail=failure == "metadata")

    def receive(*, dest, **_kwargs):
        if failure == "transfer":
            Path(str(dest) + ".part").write_bytes(b"incomplete")
            raise OSError("incomplete transfer")
        if failure == "extract":
            Path(dest).write_bytes(b"invalid archive")
            return
        _write_asset(dest, kind, b"wrong digest" if failure == "digest" else NEW)

    monkeypatch.setattr(http_client, "download", receive)
    if failure == "chmod":
        original_chmod = os.chmod

        def fail_mode(path, mode, *args, **kwargs):
            if mode == 0o755:
                raise PermissionError("cannot set executable mode")
            return original_chmod(path, mode, *args, **kwargs)

        monkeypatch.setattr(os, "chmod", fail_mode)
    if failure == "publish":
        original_replace = os.replace

        def fail_publish(source, dest, *args, **kwargs):
            if Path(dest) == target:
                raise PermissionError("cannot publish candidate")
            return original_replace(source, dest, *args, **kwargs)

        monkeypatch.setattr(os, "replace", fail_publish)

    with pytest.raises(ModelDownloadError):
        await _acquire(manager, kind, target)
    assert set(target.parent.iterdir()) == {target, unrelated}  # nosec B101 - pytest assertion
    assert target.read_bytes() == OLD  # nosec B101 - pytest assertion
    assert stat.S_IMODE(target.stat().st_mode) == initial_mode  # nosec B101 - pytest assertion
    assert unrelated.read_bytes() == b"separately installed archive"  # nosec B101 - pytest assertion


@pytest.mark.parametrize("kind", ["raw", "zip", "model"])
async def test_concurrent_failed_download_cannot_displace_verified_winner(manager, monkeypatch, kind):
    target = _installed(manager, kind)
    second = LLMInferenceManager(manager.config)
    _release(monkeypatch, kind)
    started, release = threading.Event(), threading.Event()
    destinations = []

    def receive(*, dest, **_kwargs):
        destinations.append(Path(dest))
        if not started.is_set():
            _write_asset(dest, kind, b"rejected replacement")
            started.set()
            if not release.wait(10):
                raise TimeoutError("waiting for winning refresh")
            raise OSError("first attempt failed")
        _write_asset(dest, kind, NEW)

    monkeypatch.setattr(http_client, "download", receive)
    pending = asyncio.create_task(_acquire(manager, kind, target))
    try:
        assert await asyncio.to_thread(started.wait, 10)  # nosec B101 - pytest assertion
        before = target.read_bytes()
        # POSIX readers may keep using the old inode while the writer renames.
        reader_context = target.open("rb") if os.name != "nt" else nullcontext(None)
        with reader_context as reader:
            winner = await _acquire(second, kind, target)
            during = target.read_bytes()
            held = reader.read() if reader is not None else OLD
    finally:
        release.set()
        with pytest.raises(ModelDownloadError):
            await pending
    assert winner == target  # nosec B101 - pytest assertion
    assert before == held == OLD  # nosec B101 - pytest assertion
    assert during == target.read_bytes() == NEW  # nosec B101 - pytest assertion
    assert len(set(destinations)) == 2  # nosec B101 - pytest assertion
    assert all(target.parent in path.parents and path != target for path in destinations)  # nosec B101
    assert set(target.parent.iterdir()) == {target}  # nosec B101 - pytest assertion
    if kind != "model" and os.name != "nt":
        assert stat.S_IMODE(target.stat().st_mode) == 0o755  # nosec B101 - pytest assertion


@pytest.mark.parametrize(
    "kind,stage", [("model", "transfer"), ("raw", "transfer"), ("zip", "transfer"), ("zip", "extract")]
)
@pytest.mark.parametrize("worker_fails", [False, True])
async def test_cancelled_refresh_cleans_owned_files_after_worker_finishes(
    manager, monkeypatch, kind, stage, worker_fails
):
    target = _installed(manager, kind)
    _release(monkeypatch, kind)
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def hold():
        started.set()
        if not release.wait(10):
            raise TimeoutError("waiting for test cancellation")
        if worker_fails:
            raise OSError("late I/O failure")

    def receive(*, dest, **_kwargs):
        if stage == "transfer":
            try:
                # The shared downloader writes a sibling .part before its own rename.
                partial = Path(str(dest) + ".part")
                partial.write_bytes(b"partial")
                hold()
                _write_asset(partial, kind, NEW)
                partial.replace(dest)
            finally:
                finished.set()
        else:
            _write_asset(dest, kind, NEW)

    monkeypatch.setattr(http_client, "download", receive)
    if stage == "extract":
        extract = manager.llamafile._extract_llamafile_from_zip

        copy = shutil.copyfileobj

        def paused_copy(source, output, *args):
            # The archive and output are already open when cancellation arrives.
            hold()
            return copy(source, output, *args)

        monkeypatch.setattr(shutil, "copyfileobj", paused_copy)

        def paused_extract(archive, output):
            try:
                extract(archive, output)
            finally:
                finished.set()

        monkeypatch.setattr(manager.llamafile, "_extract_llamafile_from_zip", paused_extract)

    pending = asyncio.create_task(_acquire(manager, kind, target))
    try:
        assert await asyncio.to_thread(started.wait, 10)  # nosec B101 - pytest assertion
        pending.cancel()
        await asyncio.sleep(0)
        pending.cancel()
        await asyncio.sleep(0)
        returned_while_working = pending.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert not returned_while_working  # nosec B101 - pytest assertion
    assert await asyncio.to_thread(finished.wait, 10)  # nosec B101 - pytest assertion
    assert target.read_bytes() == OLD  # nosec B101 - pytest assertion
    assert set(target.parent.iterdir()) == {target}  # nosec B101 - pytest assertion


@pytest.mark.parametrize("failure", ["transfer", "digest"])
async def test_stale_model_cache_keeps_previous_bytes_on_failed_automatic_refresh(manager, monkeypatch, failure):
    target = _installed(manager, "model")

    def receive(*, dest, **_kwargs):
        if failure == "transfer":
            raise OSError("offline")
        Path(dest).write_bytes(b"wrong digest")

    monkeypatch.setattr(http_client, "download", receive)
    with pytest.raises(ModelDownloadError):
        await _acquire(manager, "model", target, force=False)
    assert set(target.parent.iterdir()) == {target}  # nosec B101 - pytest assertion
    assert target.read_bytes() == OLD  # nosec B101 - pytest assertion


@pytest.mark.parametrize("kind,digest", [("raw", DIGEST), ("model", DIGEST), ("model", None)])
async def test_valid_cache_skips_all_remote_work(manager, monkeypatch, kind, digest):
    target = _installed(manager, kind, NEW)
    _release(monkeypatch, kind, fail=True)

    def unexpected(*_args, **_kwargs):
        pytest.fail("cached file must not be downloaded")

    monkeypatch.setattr(http_client, "download", unexpected)
    assert await _acquire(manager, kind, target, force=False, digest=digest) == target  # nosec B101
    assert target.read_bytes() == NEW  # nosec B101 - pytest assertion


async def test_wrong_cached_executable_digest_is_a_typed_error(manager, monkeypatch):
    target = _installed(manager, "raw")
    _release(monkeypatch, "raw", fail=True)
    with pytest.raises(ModelDownloadError, match="Existing llamafile executable failed checksum"):
        await _acquire(manager, "raw", target, force=False)
    assert target.read_bytes() == OLD  # nosec B101 - pytest assertion


@pytest.mark.parametrize("kind", ["raw", "zip", "model"])
async def test_readers_see_the_previous_file_until_the_new_digest_is_verified(manager, monkeypatch, kind):
    target = _installed(manager, kind)
    initial_mode = stat.S_IMODE(target.stat().st_mode)
    _release(monkeypatch, kind)
    started, release = threading.Event(), threading.Event()
    verify = handler_module.verify_checksum

    def paused_checksum(path, expected):
        started.set()
        if not release.wait(10):
            raise TimeoutError("waiting for checksum verification")
        return verify(path, expected)

    monkeypatch.setattr(handler_module, "verify_checksum", paused_checksum)
    monkeypatch.setattr(http_client, "download", lambda *, dest, **_: _write_asset(dest, kind, NEW))
    pending = asyncio.create_task(_acquire(manager, kind, target))
    try:
        assert await asyncio.to_thread(started.wait, 10)  # nosec B101 - pytest assertion
        visible = target.read_bytes()
        visible_mode = stat.S_IMODE(target.stat().st_mode)
    finally:
        release.set()
        published = await pending
    assert visible == OLD and visible_mode == initial_mode  # nosec B101 - pytest assertion
    assert published == target and target.read_bytes() == NEW  # nosec B101 - pytest assertion


@pytest.mark.parametrize("kind,digest", [("raw", DIGEST), ("zip", DIGEST), ("model", None)])
async def test_first_install_returns_the_approved_target_and_leaves_no_private_files(
    manager, monkeypatch, kind, digest
):
    target = _installed(manager, kind)
    target.unlink()
    _release(monkeypatch, kind)
    monkeypatch.setattr(http_client, "download", lambda *, dest, **_: _write_asset(dest, kind, NEW))
    assert await _acquire(manager, kind, target, force=False, digest=digest) == target  # nosec B101
    assert target.read_bytes() == NEW  # nosec B101 - pytest assertion
    assert set(target.parent.iterdir()) == {target}  # nosec B101 - pytest assertion


@pytest.mark.parametrize("phase", ["open", "close"])
async def test_release_metadata_client_failure_leaves_installed_executable(manager, monkeypatch, phase):
    target = _installed(manager, "raw")
    _release(monkeypatch, "raw")

    @asynccontextmanager
    async def release_client(**_kwargs):
        if phase == "open":
            raise OSError("release client unavailable")
        yield object()
        raise OSError("release client cleanup failed")

    transfers = []

    def receive(*, dest, **_kwargs):
        transfers.append(dest)
        Path(dest).write_bytes(NEW)

    monkeypatch.setattr(handler_module, "create_async_client", release_client)
    monkeypatch.setattr(http_client, "download", receive)
    with pytest.raises(ModelDownloadError, match="release client"):
        await _acquire(manager, "raw", target)
    assert transfers == []  # nosec B101 - pytest assertion
    assert target.read_bytes() == OLD  # nosec B101 - pytest assertion


@pytest.mark.parametrize("cancel", [False, True])
async def test_shared_downloader_partial_is_private_until_model_publication(manager, monkeypatch, cancel):
    target = _installed(manager, "model")
    started, release = threading.Event(), threading.Event()

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            yield NEW[:8]
            started.set()
            if not release.wait(10):
                raise TimeoutError("waiting during first chunk")
            yield NEW[8:]

    def response(request):
        return httpx.Response(200, request=request, stream=Body(), headers={"Content-Length": str(len(NEW))})

    # The central downloader performs its normal .part write and rename. The literal
    # address and MockTransport avoid DNS or network traffic.
    with http_client.create_client(transport=httpx.MockTransport(response)) as client:
        monkeypatch.setattr(http_client, "_get_httpx_client", lambda **_: client)
        pending = asyncio.create_task(
            manager.download_model(
                "llamafile",
                "Example",
                model_url="https://93.184.216.34/model.gguf",
                model_filename=str(target),
                expected_hash=DIGEST,
                force_download=True,
            )
        )
        try:
            assert await asyncio.to_thread(started.wait, 10)  # nosec B101 - pytest assertion
            partials = list(target.parent.rglob("*.part"))
            before = target.read_bytes()
            if cancel:
                pending.cancel()
                await asyncio.sleep(0)
        finally:
            release.set()
        if cancel:
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            assert await pending == str(target)  # nosec B101 - pytest assertion
    assert len(partials) == 1 and partials[0].parent != target.parent  # nosec B101 - pytest assertion
    assert before == OLD  # nosec B101 - pytest assertion
    assert target.read_bytes() == (OLD if cancel else NEW)  # nosec B101 - pytest assertion
    assert set(target.parent.iterdir()) == {target}  # nosec B101 - pytest assertion


@pytest.mark.parametrize("kind", ["raw", "zip", "model"])
async def test_two_verified_refreshes_publish_complete_files_in_completion_order(manager, monkeypatch, kind):
    target = _installed(manager, kind)
    faster = b"separately verified second artifact"
    second_digest = hashlib.sha256(faster).hexdigest()
    second_config = manager.config.model_copy(deep=True)
    second_config.llamafile.executable_sha256 = second_digest
    second = LLMInferenceManager(second_config)
    _release(monkeypatch, kind)
    started, release = threading.Event(), threading.Event()

    def receive(*, dest, **_kwargs):
        if started.is_set():
            _write_asset(dest, kind, faster)
        else:
            _write_asset(dest, kind, NEW)
            started.set()
            if not release.wait(10):
                raise TimeoutError("waiting for second refresh")

    monkeypatch.setattr(http_client, "download", receive)
    first = asyncio.create_task(_acquire(manager, kind, target))
    try:
        assert await asyncio.to_thread(started.wait, 10)  # nosec B101 - pytest assertion
        before = target.read_bytes()
        await _acquire(second, kind, target, digest=second_digest)
        intermediate = target.read_bytes()
    finally:
        release.set()
        await first
    assert (before, intermediate, target.read_bytes()) == (OLD, faster, NEW)  # nosec B101 - pytest assertion
    assert set(target.parent.iterdir()) == {target}  # nosec B101 - pytest assertion


async def test_cancel_scope_returns_after_its_transfer_thread_and_discards_candidate(manager, monkeypatch):
    target = _installed(manager, "model")
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    observed = []

    def receive(*, dest, **_kwargs):
        started.set()
        try:
            if not release.wait(10):
                raise TimeoutError("waiting for cancel scope")
            Path(dest).write_bytes(NEW)
        finally:
            finished.set()

    async def refresh(*, task_status):
        with anyio.CancelScope() as scope:
            task_status.started(scope)
            try:
                await _acquire(manager, "model", target)
            finally:
                observed.append(finished.is_set())

    monkeypatch.setattr(http_client, "download", receive)
    async with anyio.create_task_group() as group:
        scope = await group.start(refresh)
        try:
            assert await asyncio.to_thread(started.wait, 10)  # nosec B101 - pytest assertion
            scope.cancel()
            await asyncio.sleep(0)
        finally:
            release.set()
    assert observed == [True]  # nosec B101 - pytest assertion
    assert target.read_bytes() == OLD  # nosec B101 - pytest assertion
    assert set(target.parent.iterdir()) == {target}  # nosec B101 - pytest assertion


@pytest.mark.parametrize("stage", ["transfer", "extract"])
def test_loop_shutdown_keeps_staging_owned_until_the_worker_exits(manager, monkeypatch, stage):
    kind = "model" if stage == "transfer" else "zip"
    target = _installed(manager, kind)
    _release(monkeypatch, kind)
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def wait_for_shutdown():
        started.set()
        if not release.wait(10):
            raise TimeoutError("waiting for cancellation of pending loop tasks")

    def receive(*, dest, **_kwargs):
        if stage == "transfer":
            wait_for_shutdown()
            # The real shared downloader creates the destination's parent after
            # its initial egress checks, even if shutdown started during lookup.
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
        _write_asset(dest, kind, NEW)
        if stage == "transfer":
            finished.set()

    monkeypatch.setattr(http_client, "download", receive)
    if stage == "extract":
        extract = manager.llamafile._extract_llamafile_from_zip

        def paused_extract(archive, output):
            try:
                wait_for_shutdown()
                extract(archive, output)
            finally:
                finished.set()

        monkeypatch.setattr(manager.llamafile, "_extract_llamafile_from_zip", paused_extract)

    observed = []

    async def request():
        try:
            await _acquire(manager, kind, target)
        finally:
            observed.append(finished.is_set())

    async def unblock_during_shutdown(active):
        try:
            await asyncio.Future()
        finally:
            # An abandoned caller exits during shutdown. An owning caller remains
            # blocked until this peer releases the native file operation.
            await asyncio.wait((active,), timeout=0.1)
            release.set()

    async def application():
        # asyncio.run() cancels every pending asyncio Task on return.
        active = asyncio.create_task(request())
        peer = asyncio.create_task(unblock_during_shutdown(active))
        assert await asyncio.to_thread(started.wait, 10)  # nosec B101 - pytest assertion
        return active, peer

    try:
        active, _ = asyncio.run(application())
    finally:
        release.set()
    assert active.cancelled() and observed == [True]  # nosec B101 - pytest assertion
    assert target.read_bytes() == OLD  # nosec B101 - pytest assertion
    assert set(target.parent.iterdir()) == {target}  # nosec B101 - pytest assertion
