"""Exercise workflow S3 transfers without a live provider."""

import asyncio
import io
import sys
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.Workflows.adapters.integration import storage

pytestmark = pytest.mark.asyncio
_TARGET = {"bucket": "example", "key": "report"}


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Mock:
    """Install a local provider double with the normal workflow file resolver."""
    monkeypatch.setenv("WORKFLOWS_FILE_BASE_DIR", str(tmp_path))
    provider = Mock()
    monkeypatch.setitem(sys.modules, "boto3", provider)
    return provider


@pytest.mark.parametrize("source", ["file_path", "file_uri"])
async def test_large_upload_streams_a_seekable_file(
    sdk: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """The SDK can retry an upload from its open stream without a whole-file copy."""
    path = tmp_path / "source.bin"
    size = 12 * 1024 * 1024 + 27
    with path.open("wb") as target:
        target.truncate(size)
    monkeypatch.setattr(Path, "read_bytes", Mock(side_effect=AssertionError("eager read")))
    lengths = []

    def transfer(*, Bucket, Key, Body):
        Body.read(10)
        Body.seek(0)
        while block := Body.read(64 * 1024):
            lengths.append(len(block))

    client = sdk.client.return_value
    client.put_object.side_effect = transfer
    config = {**_TARGET, source: str(path) if source == "file_path" else path.as_uri()}
    result = await storage.run_s3_upload_adapter(config, {})
    assert result == {**_TARGET, "uploaded": True, "size_bytes": size}  # nosec B101 - pytest
    assert sum(lengths) == size and max(lengths) == 64 * 1024  # nosec B101 - pytest
    assert client.put_object.call_args.kwargs["Body"].closed  # nosec B101 - pytest
    client.close.assert_called_once_with()


@pytest.mark.parametrize("direction", ["upload", "download"])
async def test_transfer_leaves_loop_responsive(sdk: Mock, direction: str) -> None:
    """Require a loop heartbeat while the provider blocks on upload or body consumption."""
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    progress = threading.Event()
    sdk_threads = []

    def stall(*args, **kwargs):
        sdk_threads.append(threading.get_ident())
        loop.call_soon_threadsafe(progress.set)
        if not progress.wait(2):
            raise TimeoutError("stalled event loop")
        return b"ok"

    client = sdk.client.return_value
    sdk.client.side_effect = lambda *a, **kw: sdk_threads.append(threading.get_ident()) or client
    if direction == "upload":
        client.put_object.side_effect = stall
        result = await storage.run_s3_upload_adapter(_TARGET, {"prev": {"text": "é"}})
        assert client.put_object.call_args.kwargs["Body"] == "é".encode()  # nosec B101 - pytest
    else:
        body = Mock(read=stall)
        client.get_object.return_value = {"Body": body}
        result = await storage.run_s3_download_adapter(_TARGET, {})
        body.close.assert_called_once_with()
    assert result["size_bytes"] == 2  # nosec B101 - pytest
    assert sdk_threads and loop_thread not in sdk_threads  # nosec B101 - pytest


@pytest.mark.parametrize("as_text", [True, False])
async def test_download_counts_source_bytes(sdk: Mock, as_text: bool) -> None:
    """Text decoding and invalid bytes must not affect size accounting."""
    raw = "café".encode() + bytes([255])
    body = io.BytesIO(raw)
    client = sdk.client.return_value
    client.get_object.return_value = {"Body": body}
    result = await storage.run_s3_download_adapter({**_TARGET, "as_text": as_text}, {})
    expected = "café" if as_text else raw
    assert result == {**_TARGET, "size_bytes": len(raw), "content": expected}  # nosec B101 - pytest
    assert body.closed  # nosec B101 - pytest
    client.close.assert_called_once_with()


async def test_closed_after_read_failure(sdk: Mock) -> None:
    """A body read error must still release the HTTP response."""
    body = Mock()
    body.read.side_effect = OSError("provider detail")
    client = sdk.client.return_value
    client.get_object.return_value = {"Body": body}
    result = await storage.run_s3_download_adapter(_TARGET, {})
    assert result == {"content": None, "error": "S3 download failed"}  # nosec B101 - pytest
    body.close.assert_called_once_with()
    client.close.assert_called_once_with()


async def test_closed_after_put_failure(sdk: Mock, tmp_path: Path) -> None:
    """The upload stream stays owned by the worker through a failed request."""
    path = tmp_path / "source.txt"
    path.write_text("test", encoding="utf-8")
    client = sdk.client.return_value
    client.put_object.side_effect = OSError("provider detail")
    result = await storage.run_s3_upload_adapter({**_TARGET, "file_path": path.name}, {})
    assert result == {"uploaded": False, "error": "S3 upload failed"}  # nosec B101 - pytest
    assert client.put_object.call_args.kwargs["Body"].closed  # nosec B101 - pytest
    client.close.assert_called_once_with()


@pytest.mark.parametrize("direction", ["upload", "download"])
async def test_no_provider_installed(monkeypatch: pytest.MonkeyPatch, direction: str) -> None:
    """Keep the optional-dependency error explicit."""
    monkeypatch.setitem(sys.modules, "boto3", None)
    adapter = storage.run_s3_upload_adapter if direction == "upload" else storage.run_s3_download_adapter
    result = await adapter(_TARGET, {})
    assert result["error"] == "boto3_not_installed"  # nosec B101 - pytest


async def test_cancelling_await_keeps_file_open_until_worker_returns(sdk: Mock, tmp_path: Path) -> None:
    """An in-flight SDK call retains its file until the worker exits."""
    source = tmp_path / "source.bin"
    source.write_bytes(b"payload")
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    client = sdk.client.return_value

    def transfer(*, Bucket, Key, Body):
        loop.call_soon_threadsafe(started.set)
        release.wait(5)

    client.put_object.side_effect = transfer
    # Record closure at the end of the file context, after the SDK has returned.
    original = Path.open

    def open_source(path, *args, **kwargs):
        handle = original(path, *args, **kwargs)
        if path.resolve() == source.resolve():
            close = handle.close

            def close_source():
                close()
                finished.set()

            handle.close = close_source
        return handle

    from unittest.mock import patch

    with patch.object(Path, "open", open_source):
        task = asyncio.create_task(storage.run_s3_upload_adapter({**_TARGET, "file_path": source.name}, {}))
        try:
            await asyncio.wait_for(started.wait(), timeout=3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not client.put_object.call_args.kwargs["Body"].closed  # nosec B101 - pytest
        finally:
            release.set()
        assert await asyncio.to_thread(finished.wait, 3)  # nosec B101 - pytest
    client.close.assert_called_once_with()


async def test_custom_endpoint_enforces_egress_and_blocks_ambient_credentials(
    sdk: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Custom endpoint_url must pass egress check and never fall back to server AWS env credentials (#5156 C1)."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "server-ak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "server-sk")
    monkeypatch.setattr(storage, "is_url_allowed_for_tenant", lambda url, _tid: "allowed.example" in url)

    blocked = await storage.run_s3_download_adapter(
        {**_TARGET, "endpoint_url": "http://169.254.169.254/latest"},
        {"tenant_id": "t1"},
    )
    assert blocked == {"error": "blocked_egress", "content": None}  # nosec B101 - pytest
    sdk.client.assert_not_called()

    missing_creds = await storage.run_s3_upload_adapter(
        {**_TARGET, "endpoint_url": "https://allowed.example", "content": "hi"},
        {"tenant_id": "t1"},
    )
    assert missing_creds == {"error": "missing_credentials", "uploaded": False}  # nosec B101 - pytest
    sdk.client.assert_not_called()


async def test_percent_encoded_file_uri_and_non_regular_file_rejection(
    sdk: Mock, tmp_path: Path
) -> None:
    """file_uri with percent-encoded spaces/UTF-8 works while non-regular files are rejected (#5156 I1/I3)."""
    spaced = tmp_path / "my report café.txt"
    spaced.write_bytes(b"hello")
    client = sdk.client.return_value
    client.put_object.return_value = {}
    ok = await storage.run_s3_upload_adapter({**_TARGET, "file_uri": spaced.as_uri()}, {})
    assert ok == {**_TARGET, "uploaded": True, "size_bytes": 5}  # nosec B101 - pytest

    subdir = tmp_path / "not_a_file"
    subdir.mkdir()
    rejected = await storage.run_s3_upload_adapter({**_TARGET, "file_path": str(subdir)}, {})
    assert rejected == {"error": "file_read_error", "uploaded": False}  # nosec B101 - pytest


async def test_download_enforces_max_bytes_limit_and_closes_body(sdk: Mock) -> None:
    """Oversized S3 downloads fail closed with response_too_large and release resources (#5156 I2)."""
    body = io.BytesIO(b"x" * 2048)
    client = sdk.client.return_value
    client.get_object.return_value = {"Body": body}
    res = await storage.run_s3_download_adapter({**_TARGET, "max_bytes": 512}, {})
    assert res == {"error": "response_too_large", "content": None}  # nosec B101 - pytest
    assert body.closed  # nosec B101 - pytest
    client.close.assert_called_once_with()
