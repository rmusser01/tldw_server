from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import pytest


def _saved_config(models_dir: Path, **overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "models_dir": str(models_dir),
        "allowed_paths": [],
    }
    values.update(overrides)
    return values


@pytest.mark.unit
@pytest.mark.parametrize("url", ["", "file:///tmp/model.gguf", "ftp://example.com/model.gguf"])
def test_validate_download_request_rejects_empty_and_unsupported_urls(tmp_path: Path, url: str) -> None:
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError
    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service
    from tldw_Server_API.app.api.v1.schemas.llamacpp_admin_schemas import LlamaCppAssetDownloadRequest

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    payload = LlamaCppAssetDownloadRequest(url=url, filename="model.gguf")

    with pytest.raises(ServerError):
        llamacpp_acquisition_service.validate_download_request(payload, _saved_config(models_dir))


@pytest.mark.unit
@pytest.mark.parametrize(
    "url",
    [
        "http://localhost/model.gguf",
        "http://127.0.0.1/model.gguf",
        "http://10.0.0.1/model.gguf",
        "http://169.254.1.1/model.gguf",
    ],
)
def test_validate_download_request_rejects_private_network_sources_by_default(tmp_path: Path, url: str) -> None:
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError
    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service
    from tldw_Server_API.app.api.v1.schemas.llamacpp_admin_schemas import LlamaCppAssetDownloadRequest

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    payload = LlamaCppAssetDownloadRequest(url=url, filename="model.gguf")

    with pytest.raises(ServerError, match="private|local|loopback|link-local"):
        llamacpp_acquisition_service.validate_download_request(payload, _saved_config(models_dir))


@pytest.mark.unit
def test_validate_download_request_allows_private_network_when_explicitly_enabled(tmp_path: Path) -> None:
    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service
    from tldw_Server_API.app.api.v1.schemas.llamacpp_admin_schemas import LlamaCppAssetDownloadRequest

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    payload = LlamaCppAssetDownloadRequest(url="http://10.0.0.1/model.gguf", filename="model.gguf")

    validated = llamacpp_acquisition_service.validate_download_request(
        payload,
        _saved_config(models_dir, allow_private_downloads=True),
    )

    assert validated.destination_path == models_dir / "model.gguf"
    assert validated.source_url.startswith("http://10.0.0.1/")


@pytest.mark.unit
@pytest.mark.parametrize(
    "url",
    [
        "https://user:pass@example.com/releases/model.gguf",
        "https://example.com/releases/model.gguf?token=secret&download=1",
    ],
)
def test_validate_download_request_rejects_credentialed_or_secret_urls(tmp_path: Path, url: str) -> None:
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError
    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service
    from tldw_Server_API.app.api.v1.schemas.llamacpp_admin_schemas import LlamaCppAssetDownloadRequest

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    payload = LlamaCppAssetDownloadRequest(url=url, filename="model.gguf")

    with pytest.raises(ServerError, match="credentials|secret"):
        llamacpp_acquisition_service.validate_download_request(payload, _saved_config(models_dir))


@pytest.mark.unit
def test_validate_download_request_fails_closed_when_dns_cannot_be_verified(monkeypatch, tmp_path: Path) -> None:
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError
    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service
    from tldw_Server_API.app.api.v1.schemas.llamacpp_admin_schemas import LlamaCppAssetDownloadRequest

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    payload = LlamaCppAssetDownloadRequest(url="https://unresolved.example/model.gguf")
    monkeypatch.setattr(
        llamacpp_acquisition_service.socket,
        "getaddrinfo",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("dns unavailable")),
    )

    with pytest.raises(ServerError, match="resolve|verify"):
        llamacpp_acquisition_service.validate_download_request(payload, _saved_config(models_dir))


@pytest.mark.unit
def test_validate_download_payload_rechecks_dns_before_worker_download(monkeypatch, tmp_path: Path) -> None:
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError
    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    destination = models_dir / "model.gguf"
    payload = {
        "source_url": "https://example.com/model.gguf",
        "destination_path": str(destination),
        "register_asset": True,
    }
    monkeypatch.setattr(
        llamacpp_acquisition_service.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(None, None, None, None, ("127.0.0.1", 0))],
    )

    with pytest.raises(ServerError, match="private|local|loopback"):
        llamacpp_acquisition_service.validate_download_payload(payload, _saved_config(models_dir))


@pytest.mark.unit
@pytest.mark.asyncio
async def test_download_to_partial_rejects_redirect_to_private_target(monkeypatch, tmp_path: Path) -> None:
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError
    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service
    from tldw_Server_API.app.core import http_client

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    partial_path = models_dir / "model.gguf.partial"
    validated = llamacpp_acquisition_service.LlamaCppValidatedDownload(
        source_url="https://example.com/model.gguf",
        source_label="example.com/model.gguf",
        destination_path=models_dir / "model.gguf",
    )

    def fake_getaddrinfo(host: str, *_args, **_kwargs):
        if host == "example.com":
            return [(None, None, None, None, ("93.184.216.34", 0))]
        if host == "127.0.0.1":
            return [(None, None, None, None, ("127.0.0.1", 0))]
        raise AssertionError(f"unexpected host lookup: {host}")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "example.com":
            return httpx.Response(
                302,
                headers={"location": "http://127.0.0.1/internal-model.gguf"},
                request=request,
            )
        return httpx.Response(200, content=b"internal", request=request)

    transport = httpx.MockTransport(handler)

    def fake_async_client(**kwargs):
        return httpx.AsyncClient(
            transport=transport,
            timeout=kwargs.get("timeout"),
            follow_redirects=False,
        )

    monkeypatch.setattr(llamacpp_acquisition_service.socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(llamacpp_acquisition_service, "_read_saved_config", lambda: _saved_config(models_dir))
    monkeypatch.setattr(http_client, "create_async_client", fake_async_client)

    with pytest.raises(ServerError, match="private|local|loopback"):
        await llamacpp_acquisition_service.download_to_partial(validated, partial_path)

    assert not partial_path.exists()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_download_to_partial_offloads_config_and_url_validation(monkeypatch, tmp_path: Path) -> None:
    import threading

    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service
    from tldw_Server_API.app.core import http_client

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    partial_path = models_dir / "model.gguf.partial"
    validated = llamacpp_acquisition_service.LlamaCppValidatedDownload(
        source_url="https://example.com/model.gguf",
        source_label="example.com/model.gguf",
        destination_path=models_dir / "model.gguf",
    )
    event_loop_thread = threading.get_ident()
    calls: list[str] = []

    def fake_read_saved_config() -> dict[str, object]:
        assert threading.get_ident() != event_loop_thread
        calls.append("config")
        return _saved_config(models_dir)

    def fake_validate_source_url(url: str, config: dict[str, object], warnings: list[str]) -> str:
        assert threading.get_ident() != event_loop_thread
        calls.append("validate")
        return url

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"model-bytes", request=request)

    transport = httpx.MockTransport(handler)

    def fake_async_client(**kwargs):
        return httpx.AsyncClient(
            transport=transport,
            timeout=kwargs.get("timeout"),
            follow_redirects=False,
        )

    monkeypatch.setattr(llamacpp_acquisition_service, "_read_saved_config", fake_read_saved_config)
    monkeypatch.setattr(llamacpp_acquisition_service, "_validate_source_url", fake_validate_source_url)
    monkeypatch.setattr(http_client, "create_async_client", fake_async_client)

    bytes_written = await llamacpp_acquisition_service.download_to_partial(validated, partial_path)

    assert bytes_written == len(b"model-bytes")
    assert partial_path.read_bytes() == b"model-bytes"
    assert calls == ["config", "validate"]


@pytest.mark.unit
def test_validate_download_request_rejects_malformed_port(monkeypatch, tmp_path: Path) -> None:
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError
    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service
    from tldw_Server_API.app.api.v1.schemas.llamacpp_admin_schemas import LlamaCppAssetDownloadRequest

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    payload = LlamaCppAssetDownloadRequest(url="https://example.com:bad/model.gguf", filename="model.gguf")
    monkeypatch.setattr(
        llamacpp_acquisition_service.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [(None, None, None, None, ("93.184.216.34", 0))],
    )

    with pytest.raises(ServerError, match="invalid"):
        llamacpp_acquisition_service.validate_download_request(payload, _saved_config(models_dir))


@pytest.mark.unit
def test_redacted_source_label_removes_credentials_and_secret_queries() -> None:
    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service

    label = llamacpp_acquisition_service.redacted_source_label(
        "https://user:pass@example.com/models/model.gguf?token=secret&download=1"
    )

    assert "user" not in label
    assert "pass" not in label
    assert "secret" not in label
    assert "token=" not in label
    assert "download=1" in label


@pytest.mark.unit
def test_resolve_download_destination_uses_allowlisted_models_dir_and_blocks_traversal(tmp_path: Path) -> None:
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError
    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service
    from tldw_Server_API.app.api.v1.schemas.llamacpp_admin_schemas import LlamaCppAssetDownloadRequest

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    payload = LlamaCppAssetDownloadRequest(url="https://example.com/releases/model.gguf")

    destination = llamacpp_acquisition_service.resolve_download_destination(payload, _saved_config(models_dir))

    assert destination == models_dir / "model.gguf"

    traversal = LlamaCppAssetDownloadRequest(url="https://example.com/releases/model.gguf", filename="../model.gguf")
    with pytest.raises(ServerError, match="filename"):
        llamacpp_acquisition_service.resolve_download_destination(traversal, _saved_config(models_dir))


@pytest.mark.unit
def test_resolve_download_destination_rejects_delimiters_and_outside_allowed_paths(tmp_path: Path) -> None:
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError
    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service
    from tldw_Server_API.app.api.v1.schemas.llamacpp_admin_schemas import LlamaCppAssetDownloadRequest

    models_dir = tmp_path / "models"
    outside_dir = tmp_path / "outside"
    models_dir.mkdir()
    outside_dir.mkdir()

    bad_name = LlamaCppAssetDownloadRequest(url="https://example.com/model.gguf", filename="bad,name.gguf")
    with pytest.raises(ServerError, match="delimiter"):
        llamacpp_acquisition_service.resolve_download_destination(bad_name, _saved_config(models_dir))

    outside = LlamaCppAssetDownloadRequest(
        url="https://example.com/model.gguf",
        destination_dir=str(outside_dir),
        filename="model.gguf",
    )
    with pytest.raises(ServerError, match="allowed"):
        llamacpp_acquisition_service.resolve_download_destination(outside, _saved_config(models_dir))


@pytest.mark.unit
def test_partial_path_and_completed_download_validation(tmp_path: Path) -> None:
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError
    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service

    final_path = tmp_path / "models" / "model.gguf"
    final_path.parent.mkdir()
    final_path.write_bytes(b"model-bytes")
    digest = hashlib.sha256(b"model-bytes").hexdigest()

    partial = llamacpp_acquisition_service.partial_download_path(final_path, "job-123")
    assert partial.parent == final_path.parent
    assert partial.name.endswith(".job-123.partial")

    warnings = llamacpp_acquisition_service.validate_completed_download(final_path, digest, len(b"model-bytes"))
    assert warnings == []

    with pytest.raises(ServerError, match="checksum"):
        llamacpp_acquisition_service.validate_completed_download(final_path, "0" * 64, len(b"model-bytes"))


@pytest.mark.unit
def test_register_completed_download_delegates_to_inventory_registration(monkeypatch, tmp_path: Path) -> None:
    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service

    registered: list[Path] = []
    model_path = tmp_path / "models" / "model.gguf"
    model_path.parent.mkdir()
    model_path.write_text("model")

    def fake_register_asset_path(path: Path) -> dict[str, object]:
        registered.append(path)
        return {
            "asset_id": "gguf:registered",
            "kind": "gguf",
            "identity_basis": "resolved_path",
            "path": str(path),
            "resolved_path": str(path),
            "display_name": "model",
            "source": "registered_path",
            "metadata": {},
            "capabilities": ["unknown"],
            "mmproj_asset_ids": [],
            "base_model_asset_ids": [],
            "warnings": [],
        }

    monkeypatch.setattr(
        llamacpp_acquisition_service.llamacpp_inventory_service,
        "register_asset_path",
        fake_register_asset_path,
    )

    asset = llamacpp_acquisition_service.register_completed_download(model_path)

    assert asset.asset_id == "gguf:registered"
    assert registered == [model_path]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", ["connect", "status", "cancel-open", "cancel-status", "exit", "redirect-exit", "success"]
)
async def test_download_closes_each_acquired_resource(monkeypatch, tmp_path, mode):
    import asyncio
    from contextlib import asynccontextmanager

    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service as service

    events = []

    class Response:
        status_code = 302 if mode == "redirect-exit" else 200
        headers = {"location": "/other.gguf", "content-length": "4"}

        def raise_for_status(self):
            if mode == "status":
                raise httpx.HTTPStatusError(
                    "status", request=httpx.Request("GET", "https://example.com"), response=self
                )
            if mode == "cancel-status":
                raise asyncio.CancelledError

        async def aiter_bytes(self):
            assert events == ["client", "enter"]  # nosec B101 - pytest assertion
            yield b"GGUF"

    class Client:
        @asynccontextmanager
        async def stream(self, method, url):
            events.append("enter")
            if mode == "connect":
                raise httpx.ConnectError("connect")
            if mode == "cancel-open":
                raise asyncio.CancelledError
            try:
                yield Response()
            finally:
                events.append("exit")
                if mode in {"exit", "redirect-exit"}:
                    raise OSError("exit")

        async def aclose(self):
            events.append("close")

    def make_client(**kwargs):
        events.append("client")
        return Client()

    monkeypatch.setattr(service.http_client, "create_async_client", make_client)
    monkeypatch.setattr(service, "_read_saved_config", lambda: {})
    monkeypatch.setattr(service, "_validate_source_url", lambda url, config, warnings: url)
    final = tmp_path / "model.gguf"
    validated = service.LlamaCppValidatedDownload("https://example.com/model.gguf", "model", final)
    partial = tmp_path / "test.partial"
    if mode == "success":
        assert await service.download_to_partial(validated, partial) == 4  # nosec B101 - pytest assertion
        assert partial.read_bytes() == b"GGUF"  # nosec B101 - pytest assertion
    else:
        error = asyncio.CancelledError if mode.startswith("cancel") else service.LlamaCppDownloadError
        with pytest.raises(error):
            await service.download_to_partial(validated, partial)
    assert events == (  # nosec B101 - pytest assertion
        ["client", "enter", "close"] if mode in {"connect", "cancel-open"} else ["client", "enter", "exit", "close"]
    )


@pytest.mark.parametrize("links", [True, False])
@pytest.mark.parametrize("overwrite", [False, True])
def test_competing_publishers_preserve_the_winner(monkeypatch, tmp_path, overwrite, links):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service as service
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError

    if not links:

        def unsupported(*args, **kwargs):
            import errno

            raise OSError(errno.EOPNOTSUPP, "fixture volume lacks hard links")

        monkeypatch.setattr(service.os, "link", unsupported)
    final = tmp_path / "model.gguf"
    unrelated = tmp_path / "unrelated.partial"
    unrelated.write_bytes(b"another job")
    barrier = threading.Barrier(2, timeout=5)
    old_exists = Path.exists

    # Make both dev publishers observe the absent destination before either renames.
    def synchronized_exists(path):
        exists = old_exists(path)
        if path == final:
            barrier.wait()
        return exists

    monkeypatch.setattr(Path, "exists", synchronized_exists)
    start = threading.Barrier(2, timeout=5)

    def publish(payload):
        source = tmp_path / f"{payload[-1]}.partial"
        source.write_bytes(payload)
        start.wait()
        try:
            service.promote_partial_download(source, final, overwrite=overwrite)
        except ServerError as exc:
            return "conflict", payload, str(exc)
        return "published", payload, ""

    with ThreadPoolExecutor(max_workers=2) as workers:
        outcomes = list(workers.map(publish, (b"GGUF-one", b"GGUF-two")))
    winners = [payload for status, payload, _ in outcomes if status == "published"]
    assert len(winners) == (2 if overwrite else 1)  # nosec B101 - pytest assertion
    assert final.read_bytes() in winners  # nosec B101 - pytest assertion
    assert unrelated.read_bytes() == b"another job"  # nosec B101 - pytest assertion
    if not overwrite:
        assert "already exists" in next(message for status, _, message in outcomes if status == "conflict").lower()  # nosec B101 - pytest assertion


@pytest.mark.parametrize(("platform", "denials", "published"), [("win32", 2, True), ("win32", 9, False), ("linux", 1, False)])
def test_only_windows_retries_a_denied_replace(monkeypatch, tmp_path, platform, denials, published):
    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service as service

    source, final = tmp_path / "new.partial", tmp_path / "model.gguf"
    source.write_bytes(b"new")
    final.write_bytes(b"old")
    replace, attempts = Path.replace, []

    def denied_at_first(self, target):
        attempts.append(target)
        if len(attempts) <= denials:
            raise PermissionError(5, "Access is denied")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", denied_at_first)
    monkeypatch.setattr(service.sys, "platform", platform)
    monkeypatch.setattr(service.time, "sleep", lambda delay: None)
    if published:
        service.promote_partial_download(source, final, overwrite=True)
    else:
        with pytest.raises(PermissionError):
            service.promote_partial_download(source, final, overwrite=True)
    assert final.read_bytes() == (b"new" if published else b"old")  # nosec B101 - pytest assertion
    assert len(attempts) == {"win32": min(denials + 1, 5), "linux": 1}[platform]  # nosec B101 - pytest assertion


def test_missing_native_no_replace_preserves_existing_target(monkeypatch, tmp_path):
    import errno

    from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service as service

    # Some POSIX mounts reject the exclusive-rename flag even when libc has it.
    if service.os.name == "nt":
        pytest.skip("Windows uses os.rename for no-replace")

    class NoRename:
        def renamex_np(self, *args):
            service.ctypes.set_errno(errno.ENOTSUP)
            return -1

        renameat2 = renamex_np

    monkeypatch.setattr(service.ctypes, "CDLL", lambda *a, **kw: NoRename())
    monkeypatch.setattr(service, "link_if_supported", lambda *args: False)
    stage = tmp_path / "one.partial"
    final = tmp_path / "model.gguf"
    stage.write_bytes(b"GGUF-new")
    final.write_bytes(b"GGUF-original")
    with pytest.raises(service.PublicationUnsupported) as exc:
        service.promote_partial_download(stage, final)
    assert exc.value.failure_code == "atomic_publication_unavailable"  # nosec B101 - pytest assertion
    assert final.read_bytes() == b"GGUF-original" and stage.read_bytes() == b"GGUF-new"  # nosec B101 - pytest assertion
