"""The worker must connect only to approved addresses on each download hop."""

from pathlib import Path

import httpx
import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Local_LLM import llamacpp_acquisition_service as svc
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ServerError


@pytest.fixture
def download(monkeypatch, tmp_path):
    config = {"models_dir": str(tmp_path)}
    answers = {"models.example": "93.184.216.34", "cdn.example": "93.184.216.35"}
    calls = []

    def resolve(host, *args, **kwargs):
        return [(None, None, None, None, (answers[host], 0))]

    def respond(request):
        host = request.headers["host"]
        calls.append((host, request.url.host, request.extensions.get("sni_hostname")))
        if host == "models.example":
            return httpx.Response(302, headers={"location": "https://cdn.example/asset.gguf"})
        return httpx.Response(200, content=b"GGUF")

    monkeypatch.setenv("EGRESS_ALLOWLIST", "models.example,cdn.example")
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "true")
    monkeypatch.setattr(svc.socket, "getaddrinfo", resolve)
    monkeypatch.setattr(svc, "_read_saved_config", lambda: config)
    monkeypatch.setattr(
        http_client, "create_async_client", lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(respond))
    )
    queued = svc.validate_download_request(
        svc.LlamaCppAssetDownloadRequest(url="https://models.example/asset.gguf", filename="asset.gguf")
    )
    return queued, config, answers, calls


@pytest.mark.parametrize("blocked,expected", [("models.example", []), ("cdn.example", ["models.example"])])
async def test_worker_honors_current_policy_before_each_hop(download, monkeypatch, tmp_path, blocked, expected):
    queued, _, _, calls = download
    monkeypatch.setenv("EGRESS_DENYLIST", blocked)
    partial = tmp_path / "asset.partial"
    with pytest.raises(ServerError, match="egress") as exc:
        await svc.download_to_partial(queued, partial)
    assert blocked not in str(exc.value)
    assert [call[0] for call in calls] == expected
    assert not partial.exists()


@pytest.mark.parametrize("local", [False, True])
async def test_download_pins_approved_addresses_and_retains_progress(download, monkeypatch, tmp_path, local):
    queued, config, answers, calls = download
    if local:
        config["allow_private_downloads"] = True
        monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "false")
        answers["cdn.example"] = "10.0.0.8"
    partial = tmp_path / "asset.partial"
    events = []
    assert await svc.download_to_partial(queued, partial, progress_callback=events.append) == 4
    assert calls == [(host, ip, host) for host, ip in answers.items()]
    assert partial.read_bytes() == b"GGUF"
    assert events[0]["bytes_downloaded"] == events[0]["total_bytes"] == 4


@pytest.mark.parametrize("mode", ["limit", "cancel"])
async def test_checked_download_stops_before_writing(download, tmp_path: Path, mode):
    queued, _, _, _ = download
    partial = tmp_path / "asset.partial"
    with pytest.raises(svc.LlamaCppDownloadCancelled if mode == "cancel" else ServerError):
        await svc.download_to_partial(queued, partial, cancel_check=lambda: mode == "cancel", max_bytes=3)
    assert not partial.read_bytes()


@pytest.mark.parametrize("allow_private,globally_block", [(False, False), (True, True)])
async def test_private_installation_requires_both_policies(
    download, monkeypatch, tmp_path, allow_private, globally_block
):
    queued, config, answers, calls = download
    config["allow_private_downloads"] = allow_private
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", str(globally_block))
    answers["cdn.example"] = "10.0.0.8"
    with pytest.raises(ServerError):
        await svc.download_to_partial(queued, tmp_path / "asset.partial")
    assert [call[0] for call in calls] == ["models.example"]


async def test_relative_redirect_preserves_pins_without_reading_the_body(download, monkeypatch, tmp_path):
    queued, _, answers, calls = download

    class UnreadableBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            pytest.fail("The redirect body must not be consumed")
            yield b""

    def respond(request):
        calls.append(request.url.host)
        answers["models.example"] = "93.184.216.36"
        return httpx.Response(302, headers={"location": "/current.gguf"}, stream=UnreadableBody())

    monkeypatch.setattr(
        http_client, "create_async_client", lambda **kw: httpx.AsyncClient(transport=httpx.MockTransport(respond))
    )
    with pytest.raises(ServerError, match="egress"):
        await svc.download_to_partial(queued, tmp_path / "asset.partial")
    assert calls == ["93.184.216.34"]
