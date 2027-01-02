"""One monotonic deadline covers each remote image generation operation."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Image_Generation.adapters import image_format_utils
from tldw_Server_API.app.core.Image_Generation.adapters import modelstudio_image_adapter as modelstudio
from tldw_Server_API.app.core.Image_Generation.adapters import novita_image_adapter as novita
from tldw_Server_API.app.core.Image_Generation.adapters.base import ImageGenRequest, ImageGenResult
from tldw_Server_API.app.core.Image_Generation.exceptions import ImageGenerationError

SUBMITTED = {"task_id": "job"}
PENDING = {"status": "pending", "message": "in queue"}
READY = {"output": {"task_status": "succeeded", "images": [{"image": {"url": "https://cdn.aliyuncs.com/a.png"}}]}}
SYNC_UNSUPPORTED = httpx.Response(
    403,
    json={"code": "AccessDenied", "message": "Current user api does not support synchronous calls."},
)
PNG = b"\x89PNG\r\n\x1a\nabc"


class _Provider:
    """Drive synchronous I/O, including sleep, with a per-adapter clock."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, module: Any) -> None:
        self.now = 100.0
        self.calls: list[tuple[str, float, float | None]] = []
        self.sleeps: list[float] = []
        self.responses: list[tuple[float, Any]] = []
        config = SimpleNamespace(
            novita_image_api_key="fixture",
            novita_image_base_url="https://example.org",
            novita_image_timeout_seconds=10,
            novita_image_poll_interval_seconds=2,
            modelstudio_image_api_key="fixture",
            modelstudio_image_base_url="https://example.org",
            modelstudio_image_timeout_seconds=10,
            modelstudio_image_poll_interval_seconds=2,
            modelstudio_image_mode="async",
            inline_max_bytes=1000,
        )
        monkeypatch.setattr(module, "get_image_generation_config", lambda: config)
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: self.now, sleep=self.sleep))
        monkeypatch.setattr(module, "fetch_json", self.fetch)
        monkeypatch.setattr(module, "fetch_image_bytes", self.fetch)
        if module is modelstudio:
            monkeypatch.setattr(http_client, "fetch", self.fetch_http)
        monkeypatch.setattr(modelstudio, "evaluate_url_policy", lambda *_a, **_kw: SimpleNamespace(allowed=True))
        self.adapter = novita.NovitaImageAdapter() if module is novita else modelstudio.ModelStudioImageAdapter()

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def fetch_http(
        self, url: str, *, method: str = "POST", timeout: float, deadline: float | None = None, **kwargs: Any
    ) -> httpx.Response:
        result = self.fetch(url, method=method, timeout=timeout, deadline=deadline, **kwargs)
        if isinstance(result, httpx.Response):
            return result
        return httpx.Response(200, json=result)

    def fetch(
        self, url: str, *, method: str = "download", timeout: float, deadline: float | None = None, **kwargs: Any
    ) -> Any:
        if method != "download":
            assert kwargs["max_response_bytes"] >= 4 * ((1000 + 2) // 3)  # nosec B101
        self.calls.append((method, timeout, deadline))
        if not self.responses:
            pytest.fail(f"Unexpected {method} at {self.now}")
        elapsed, result = self.responses.pop(0)
        self.now += elapsed
        if isinstance(result, BaseException):
            raise result
        return result

    def generate(self, *responses: tuple[float, Any], mode: str = "async") -> ImageGenResult:
        self.responses = list(responses)
        return self.adapter.generate(
            ImageGenRequest(
                backend=self.adapter.name,
                prompt="test",
                negative_prompt=None,
                width=None,
                height=None,
                steps=None,
                cfg_scale=None,
                seed=None,
                sampler=None,
                model="fixture",
                format="png",
                extra_params={"mode": mode},
            )
        )


@pytest.fixture(params=(novita, modelstudio), ids=("novita", "modelstudio"))
def provider(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> _Provider:
    return _Provider(monkeypatch, request.param)


def test_late_poll_and_short_sleep_use_remaining_time(provider: _Provider) -> None:
    with pytest.raises(ImageGenerationError, match="timed out"):
        provider.generate((6, SUBMITTED), (1, PENDING), (0.75, PENDING))
    assert provider.calls == [("POST", 10, 110), ("GET", 4, 110), ("GET", 1, 110)]  # nosec B101
    assert provider.sleeps == [2, 0.25]  # nosec B101


def test_result_download_uses_remaining_time(provider: _Provider) -> None:
    result = provider.generate((2, SUBMITTED), (7.75, READY), (0.125, (PNG, "image/png")))
    assert result.content == PNG  # nosec B101
    assert provider.calls == [("POST", 10, 110), ("GET", 8, 110), ("download", 0.25, 110)]  # nosec B101


@pytest.mark.parametrize(
    "responses",
    [
        [(10, SUBMITTED)],
        [(1, SUBMITTED), (9, READY)],
        [(1, SUBMITTED), (8, READY), (1.5, (PNG, "image/png"))],
        [(1, SUBMITTED), (8, READY), (1, ImageGenerationError("transport failure"))],
    ],
    ids=("submit", "poll", "download", "download-error"),
)
def test_expiry_rejects_late_results(provider: _Provider, responses: list[tuple[float, Any]]) -> None:
    with pytest.raises(ImageGenerationError, match="timed out"):
        provider.generate(*responses)
    assert len(provider.calls) == len(responses)  # nosec B101
    assert not provider.sleeps  # nosec B101


def test_remote_cancellation_is_terminal(provider: _Provider) -> None:
    with pytest.raises(ImageGenerationError, match="task failed: cancelled"):
        provider.generate((1, SUBMITTED), (1, {"status": "cancelled"}))
    assert not provider.sleeps  # nosec B101


def test_modelstudio_auto_shares_budget_with_async_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _Provider(monkeypatch, modelstudio)
    result = provider.generate((6, SYNC_UNSUPPORTED), (1, SUBMITTED), (1, READY), (1, (PNG, "image/png")), mode="auto")
    assert result.content == PNG  # nosec B101
    assert provider.calls == [("POST", 10, 110), ("POST", 4, 110), ("GET", 3, 110), ("download", 2, 110)]  # nosec B101


def test_modelstudio_auto_does_not_restart_after_sync_download_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _Provider(monkeypatch, modelstudio)
    with pytest.raises(ImageGenerationError, match="timed out"):
        provider.generate((9, READY), (1, (PNG, "image/png")), mode="auto")
    assert provider.calls == [("POST", 10, 110), ("download", 1, 110)]  # nosec B101


def test_modelstudio_auto_propagates_caller_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _Provider(monkeypatch, modelstudio)
    with pytest.raises(asyncio.CancelledError):
        provider.generate((10, asyncio.CancelledError()), mode="auto")


def test_download_passes_deadline_and_output_limit_to_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    options = {}

    def transport(**kwargs: Any) -> Any:
        options.update(kwargs)
        return SimpleNamespace(status_code=200, content=PNG, headers={"content-type": "image/png; charset=binary"})

    monkeypatch.setattr(image_format_utils, "fetch", transport)
    monkeypatch.setattr(image_format_utils, "create_client", lambda **kw: pytest.fail("unbounded client"))
    actual = image_format_utils.fetch_image_bytes("https://example.org/a.png", timeout=1, deadline=110, max_bytes=123)
    assert actual == (PNG, "image/png")  # nosec B101
    assert options["deadline"] == 110 and options["max_response_bytes"] == 123  # nosec B101


def test_deadline_download_rejects_bad_http_status(monkeypatch: pytest.MonkeyPatch) -> None:
    """The HTTP transport returns non-success responses once retries run out."""
    failed = SimpleNamespace(status_code=503, content=b"", headers={})
    monkeypatch.setattr(image_format_utils, "fetch", lambda **kw: failed)
    with pytest.raises(ImageGenerationError, match="image fetch failed with status 503"):
        image_format_utils.fetch_image_bytes("https://example.org/a.png", timeout=1, deadline=110, max_bytes=123)


def test_inline_result_must_be_ready_before_deadline(provider: _Provider, monkeypatch: pytest.MonkeyPatch) -> None:
    def slow_decode(*args: Any, **kwargs: Any) -> bytes:
        provider.now += 1
        return PNG

    module = novita if provider.adapter.name == "novita" else modelstudio
    monkeypatch.setattr(module, "decode_base64_image", slow_decode)
    with pytest.raises(ImageGenerationError, match="timed out"):
        provider.generate((1, SUBMITTED), (8.5, {"status": "success", "b64_json": "fixture"}))


def test_auto_mode_async_timeout_keeps_timeout_message(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = _Provider(monkeypatch, modelstudio)
    with pytest.raises(ImageGenerationError, match="timed out"):
        provider.generate((8, SYNC_UNSUPPORTED), (1, SUBMITTED), (1, PENDING), mode="auto")
    assert not provider.sleeps  # nosec B101
