"""Compare OCR transport advertised over HTTP with the adapter's synchronous request."""

import base64
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import ocr
from tldw_Server_API.app.core import http_client
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import registry

_PAGE = b"\x89PNG\r\n\x1a\n\x00\xfe"
_PROMPT = "Read the page"


@pytest.fixture
def discovery(monkeypatch):
    app = FastAPI()
    app.include_router(ocr.router, prefix="/api/v1")
    app.dependency_overrides[ocr.get_request_user] = lambda: "operator"
    app.dependency_overrides[ocr.check_rate_limit] = lambda: None
    monkeypatch.setattr(
        http_client, "create_client",
        lambda **kwargs: httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200)), **kwargs),
    )
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize(("backend", "flag_prefix", "flag", "host", "inline"), [
    ("dots", "DOTS_VLLM", None, "ocr.example", True),
    ("dots", "DOTS_VLLM", "off", "localhost", False),
    ("hunyuan", "HUNYUAN_VLLM", "invalid", "ocr.example", True),
    ("nemotron_parse", "NEMOTRON_VLLM", "no", "localhost", False),
    ("points", "POINTS_SGLANG", None, "localhost", False),
    ("dolphin", "DOLPHIN", "false", "ocr.example", True),
    ("dolphin", "DOLPHIN", "false", "[::1]", False),
])
def test_discovery_matches_registered_backend_request(monkeypatch, discovery, backend, flag_prefix, flag, host, inline):
    url = f"http://{host}/v1/chat/completions"
    monkeypatch.setenv(f"{flag_prefix}_URL", url)
    monkeypatch.setenv(f"{flag_prefix}_TIMEOUT", "17")
    if flag is None:
        monkeypatch.delenv(f"{flag_prefix}_USE_DATA_URL", raising=False)
    else:
        monkeypatch.setenv(f"{flag_prefix}_USE_DATA_URL", flag)
    monkeypatch.setenv("DOLPHIN_REMOTE_MODE", "openai")
    monkeypatch.setenv("DOLPHIN_DISABLE_JSON", "true")
    monkeypatch.setenv("NEMOTRON_RESIZE_MODE", "none")
    prefix = {"nemotron_parse": "NEMOTRON", "dots": "DOTS_OCR"}.get(backend, backend.upper())
    monkeypatch.setenv(f"{prefix}_PROMPT", _PROMPT)
    generation_prefix = "DOTS_VLLM" if backend == "dots" else prefix
    monkeypatch.setenv(f"{generation_prefix}_MAX_NEW_TOKENS", "27")
    model_prefix = "DOLPHIN_REMOTE" if backend == "dolphin" else flag_prefix
    monkeypatch.setenv(f"{model_prefix}_MODEL", "test-model")
    monkeypatch.setenv("NEMOTRON_SKIP_SPECIAL_TOKENS", "false")

    def fetch(*, method, url, json, timeout):
        assert method == "POST" and timeout == 17
        assert url == f"http://{host}/v1/chat/completions"
        assert json["model"] == "test-model"
        assert json["max_new_tokens"] == 27
        if backend in ("hunyuan", "dolphin"):
            assert json["max_tokens"] == 27
        if backend == "nemotron_parse":
            assert json["skip_special_tokens"] is False
        prompt, image = json["messages"][0]["content"]
        assert prompt == {"type": "text", "text": _PROMPT}
        image_url = image["image_url"]["url"]
        if inline:
            assert image_url == "data:image/png;base64," + base64.b64encode(_PAGE).decode()
        else:
            assert Path(image_url).read_bytes() == _PAGE
        return {"choices": [{"message": {"content": "page text"}}]}

    monkeypatch.setattr(http_client, "fetch_json", fetch)
    response = discovery.get("/api/v1/ocr/backends")
    assert response.status_code == 200
    adapter = registry.get_backend(backend)
    flag_key = "vllm_use_data_url" if backend == "dots" else "use_data_url"
    assert adapter.describe()[flag_key] == str(inline).lower()
    assert response.json()[backend]["use_data_url"] is inline
    assert adapter.ocr_image(_PAGE) == "page text"


@pytest.mark.parametrize("remote_mode", ["dolphin_vllm", "dolphin_trt"])
def test_native_dolphin_sends_raw_base64(monkeypatch, discovery, remote_mode):
    monkeypatch.setenv("DOLPHIN_URL", "http://localhost:8080")
    monkeypatch.setenv("DOLPHIN_REMOTE_MODE", remote_mode)
    monkeypatch.setenv("DOLPHIN_USE_DATA_URL", "false")
    monkeypatch.setenv("DOLPHIN_DISABLE_JSON", "true")
    monkeypatch.setenv("DOLPHIN_PROMPT", _PROMPT)

    def fetch(*, url, json, **kwargs):
        assert url == "http://localhost:8080/generate"
        assert base64.b64decode(json["image_base64"], validate=True) == _PAGE
        if remote_mode == "dolphin_vllm":
            assert json["encoder_prompt"] == _PROMPT and json["decoder_prompt"] == "<Answer/>"
        else:
            assert json["prompt"] == _PROMPT
        return {"text": ["page text"]}

    monkeypatch.setattr(http_client, "fetch_json", fetch)
    info = discovery.get("/api/v1/ocr/backends").json()["dolphin"]
    assert info["remote_mode"] == remote_mode
    assert info["use_data_url"] is None
    assert registry.get_backend("dolphin").ocr_image(_PAGE) == "page text"


def test_discovery_without_an_active_http_transport(monkeypatch, discovery):
    monkeypatch.delenv("DOTS_VLLM_URL", raising=False)
    monkeypatch.setenv("DOLPHIN_MODE", "transformers")
    monkeypatch.setenv("DOLPHIN_URL", "http://localhost:8080")
    response = discovery.get("/api/v1/ocr/backends")
    assert response.status_code == 200
    assert response.json()["dots"]["use_data_url"] is None
    assert response.json()["dolphin"]["use_data_url"] is None


def test_sglang_leaves_the_caller_owned_path_intact(monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends.points_reader import _ocr_via_sglang

    path = tmp_path / "page.png"
    path.write_bytes(_PAGE)
    monkeypatch.delenv("POINTS_SGLANG_USE_DATA_URL", raising=False)

    def fetch(*, json, **kwargs):
        assert json["messages"][0]["content"][1]["image_url"]["url"] == str(path)
        assert path.read_bytes() == _PAGE
        return {"choices": [{"message": {"content": "page text"}}]}

    monkeypatch.setattr(http_client, "fetch_json", fetch)
    assert _ocr_via_sglang(str(path), _PROMPT) == "page text"
    assert path.read_bytes() == _PAGE
