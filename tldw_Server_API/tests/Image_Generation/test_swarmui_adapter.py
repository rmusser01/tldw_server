import pytest

import tldw_Server_API.app.core.Image_Generation.adapters.swarmui_adapter as swarmui_module
from tldw_Server_API.app.core.Image_Generation.adapters.base import ImageGenRequest
from tldw_Server_API.app.core.Image_Generation.config import ImageGenerationConfig
from tldw_Server_API.app.core.Image_Generation.exceptions import ImageGenerationError

PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4nGMAAQAABQABDQottAAAAABJRU5ErkJggg=="


def _make_config(**overrides) -> ImageGenerationConfig:
    base = dict(
        default_backend="stable_diffusion_cpp",
        enabled_backends=["stable_diffusion_cpp"],
        max_width=1024,
        max_height=1024,
        max_pixels=1024 * 1024,
        max_steps=50,
        max_prompt_length=1000,
        inline_max_bytes=4000000,
        sd_cpp_diffusion_model_path=None,
        sd_cpp_llm_path=None,
        sd_cpp_binary_path=None,
        sd_cpp_model_path=None,
        sd_cpp_vae_path=None,
        sd_cpp_lora_paths=[],
        sd_cpp_allowed_extra_params=[],
        sd_cpp_default_steps=25,
        sd_cpp_default_cfg_scale=7.5,
        sd_cpp_default_sampler="euler_a",
        sd_cpp_device="auto",
        sd_cpp_timeout_seconds=120,
        swarmui_base_url="http://localhost:7801",
        swarmui_default_model=None,
        swarmui_swarm_token=None,
        swarmui_allowed_extra_params=[],
        swarmui_timeout_seconds=120,
        openrouter_image_base_url=None,
        openrouter_image_api_key=None,
        openrouter_image_default_model=None,
        openrouter_image_allowed_extra_params=[],
        openrouter_image_timeout_seconds=120,
        novita_image_base_url=None,
        novita_image_api_key=None,
        novita_image_default_model=None,
        novita_image_allowed_extra_params=[],
        novita_image_timeout_seconds=180,
        novita_image_poll_interval_seconds=2,
        together_image_base_url=None,
        together_image_api_key=None,
        together_image_default_model=None,
        together_image_allowed_extra_params=[],
        together_image_timeout_seconds=120,
        modelstudio_image_base_url=None,
        modelstudio_image_api_key=None,
        modelstudio_image_default_model=None,
        modelstudio_image_region="sg",
        modelstudio_image_mode="auto",
        modelstudio_image_poll_interval_seconds=2,
        modelstudio_image_timeout_seconds=180,
        modelstudio_image_allowed_extra_params=[],
    )
    base.update(overrides)
    return ImageGenerationConfig(**base)


def _make_request(**overrides) -> ImageGenRequest:
    base = dict(
        backend="swarmui",
        prompt="hello",
        negative_prompt="nope",
        width=512,
        height=512,
        steps=20,
        cfg_scale=7.5,
        seed=123,
        sampler="euler",
        model=None,
        format="png",
        extra_params={},
        request_id=None,
    )
    base.update(overrides)
    return ImageGenRequest(**base)


def test_swarmui_generate_data_url(monkeypatch):
    cfg = _make_config()
    monkeypatch.setattr(swarmui_module, "get_image_generation_config", lambda: cfg)

    calls = []

    def fake_fetch_json(method, url, json, **kwargs):
        calls.append((url, json))
        if url.endswith("/API/GetNewSession"):
            return {"session_id": "sess"}
        if url.endswith("/API/GenerateText2Image"):
            assert json["prompt"] == "hello"
            assert json["negativeprompt"] == "nope"
            return {"images": [f"data:image/png;base64,{PNG_B64}"]}
        raise AssertionError("unexpected URL")

    monkeypatch.setattr(swarmui_module, "fetch_json", fake_fetch_json)

    adapter = swarmui_module.SwarmUIAdapter()
    result = adapter.generate(_make_request())
    assert result.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert result.content_type == "image/png"
    assert result.bytes_len == len(result.content)
    assert len(calls) == 2


def test_swarmui_rejects_off_origin_image_url_with_token(result_download):
    run, seen, _ = result_download
    with pytest.raises(ImageGenerationError, match="off-origin"):
        run("https://other.example.org/out.png")
    assert seen == []


def test_swarmui_invalid_session_refresh(monkeypatch):
    cfg = _make_config()
    monkeypatch.setattr(swarmui_module, "get_image_generation_config", lambda: cfg)

    session_calls = []
    generate_calls = []

    def fake_fetch_json(method, url, json, **kwargs):
        if url.endswith("/API/GetNewSession"):
            session_calls.append(url)
            return {"session_id": f"sess-{len(session_calls)}"}
        if url.endswith("/API/GenerateText2Image"):
            generate_calls.append(json)
            if len(generate_calls) == 1:
                return {"error_id": "invalid_session_id"}
            return {"images": ["View/local/raw/test.png"]}
        raise AssertionError("unexpected URL")

    def fake_fetch_image_bytes(url, **kwargs):
        assert url.endswith("/View/local/raw/test.png")
        return b"\x89PNG\r\n\x1a\nabc", "image/png"

    monkeypatch.setattr(swarmui_module, "fetch_json", fake_fetch_json)
    monkeypatch.setattr(swarmui_module, "fetch_shared_image_bytes", fake_fetch_image_bytes)

    adapter = swarmui_module.SwarmUIAdapter()
    result = adapter.generate(_make_request())
    assert result.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert result.content_type == "image/png"
    assert len(session_calls) == 2
    assert len(generate_calls) == 2


def test_swarmui_converts_to_jpg(monkeypatch):
    cfg = _make_config()
    monkeypatch.setattr(swarmui_module, "get_image_generation_config", lambda: cfg)

    data_url = f"data:image/png;base64,{PNG_B64}"

    def fake_fetch_json(method, url, json, **kwargs):
        if url.endswith("/API/GetNewSession"):
            return {"session_id": "sess"}
        if url.endswith("/API/GenerateText2Image"):
            return {"images": [data_url]}
        raise AssertionError("unexpected URL")

    monkeypatch.setattr(swarmui_module, "fetch_json", fake_fetch_json)

    adapter = swarmui_module.SwarmUIAdapter()
    result = adapter.generate(_make_request(format="jpg"))
    assert result.content_type == "image/jpeg"
    assert result.content[:2] == b"\xff\xd8"


@pytest.fixture
def result_download(monkeypatch):
    """Run the adapter against a synthetic provider and record the wire-level image requests."""
    import base64

    import httpx

    from tldw_Server_API.app.core.Image_Generation import config as image_config
    from tldw_Server_API.app.core.Image_Generation.adapters import image_format_utils

    seen = []
    checked = []
    monkeypatch.setattr(image_config, "_config_cache", None)

    def run(image, *, token="fixture", origins="[]", redirects=(), denied=None):
        monkeypatch.setattr(image_config, "_config_cache", None)
        section = {
            "swarmui_base_url": "https://render.example.org/sub",
            "swarmui_result_origins": origins,
        }
        if token is not None:
            section["swarmui_swarm_token"] = token
        monkeypatch.setattr(image_config, "get_config_section", lambda *args, **kwargs: section)

        def generate(*, url, **kwargs):
            if url.endswith("/API/GetNewSession"):
                return {"session_id": "session"}
            assert url.endswith("/API/GenerateText2Image")
            return {"images": [image]}

        def check(url):
            checked.append(url)
            if url == denied:
                raise ImageGenerationError("blocked by egress policy")

        def handle(request):
            seen.append((str(request.url), request.headers.get("cookie")))
            if len(seen) <= len(redirects):
                return httpx.Response(
                    302,
                    headers={
                        "location": redirects[len(seen) - 1],
                        "set-cookie": "ambient=fixture; Domain=example.org; Path=/",
                    },
                )
            return httpx.Response(200, content=base64.b64decode(PNG_B64), headers={"content-type": "image/png"})

        monkeypatch.setattr(swarmui_module, "fetch_json", generate)
        monkeypatch.setattr(image_format_utils, "_validate_egress_or_raise", check)
        monkeypatch.setattr(
            image_format_utils, "create_client", lambda **kwargs: httpx.Client(transport=httpx.MockTransport(handle))
        )
        result = swarmui_module.SwarmUIAdapter().generate(_make_request())
        assert result.content == base64.b64decode(PNG_B64)

    return run, seen, checked


@pytest.mark.parametrize(
    ("image", "expected_url"),
    [
        ("View/my image.png", "https://render.example.org/sub/View/my%20image.png"),
        ("https://RENDER.example.org:443/file.png", "https://render.example.org/file.png"),
    ],
)
def test_swarmui_provider_receives_cookie(result_download, image, expected_url):
    run, seen, _ = result_download
    run(image)
    assert seen == [(expected_url, "swarm_token=fixture")]


@pytest.mark.parametrize("token", ["fixture", ""])
@pytest.mark.parametrize("prefix", ["https:", ""])
def test_swarmui_configured_cdn_is_anonymous(result_download, token, prefix):
    run, seen, checked = result_download
    run(f"{prefix}//cdn.example.org/image.png?q=public", token=token, origins='["https://cdn.example.org:443"]')
    assert seen == [("https://cdn.example.org/image.png?q=public", None)]
    assert checked == [seen[0][0]]


def test_swarmui_checks_each_redirect_and_scopes_explicit_and_ambient_cookies(result_download):
    run, seen, checked = result_download
    provider = "https://render.example.org/sub/result"
    cdn = "https://cdn.example.org/image.png"
    run(provider, origins="https://cdn.example.org", redirects=["/next", cdn])
    assert seen[0] == (provider, "swarm_token=fixture")
    assert "swarm_token=fixture" in seen[1][1]
    assert "ambient=fixture" in seen[1][1]
    assert seen[2] == (cdn, None)
    assert checked == [provider, "https://render.example.org/next", cdn]


@pytest.mark.parametrize(
    ("start", "redirects", "expected_cookies"),
    [
        (
            "https://cdn.example.org/image.png",
            ["https://render.example.org/sub/secret.png"],
            [None, None],
        ),
        (
            "https://render.example.org/sub/start.png",
            ["https://cdn.example.org/hop", "https://render.example.org/sub/secret.png"],
            ["swarm_token=fixture", None, None],
        ),
    ],
)
def test_swarmui_bounce_back_redirects_never_reattach_credentials(result_download, start, redirects, expected_cookies):
    run, seen, _ = result_download
    run(start, origins="https://cdn.example.org", redirects=redirects)
    assert [cookie for _, cookie in seen] == expected_cookies


@pytest.mark.parametrize(
    "redirect",
    [
        "https://other.example.org/image.png",
        "https://render.example.org:8443/image.png",
        "http://render.example.org/image.png",
        "https://cdn.example.org:8443/image.png",
    ],
)
def test_swarmui_disallows_unconfigured_redirects(result_download, redirect):
    run, seen, _ = result_download
    with pytest.raises(ImageGenerationError, match="off-origin"):
        run("file.png", origins="https://cdn.example.org", redirects=[redirect])
    assert seen == [("https://render.example.org/sub/file.png", "swarm_token=fixture")]


def test_swarmui_cdn_configuration_does_not_override_egress(result_download):
    run, seen, checked = result_download
    cdn = "https://cdn.example.org/image.png"
    with pytest.raises(ImageGenerationError, match="blocked by egress"):
        run("file.png", origins="https://cdn.example.org", redirects=[cdn], denied=cdn)
    assert checked == ["https://render.example.org/sub/file.png", cdn]
    assert len(seen) == 1


def test_swarmui_token_free_provider_stays_anonymous(result_download):
    run, seen, _ = result_download
    run("file.png", token=None)
    assert seen == [("https://render.example.org/sub/file.png", None)]


@pytest.mark.parametrize(
    "origin", ["https://cdn.example.org/path", "https://cdn.example.org:bad", "http://cdn.example.org"]
)
def test_swarmui_cdn_setting_requires_a_complete_https_origin(result_download, origin):
    run, seen, _ = result_download
    with pytest.raises(ImageGenerationError, match="off-origin"):
        run("https://cdn.example.org/image.png", origins=origin)
    assert seen == []


@pytest.mark.parametrize("image", ["https://[invalid/image.png", "https://render.example.org:bad/file.png"])
def test_invalid_swarmui_image_reference_is_a_generation_error(result_download, image):
    run, seen, _ = result_download
    with pytest.raises(ImageGenerationError):
        run(image)
    assert seen == []


def test_configured_alternate_port_is_anonymous_even_on_provider_host(result_download):
    run, seen, _ = result_download
    target = "https://render.example.org:8443/image.png"
    run("file.png", origins='["https://render.example.org:8443"]', redirects=[target])
    assert seen[-1] == (target, None)


def test_configured_origin_must_use_https(result_download):
    run, seen, _ = result_download
    with pytest.raises(ImageGenerationError, match="off-origin"):
        run("http://cdn.example.org/image.png", origins="http://cdn.example.org")
    assert seen == []
