"""End-to-end output contracts for generated rasters, with offline providers."""

import base64
import io
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from tldw_Server_API.app.core.File_Artifacts.adapters import image_adapter
from tldw_Server_API.app.core.File_Artifacts.file_artifacts_schemas import FileCreateOptions
from tldw_Server_API.app.core.File_Artifacts.file_artifacts_service import FileArtifactsService
from tldw_Server_API.app.core.Image_Generation import adapter_registry, config
from tldw_Server_API.app.core.Image_Generation.adapters import (
    image_format_utils as utils,
)
from tldw_Server_API.app.core.Image_Generation.adapters import (
    modelstudio_image_adapter as studio,
)
from tldw_Server_API.app.core.Image_Generation.adapters import (
    novita_image_adapter as novita,
)
from tldw_Server_API.app.core.Image_Generation.adapters import (
    openrouter_image_adapter as router,
)
from tldw_Server_API.app.core.Image_Generation.adapters import (
    stable_diffusion_cpp_adapter as local,
)
from tldw_Server_API.app.core.Image_Generation.adapters import (
    swarmui_adapter as swarm,
)
from tldw_Server_API.app.core.Image_Generation.adapters import (
    together_image_adapter as together,
)
from tldw_Server_API.app.core.Image_Generation.adapters.base import ImageGenRequest
from tldw_Server_API.app.core.Image_Generation.exceptions import ImageGenerationError

REMOTE = {
    router: router.OpenRouterImageAdapter,
    studio: studio.ModelStudioImageAdapter,
    together: together.TogetherImageAdapter,
    novita: novita.NovitaImageAdapter,
}
PROVIDERS = {**REMOTE, swarm: swarm.SwarmUIAdapter, local: local.StableDiffusionCppAdapter}


def raster(fmt: str) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (2, 2), "green").save(buf, format=fmt)
    return buf.getvalue()


def data_url(content: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(content).decode('ascii')}"


@pytest.fixture
def make_backend(monkeypatch):
    def make(module, content=b"", mime="", *, response=None, **options):
        section = dict(
            sd_cpp_binary_path=sys.executable,
            sd_cpp_model_path=__file__,
            swarmui_default_model="test",
            together_image_api_key="fixture",
            openrouter_image_api_key="fixture",
            modelstudio_image_api_key="fixture",
            novita_image_api_key="fixture",
            modelstudio_image_mode="sync",
            enabled_backends="together",
            **options,
        )
        monkeypatch.setattr(config, "get_config_section", lambda *_args, **_kwargs: section)
        cfg = config.get_image_generation_config(reload=True)
        monkeypatch.setattr(module, "get_image_generation_config", lambda: cfg)
        caps = []

        def fetch_json(**kwargs):
            caps.append(kwargs.get("max_response_bytes"))
            if kwargs["url"].endswith("/GetNewSession"):
                return {"session_id": "session"}
            if module is novita and kwargs["method"] == "POST":
                return {"task_id": "task"}
            if response is not None:
                return response
            return {"status": "success", "images": [data_url(content, mime)]}

        def run(cmd, **kwargs):
            Path(cmd[cmd.index("-o") + 1]).write_bytes(content)
            return SimpleNamespace(returncode=0)

        if module is local:
            monkeypatch.setattr(module.subprocess, "run", run)
        else:
            monkeypatch.setattr(module, "fetch_json", fetch_json)
        return PROVIDERS[module](), caps

    yield make
    config.reset_image_generation_config_cache()


def request_for(backend, fmt="png"):
    return ImageGenRequest(
        backend=backend.name,
        prompt="tree",
        negative_prompt=None,
        width=512,
        height=512,
        steps=20,
        cfg_scale=7.0,
        seed=None,
        sampler=None,
        model=None,
        format=fmt,
        extra_params={},
    )


@pytest.mark.parametrize("module", PROVIDERS)
@pytest.mark.parametrize(
    "actual,claimed,requested,expected",
    [
        ("JPEG", "image/png", "png", "PNG"),
        ("PNG", "application/octet-stream", "jpg", "JPEG"),
        ("PNG", "", "png", "PNG"),
    ],
)
def test_provider_raster_and_mime_match_request(make_backend, module, actual, claimed, requested, expected):
    backend, caps = make_backend(module, raster(actual), claimed, acquisition_max_bytes=4096)
    result = backend.generate(request_for(backend, requested))
    with Image.open(io.BytesIO(result.content)) as image:
        image.load()
        assert image.format == expected
    assert result.content_type == Image.MIME[expected]
    assert result.bytes_len == len(result.content)
    if module is not local:
        assert caps and set(caps) == {4096}


@pytest.mark.parametrize("module", PROVIDERS)
def test_cmyk_jpeg_is_converted_to_rgb_png(make_backend, module):
    """A supported JPEG can be encoded in a color space PNG cannot store."""
    source = io.BytesIO()
    Image.new("CMYK", (3, 2), (0, 255, 255, 0)).save(source, format="JPEG")
    backend, _ = make_backend(module, source.getvalue(), "image/png")
    result = backend.generate(request_for(backend, "png"))
    with Image.open(io.BytesIO(result.content)) as image:
        assert (result.content_type, image.format, image.mode) == ("image/png", "PNG", "RGB")
        assert image.getpixel((0, 0)) == (255, 0, 0)


@pytest.mark.parametrize("module", PROVIDERS)
def test_matching_signature_alone_cannot_publish_an_image(make_backend, module):
    backend, _ = make_backend(module, raster("PNG")[:45], "image/png")
    with pytest.raises(ImageGenerationError, match="invalid image content"):
        backend.generate(request_for(backend))


@pytest.mark.parametrize("module", REMOTE)
def test_provider_precedence_and_ignored_text(make_backend, module):
    backend, _ = make_backend(module)
    first, second = raster("PNG"), raster("JPEG")
    image = data_url(first)
    other = data_url(second)
    both = {"data": [other], "images": [image, other], "text": other}
    links = {"image_url": {"url": image}, "url": other}
    for payload in (both, links):
        assert backend._extract_image_content(payload)[0] == (second if module is together else first)
    choices = {"choices": [{"message": {"content": ["test", {"image_url": image}]}}]}
    for envelope, accepts in [(choices, module in {router, studio}), ({"results": [image]}, module is studio)]:
        if accepts:
            assert backend._extract_image_content(envelope)[0] == first
        else:
            with pytest.raises(ImageGenerationError, match="did not return image content"):
                backend._extract_image_content(envelope)


@pytest.mark.parametrize(
    "response",
    [
        {"data": [{"b64_json": "YWJj"}]},
        {"images": ["data:image/png;base64,"]},
        {"images": ["data:image/png;base64,***"]},
        {"message": {"content": "no image"}},
        {"images": [data_url(raster("PNG")[:45])]},
        {"images": [data_url(raster("PNG")[:-1])]},
        {"images": [data_url(raster("PNG")[:-4] + bytes(4))]},
    ],
)
@pytest.mark.asyncio
async def test_file_artifacts_does_not_publish_invalid_provider_output(make_backend, monkeypatch, response):
    backend, _ = make_backend(router, response=response)
    registry = SimpleNamespace(resolve_backend=lambda name: name, get_adapter=lambda name: backend)
    monkeypatch.setattr(image_adapter, "get_registry", lambda: registry)
    db = Mock()
    service = FileArtifactsService(db, user_id=1)
    write_export = AsyncMock()
    monkeypatch.setattr(service, "_write_export_file", write_export)
    with pytest.raises(image_adapter.FileArtifactsError) as error:
        await service.export_artifact_for_job(
            adapter=image_adapter.ImageAdapter(),
            structured={"backend": backend.name, "prompt": "tree"},
            export_format="png",
            file_id=1,
            options=FileCreateOptions(persist=True),
        )
    assert error.value.code == "image_generation_failed"
    write_export.assert_not_awaited()
    db.update_file_artifact_export.assert_not_called()


def test_response_traversal_limits_depth_and_width(make_backend):
    backend, _ = make_backend(router)
    nested = {}
    for _ in range(40):
        nested = {"message": nested}
    for payload in (nested, {"images": [None] * 5000}):
        with pytest.raises(ImageGenerationError, match="too complex"):
            backend._extract_image_content(payload)


@pytest.mark.parametrize("module", REMOTE)
def test_provider_owns_remote_url_and_byte_limit(make_backend, module, monkeypatch):
    url = "https://dashscope.aliyuncs.com/example.png"
    backend, _ = make_backend(module, acquisition_max_bytes=4096)
    expected = raster("PNG")
    fetch = Mock(return_value=(expected, "image/jpeg"))
    monkeypatch.setattr(module, "fetch_image_bytes", fetch)
    assert backend._extract_image_content({"images": [{"image_url": {"url": url}}]})[0] == expected
    assert fetch.call_args.args == (url,)
    assert fetch.call_args.kwargs["max_bytes"] == 4096


def test_webp_is_verified_and_swarmui_still_rejects_webp_output(make_backend):
    content = raster("WEBP")
    backend, _ = make_backend(together, content, "image/png")
    result = backend.generate(request_for(backend, "webp"))
    assert (result.content, result.content_type) == (content, "image/webp")
    backend, _ = make_backend(swarm, content)
    with pytest.raises(ImageGenerationError, match="unsupported output format"):
        backend.generate(request_for(backend, "webp"))


def test_reject_base64_before_decode_including_last_quartet(monkeypatch):
    monkeypatch.setattr(utils.base64, "b64decode", lambda *args, **kw: pytest.fail("oversize decode"))
    with pytest.raises(ImageGenerationError, match="too large"):
        utils.decode_base64_image("YWJj", max_bytes=2)


def test_bound_local_read(make_backend, monkeypatch):
    backend, _ = make_backend(local, raster("PNG"), acquisition_max_bytes=32)
    original = Path.open

    def bounded_open(path, *args, **kwargs):
        file = original(path, *args, **kwargs)
        if path.name == "image.png" and "r" in file.mode:
            read = file.read

            def bounded_read(size=-1):
                assert 0 < size <= 33
                return read(size)

            file.read = bounded_read
        return file

    monkeypatch.setattr(Path, "open", bounded_open)
    with pytest.raises(ImageGenerationError, match="too large"):
        backend.generate(request_for(backend))


def test_limit_pixels_and_converted_bytes(make_backend):
    backend, _ = make_backend(together, raster("PNG"), max_pixels=3)
    with pytest.raises(ImageGenerationError, match="pixel"):
        backend.generate(request_for(backend))
    backend, _ = make_backend(together, raster("PNG"), acquisition_max_bytes=256)
    with pytest.raises(ImageGenerationError, match="too large"):
        backend.generate(request_for(backend, "jpg"))


@pytest.mark.asyncio
async def test_durable_workflow_output_can_exceed_inline_limit(make_backend, monkeypatch, tmp_path):
    from tldw_Server_API.app.core.Workflows.adapters.content import image

    content = raster("PNG")
    backend, _ = make_backend(together, content, inline_max_bytes=8, acquisition_max_bytes=4096)
    registry = SimpleNamespace(resolve_backend=lambda name: name, get_adapter=lambda name: backend)
    monkeypatch.setattr(adapter_registry, "get_registry", lambda: registry)
    monkeypatch.setattr(image, "is_test_mode", lambda: False)
    monkeypatch.setattr(image, "resolve_artifacts_dir", lambda _: tmp_path)
    result = await image.run_image_gen_adapter(
        {"backend": backend.name, "prompt": "tree", "save_artifact": False}, {"user_id": "1"}
    )
    assert result["count"] == 1, result
    assert next(tmp_path.glob("generated_*.png")).read_bytes() == content


def test_multimodal_prose_starting_with_url_is_ignored_without_fetch():
    from tldw_Server_API.app.core.Image_Generation.adapters import response_images

    expected = raster("PNG")
    fetched: list[str] = []

    def fail_fetch(url: str) -> tuple[bytes, str]:
        fetched.append(url)
        raise AssertionError(f"unexpected fetch: {url}")

    payload = {
        "choices": [
            {
                "message": {
                    "content": [
                        "https://example.com is the reference style; here is your image:",
                        {"type": "image_url", "image_url": {"url": data_url(expected)}},
                    ]
                }
            }
        ]
    }
    content, content_type = response_images.extract_image_content(
        payload,
        provider="OpenRouter",
        containers=("choices", "message", "content"),
        fetch_url=fail_fetch,
        max_bytes=4096,
    )
    assert fetched == []
    assert (content, content_type) == (expected, "image/png")


def test_decompression_bomb_error_reports_pixel_limit(monkeypatch):
    from tldw_Server_API.app.core.Utils import image_validation

    def raise_bomb(_content: bytes) -> None:
        raise Image.DecompressionBombError("exceeds limit")

    monkeypatch.setattr(image_validation, "validate_image_pixel_limit", raise_bomb)
    with pytest.raises(ImageGenerationError, match="image exceeds pixel limit"):
        utils.validate_and_convert_image_output(
            raster("PNG"),
            "image/png",
            "png",
            max_pixels=1024 * 1024,
            max_bytes=4096,
        )
