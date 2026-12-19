import base64
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Slides.slides_assets import (
    MAX_RESOLVED_SLIDE_ASSET_BYTES,
    SlidesAssetError,
    parse_slide_asset_ref,
    resolve_slide_asset,
)


def test_parse_slide_asset_ref_accepts_output_refs():
    assert parse_slide_asset_ref("output:123") == ("output", 123)


def test_resolve_slide_asset_reads_output_artifact_bytes(tmp_path, monkeypatch):
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir()
    file_path = outputs_dir / "cover.png"
    raw_bytes = b"png-bytes"
    file_path.write_bytes(raw_bytes)

    fake_db = SimpleNamespace(
        get_output_artifact=lambda output_id: SimpleNamespace(
            id=output_id,
            format="png",
            storage_path="cover.png",
            metadata_json=None,
            title="Cover",
            type="generated_image",
        ),
        resolve_output_storage_path=lambda path_value: str(path_value),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Slides.slides_assets._resolve_output_path_for_user",
        lambda user_id, path_value: file_path,
    )

    resolved = resolve_slide_asset("output:123", collections_db=fake_db, user_id=1)

    assert resolved["mime"] == "image/png"
    assert base64.b64decode(resolved["data_b64"]) == raw_bytes
    assert resolved["download_path"] == "/api/v1/outputs/123/download"


def test_resolve_slide_asset_requires_user_context_for_output_refs():
    with pytest.raises(SlidesAssetError) as exc:
        resolve_slide_asset("output:123")

    assert exc.value.code == "slide_asset_context_required"


def test_resolve_slide_asset_rejects_oversized_files_before_read(tmp_path, monkeypatch):
    file_path = tmp_path / "cover.png"
    file_path.write_bytes(b"x" * (MAX_RESOLVED_SLIDE_ASSET_BYTES + 1))

    fake_db = SimpleNamespace(
        get_output_artifact=lambda output_id: SimpleNamespace(
            id=output_id,
            format="png",
            storage_path="cover.png",
            metadata_json=None,
            title="Cover",
            type="generated_image",
        ),
        resolve_output_storage_path=lambda path_value: str(path_value),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Slides.slides_assets._resolve_output_path_for_user",
        lambda user_id, path_value: file_path,
    )
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self: (_ for _ in ()).throw(AssertionError("read_bytes should not be called")),
    )

    with pytest.raises(SlidesAssetError) as exc:
        resolve_slide_asset(
            "output:123",
            collections_db=fake_db,
            user_id=1,
            max_bytes=MAX_RESOLVED_SLIDE_ASSET_BYTES,
        )

    assert exc.value.code == "slide_asset_too_large"


def test_resolve_slide_asset_enforces_default_size_limit_before_read(tmp_path, monkeypatch):
    file_path = tmp_path / "cover.png"
    file_path.write_bytes(b"x" * (MAX_RESOLVED_SLIDE_ASSET_BYTES + 1))

    fake_db = SimpleNamespace(
        get_output_artifact=lambda output_id: SimpleNamespace(
            id=output_id,
            format="png",
            storage_path="cover.png",
            metadata_json=None,
            title="Cover",
            type="generated_image",
        ),
        resolve_output_storage_path=lambda path_value: str(path_value),
    )
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Slides.slides_assets._resolve_output_path_for_user",
        lambda user_id, path_value: file_path,
    )
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self: (_ for _ in ()).throw(AssertionError("read_bytes should not be called")),
    )

    with pytest.raises(SlidesAssetError) as exc:
        resolve_slide_asset("output:123", collections_db=fake_db, user_id=1)

    assert exc.value.code == "slide_asset_too_large"


@pytest.mark.parametrize("limit", [3, 4, 5])
def test_inline_limit_applies_before_decoding_even_in_the_same_quartet(limit, monkeypatch):
    from tldw_Server_API.app.core.Slides.slides_images import SlidesImageError, validate_images_payload

    image = {"mime": "image/png", "data_b64": base64.b64encode(b"x" * limit).decode()}
    assert validate_images_payload([image], max_bytes=limit)[0]["data_b64"] == image["data_b64"]
    image["data_b64"] = base64.b64encode(b"x" * (limit + 1)).decode()
    monkeypatch.setattr(base64, "b64decode", lambda *a, **kw: pytest.fail("decoded oversized data"))
    with pytest.raises(SlidesImageError, match="image_data_too_large"):
        validate_images_payload([image], max_bytes=limit)


@pytest.mark.parametrize("size", [4, 5, 50])
def test_render_copies_only_bounded_bytes_without_encoding(tmp_path, monkeypatch, size):
    from tldw_Server_API.app.core.Slides import presentation_rendering as renderer
    from tldw_Server_API.app.core.Slides import slides_assets

    source = tmp_path / "cover.png"
    source.write_bytes(b"a" * size)
    db = SimpleNamespace(
        get_output_artifact=lambda _: SimpleNamespace(storage_path=source.name, format="png"),
        resolve_output_storage_path=lambda path: path,
    )
    monkeypatch.setattr(slides_assets, "_resolve_output_path_for_user", lambda *_: source)
    monkeypatch.setattr(renderer, "MAX_RESOLVED_SLIDE_ASSET_BYTES", 4)
    monkeypatch.setattr(base64, "b64encode", lambda *_: pytest.fail("encoded a render-only file"))
    stat = Path.stat
    monkeypatch.setattr(Path, "stat", lambda p, **kw: SimpleNamespace(st_size=4) if p == source else stat(p, **kw))
    original = Path.open
    reads = []

    def open_source(path, *args, **kwargs):
        handle = original(path, *args, **kwargs)
        if path == source:
            read = handle.read

            def bounded(size=-1):
                reads.append(size)
                return read(size)

            handle.read = bounded
        return handle

    monkeypatch.setattr(Path, "open", open_source)
    slide = {"metadata": {"images": [{"asset_ref": "output:7"}]}}
    args = {"temp_dir": tmp_path, "slide_index": 1, "collections_db": db, "user_id": 1}
    if size > 4:
        with pytest.raises(renderer.PresentationRenderError, match="presentation_render_asset_unavailable"):
            renderer._materialize_slide_image(slide, **args)
        assert not list(tmp_path.glob("slide-*"))
    else:
        result = renderer._materialize_slide_image(slide, **args)
        assert result.suffix == ".png"
        assert result.read_bytes() == b"aaaa"
    assert reads and all(0 < count <= 5 for count in reads)


def test_render_rejects_inline_image_before_decode(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Slides import presentation_rendering as renderer

    monkeypatch.setattr(renderer, "MAX_RESOLVED_SLIDE_ASSET_BYTES", 4)
    monkeypatch.setattr(base64, "b64decode", lambda *a, **kw: pytest.fail("decoded oversized image"))
    slide = {"metadata": {"images": [{"mime": "image/png", "data_b64": "QUJDREU="}]}}
    with pytest.raises(renderer.PresentationRenderError, match="presentation_render_asset_invalid"):
        renderer._materialize_slide_image(slide, temp_dir=tmp_path, slide_index=0, collections_db=None, user_id=1)


def test_render_keeps_narration_limit_independent_of_image_limit(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Slides import presentation_rendering as renderer
    from tldw_Server_API.app.core.Slides import slides_assets

    source = tmp_path / "clip.wav"
    source.write_bytes(b"audio")
    db = SimpleNamespace(
        get_output_artifact=lambda _: SimpleNamespace(storage_path=source.name, format="wav"),
        resolve_output_storage_path=lambda path: path,
    )
    monkeypatch.setattr(slides_assets, "_resolve_output_path_for_user", lambda *_: source)
    monkeypatch.setattr(renderer, "MAX_RESOLVED_SLIDE_ASSET_BYTES", 4)
    monkeypatch.setattr(renderer, "MAX_RENDER_AUDIO_ASSET_BYTES", 5)
    slide = {"metadata": {"studio": {"audio": {"asset_ref": "output:7"}}}}
    result = renderer._materialize_slide_audio(slide, temp_dir=tmp_path, slide_index=2, collections_db=db, user_id=1)
    assert result.read_bytes() == b"audio"
