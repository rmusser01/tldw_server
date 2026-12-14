"""Round-trip PNG palette and color-key alpha through character storage."""

import base64
import io
from pathlib import Path

import httpx
import pytest
from PIL import Image

from tldw_Server_API.app.core.AuthNZ.settings import get_settings, reset_settings
from tldw_Server_API.app.core.Character_Chat.modules.character_db import _prepare_character_data_for_db_storage


def _png(mode: str, size: tuple[int, int] = (2, 1)) -> str:
    image = Image.new(mode, size)
    if mode == "P":
        image.putpalette([255, 0, 0, 0, 0, 255])
        image.putdata([0, 1])
        image.info["transparency"] = 0
    elif mode == "RGB" and size == (2, 1):
        image.putdata([(255, 0, 0), (0, 0, 255)])
        image.info["transparency"] = (0, 0, 255)
    elif mode == "L":
        image.putdata([0, 1])
        image.info["transparency"] = 0
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _alpha(value: str) -> list[int]:
    with Image.open(io.BytesIO(base64.b64decode(value))) as stored:
        assert stored.format == "WEBP"
        rgba = stored.convert("RGBA")
        return [rgba.getpixel((x, 0))[3] for x in (0, 1)]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(("first", "second"), [("P", "RGB"), ("RGB", "P")])
async def test_character_create_and_update_round_trip_png_transparency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: str, second: str
) -> None:
    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    reset_settings()
    try:
        from tldw_Server_API.app.main import app

        expected = {"P": [0, 255], "RGB": [255, 0]}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"X-API-KEY": get_settings().SINGLE_USER_API_KEY},
        ) as client:
            created = await client.post(
                "/api/v1/characters/", json={"name": f"Alpha {first}", "image_base64": _png(first)}
            )
            assert created.status_code == 201, created.text
            data = created.json()
            url = f"/api/v1/characters/{data['id']}"
            updated = await client.put(
                url, params={"expected_version": data["version"]}, json={"image_base64": _png(second)}
            )
            assert updated.status_code == 200, updated.text
            fetched = await client.get(url)
            assert fetched.status_code == 200, fetched.text
            assert _alpha(data["image_base64"]) == expected[first]
            assert _alpha(fetched.json()["image_base64"]) == expected[second]
    finally:
        reset_settings()


@pytest.mark.unit
def test_grayscale_transparency_includes_zero_as_a_color_key() -> None:
    data = _prepare_character_data_for_db_storage({"image_base64": _png("L")})
    assert _alpha(base64.b64encode(data["image"]).decode("ascii")) == [0, 255]


@pytest.mark.unit
@pytest.mark.parametrize(("size", "expected"), [((32, 48), (32, 48)), ((1024, 512), (512, 256))])
def test_opaque_rgb_storage_preserves_dimensions_or_scales_to_fit(
    size: tuple[int, int], expected: tuple[int, int]
) -> None:
    data = _prepare_character_data_for_db_storage({"image_base64": _png("RGB", size)})
    with Image.open(io.BytesIO(data["image"])) as stored:
        assert (stored.format, stored.mode, stored.size) == ("WEBP", "RGB", expected)
