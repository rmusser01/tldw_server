"""Safety and geometry of reviewable VN image derivatives."""

from io import BytesIO

import pytest
from PIL import Image

from tldw_Server_API.app.core.VN_Assets.derived import depth_size, sprite_cutout


def _encode(image: Image.Image) -> bytes:
    """Use real, lossless image data for geometry checks."""
    buf = BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def test_transparent_sprite_preserves_partial_alpha() -> None:
    """Existing transparency takes precedence over color matching."""
    image = Image.new("RGBA", (5, 8))
    image.putpixel((1, 3), (240, 240, 240, 128))
    png, crop = sprite_cutout(_encode(image))
    assert crop == {"x": 1, "y": 3, "width": 1, "height": 1}
    with Image.open(BytesIO(png)) as result:
        assert result.getpixel((0, 0)) == (240, 240, 240, 128)


def test_solid_or_mixed_corners_do_not_create_an_empty_sprite() -> None:
    """A single color and conflicting matte samples both require manual intervention."""
    image = Image.new("RGB", (6, 6), "white")
    with pytest.raises(ValueError, match="empty_cutout"):
        sprite_cutout(_encode(image))
    image.putpixel((0, 0), (0, 0, 0))
    with pytest.raises(ValueError, match="flat_background"):
        sprite_cutout(_encode(image))


def test_depth_rejects_incomplete_bytes_even_with_a_valid_header() -> None:
    """A forged size header alone cannot establish a usable depth map."""
    data = _encode(Image.new("L", (100, 100)))[:32]
    with pytest.raises(ValueError, match="invalid_derived_image"):
        depth_size(data, 100, 100)
