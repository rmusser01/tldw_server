"""Decode static originals safely without resizing or re-encoding."""

import io

import pytest
from PIL import Image

from tldw_Server_API.app.core.Image_Search.contracts import ImageLimits, ImageSearchError
from tldw_Server_API.app.core.Image_Search.images import validate_image


def image_bytes(format="PNG", size=(20, 10), animated=False):
    output = io.BytesIO()
    image = Image.new("RGB", size, "red")
    if animated:
        image.save(
            output, format=format, save_all=True, append_images=[Image.new("RGB", size, "blue")], duration=100, loop=0
        )
    else:
        image.save(output, format=format)
    return output.getvalue()


LIMITS = ImageLimits(100000, 100000, frozenset({"image/png", "image/jpeg", "image/webp"}))


@pytest.mark.parametrize("format,mime", [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")])
def test_valid_static_original_is_preserved(format, mime):
    data = image_bytes(format)
    resolved = validate_image(data, mime, LIMITS)
    assert (resolved.data, resolved.mime_type, resolved.width, resolved.height, resolved.public_url) == (
        data,
        mime,
        20,
        10,
        None,
    )


@pytest.mark.parametrize(
    "data,mime,limits,reason",
    [
        (b"not an image", None, LIMITS, "unsupported_image"),
        (image_bytes(), "image/jpeg", LIMITS, "unsupported_image"),
        (image_bytes("GIF"), "image/gif", LIMITS, "unsupported_image"),
        (image_bytes(animated=True), "image/png", LIMITS, "unsupported_image"),
        (image_bytes(), "image/png", ImageLimits(1, 100000, LIMITS.mime_types), "image_limit_exceeded"),
        (image_bytes(), None, ImageLimits(100000, 199, LIMITS.mime_types), "image_limit_exceeded"),
        (image_bytes(), None, ImageLimits(100000, 200, LIMITS.mime_types, 19), "image_limit_exceeded"),
        (image_bytes(), None, ImageLimits(100000, 200, LIMITS.mime_types, None, 9), "image_limit_exceeded"),
        (image_bytes(), None, ImageLimits(100000, 200, frozenset({"image/jpeg"})), "unsupported_image"),
        (image_bytes()[:-15], "image/png", LIMITS, "unsupported_image"),
        (image_bytes("JPEG")[:200], "image/jpeg", LIMITS, "unsupported_image"),
    ],
)
def test_invalid_or_over_limit_images_are_rejected(data, mime, limits, reason):
    with pytest.raises(ImageSearchError) as error:
        validate_image(data, mime, limits)
    assert error.value.reason_code == reason


def test_decompression_warning_is_rejected(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 150)
    with pytest.raises(ImageSearchError) as error:
        validate_image(image_bytes(), None, LIMITS)
    assert error.value.reason_code == "image_limit_exceeded"
