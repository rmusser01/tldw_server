"""Bounded image checks for VN depth companions and opt-in sprite cutouts."""

from io import BytesIO

from PIL import Image, ImageChops, ImageDraw, ImageOps


def _decode(data: bytes, pixel_limit: int) -> Image.Image:
    """Reject animated, oversized and undecodable inputs before deriving assets."""
    try:
        with Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as source:
            if source.width * source.height > pixel_limit or getattr(source, "is_animated", False):
                raise ValueError("vn_asset_unsupported_derived_image")
            return ImageOps.exif_transpose(source)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("vn_asset_invalid_derived_image") from exc


def depth_size(data: bytes, width: int | None, height: int | None) -> tuple[int, int]:
    """Compare decoded dimensions with the approved parent, never the request size."""
    image = _decode(data, 16_777_216)
    if width not in (None, image.width) or height not in (None, image.height):
        raise ValueError("vn_asset_depth_size_mismatch")
    return image.size


def sprite_cutout(data: bytes) -> tuple[bytes, dict[str, int]]:
    """Trim alpha or remove a near-uniform edge-connected matte, preserving holes."""
    image = _decode(data, 4_194_304).convert("RGBA")
    alpha = image.getchannel("A")
    if alpha.getextrema()[0] == 255:
        rgb = image.convert("RGB")
        matte = rgb.getpixel((0, 0))
        diff = ImageChops.difference(rgb, Image.new("RGB", image.size, matte))
        red, green, blue = diff.split()
        distance = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        for point in ((-1, 0), (0, -1), (-1, -1)):
            pixel = distance.getpixel(point)
            if not isinstance(pixel, int) or pixel > 24:
                raise ValueError("vn_sprite_needs_flat_background")
        # A one-pixel frame connects every exterior region, but not enclosed details.
        mask = ImageOps.expand(distance.point(lambda value: 255 if value > 24 else 0), 1)
        ImageDraw.floodfill(mask, (0, 0), 128)
        alpha = ImageOps.crop(mask, 1).point(lambda value: 0 if value == 128 else 255)
        image.putalpha(alpha)
    bounds = alpha.getbbox()
    if not bounds:
        raise ValueError("vn_sprite_empty_cutout")
    left, top, right, bottom = bounds
    output = BytesIO()
    image.crop(bounds).save(output, format="PNG")
    return output.getvalue(), {"x": left, "y": top, "width": right - left, "height": bottom - top}
