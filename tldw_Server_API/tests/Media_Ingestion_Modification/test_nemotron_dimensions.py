"""Exercise Nemotron page fitting without running a model."""

from io import BytesIO

import pytest
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image

from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends import nemotron_parse as nemotron

pytestmark = pytest.mark.unit


def _page(size):
    output = BytesIO()
    with Image.new("L", size, 255) as image:
        image.save(output, format="PNG")
    return output.getvalue()


def _dimensions(data):
    with Image.open(BytesIO(data)) as image:
        return image.size


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((1200, 1600), (1200, 1600)),
        ((512, 640), (1024, 1280)),
        ((700, 700), (1280, 1280)),
        ((900, 2600), (709, 2048)),
        ((2400, 960), (1648, 659)),
        ((1600, 800), (1648, 824)),
        ((800, 1600), (1024, 2048)),
        ((1649, 1800), (1648, 1799)),
        ((1300, 2049), (1299, 2048)),
        ((1648, 800), (1648, 800)),
    ],
)
def test_fit_range_prioritizes_maxima_without_stretching(monkeypatch, size, expected):
    monkeypatch.setenv("NEMOTRON_RESIZE_MODE", "fit_range")
    source = _page(size)
    prepared = nemotron._prepare_image_bytes(source)
    assert _dimensions(prepared) == expected
    if size == expected:
        assert prepared == source


@pytest.mark.parametrize(("mode", "size"), [("none", (2000, 1200)), ("fit_max", (300, 320))])
def test_no_resize_retains_original_bytes(monkeypatch, mode, size):
    monkeypatch.setenv("NEMOTRON_RESIZE_MODE", mode)
    source = _page(size)
    assert nemotron._prepare_image_bytes(source) == source


def test_remote_and_local_fallback_use_same_bounded_page(monkeypatch):
    monkeypatch.setenv("NEMOTRON_MODE", "auto")
    monkeypatch.setenv("NEMOTRON_RESIZE_MODE", "fit_range")
    monkeypatch.setenv("NEMOTRON_VLLM_URL", "http://ocr.invalid")
    observed = []

    def remote(data, *_):
        observed.append(("remote", _dimensions(data)))
        return ""

    def local(data, *_):
        observed.append(("local", _dimensions(data)))
        return "local result"

    monkeypatch.setattr(nemotron, "_ocr_via_vllm", remote)
    monkeypatch.setattr(nemotron, "_ocr_via_transformers", local)
    result = nemotron.NemotronParseBackend().ocr_image_structured(_page((2400, 960)))
    assert result.text == "local result"
    assert observed == [("remote", (1648, 659)), ("local", (1648, 659))]


@given(width=st.integers(1, 100_000), height=st.integers(1, 100_000), fit_range=st.booleans())
def test_fit_dimensions_are_bounded_and_proportional(width, height, fit_range):
    w, h = nemotron._fit_dimensions(width, height, fit_range=fit_range)
    assert 1 <= w <= 1648
    assert 1 <= h <= 2048
    assert abs(w * height - h * width) <= width + height
    if not fit_range:
        assert w <= width and h <= height
    elif max(1024 / width, 1280 / height) <= min(1648 / width, 2048 / height):
        assert w >= 1024 and h >= 1280
