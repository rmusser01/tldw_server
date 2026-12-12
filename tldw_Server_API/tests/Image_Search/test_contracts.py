"""Original arguments must survive strict image-search validation unchanged."""

import pytest
from pydantic import ValidationError

from tldw_Server_API.app.core.Image_Search.contracts import ImageSearchRequest


def test_inline_control_character_is_not_repaired():
    with pytest.raises(ValidationError):
        ImageSearchRequest.model_validate({"image_base64": "aG\x00k=", "mime_type": "image/png"})


def test_omitted_limit_survives_validation():
    request = ImageSearchRequest.model_validate({"upload_id": 1})
    assert "limit" not in request.model_fields_set
    assert request.limit is None


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"upload_id": None},
        {"upload_id": True},
        {"upload_id": "1"},
        {"upload_id": 0},
        {"upload_id": 1, "image_url": None},
        {"upload_id": 1, "image_base64": "aGk="},
        {"upload_id": 1, "mime_type": "image/png"},
        {"image_base64": "aGk="},
        {"image_base64": "aGk=", "mime_type": "image/gif"},
        {"image_base64": " aGk=", "mime_type": "image/png"},
        {"image_base64": "data:image/png;base64,aGk=", "mime_type": "image/png"},
        {"upload_id": 1, "limit": True},
        {"upload_id": 1, "limit": 26},
        {"upload_id": 1, "limit": None},
        {"upload_id": 1, "query": " "},
        {"upload_id": 1, "query": "x" * 501},
        {"upload_id": 1, "backend": "x" * 65},
        {"upload_id": 1, "language": "x" * 17},
        {"upload_id": 1, "unknown": 1},
        {"image_url": "file:///tmp/x.png"},
        {"image_url": "https://user:pass@example.com/a.png"},
        {"image_url": "https://127.0.0.1/a"},
        {"image_url": "https://example.com/a\x00.png"},
        {"image_url": "https://example.com/" + "x" * 8192},
    ],
)
def test_invalid_original_arguments_are_rejected(raw):
    with pytest.raises(ValidationError):
        ImageSearchRequest.model_validate(raw)


def test_options_trim_without_mutating_image_source():
    request = ImageSearchRequest.model_validate(
        {"image_url": "https://example.com/a.png", "query": " lamp ", "language": " en "}
    )
    assert (request.query, request.language, request.image_url) == ("lamp", "en", "https://example.com/a.png")


def test_encoded_size_checked_before_decode():
    with pytest.raises(ValidationError):
        ImageSearchRequest.model_validate({"image_base64": "A" * (4 * 1024 * 1024 + 4), "mime_type": "image/png"})


@pytest.mark.parametrize(
    "keys",
    [
        (),
        ("upload_id",),
        ("image_url",),
        ("image_base64",),
        ("upload_id", "image_url"),
        ("upload_id", "image_base64"),
        ("image_url", "image_base64"),
        ("upload_id", "image_url", "image_base64"),
    ],
    ids=["none", "upload", "url", "inline", "upload-url", "upload-inline", "url-inline", "all-three"],
)
def test_exactly_one_original_source(keys):
    values = {"upload_id": 1, "image_url": "https://example.com/a.png", "image_base64": "aGk="}
    raw = {key: values[key] for key in keys}
    if "image_base64" in keys:
        raw["mime_type"] = "image/png"
    if len(keys) == 1:
        assert ImageSearchRequest.model_validate(raw)
    else:
        with pytest.raises(ValidationError):
            ImageSearchRequest.model_validate(raw)
