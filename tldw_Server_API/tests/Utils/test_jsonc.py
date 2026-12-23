"""Shared JSONC comment stripping preserves JSON token boundaries."""

import json

import pytest

from tldw_Server_API.app.core.Utils.jsonc import strip_jsonc_comments


def test_comments_preserve_escaped_strings_and_crlf():
    raw = '{"url":"https://example.invalid/a//b", "note":"quote: \\"/* text */" /* block */}// tail\r\n'

    assert json.loads(strip_jsonc_comments(raw)) == {
        "url": "https://example.invalid/a//b",
        "note": 'quote: "/* text */',
    }


@pytest.mark.parametrize("raw", ['{"a": 1} /* open', '{"a": 1/* block */2}'])
def test_comments_cannot_hide_invalid_json(raw):
    with pytest.raises(json.JSONDecodeError):
        json.loads(strip_jsonc_comments(raw))
