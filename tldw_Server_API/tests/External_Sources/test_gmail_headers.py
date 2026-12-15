"""Gmail message and MIME part header handling."""

import base64
from collections.abc import Iterator

import pytest

from tldw_Server_API.app.services import connectors_worker as worker

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("headers", [None, "Subject: Hello", {"name": "Subject", "value": "Hello"}])
def test_gmail_ignores_malformed_header_lists(headers: object) -> None:
    assert worker._gmail_headers_map({"headers": headers}) == {}


def test_gmail_message_uses_first_usable_header() -> None:
    headers = [
        None,
        "bad entry",
        {"name": "  ", "value": "ignored"},
        {"name": "SUBJECT", "value": "  "},
        {"name": " Subject ", "value": " Budget Update "},
        {"name": "subject", "value": "Late duplicate"},
    ]
    assert worker._gmail_headers_map({"headers": headers}) == {"subject": "Budget Update"}


def test_nested_attachment_uses_first_usable_headers_in_one_pass() -> None:
    class Headers(list[object]):
        passes = 0

        def __iter__(self) -> Iterator[object]:
            self.passes += 1
            return super().__iter__()

    headers = Headers(
        [
            None,
            "bad entry",
            {"name": "Content-Disposition", "value": " "},
            {"name": " Content-DISPOSITION ", "value": " Attachment "},
            {"name": "content-disposition", "value": "inline"},
            {"name": "content-id", "value": "  "},
            {"name": "Content-ID", "value": " <first> "},
            {"name": "CONTENT-ID", "value": "<second>"},
        ]
    )
    attachment = {
        "mimeType": "text/plain",
        "headers": headers,
        "body": {"data": base64.urlsafe_b64encode(b"Attachment").decode()},
    }
    payload = {"parts": [{"mimeType": "multipart/mixed", "parts": [attachment]}]}

    (item,) = worker._collect_gmail_attachments(payload)
    assert item["disposition"] == "Attachment"
    assert item["content_id"] == "<first>"
    assert headers.passes == 1
    assert worker._collect_gmail_body_text(payload) == ""
