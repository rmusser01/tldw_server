"""Regression coverage for forwarded correspondence and stdlib email isolation."""

from __future__ import annotations

import importlib
import multiprocessing
import sys
from email import contentmanager, policy
from email.message import EmailMessage, Message

import pytest


def _forwarded_correspondence() -> bytes:
    """Build a thread with plain/HTML alternatives, inline HTML and two attachments."""
    original = EmailMessage()
    original["Subject"] = "Agenda"
    original.set_content("Bring the agenda.")

    reply = EmailMessage()
    reply["Subject"] = "Meeting room"
    reply.set_content("<p>The room is reserved.</p>", subtype="html", disposition="inline")
    reply.add_attachment(original, filename="agenda.eml")

    cover = EmailMessage()
    cover["Subject"] = "Next Tuesday"
    cover.set_content("Meet on Tuesday.", disposition="inline")
    cover.add_alternative("<p>Tuesday's HTML edition.</p>", subtype="html")
    cover.add_attachment(reply, filename="résumé.eml")
    return cover.as_bytes()


@pytest.mark.parametrize(
    ("enabled", "depth", "levels", "skip_reason"),
    [(False, 3, 1, "disabled"), (True, 1, 1, "depth_limit"), (True, 2, 2, "depth_limit"), (True, 3, 3, None)],
)
def test_forwarded_correspondence_respects_each_boundary(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
    depth: int,
    levels: int,
    skip_reason: str | None,
) -> None:
    """Each permitted level owns its body, filename and immediate attachment."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Email.Email_Processing_Lib import process_email_task

    data = _forwarded_correspondence()
    serialized = []
    as_bytes = Message.as_bytes

    def record_serialization(message: Message, *args, **kwargs) -> bytes:
        serialized.append(message["Subject"])
        return as_bytes(message, *args, **kwargs)

    monkeypatch.setattr(Message, "as_bytes", record_serialization)
    result = process_email_task(
        file_bytes=data,
        filename="cover.eml",
        perform_chunking=False,
        ingest_attachments=enabled,
        max_depth=depth,
    )

    expected = [
        ("cover.eml", "Next Tuesday", "Meet on Tuesday.", ["résumé.eml"]),
        ("résumé.eml", "Meeting room", "The room is reserved.", ["agenda.eml"]),
        ("agenda.eml", "Agenda", "Bring the agenda.", []),
    ]
    for level, (filename, subject, body, attachments) in enumerate(expected[:levels], start=1):
        assert result["status"] == "Success"
        assert result["content"] == body
        assert result["metadata"]["filename"] == filename
        email = result["metadata"]["email"]
        assert email["subject"] == subject
        assert [item["name"] for item in email["attachments"]] == attachments
        if level < levels:
            assert email["attachments"][0]["extraction_status"] == "captured"
            (result,) = result["children"]
        else:
            assert "children" not in result
            if attachments:
                assert email["attachments"][0]["extraction_reason"] == skip_reason
    assert set(serialized) <= {row[1] for row in expected[1:levels]}


@pytest.mark.parametrize(
    ("extract", "reason"),
    [(False, "disabled"), (True, "mime_not_allowed")],
)
def test_inline_international_message_is_an_attachment(extract: bool, reason: str) -> None:
    """A forwarded UTF-8 message with only a Content-ID still owns its descendants."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Email.Email_Processing_Lib import process_email_task

    inner = EmailMessage(policy=policy.SMTPUTF8)
    inner["Subject"] = "Réunion"
    inner.set_content("Le café est réservé.")
    inner.add_attachment(b"menu", maintype="application", subtype="pdf", filename="menu.pdf")
    outer = EmailMessage(policy=policy.SMTPUTF8)
    outer.set_content("See you there.")
    outer.add_attachment(inner, subtype="global", disposition="inline", cid="<invitation>")
    result = process_email_task(
        file_bytes=outer.as_bytes(),
        filename="invitation.eml",
        perform_chunking=False,
        extract_attachments=extract,
        max_depth=2,
    )
    assert result["content"] == "See you there."
    assert "children" not in result
    assert result["metadata"]["email"]["attachments"] == [
        {
            "name": "<invitation>",
            "content_type": "message/global",
            "content_id": "<invitation>",
            "disposition": "inline",
            "size": None,
            "extraction_status": "skipped",
            "extraction_reason": reason,
        }
    ]


def _check_stdlib_email_in_fresh_interpreter() -> None:
    """Capture the standard handlers before ingestion has had a chance to import."""
    module_name = "tldw_Server_API.app.core.Ingestion_Media_Processing.Email.Email_Processing_Lib"
    assert module_name not in sys.modules
    original_attach = EmailMessage.add_attachment
    original_set = contentmanager.set_message_content
    original_handler = policy.default.content_manager.set_handlers[Message]

    for _ in range(3):
        if module_name in sys.modules:
            importlib.reload(sys.modules[module_name])
        else:
            importlib.import_module(module_name)
        assert EmailMessage.add_attachment is original_attach
        assert contentmanager.set_message_content is original_set
        assert policy.default.content_manager.set_handlers[Message] is original_handler
        inner = EmailMessage()
        inner.set_content("See you on Tuesday.")
        outer = EmailMessage()
        outer.add_attachment(inner, filename="invitation.eml")
        (attached,) = outer.iter_attachments()
        assert attached.get_content_type() == "message/rfc822"
        assert attached.get_content().get_content() == "See you on Tuesday.\n"


def test_import_and_reloads_preserve_process_wide_email_behavior() -> None:
    """The test suite itself may already have imported ingestion."""
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        pool.apply_async(_check_stdlib_email_in_fresh_interpreter).get(timeout=120)
