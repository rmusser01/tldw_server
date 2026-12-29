"""Export filenames fit a 255-byte component without shortening the archive title."""

import json
import re
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Chatbooks.chatbook_models import ContentType
from tldw_Server_API.app.core.Chatbooks.chatbook_service import ChatbookService
from tldw_Server_API.tests.Chatbooks import test_chatbook_service

mock_db = test_chatbook_service.mock_db
service = test_chatbook_service.service


@pytest.mark.parametrize("continuation", [True, False])
@pytest.mark.parametrize("title", ["本" * 100, "A" * 100, "A" + "𠀀" * 99], ids=["cjk", "ascii", "mixed"])
async def test_archive_name_fits_and_manifest_keeps_title(service, continuation, title):
    if continuation:
        service._evaluations_db = MagicMock()
        service._evaluations_db.list_runs.return_value = ([{"id": "run-5", "eval_id": "eval_1"}], False)
        cursor = "cursor-4"
        success, message, path = await service.continue_chatbook_export(
            "original",
            [{"evaluation_id": "eval_1", "continuation_token": cursor}],
            name=title,
        )
    else:
        with patch.object(service, "_collect_conversations"):
            success, message, path = await service.create_chatbook(
                name=title,
                description="Filename length",
                content_selections={ContentType.CONVERSATION: ["example"]},
                async_mode=False,
            )
    assert success, message
    assert len(Path(path).name.encode()) <= 255
    with zipfile.ZipFile(path) as archive:
        assert json.loads(archive.read("manifest.json"))["name"] == title


@given(st.text(alphabet="漢𠀀é123! _", max_size=100).map(lambda value: value * 10))
def test_sanitized_name_uses_longest_complete_prefix(title):
    timestamp = "20261214_111222"
    filename = ChatbookService._build_export_filename(title, timestamp)
    stem, suffix = filename.rsplit("_" + timestamp + "_", 1)
    assert re.fullmatch(r"[0-9a-f]{8}\.zip", suffix)
    sanitized = "".join(c if c.isalnum() or c in "_-" else "_" for c in title) or "chatbook"
    assert sanitized.startswith(stem) and stem
    assert len(filename.encode()) <= 255
    if stem != sanitized:
        assert len(filename.encode()) + len(sanitized[len(stem)].encode()) > 255


def test_empty_name_uses_default_and_preserves_distinct_suffixes():
    first, second = (ChatbookService._build_export_filename("", "20261214_111222") for _ in range(2))
    assert first.startswith("chatbook_20261214_111222_")
    assert first != second
