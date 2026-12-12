"""Accepted import execution keeps source-specific defaults and validation."""

from unittest.mock import Mock

import pytest

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject
from tldw_Server_API.app.core.Chatbooks.chatbook_models import ConflictResolution
from tldw_Server_API.app.core.Chatbooks.services import jobs_worker
from tldw_Server_API.app.core.DB_Management.chacha.chat_copy_authority import ChatCopyAuthority
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import NativeAdmission

pytestmark = pytest.mark.unit


@pytest.fixture
def authority():
    owner_namespace = "a" * 32
    return ChatCopyAuthority(
        FrozenChatSubject(1, "pool-identifier", "1", owner_namespace),
        NativeAdmission("1", 0, owner_namespace),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("format_options,expected", [({}, (True, True)), ({"import_media": False}, (False, True))])
async def test_archive_import_uses_source_defaults(authority, tmp_path, format_options, expected):
    path = tmp_path / "source.chatbook"
    service = Mock()
    service._resolve_import_upload_path.return_value = path
    service._build_import_file_token.return_value = "temp/source.chatbook"
    service._import_chatbook_sync.return_value = (True, "imported", {"imported_items": {}})

    async def finalize(*result):
        return result

    service.finalize_account_restore = finalize
    await jobs_worker._handle_import(service, {"file_token": "temp/source.chatbook", **format_options}, authority)

    service._import_chatbook_sync.assert_called_once_with(
        str(path), None, ConflictResolution.SKIP, False, *expected, admission=authority.admission,
    )


@pytest.mark.asyncio
async def test_openwebui_db_import_requires_a_selected_source_user(authority, tmp_path):
    service = Mock()
    service._resolve_import_upload_path.return_value = tmp_path / "source.db"
    service._build_import_file_token.return_value = "temp/source.db"

    with pytest.raises(ValueError, match="selected_openwebui_user_id is required"):
        await jobs_worker._handle_import(
            service, {"file_token": "temp/source.db", "source_format": "openwebui_db"}, authority,
        )

    service.import_openwebui_db.assert_not_called()
