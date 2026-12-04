"""Original owner authority carried by linked Research handoffs."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject, execution_json
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import (
    NativeAdmission,
    decode_native_admission,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
    from tldw_Server_API.app.core.DB_Management.ResearchSessionsDB import ResearchChatHandoffRow


class ResearchHandoffRejected(ValueError):
    """The original authority cannot publish to this destination."""

    retryable = False


@dataclass(frozen=True)
class OriginalResearchChat:
    """The accepted chat in the original owner namespace and account pool."""

    chat_id: str
    admission: NativeAdmission
    subject: FrozenChatSubject

    def __post_init__(self) -> None:
        if (
            type(self.chat_id) is not str
            or not 0 < len(self.chat_id) <= 255
            or self.chat_id != self.chat_id.strip()
            or not isinstance(self.admission, NativeAdmission)
            or not isinstance(self.subject, FrozenChatSubject)
            or self.subject.client_id != self.admission.client_id
            or self.subject.owner_namespace_id != self.admission.owner_namespace_id
        ):
            raise ResearchHandoffRejected("research_chat_original_invalid")

    def encode_subject(self) -> str:
        return execution_json(asdict(self.subject))


@dataclass(frozen=True)
class AcceptedResearchChat(OriginalResearchChat):
    """Keep the configured owner handle until the synchronous Research insert commits."""

    database: CharactersRAGDB

    @contextmanager
    def guard_insert(self) -> Iterator[None]:
        """Serialize the Research receipt commit with owner closure and target deletion."""
        from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
        from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError, NotFoundError

        with chacha_operation(independent=True), self.database.transaction() as conn:
            try:
                self.database.require_chat_write_admission(self.admission, conn=conn)
                self.database.message_store._lock_history_owner(conn, self.chat_id, self.subject.client_id)
            except NotFoundError:
                raise ValueError("chat_handoff.chat_id is not owned by the current user or was not found") from None
            except ConflictError:
                raise ResearchHandoffRejected("research_chat_original_unavailable") from None
            yield


def read_original_research_chat(handoff: ResearchChatHandoffRow) -> OriginalResearchChat:
    """Decode the immutable stored original, including exact JSON shape."""
    try:
        admission = decode_native_admission(handoff.chat_admission_json, expected_client_id=handoff.owner_user_id)
        raw_subject = handoff.chat_subject_json
        if type(raw_subject) is not str or len(raw_subject) > 8192:
            raise ValueError
        original = OriginalResearchChat(handoff.chat_id, admission, FrozenChatSubject(**json.loads(raw_subject)))
        # Canonical equality rejects duplicate keys, unknown fields and alternate coercions.
        if original.encode_subject() != raw_subject:
            raise ValueError
    except (ValueError, TypeError, RecursionError):
        raise ResearchHandoffRejected("research_chat_original_invalid") from None
    return original


async def _native_repo():
    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import AuthnzNativeStorageRepo

    return AuthnzNativeStorageRepo(await get_db_pool())


async def accept_original_research_chat(owner_user_id: int, chat_id: str) -> AcceptedResearchChat:
    """Capture the original authority and configured handle used during Research acceptance."""
    from tldw_Server_API.app.core.Character_Chat import chacha_db_provider as provider
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    chat_id = chat_id.strip()
    if not chat_id:
        raise ValueError("chat_handoff.chat_id is required")
    chat_db = await provider.get_chacha_db_for_owner(owner_user_id)
    try:
        admission = await provider.capture_owner_chat_write_admission(owner_user_id, chat_db)
        native = await _native_repo()
        subject = await native.resolve_original_chat_subject(
            client_id=admission.client_id, owner_namespace_id=admission.owner_namespace_id
        )
        if subject.user_id != owner_user_id:
            raise ResearchHandoffRejected("research_chat_original_invalid")
        return AcceptedResearchChat(chat_id, admission, subject, chat_db)
    except ConflictError:
        raise ResearchHandoffRejected("research_chat_original_unavailable") from None


async def open_original_research_chat(original: OriginalResearchChat) -> CharactersRAGDB:
    """Resolve and verify both the retained subject and its live destination."""
    from tldw_Server_API.app.core.Character_Chat import chacha_db_provider as provider
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import ConflictError

    subject = original.subject
    native = await _native_repo()
    try:
        resolved = await native.resolve_original_chat_subject(
            client_id=subject.client_id, owner_namespace_id=subject.owner_namespace_id
        )
        if resolved != subject or await native.subject_pool_identity(subject.user_id) != subject.user_pool_id:
            raise ResearchHandoffRejected("research_chat_original_unavailable")
        return await provider.get_chacha_db_for_owner(
            subject.user_id, expected_owner_namespace_id=subject.owner_namespace_id
        )
    except (ValueError, ConflictError, FileNotFoundError):
        raise ResearchHandoffRejected("research_chat_original_unavailable") from None


async def presented_research_chat(handoff: ResearchChatHandoffRow | None) -> str | None:
    """Keep optional Chat reads independent of Research availability."""
    if handoff is None:
        return None
    from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import chacha_operation
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDBError

    try:
        original = read_original_research_chat(handoff)
        chat_db = await open_original_research_chat(original)
        with chacha_operation(independent=True):
            conversation = await asyncio.to_thread(chat_db.get_conversation_by_id, original.chat_id)
        if conversation is not None and conversation["client_id"] == original.subject.client_id:
            return original.chat_id
    except (CharactersRAGDBError, OSError, RuntimeError, ValueError):
        return None
    return None
