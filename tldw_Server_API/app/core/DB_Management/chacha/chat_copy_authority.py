"""Server-only original owner authority for managed chat content copies."""

from dataclasses import dataclass

from tldw_Server_API.app.core.AuthNZ.dsr_execution_types import FrozenChatSubject

from .native_ownership_types import NativeAdmission


@dataclass(frozen=True)
class ChatCopyAuthority:
    """One original open admission and the permanent subject that issued it."""

    subject: FrozenChatSubject
    admission: NativeAdmission

    def __post_init__(self) -> None:
        if (
            type(self.subject) is not FrozenChatSubject
            or type(self.admission) is not NativeAdmission
            or self.subject.client_id != self.admission.client_id
            or self.subject.owner_namespace_id != self.admission.owner_namespace_id
        ):
            raise ValueError("invalid_chat_copy_authority")
