"""Conversation ownership and scope validation for Chat."""

from __future__ import annotations

from typing import Any, Literal, Protocol

from fastapi import HTTPException, status
from pydantic import BaseModel, ValidationError, model_validator

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


class _ConversationOwner(Protocol):
    @property
    def id(self) -> int | str | None: ...


class ConversationScopeParams(BaseModel):
    """Scope parameters for filtering conversations by global or workspace scope."""

    scope_type: Literal["global", "workspace"] = "global"
    workspace_id: str | None = None

    @model_validator(mode="after")
    def _validate_workspace_scope(self) -> "ConversationScopeParams":
        if self.scope_type == "workspace" and not self.workspace_id:
            raise ValueError("workspace_id is required when scope_type='workspace'")
        if self.scope_type == "global":
            self.workspace_id = None
        return self


def _resolve_conversation_scope(
    scope_type: Literal["global", "workspace"] | None,
    workspace_id: str | None,
) -> ConversationScopeParams:
    try:
        return ConversationScopeParams(
            scope_type=scope_type or "global",
            workspace_id=workspace_id,
        )
    except ValidationError as exc:
        detail = exc.errors()[0].get("msg") if exc.errors() else str(exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=detail,
        ) from exc


def _scoped_conversation_fields(conversation: dict[str, Any]) -> dict[str, Any]:
    return {
        "scope_type": conversation.get("scope_type") or "global",
        "workspace_id": conversation.get("workspace_id"),
    }


def require_live_conversation(db: CharactersRAGDB, conversation_id: str) -> dict[str, Any]:
    """Require a live saved target. Callers still decide ownership and assistant matching."""
    conversation = db.get_conversation_by_id(conversation_id)
    if not conversation or conversation.get("deleted"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
    return conversation


def _verify_conversation_ownership(
    db: CharactersRAGDB,
    conversation_id: str,
    current_user: _ConversationOwner,
    scope: ConversationScopeParams | None = None,
    *,
    use_stored_scope: bool = False,
    conceal_foreign: bool = False,
) -> dict[str, Any]:
    """Verify ownership and scope, retaining Chat's concealed foreign-target denial."""
    conversation = require_live_conversation(db, conversation_id)
    conv_client_id = conversation.get("client_id")
    user_id = current_user.id
    ownership_error = HTTPException(
        status_code=status.HTTP_404_NOT_FOUND if conceal_foreign else status.HTTP_403_FORBIDDEN,
        detail="Conversation not found" if conceal_foreign else "Forbidden for this conversation",
    )
    if conv_client_id is None or user_id is None:
        raise ownership_error
    try:
        if int(conv_client_id) != int(user_id):
            raise ownership_error
    except (TypeError, ValueError):
        if str(conv_client_id) != str(user_id):
            raise ownership_error from None
    expected_scope = scope or (
        _resolve_conversation_scope(**_scoped_conversation_fields(conversation))
        if use_stored_scope else ConversationScopeParams()
    )
    conversation_scope = conversation.get("scope_type") or "global"
    conversation_workspace_id = conversation.get("workspace_id")
    if conversation_scope != expected_scope.scope_type:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
    if (
        expected_scope.scope_type == "workspace"
        and conversation_workspace_id != expected_scope.workspace_id
    ):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")
    return conversation
