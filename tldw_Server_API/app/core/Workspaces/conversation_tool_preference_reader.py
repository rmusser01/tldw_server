"""Typed read-only preference input for unmounted conversation admission."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from tldw_Server_API.app.core.DB_Management.chacha.conversation_tool_preference_store import (
    read_owned_conversation_tool_preference,
)
from tldw_Server_API.app.core.Workspaces.conversation_tool_admission import ConversationToolDisableRead

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.chacha.conversation_store import ConversationScopeRevision
    from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


def read_conversation_tool_disables(
    db: CharactersRAGDB, *, scope: ConversationScopeRevision,
) -> ConversationToolDisableRead | None:
    """Recover a committed preference, distinguishing verified absence from refusal."""
    stored = read_owned_conversation_tool_preference(db.ctx, scope=scope)
    if stored is None:
        return None
    revision, payload = stored
    if payload is None:
        names: frozenset[str] = frozenset()
    else:
        try:
            data = json.loads(payload)
        except (ValueError, RecursionError):
            return None
        if type(data) is not list or any(type(name) is not str for name in data):
            return None
        names = frozenset(data)
        if len(names) != len(data):
            return None
    observed = ConversationToolDisableRead(scope, f"{scope.source_incarnation_id}:{revision}", names)
    return observed if observed._matches(scope) else None
