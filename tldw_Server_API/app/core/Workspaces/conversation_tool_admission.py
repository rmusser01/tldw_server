"""Unmounted deny-only projection for the native read-only Workspace catalog."""

from __future__ import annotations

from dataclasses import dataclass

from tldw_Server_API.app.core.DB_Management.chacha.conversation_store import ConversationScopeRevision
from tldw_Server_API.app.core.MCP_unified.modules.registry import (
    WORKSPACE_PREVIEW_TOOLS,
    WorkspaceToolDefinitionRevision,
)
from tldw_Server_API.app.core.Persona.policy_evaluator import WorkspaceToolDecision

_NATIVE_NAMES = frozenset(name for _, name in WORKSPACE_PREVIEW_TOOLS)
_HEX = frozenset("0123456789abcdef")
_Definitions = dict[str, WorkspaceToolDefinitionRevision]
_DefinitionSnapshot = tuple[tuple[str, WorkspaceToolDefinitionRevision], ...]


def _is_workspace_scope(scope: ConversationScopeRevision | None) -> bool:
    return (
        type(scope) is ConversationScopeRevision
        and scope._is_well_formed()
        and scope.scope_type == "workspace"
    )


def _hex_token(value: str, size: int) -> bool:
    return type(value) is str and len(value) == size and set(value) <= _HEX


def _definition_snapshot(definitions: _Definitions | None) -> _DefinitionSnapshot | None:
    if type(definitions) is not dict or len(definitions) > len(_NATIVE_NAMES):
        return None
    items = tuple(definitions.items())
    if any(
        type(name) is not str
        or name not in _NATIVE_NAMES
        or type(revision) is not WorkspaceToolDefinitionRevision
        or not _hex_token(revision.token, 32)
        or not _hex_token(revision.definition_sha256, 64)
        for name, revision in items
    ):
        return None
    return tuple(sorted(items))


@dataclass(frozen=True, slots=True)
class ConversationToolDisableRead:
    """One trusted preference read, including a witness for verified absence.

    The reader must not reuse a revision across an edit or reset, even if the
    same disabled names recur. An unavailable or corrupt read is not this type.
    """

    scope: ConversationScopeRevision
    revision: str
    disabled_names: frozenset[str]

    def _matches(self, scope: ConversationScopeRevision) -> bool:
        return (
            _is_workspace_scope(self.scope)
            and self.scope == scope
            and type(self.revision) is str
            and 0 < len(self.revision) <= 128
            and self.revision.isascii()
            and self.revision.isprintable()
            and self.revision == self.revision.strip()
            and type(self.disabled_names) is frozenset
            and len(self.disabled_names) <= len(_NATIVE_NAMES)
            and all(type(name) is str and name in _NATIVE_NAMES for name in self.disabled_names)
        )


def _valid_decision(decision: WorkspaceToolDecision) -> bool:
    if type(decision) is not WorkspaceToolDecision:
        return False
    posture = decision.disposition
    cap = decision.max_calls_per_turn
    return (
        type(posture) is str
        and posture in ("allow", "ask", "deny", "conditional")
        and (cap is None or (type(cap) is int and cap > 0))
        and type(decision.requires_confirmation) is bool
        and (posture not in ("ask", "allow") or decision.requires_confirmation == (posture == "ask"))
    )


@dataclass(frozen=True, slots=True)
class CapturedConversationToolDisables:
    """Frozen conversation restrictions, not cached policy or authority to execute."""

    _preference: ConversationToolDisableRead
    _definitions: _DefinitionSnapshot

    def project(
        self,
        *,
        scope: ConversationScopeRevision | None,
        definitions: _Definitions | None,
        decisions: dict[str, WorkspaceToolDecision] | None,
    ) -> dict[str, WorkspaceToolDecision] | None:
        """Filter current server decisions; None is refusal and {} is explicitly empty."""
        if (
            not _is_workspace_scope(scope)
            or scope != self._preference.scope
            or _definition_snapshot(definitions) != self._definitions
            or type(decisions) is not dict
            or len(decisions) > len(self._definitions)
        ):
            return None
        known = {name for name, _ in self._definitions}
        current = tuple(decisions.items())
        if any(type(name) is not str or name not in known or not _valid_decision(decision) for name, decision in current):
            return None
        return {
            name: decision
            for name, decision in current
            if name not in self._preference.disabled_names and decision.disposition != "deny"
        }


def capture_conversation_tool_disables(
    *,
    scope: ConversationScopeRevision | None,
    observed: ConversationToolDisableRead | None,
    current: ConversationToolDisableRead | None,
    observed_definitions: _Definitions | None,
    current_definitions: _Definitions | None,
) -> CapturedConversationToolDisables | None:
    """Capture matching observations from trusted reads, without performing any read."""
    if (
        scope is None
        or not _is_workspace_scope(scope)
        or type(observed) is not ConversationToolDisableRead
        or type(current) is not ConversationToolDisableRead
        or not observed._matches(scope)
        or not current._matches(scope)
        or observed != current
    ):
        return None
    definitions = _definition_snapshot(observed_definitions)
    if definitions is None or definitions != _definition_snapshot(current_definitions):
        return None
    return CapturedConversationToolDisables(observed, definitions)
